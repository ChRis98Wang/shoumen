"""Paired T1 depth histories and contact-free relative scoring labels."""
import argparse
from pathlib import Path
import sys
from hashlib import sha256

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from scripts.encode_depth_cnn import delivered_windows
from scripts.train_depth_cnn import cap_pixels
from shoumen.ego_clock import CAMERA_HZ, CONTROLS_PER_CAPTURE, PREDICTOR_TIMING
from shoumen.lab_runtime import open_ego_scene
from shoumen.perception.depth_cnn import walker_metadata
from shoumen.perception.ego_depth import EGO
from shoumen.perception.head_camera import CameraMount, rotation_from_xyzw
from shoumen.perception.relative_memory import level, front_toes
from shoumen.perception.ego_fusion import (
    FORECAST_STEPS, FUSED_PROTOCOL, exposure, fusion_layout,
)
from shoumen.soccer.shooting import BALL, sample_shots
from shoumen.timing import CONTROL_HZ, PHYSICS_STEPS_PER_CONTROL


def people_negatives(active, seed):
    """Reserve one quarter of populated scenes without consuming the shot or sensor RNG."""
    rng = torch.Generator(device=active.device).manual_seed(seed ^ 0x71A9)
    return active & (torch.rand(active.shape, device=active.device, generator=rng) < .25)


def optical_heads(heads, position, origins, rotation, cam):
    """Keep only projected centres with visible person pixels on this exposure."""
    delta = heads + (origins - position)[:, None]
    optical = (delta @ rotation - cam.translation[:, None]) @ rotation_from_xyzw(cam.q)
    u, v, _, index = cap_pixels(optical.flatten(0, 1))
    changed = cam.people.occluded.flatten(1).gather(1, index.reshape(len(heads), -1))
    in_view = (u >= 0) & (v >= 0) & (u < EGO.width) & (v < EGO.height)
    keep = (cam.people.layout[..., 0] > 0) & in_view.view_as(heads[..., 0]) & (optical[..., 2] > .35)
    keep &= changed.view(*keep.shape, 9).sum(-1) >= 4
    return optical.masked_fill(~keep[..., None], 0.)


@torch.no_grad()
def collect(env, args):
    n, device = env.num_envs, env.device
    ids = torch.arange(n, device=device)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    mount = CameraMount.from_json(args.calibration)
    rates_rng = torch.Generator(device=device).manual_seed(args.seed ^ 0x7195)
    walking = getattr(args, "walking_people", False)
    people = walking or getattr(args, "people", False)
    if walking:
        from shoumen.perception.ego_tof import FmnCamera as Camera, PROFILE_SEED, RAMP_CONTROLS
    else:
        from shoumen.perception.ego_camera import EgoDepthCamera as Camera
    cam = Camera(env.body.model, args.calibration, randomize=True,
                 generator=torch.Generator(device=device).manual_seed(args.seed ^ 0x3713))
    if people:
        cam.enable_people(env.scene.env_origins, args.seed)
        if walking:
            cam.profile_rng.manual_seed(PROFILE_SEED ^ args.seed)
            cam.steps.fill_(RAMP_CONTROLS)
            cam.people.walking = cam.people.mix_with_clear = True
        cam.people.record_occlusion = args.images
    cam.reset(0., ids)
    if args.images:
        images, received, optical_truth, occlusion, heads = [], [], [], [], []
        def save_frame(depth, arrived):
            images.append(depth.half().cpu())
            received.append(arrived.cpu())
        cam.record_depth = save_frame
    delay = cam.buffer.sampled_delay_s
    shots = sample_shots(n, generator=rng)
    env.reset_ball(ids, shots.position, shots.velocity, shots.angular_velocity)
    if people:
        no_ball = people_negatives(cam.people.active, args.seed)
        # The default park (4, 2) is in the ToF image. Park behind the goal instead.
        env.reset_ball(no_ball, (-10., 2., BALL.radius))
    nod = torch.rand(n, device=device, generator=rng) < 0.5
    phase = torch.rand(n, device=device, generator=rng) * 6.283185
    stance = env.body.stance.expand(n, -1)
    motion = stance.new_tensor([0., .11, -.22] * 2 + [0., -.11, .22] * 2)
    sensor, flags, labels, midpoints, tilt, rotation, fk_error = [], [], [], [], [], [], []
    # Keep exposures from 0 through 1.2 s and enough future labels for the last launch.
    last_capture = round(1.2 * CAMERA_HZ) * CONTROLS_PER_CAPTURE
    for tick in range(last_capture + max(FORECAST_STEPS) + 1):
        if tick:
            delta = (torch.sin(phase + tick * (9.0 / CONTROL_HZ)) * nod).unsqueeze(1)
            env.step_physics(stance + delta * motion, ticks=PHYSICS_STEPS_PER_CONTROL)
        # Simulator positions are used solely for rendering and scoring.
        labels.append(env.ball_position.clone())
        if tick % CONTROLS_PER_CAPTURE or tick > last_capture:
            continue
        sample = env.body.feedback()
        if walking and args.images:
            # render() advances the pose by one exposure.
            centers = cam.people.head_centers()[..., :3]
        point, ok = cam.optical_detection(env.body.manager.get_state_0(), sample.base_pose)
        jitter = torch.randn(n, 14, device=device, generator=cam.generator) * .005
        enc = sample.q + jitter[:, :12]
        rp = sample.rpy[:, :2] + jitter[:, 12:]
        dq, gyro = env.body.proprioceptive_rates(sample)
        sensor.append(exposure(point, enc, rp, mount, stance, dq, gyro, noise_rng=rates_rng))
        flags.append(ok)
        tilt.append(sample.rpy[:, :2].clone())
        R = rotation_from_xyzw(sample.base_pose[:, 3:])
        rotation.append(R)
        if args.images:
            # Only for optical supervision. Neither absolute position nor yaw is saved.
            delta = env.ball_position + env.scene.env_origins - sample.base_pose[:, :3]
            local = torch.bmm(delta[:, None], R).squeeze(1) - cam.translation
            xyz = torch.bmm(local[:, None], rotation_from_xyzw(cam.q)).squeeze(1)
            if people:
                xyz = xyz.masked_fill(no_ball[:, None], 0.)
                # Store only the nine supervision pixels, never the full segmentation mask.
                index = cap_pixels(xyz)[-1]
                occlusion.append(cam.people.occluded.flatten(1).gather(1, index))
                if walking:
                    heads.append(optical_heads(centers, sample.base_pose[:, :3], env.scene.env_origins, R, cam))
            optical_truth.append(xyz)
        midpoints.append(env.front_foot_positions.mean(1))
        actual = (sample.toe_positions - sample.base_pose[:, None, :3]) @ R
        fk_error.append((actual - front_toes(sample.q)).norm(dim=-1))
    labels = torch.stack(labels)
    sensor, flags = torch.stack(sensor), torch.stack(flags)
    Y, use, key, pitches = [], [], [], []
    for i in range(2, len(sensor)):
        future = i * CONTROLS_PER_CAPTURE + torch.tensor(FORECAST_STEPS, device=device)
        offset = labels[future].transpose(0, 1) - midpoints[i][:, None]
        target = level(offset @ rotation[i], tilt[i][:, None])
        touch = env.robot_touch_tick[:, None]
        good = ((touch == 0) | (touch > future * PHYSICS_STEPS_PER_CONTROL)) & (target[..., 0] >= -0.07)
        if people:
            good &= ~no_ball[:, None]
            target = target.masked_fill(no_ball[:, None, None], 0.)
        Y.append(target)
        use.append(good & target.isfinite().all(-1))
        key.append((target[..., 0] < .50) & good)
        pitches.append(tilt[i][:, 1])
    # Only relative features and relative labels leave the simulator.
    data = {name: torch.stack(rows, 1).cpu() for name, rows in
            dict(y=Y, use=use, key=key, pitch=pitches).items()}
    data.update(x=delivered_windows(sensor, flags, delay).cpu(), ego_timing=PREDICTOR_TIMING, people=people,
                walking_people=walking,
                forecast_steps=FORECAST_STEPS, protocol=FUSED_PROTOCOL, layout=fusion_layout(),
                calibration_sha256=sha256(args.calibration.read_bytes()).hexdigest(),
                seed=args.seed, nod=nod.cpu(), rolling=shots.rolling.cpu(), delay=delay.cpu())
    if people:
        data.update(people_active=cam.people.active.cpu(), no_ball=no_ball.cpu())
        data["rolling"] &= ~data["no_ball"]
        print(dict(people=int(data["people_active"].sum()), no_ball=int(data["no_ball"].sum())), flush=True)
    if not data["x"].isfinite().all() or (data["x"][..., 7] > data["x"][..., -1]).any():
        raise ValueError("Invalid exposure timeline")
    fk = torch.stack(fk_error)
    print(dict(seed=args.seed, shots=n, shape=list(data['x'].shape), max_fk_m=fk.max().item(),
               median_fk_m=fk.median().item(), valid_targets=int(data['use'].sum()),
               near_targets=int(data['key'].sum()), pitch_p95_rad=float(data['pitch'].abs().quantile(.95))), flush=True)
    if fk.quantile(.99) > 0.001:
        raise RuntimeError("T1-V2 geometry does not match the FK")
    if args.images:
        data["depth"] = torch.cat(images).reshape(len(sensor), n, 190, 288)
        data["received"] = torch.cat(received).reshape(len(sensor), n)
        data["optical_label"] = torch.stack(optical_truth).cpu()
        if people:
            data["cap_occluded"] = torch.stack(occlusion).cpu()
        if walking:
            data.update(head_optical=torch.stack(heads).cpu(), **walker_metadata())
        # Body-only channels. Never substitute the baseline ball positions for the CNN.
        data["body"] = sensor[..., 3:].cpu()
        data["stance"] = env.body.stance.cpu()
    torch.save(data, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", action="store_true", help="Archive noisy depth and optical supervision for the CNN")
    parser.add_argument("--people", action="store_true", help="Add human distractors and populated no-ball scenes")
    parser.add_argument("--walking-people", action="store_true", help="Include walking people, no-ball and clear scenes")
    parser.add_argument("--num-envs", type=int, default=2048)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, default=Path("runs/calibration/head_camera.json"))
    args = parser.parse_args()
    if args.output.exists() or args.num_envs <= 0:
        parser.error("Use a new output file and a positive environment count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sys.argv[:] = sys.argv[:1]
    torch.set_num_threads(1)

    def make_cfg():
        from shoumen.tasks.goalkeeper_direct.config.t1.planner_pitch import PlannerPitchEnvCfg

        cfg = PlannerPitchEnvCfg()
        cfg.scene.num_envs = args.num_envs
        cfg.seed = args.seed
        return cfg

    with open_ego_scene(make_cfg, args.num_envs) as (cfg, _):
        from shoumen.sim.lab31_backend import KeeperPitchRuntime
        from shoumen.tasks.goalkeeper_direct.config.t1.planner_pitch import PlannerPitchEnv

        class CollectionPitch(KeeperPitchRuntime, PlannerPitchEnv):
            pass

        env = CollectionPitch(cfg)
        try:
            env.reset(seed=args.seed)
            collect(env, args)
        finally:
            env.close()
