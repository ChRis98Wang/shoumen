"""Paired 10 Hz T1 depth histories and contact-free relative scoring labels."""
import argparse
from pathlib import Path
import sys
from hashlib import sha256

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shoumen.lab_runtime import open_ego_scene
from shoumen.perception.head_camera import CameraMount, rotation_from_xyzw
from shoumen.perception.relative_memory import level, front_toes
from shoumen.perception.ego_fusion import (
    FORECAST_STEPS, FUSED_PROTOCOL, exposure, fused_history, fusion_layout,
)
from shoumen.soccer.shooting import sample_shots
from shoumen.timing import CONTROL_HZ, CONTROLS_PER_STEP, PHYSICS_STEPS_PER_CONTROL, PLANNER_HZ


@torch.no_grad()
def collect(env, args):
    from shoumen.perception.ego_camera import EgoDepthCamera

    n, device = env.num_envs, env.device
    ids = torch.arange(n, device=device)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    mount = CameraMount.from_json(args.calibration)
    rates_rng = torch.Generator(device=device).manual_seed(args.seed ^ 0x7195)
    cam = EgoDepthCamera(env.body.model, args.calibration, randomize=True,
                         generator=torch.Generator(device=device).manual_seed(args.seed ^ 0x3713))
    cam.reset(0., ids)
    if args.images:
        images, received, optical_truth = [], [], []
        def save_frame(depth, arrived):
            images.append(depth.half().cpu())
            received.append(arrived.cpu())
        cam.record_depth = save_frame
    delay = cam.buffer.sampled_delay_s
    shots = sample_shots(n, generator=rng)
    env.reset_ball(ids, shots.position, shots.velocity, shots.angular_velocity)
    nod = torch.rand(n, device=device, generator=rng) < 0.5
    phase = torch.rand(n, device=device, generator=rng) * 6.283185
    stance = env.body.stance.expand(n, -1)
    motion = stance.new_tensor([0., .11, -.22] * 2 + [0., -.11, .22] * 2)
    sensor, flags, labels, times, midpoints, tilt, rotation, fk_error = [], [], [], [], [], [], [], []
    # Keep exposures from 0 through 1.2 s and enough future labels for the last launch.
    last_capture = 12 * CONTROLS_PER_STEP
    for tick in range(last_capture + max(FORECAST_STEPS) + 1):
        if tick:
            delta = (torch.sin(phase + tick * (9.0 / CONTROL_HZ)) * nod).unsqueeze(1)
            env.step_physics(stance + delta * motion, ticks=PHYSICS_STEPS_PER_CONTROL)
        # Simulator positions are used solely for rendering and scoring.
        labels.append(env.ball_position.clone())
        if tick % CONTROLS_PER_STEP or tick > last_capture:
            continue
        sample = env.body.feedback()
        point, ok = cam.optical_detection(env.body.manager.get_state_0(), sample.base_pose)
        jitter = torch.randn(n, 14, device=device, generator=cam.generator) * .005
        enc = sample.q + jitter[:, :12]
        rp = sample.rpy[:, :2] + jitter[:, 12:]
        dq, gyro = env.body.proprioceptive_rates(sample)
        sensor.append(exposure(point, enc, rp, mount, stance, dq, gyro, noise_rng=rates_rng))
        flags.append(ok)
        times.append(tick / CONTROL_HZ)
        tilt.append(sample.rpy[:, :2].clone())
        R = rotation_from_xyzw(sample.base_pose[:, 3:])
        rotation.append(R)
        if args.images:
            # Only for optical supervision. Neither absolute position nor yaw is saved.
            delta = env.ball_position + env.scene.env_origins - sample.base_pose[:, :3]
            local = torch.bmm(delta[:, None], R).squeeze(1) - cam.translation
            optical_truth.append(torch.bmm(local[:, None], rotation_from_xyzw(cam.q)).squeeze(1))
        midpoints.append(env.front_foot_positions.mean(1))
        actual = (sample.toe_positions - sample.base_pose[:, None, :3]) @ R
        fk_error.append((actual - front_toes(sample.q)).norm(dim=-1))
    labels = torch.stack(labels)
    times = torch.tensor(times, device=device, dtype=torch.float64)
    sensor, flags = torch.stack(sensor), torch.stack(flags)
    X, Y, use, key, pitches = [], [], [], [], []
    for i in range(2, len(times)):
        # Four *delivered* slots, never a future exposure or a repeated frame.
        newest = i - (delay * PLANNER_HZ).ceil().long()
        j = newest[:, None] + torch.arange(-3, 1, device=device)
        index = j.clamp_min(0)
        ages = (times[i] - times[index]).float()
        visible = flags[index, ids[:, None]] & (j >= 0)
        X.append(fused_history(sensor[index, ids[:, None]], ages.masked_fill(j < 0, -1.), visible))
        future = i * CONTROLS_PER_STEP + torch.tensor(FORECAST_STEPS, device=device)
        offset = labels[future].transpose(0, 1) - midpoints[i][:, None]
        target = level(offset @ rotation[i], tilt[i][:, None])
        touch = env.robot_touch_tick[:, None]
        good = ((touch == 0) | (touch > future * PHYSICS_STEPS_PER_CONTROL)) & (target[..., 0] >= -0.07)
        Y.append(target)
        use.append(good & target.isfinite().all(-1))
        key.append((target[..., 0] < .50) & good)
        pitches.append(tilt[i][:, 1])
    # Only relative features and relative labels leave the simulator.
    data = {name: torch.stack(rows, 1).cpu() for name, rows in
            dict(x=X, y=Y, use=use, key=key, pitch=pitches).items()}
    data.update(forecast_steps=FORECAST_STEPS, protocol=FUSED_PROTOCOL, layout=fusion_layout(),
                calibration_sha256=sha256(args.calibration.read_bytes()).hexdigest(),
                seed=args.seed, nod=nod.cpu(), rolling=shots.rolling.cpu(), delay=delay.cpu())
    if not data["x"].isfinite().all() or (data["x"][..., 7] > data["x"][..., -1]).any():
        raise ValueError("Invalid exposure timeline")
    fk = torch.stack(fk_error)
    print(dict(seed=args.seed, shots=n, shape=list(data['x'].shape), max_fk_m=fk.max().item(),
               median_fk_m=fk.median().item(), valid_targets=int(data['use'].sum()),
               near_targets=int(data['key'].sum()), pitch_p95_rad=float(data['pitch'].abs().quantile(.95))), flush=True)
    if fk.quantile(.99) > 0.001:
        raise RuntimeError("T1-V2 geometry does not match the FK")
    if args.images:
        data["depth"] = torch.cat(images).reshape(len(times), n, 190, 288)
        data["received"] = torch.cat(received).reshape(len(times), n)
        data["optical_label"] = torch.stack(optical_truth).cpu()
        # Body-only channels. Never substitute the baseline ball positions for the CNN.
        data["body"] = sensor[..., 3:].cpu()
        data["stance"] = env.body.stance.cpu()
    torch.save(data, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", action="store_true", help="Archive noisy depth and optical supervision for the CNN")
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
