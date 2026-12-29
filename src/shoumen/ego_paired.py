"""Record the frozen first-shot ToF evaluation and its paired empty net."""

from hashlib import sha256
import json
import time

import numpy as np
import torch

from shoumen.ego_clock import DECISIONS_PER_CAPTURE, EGO_TIMING, PLANNER_HZ, PLANNER_PREPARATION_STEPS
from shoumen.ego_score import (
    ALL_SEEDS, CAPTURE_MS, FORECAST_STEPS as SCORING_STEPS, HORIZON_MS, N_ENVS, STEPS, TICK_MS,
    fixed_gap_action, require, same_fields, same_people_fixture,
)
from shoumen.learning.front_pair import decode_gap, decode_midpoint_curves, front_pair_geometry
from shoumen.learning.goal_curve import CURVE_PROFILE
from shoumen.learning.keeper_execution import ground_mask
from shoumen.learning.planner import policy_observation
from shoumen.learning.shot_reward import CATCH
from shoumen.planner_run import _environment_identity, _load_checkpoint, _verify_identity, make_env_policy
from shoumen.perception.ego_fusion import FORECAST_STEPS
from shoumen.perception.ego_tof import RAMP_CONTROLS
from shoumen.timing import ACTIVE_STEPS, KEY_STEPS, PHYSICS_HZ
from shoumen.soccer.shooting import GOAL_HEIGHT, GOAL_WIDTH, sample_shots


def _cpu(value):
    return value.detach().cpu().numpy().copy()


def _archive(out, name, fields):
    with (out / f"{name}.npz").open("xb") as stream:
        np.savez_compressed(stream, **{
            key: _cpu(value) if torch.is_tensor(value) else value
            for key, value in fields.items()
        })


def _stamp(out, event, **fields):
    row = dict(epoch=time.time(), event=event, **fields)
    with (out / "time.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
    print(row, flush=True)


def _fixture(env, obs):
    body, cam, core = env.body, env._camera, env.core
    robot = body.robot.data
    fixture = dict(
        pos=env.ball_position, vel=env.ball_velocity, spin=env.ball_angular_velocity,
        origin=body.origin - env.scene.env_origins, axes=body.axes,
        world_origin=env.scene.env_origins, initial_feet=core._initial_feet,
        root=robot.root_link_pose_w.torch, root_velocity=robot.root_com_vel_w.torch,
        joint=robot.joint_pos.torch, joint_vel=robot.joint_vel.torch,
        mass=robot.body_mass.torch, inertia=robot.body_inertia.torch,
        com=robot.body_com_pos_b.torch, cam_delay=cam.buffer.sampled_delay_s,
        obs=obs["policy"], feet=env.front_foot_positions, toe_offsets=body._toe_centers,
        weights=core._weights, first_image_features=env._track.samples[:, -1],
        first_detection=env._track.visible[:, -1],
    )
    for source, keys in (
        (body, "_gain _pulse _pulse_start _mu _restitution"),
        (core, "_delay _sensor_bias _action_delay _sensors _targets"),
        (cam, "q translation scale steps sigma rect miss holes"),
    ):
        fixture.update({key: getattr(source, key) for key in keys.split()})
    if cam.people is not None:
        fixture["people_layout"] = cam.people.layout
    result = {key: _cpu(value) for key, value in fixture.items()}
    # The paired replay checks this metadata along with all sampled initial states.
    result.update(goal_width_m=np.array(GOAL_WIDTH), goal_height_m=np.array(GOAL_HEIGHT),
                  curve_profile=np.array(CURVE_PROFILE))
    if cam.people is not None and getattr(cam.people, "walking", False):
        result["walking_people"] = np.array(True)
    if EGO_TIMING != "standard":
        result["ego_timing"] = np.array(EGO_TIMING)
    return result


def _pack(records):
    return {
        key: torch.stack([row[key] for row in records]) if torch.is_tensor(value)
        else np.array([row[key] for row in records])
        for key, value in records[0].items()
    }


def _reset_camera_profile(cam, state, profile):
    """Replay the same camera draws at either end of the ToF curriculum."""
    require(profile in ("light", "full"), "Unknown ToF profile")
    steps = RAMP_CONTROLS if profile == "full" else 0
    cam.profile_rng.set_state(state)
    cam.steps.fill_(steps)
    return steps


def _play_action(proposed, live, eligible, fixed_gap_m):
    """Override only the gap of a committing packet, leaving the archived sample intact."""
    action = proposed.clone()
    if fixed_gap_m is not None:
        action[live & eligible & (proposed[:, 0] != 0), 13] = fixed_gap_action(fixed_gap_m)
    action[~live] = 0
    return action


class _PairedExposures:
    """Replay full camera batches so a reset elsewhere cannot shift a live lane's noise."""

    def __init__(self, env, arm):
        self.env, self.arm, self.cam = env, arm, env._camera
        self.capture = env._capture
        self.lanes = torch.arange(env.num_envs, device=env.device)
        self.frames = []
        if arm is None:
            env._capture = self
            return
        self.render = self.cam.people.render
        require(self.cam.record_depth is None and self.cam.training_chunk >= env.num_envs,
                "People A/B needs one full detector batch per exposure")
        if arm == "clear":
            # Keep sampling exactly the same people and RNG stream without painting them.
            self.cam.people.render = lambda *args: None
        else:
            self.cam.people.record_occlusion = True
        env._capture = self

    def __call__(self, ids=None):
        ms = self.env._ticks * TICK_MS
        if ids is not None and ms:
            # First shots only. Ignore later episode resets, which take no simulated time.
            return self.capture(ids)
        if ids is None and DECISIONS_PER_CAPTURE > 1:
            self.cam.advance_controls()
            if ms % CAPTURE_MS:
                return
            ids = self.lanes
        if self.arm is None:
            return self.capture(ids)
        if ids is not None:
            require(torch.equal(ids, self.lanes), "Expected cameras in launch order")
        streams = (self.cam.profile_rng, self.env._vision_rng, self.env._rates_rng)
        state = torch.stack([g.get_state() for g in streams])

        def record(depth, received):
            pixels = torch.zeros_like(received, dtype=torch.int32)
            if self.arm == "people":
                pixels = (self.cam.people.occluded & (depth > 0)).sum((1, 2), dtype=torch.int32)
            self.frames.append(dict(ms=ms, sensor_rng=state, received=received.clone(), pixels=pixels))

        self.cam.record_depth = record
        try:
            self.capture(ids)
        finally:
            self.cam.record_depth = None

    def close(self):
        self.env._capture = self.capture
        if self.arm is not None:
            self.cam.people.render = self.render
            self.cam.people.record_occlusion = False


@torch.inference_mode()
def play(env, app, args):
    """Play one paired seed in an initialized ToF environment."""
    import warp as wp

    n, device = env.num_envs, env.device
    require(args.seed in ALL_SEEDS and n == N_ENVS, "Paired evaluation requires a fixed seed and 256 lanes")
    fixed_gap_m = getattr(args, "fixed_gap_m", None)
    if fixed_gap_m is not None:
        require(abs(decode_gap(fixed_gap_action(fixed_gap_m)) - fixed_gap_m) < 1e-7,
                "Unexpected gap decoder for paired evaluation")
    require(CATCH.preparation_steps == PLANNER_PREPARATION_STEPS
            and ACTIVE_STEPS == 25 and FORECAST_STEPS == SCORING_STEPS,
            "Expected the 50 Hz Keeper preview and frozen forecast")

    out, reference = args.out_dir, args.reference
    people_ab_arm = getattr(args, "people_ab_arm", None)
    if people_ab_arm:
        require(env._camera.people is not None and fixed_gap_m is None
                and people_ab_arm == ("people" if reference is not None else "clear"),
                "People A/B requires --people on both arms, a clear reference and no gap override")
    ckpt = _load_checkpoint(args.checkpoint)
    _verify_identity(ckpt["identity"], _environment_identity(env))
    _stamp(out, "checkpoint", update=ckpt["updates"], seed=args.seed, path=str(args.checkpoint),
           goal_width_m=GOAL_WIDTH, goal_height_m=GOAL_HEIGHT, curve_profile=CURVE_PROFILE,
           tof_profile=args.tof_profile, ego_timing=EGO_TIMING, fixed_gap_m=fixed_gap_m, people_ab_arm=people_ab_arm)
    policy = make_env_policy(env, tuple(ckpt["identity"]["skills"])).eval()
    policy.load_state_dict(ckpt["policy"])
    cam, core, body = env._camera, env.core, env.body
    draws = sample_shots(n, generator=torch.Generator(device=device).manual_seed(args.seed))

    model = body.model
    world = model.body_world.numpy()
    ids = []
    for name in ("FL_FOOT_Link", "FR_FOOT_Link"):
        group = [i for i, label in enumerate(model.body_label) if label.endswith("/" + name)]
        group.sort(key=lambda i: world[i])
        require(world[group].tolist() == list(range(n)), f"Expected one {name} per lane")
        ids.append(group)
    toe_ids = torch.tensor(ids, device=device).T.contiguous()

    rng = (core._rng, core._transport_rng, env._vision_rng, env._rates_rng, cam.profile_rng, body._rng, env._shot_rng)
    if cam.people is not None:
        rng += (cam.people.rng,)
        people_state = cam.people.rng.get_state()
    streams = []
    if reference is not None:
        with np.load(reference / "rng.npz", allow_pickle=False) as saved:
            streams = list(torch.from_numpy(saved["states"]))
        require(len(streams) == STEPS, "Expected one RNG state per decision")

    # These tensors replay the simulator settling inputs across Kit launches.
    # The actor still reads only the normal environment observation.
    inputs = dict(
        q=body.initial.q, rpy=body.initial.rpy, toes=body.initial.toe_positions,
        pose=body.initial.base_pose, vel=body.initial.base_velocity, joint_pos=body._joint_pos,
        joint_vel=body._joint_vel, origin=body.origin, axes=body.axes,
    )
    if reference is not None:
        with np.load(reference / "settled.npz", allow_pickle=False) as saved:
            for key, value in inputs.items():
                value.copy_(torch.as_tensor(saved[key], device=device))
        # These two caches were built from this process's original settled pose.
        core._initial_feet.copy_(core._local(body.initial.toe_positions))
        core._initial_gap.copy_(front_pair_geometry(core._initial_feet).actual_m)
    _archive(out, "settled", inputs)

    episode_seconds = env.episode_seconds
    profile = cam.profile_rng.get_state()
    record_pitch_tick, run_control, submit = env._record_pitch_tick, env._run_control, env._submit
    base = None
    packets = torch.zeros(n, 14, device=device)
    fire = torch.full((n,), -1, device=device, dtype=torch.long)
    curves = torch.zeros(n, 5, 3, device=device)
    gaps = torch.zeros(n, device=device)
    viewer = None
    exposure_log = _PairedExposures(env, people_ab_arm) if people_ab_arm or DECISIONS_PER_CAPTURE > 1 else None
    try:
        for arm in ("A",) if reference is not None else ("A", "empty"):
            _stamp(out, "reset", arm=arm)
            env.episode_seconds = HORIZON_MS / 1000
            profile_steps = _reset_camera_profile(cam, profile, args.tof_profile)
            if cam.people is not None:
                cam.people.rng.set_state(people_state)
            obs, _ = env.reset(seed=args.seed)
            require(env._ticks == 0, "Nonzero launch time")
            initial = _fixture(env, obs)
            require((initial["steps"] == profile_steps).all(), "ToF ramp changed at reset")
            _archive(out, f"{arm}_initial", initial)
            if reference is not None:
                with np.load(reference / "A_initial.npz", allow_pickle=False) as saved:
                    compare = same_people_fixture if people_ab_arm else same_fields
                    compare(initial, dict(saved), "Candidate initial state")
            if base is None:
                base = initial
                origins = env.scene.env_origins
                torch.testing.assert_close(env.ball_position, draws.position + origins - origins, atol=0, rtol=0)
                require(torch.equal(env.ball_velocity, draws.velocity), "Ball launch velocity mismatch")
                require(torch.equal(env.ball_angular_velocity, draws.angular_velocity), "Ball launch spin mismatch")
                _archive(out, "draw", vars(draws))
            else:
                same_fields(initial, base, "Empty net initial state")
                _stamp(out, "fixture_check", arm=arm, difference={})
            if arm == "empty":
                # Keep the same pitch and shot with the keeper out of the goal mouth.
                pose = body.initial.base_pose.clone()
                pose[:, 1] += 6.0
                body.robot.write_root_link_pose_to_sim_index(root_pose=pose)
                env.sim.forward()
                require((env.front_foot_positions[..., 1] > 5).all(), "Keeper not displaced")
                require(torch.equal(env.ball_position, torch.as_tensor(base["pos"], device=device)), "Ball moved")
                require(torch.equal(env.ball_velocity, draws.velocity), "Ball launch velocity mismatch")
                require(torch.equal(env.ball_angular_velocity, draws.angular_velocity), "Ball launch spin mismatch")

            if arm == "A" and getattr(args, "gui", False):
                from shoumen.ego_gui import KeeperWindow

                key_steps = torch.tensor(KEY_STEPS, device=device)
                viewer = KeeperWindow(model, env.scene.env_origins.cpu().tolist(), args.gui_env, args.gui_speed)
                if cam.people is not None and getattr(cam.people, "walking", False) and people_ab_arm != "clear":
                    viewer.set_walkers(initial["people_layout"])
                viewer.record(body.manager.get_state_0())

            history, controls, decisions = [], [], []
            live = torch.ones(n, dtype=torch.bool, device=device)

            def capture_tick():
                record_pitch_tick()
                history.append((env._previous_ball.clone(),
                                wp.to_torch(body.manager.get_state_0().body_q)[toe_ids],
                                env._ball_contacts.clone()))

            def capture_control(acquire):
                start, frame = core._start.clone(), core._frame.clone()
                result = run_control(acquire)
                pose = body.robot.data.root_link_pose_w.torch.clone()
                pose[:, :3] -= env.scene.env_origins
                controls.append(dict(
                    tick=env._ticks, pose=pose, feet=env.front_foot_positions,
                    ball=env.ball_position, velocity=env.ball_velocity, skill=core.skill_ids.clone(),
                    frame=frame, start=start, goal=env.goal_tick.clone(), touch=env.robot_touch_tick.clone(),
                    front=env.front_ball_touch_tick.clone(), ground=env.ground_touch_tick.clone(),
                    post=env.frame_touch_tick.clone(), fell=result[1].clone(), held=result[2].clone(),
                    invalid=result[3].clone(), exposure=env._track.last_read.clone(),
                    visible=env._visible_history[:, -1].clone(), capture=env._track.stamp[:, -1].clone(),
                    ready=env._track.ready[:, -1].clone(), seen=env._track.visible[:, -1].clone(),
                ))
                if arm == "A":
                    # Copy before another control or an autoreset mutates the buffers.
                    controls[-1].update(support=ground_mask(body), front_q=core._previous_q[:, :6].clone(),
                                        front_target=core._targets[:, -1, :6].clone())
                if viewer is not None and viewer.running:
                    # Record before the planner step can reset a terminal world.
                    # During empty-net collection only replay the recorded keeper.
                    if arm == "A":
                        weights = core._weights[key_steps[core.skill_ids], 0, None]
                        target = (weights @ core._points).squeeze(1)
                        key_z = (body.axes[:, 2] * target).sum(1) + (body.origin - env.scene.env_origins)[:, 2]
                        viewer.record(body.manager.get_state_0(), dict(controls[-1], key_z=key_z))
                    else:
                        viewer.pump()
                return result

            def capture_submit(action):
                eligible, accepted = submit(action)
                row.update(eligible=eligible.clone(), accepted=accepted.clone(), points=core._points.clone(),
                           gap=env._command_gap.clone(), first_active=core._start.clone())
                if arm == "A":
                    take = accepted & live
                    fire[take] = j
                    packets[take] = action[take]
                    curves[take] = core._points[take]
                    gaps[take] = env._command_gap[take]
                return eligible, accepted

            env._record_pitch_tick, env._run_control, env._submit = capture_tick, capture_control, capture_submit
            for j in range(STEPS):
                require(env._ticks == j * (PHYSICS_HZ // PLANNER_HZ), "Unexpected decision tick")
                if j == len(streams):
                    streams.append([g.get_state() for g in rng])
                else:
                    for generator, state in zip(rng, streams[j], strict=True):
                        generator.set_state(state)
                now = env._ticks / PHYSICS_HZ
                features, mask = env._track.features(now)
                observation = policy_observation(obs, n)
                proposed = policy.act(observation, deterministic=True)[0]
                if arm == "A":
                    eligible = mask[:, -1] & (observation[:, 186] > .5)
                    action = _play_action(proposed, live, eligible, fixed_gap_m)
                else:
                    action = torch.zeros_like(proposed)
                row = dict(
                    ms=env._ticks * TICK_MS, live=live.clone(), proposed=proposed,
                    action=action.clone(), features=features.clone(), valid=mask.clone(),
                    yaw=body.feedback().rpy[:, 2].clone(), mid=env.front_foot_positions.mean(1),
                    slots=env._track.slots(now).clone(),
                    rng=sha256(b"".join(g.get_state().cpu().numpy().tobytes() for g in rng)).hexdigest(),
                    obs=observation.clone(),
                )
                obs, _, term, trunc, info = env.step(action)
                row.update(term=term.clone(), trunc=trunc.clone(), end_goal=info["goal_tick"].clone(),
                           end_touch=info["robot_touch_tick"].clone(), invalid=info["invalid_transition"].clone())
                decisions.append(row)
                live &= ~(term | trunc)
                if arm == "empty" and not live.any():
                    break

            if arm == "A" and viewer is not None:
                viewer.complete = True
            _archive(out, f"{arm}_controls", _pack(controls))
            _archive(out, f"{arm}_decisions", _pack(decisions))
            _archive(out, f"{arm}_physics", dict(zip(("ball", "toes", "contacts"), map(torch.stack, zip(*history)))))
            if arm == "A":
                if people_ab_arm:
                    _archive(out, "people_ab", dict(
                        arm=people_ab_arm, checkpoint_sha256=sha256(args.checkpoint.read_bytes()).hexdigest(),
                        predictor_sha256=env._track.sha256, **_pack(exposure_log.frames),
                    ))
                _, decoded = decode_midpoint_curves(
                    packets[:, 0].long(), packets[:, 1:13].reshape(n, 4, 3),
                    torch.as_tensor(initial["initial_feet"], device=device), tables=core._midpoint_tables,
                )
                require(torch.equal(decoded[fire >= 0], curves[fire >= 0]), "Curve packet mismatch")
                require(torch.equal(decode_gap(packets[:, 13])[fire >= 0], gaps[fire >= 0]), "Gap mismatch")
                packet = dict(packet=packets, fire=fire, points=curves, gap=gaps)
                if fixed_gap_m is not None:
                    packet["fixed_gap_m"] = fixed_gap_m
                _archive(out, "original_packet", packet)
            _stamp(out, "finished", arm=arm, steps=j + 1, physics_ms=len(history) * TICK_MS, commits=fire.tolist())
            env._record_pitch_tick, env._run_control, env._submit = record_pitch_tick, run_control, submit
        _archive(out, "rng", dict(states=torch.stack([torch.stack(list(states)) for states in streams])))
        if viewer is not None and viewer.running:
            print(f"Trajectories saved to {out}. Close the Newton window to finish.", flush=True)
            viewer.review()
    finally:
        if exposure_log is not None:
            exposure_log.close()
        env.episode_seconds = episode_seconds
        env._record_pitch_tick, env._run_control, env._submit = record_pitch_tick, run_control, submit
        if viewer is not None:
            viewer.close()
