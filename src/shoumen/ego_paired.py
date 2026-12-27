"""Record the frozen first-shot ToF evaluation and its paired empty net."""

from hashlib import sha256
import json
import time

import numpy as np
import torch

from shoumen.ego_clock import EGO_TIMING, PLANNER_HZ, PLANNER_PREPARATION_STEPS
from shoumen.ego_score import (
    FORECAST_STEPS as SCORING_STEPS, HORIZON_MS, N_ENVS, SEEDS, STEPS, TICK_MS, require, same_fields,
)
from shoumen.learning.front_pair import decode_gap, decode_midpoint_curves, front_pair_geometry
from shoumen.learning.planner import policy_observation
from shoumen.learning.shot_reward import CATCH
from shoumen.planner_run import _environment_identity, _load_checkpoint, _verify_identity, make_env_policy
from shoumen.perception.ego_fusion import FORECAST_STEPS
from shoumen.perception.ego_tof import RAMP_CONTROLS
from shoumen.timing import ACTIVE_STEPS, PHYSICS_HZ
from shoumen.soccer.shooting import sample_shots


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


@torch.inference_mode()
def play(env, app, args):
    """Play one paired seed in an initialized ToF environment."""
    import warp as wp

    n, device = env.num_envs, env.device
    require(args.seed in SEEDS and n == N_ENVS, "Paired evaluation requires a fixed seed and 256 lanes")
    require(CATCH.preparation_steps == PLANNER_PREPARATION_STEPS
            and ACTIVE_STEPS == 25 and FORECAST_STEPS == SCORING_STEPS,
            "Expected the 50 Hz Keeper preview and frozen forecast")

    out, reference = args.out_dir, args.reference
    ckpt = _load_checkpoint(args.checkpoint)
    _verify_identity(ckpt["identity"], _environment_identity(env))
    _stamp(out, "checkpoint", update=ckpt["updates"], seed=args.seed, path=str(args.checkpoint),
           tof_profile=args.tof_profile, ego_timing=EGO_TIMING)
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
                    same_fields(initial, dict(saved), "Candidate initial state")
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

                viewer = KeeperWindow(model, env.scene.env_origins.cpu().tolist(), args.gui_env, args.gui_speed)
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
                if viewer is not None and viewer.running:
                    # Record before the 10 Hz step can reset a terminal world.
                    # During empty-net collection only replay the recorded keeper.
                    if arm == "A":
                        viewer.record(body.manager.get_state_0(), controls[-1])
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
                action = proposed.clone() if arm == "A" else torch.zeros_like(proposed)
                action[~live] = 0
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
                _, decoded = decode_midpoint_curves(
                    packets[:, 0].long(), packets[:, 1:13].reshape(n, 4, 3),
                    torch.as_tensor(initial["initial_feet"], device=device), tables=core._midpoint_tables,
                )
                require(torch.equal(decoded[fire >= 0], curves[fire >= 0]), "Curve packet mismatch")
                require(torch.equal(decode_gap(packets[:, 13])[fire >= 0], gaps[fire >= 0]), "Gap mismatch")
                _archive(out, "original_packet", dict(packet=packets, fire=fire, points=curves, gap=gaps))
            _stamp(out, "finished", arm=arm, steps=j + 1, physics_ms=len(history) * TICK_MS, commits=fire.tolist())
            env._record_pitch_tick, env._run_control, env._submit = record_pitch_tick, run_control, submit
        _archive(out, "rng", dict(states=torch.stack([torch.stack(list(states)) for states in streams])))
        if viewer is not None and viewer.running:
            print(f"Trajectories saved to {out}. Close the Newton window to finish.", flush=True)
            viewer.review()
    finally:
        env.episode_seconds = episode_seconds
        env._record_pitch_tick, env._run_control, env._submit = record_pitch_tick, run_control, submit
        if viewer is not None:
            viewer.close()
