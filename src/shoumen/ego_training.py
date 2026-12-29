"""Single-card adapter for the frozen ToF and IMU experiment."""

from dataclasses import asdict
from hashlib import sha256
from io import BytesIO

import torch

from shoumen import planner_run as runner
from shoumen.ego_budget import speed_budget
from shoumen.lab_runtime import configure_headless, is_lab31, open_ego_scene, runtime_info
from shoumen.learning.planner import SKILLS, make_policy
from shoumen.learning.goal_curve import CURVE_PROFILE
from shoumen.soccer.shooting import GOAL_HEIGHT, GOAL_WIDTH
from shoumen.sim import tracker_dr
from shoumen.learning.policy import PpoConfig
from shoumen.learning.shot_reward import catch_identity
from shoumen.perception import ego_camera
from shoumen.perception.ego_tof import FmnCamera, PROFILE_SEED, RAMP_CONTROLS
from shoumen.perception.ego_fusion import FORECAST_STEPS
from shoumen.ego_clock import (
    CAMERA_HZ, CONTROLS_PER_STEP, EGO_TIMING, PLANNER_HZ, PLANNER_PREPARATION_STEPS, PREDICTOR_TIMING,
)
from shoumen.timing import CONTROL_HZ, PHYSICS_HZ


PROFILE = "dot-ego-tof-keeper50-v1"
if EGO_TIMING != "standard":
    PROFILE += f"-{EGO_TIMING}"


def init_dot_actor(policy, path, expected_sha=None):
    return _init_actor(policy, path, expected_sha, keeper=None)


def init_keeper_actor(policy, path, low_level_sha256, calibration_sha256, expected_sha=None, *, curve_parent=None):
    """Deliberate transfer, including across preview lengths. Never load old PPO state."""
    return _init_actor(policy, path, expected_sha, curve_parent=curve_parent, keeper=dict(
        low_level_sha256=low_level_sha256, calibration_sha256=calibration_sha256,
        control_hz=CONTROL_HZ, physics_hz=PHYSICS_HZ,
    ))


def _init_actor(policy, path, expected_sha, *, keeper, curve_parent=None):
    """Transfer only the compatible mean policy. Keep all new-run state fresh."""
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_sha is not None and digest != expected_sha:
        raise ValueError("Actor source changed after preflight. Use a frozen copy.")
    ck = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or ck.get("format") != runner.CHECKPOINT_FORMAT:
        raise ValueError("Expected a full V4 Planner training checkpoint")
    if keeper is None:
        source = dict(planner_hz=10, control_hz=30, forecast_steps=[13, 14, 15])
    else:
        prior = ck["identity"]
        if prior.get("planner_hz") not in (10, 25, 50) or prior.get("forecast_steps") not in (
                [22, 23, 25], [17, 18, 20]):
            raise ValueError("Unrecognized source Keeper clock or forecast steps")
        source = keeper
        if prior.get("low_level_sha256") != keeper["low_level_sha256"]:
            # Accept the exact, verified parent trio of a goal180 fine-tune.
            # Unrelated or mixed skill directories must never qualify.
            if (CURVE_PROFILE != "goal180" or prior.get("curve_profile", "legacy") != "legacy"
                    or not curve_parent or curve_parent != prior.get("low_level_sha256")):
                raise ValueError("Planner checkpoint configuration differs: low_level_sha256")
            source = dict(keeper, low_level_sha256=curve_parent)
    runner._verify_identity(ck["identity"], dict(
        task=runner.planner_task("relative-depth"), vision_mode="relative-depth",
        observation_protocol="relative-depth-pool32-proprio-gru-v4",
        action_protocol="wait-for-relative-forecast-conditional-command-v1",
        legacy_baseline=False, planner_reward="catch_v2", **source,
        predictor_shape=[4, 52], skills=list(SKILLS["all"]),
        obs_dim=205, action_dim=14, continuous_action_dim=13, gap_command_m=[0.2, 0.3],
        actor_widths=[256, 128], activation="ELU",
    ))
    target = policy.state_dict()
    names = [k for k in target if k.startswith(("actor.", "skill_head.", "mean."))]
    for key in names:
        src = ck["policy"].get(key)
        if (not isinstance(src, torch.Tensor) or src.shape != target[key].shape
                or src.dtype != target[key].dtype or not src.isfinite().all()):
            raise ValueError(f"Invalid actor parameter: {key}")
        target[key] = src
    policy.load_state_dict(target, strict=True)
    result = dict(sha256=digest, update=ck["updates"], tensors=names)
    if keeper and source is not keeper:
        result.update(curve_parent_sha256=curve_parent)
    return result


def restore_camera(camera, checkpoint):
    """Resume the per-lane curriculum across fresh episodes, including N changes."""
    if checkpoint is None:
        return
    controls = checkpoint["updates"] * checkpoint["identity"]["rollout_steps"] * CONTROLS_PER_STEP
    camera.steps.fill_(min(controls, RAMP_CONTROLS))
    camera.profile_rng.set_state(checkpoint["tof_rng_state"].cpu())
    if checkpoint["identity"].get("people"):
        camera.people.rng.set_state(checkpoint["people_rng_state"].cpu())


@torch.inference_mode()
def verify_replay(policy, obs, valid, diagnostics):
    from shoumen.onboard import _Actor

    ready = valid & (obs[..., 158] > .5) & (obs[..., 186] > .5)
    x = obs[ready][:4096]
    diagnostics["replay_rows"] = len(x)
    if not len(x):
        return
    with torch.random.fork_rng(devices=[]):
        onboard = _Actor(policy.state_dict(), policy.allowed_skills)
    direct = policy.act(x, deterministic=True)[0].cpu()
    replay = onboard(x.cpu())
    torch.testing.assert_close(direct, replay, rtol=.0001, atol=.00005)
    diagnostics["replay_absmax"] = float((direct - replay).abs().max())


def check_rollout(rollout, diagnostics):
    """Accept isolated, terminated physics failures only under the PPO validity mask."""
    obs, action, log_prob, value, latent, next_value, reward, terminated, truncated, valid = rollout
    shape = obs.shape[:2]
    if obs.ndim != 3 or obs.shape[-1] != 205 or action.shape != (*shape, 14) or latent.shape != (*shape, 13):
        raise ValueError("Expected [T,N,205] observations and [T,N,14] actions")
    for name, tensor in (("log_prob", log_prob), ("value", value), ("next_value", next_value),
                         ("reward", reward), ("terminated", terminated), ("truncated", truncated), ("valid", valid)):
        if tensor.shape != shape:
            raise ValueError(f"Expected {name} shape {tuple(shape)}, received {tuple(tensor.shape)}")
    if any(t.dtype != torch.bool for t in (terminated, truncated, valid)):
        raise ValueError("Expected boolean terminated, truncated and valid masks")

    # PlannerEnv ends and resets the affected lane. update_policy cuts its GAE
    # trace and selects only valid rows before normalization and optimization.
    invalid = ~valid
    count = int(invalid.sum())
    if count != diagnostics["invalid_transitions"] or valid.numel() - count != diagnostics["valid_ppo_samples"]:
        raise ValueError("Planner sample counts disagree with the validity mask")
    if count == valid.numel():
        raise FloatingPointError(f"No valid physics transitions in this planner update ({count} invalid)")
    diagnostics["invalid_fraction"] = count / valid.numel()
    if count:
        if (invalid & (~terminated | truncated)).any():
            raise ValueError("Invalid physics transition without a terminal reset")
        diagnostics["invalid_lanes"] = int(invalid.any(0).sum())
        diagnostics["invalid_step_lane_examples"] = invalid.nonzero()[:8].tolist()

    # A bad policy output is a training error even when physics also failed.
    if not torch.stack([t.isfinite().all() for t in (obs, action, log_prob, value, latent)]).all():
        raise FloatingPointError("Non-finite Planner observation, action, log probability, value or latent")
    ready = (obs[..., 158] > 0.5) & (obs[..., 186] > 0.5)
    chosen = action[..., 0] != 0
    if (chosen & ~ready).any() or (action[~chosen][:, 1:] != 0).any():
        raise ValueError("Conditional command violated the relative forecast gate")
    diagnostics["decision_counts"] = dict(
        eligible=int((ready & valid).sum()),
        commits=int((chosen & valid).sum()),
        left=int(((action[..., 5] >= 0) & chosen & valid).sum()),
        skills=torch.bincount(action[..., 0][valid].long(), minlength=4).tolist(),
    )


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def _pitch_dr(source_identity=None):
    """Match the payload without changing pitch contacts or the ball's trajectory."""
    if source_identity is not None:
        # Replay, warm start and full PPO resume keep the source experiment.
        return source_identity.get("tracker_dr", tracker_dr.request("deploy"))
    return tracker_dr.request(tracker_dr.DEPLOY_3KG if CURVE_PROFILE == "goal180" else "deploy")


def preflight(args, *, skills=None):
    """Strict, CPU-only load before creating a run or starting Kit."""
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    policy = make_policy(SKILLS["all"], ego_depth=True)
    report = dict(
        profile=PROFILE, curve_profile=CURVE_PROFILE, goal_width_m=GOAL_WIDTH, goal_height_m=GOAL_HEIGHT,
        profile_seed=PROFILE_SEED,
        clock_hz=[PLANNER_HZ, CONTROL_HZ, PHYSICS_HZ],
        ego_timing=EGO_TIMING, camera_hz=CAMERA_HZ, predictor_timing=PREDICTOR_TIMING,
        preparation_steps=PLANNER_PREPARATION_STEPS,
        forecast_steps=list(FORECAST_STEPS),
        nominal_speed_budget=speed_budget(),
        tof_batch=args.tof_batch,
        num_envs=args.num_envs,
        seed=args.seed,
        mode=args.mode,
        versions=runner._versions(),
        simulator=runtime_info() if not args.smoke or is_lab31() else {"runtime": "cpu-preflight"},
    )
    if args.init_dot_actor:
        report["dot_actor"] = init_dot_actor(policy, args.init_dot_actor)
        args.dot_actor_sha = report["dot_actor"]["sha256"]
    if args.init_keeper_actor:
        from shoumen.ego_assets import check_skills

        if skills is None:
            skills = check_skills(args.low_level_dir)
        args.keeper_target_sha = {k: v["sha256"] for k, v in skills.items()}
        report["keeper_actor"] = init_keeper_actor(
            policy, args.init_keeper_actor, args.keeper_target_sha, fingerprint(args.calibration),
            curve_parent=skills["sidestep"].get("curve_parent_sha256"),
        )
        args.keeper_actor_sha = report["keeper_actor"]["sha256"]
    if args.source:
        ck = runner._load_checkpoint(args.source)
        expected = dict(
            task=runner.planner_task("relative-depth"),
            vision_mode="relative-depth",
            observation_protocol="relative-depth-pool32-proprio-gru-v4",
            predictor_sha256=fingerprint(args.predictor),
            calibration_sha256=fingerprint(args.calibration),
            low_level_sha256={
                k: fingerprint(args.low_level_dir / f"{k}.pt") for k in ("sidestep", "dive", "jump")
            },
            skills=list(SKILLS["all"]),
            legacy_baseline=False,
            obs_dim=205,
            action_dim=14,
            predictor_shape=[4, 52],
            **catch_identity(),
        )
        expected.update(ego_profile=PROFILE, forecast_steps=list(FORECAST_STEPS))
        if args.resume:
            expected.update(
                goal_width_m=GOAL_WIDTH, goal_height_m=GOAL_HEIGHT, curve_profile=CURVE_PROFILE,
                seed=args.seed,
                rollout_steps=args.rollout_steps, tof_batch=args.tof_batch,
                device="cuda:0",
                randomize=True,
                ppo=asdict(runner.planner_ppo(PpoConfig())),
            )
        runner._verify_identity(ck["identity"], expected)
        policy.load_state_dict(ck["policy"], strict=True)
        if not all(p.isfinite().all() for p in policy.parameters()):
            raise ValueError("Nonfinite Planner parameters")
        report.update(source_update=ck["updates"], source_sha256=fingerprint(args.source))
        if args.resume:
            opt = torch.optim.Adam(policy.parameters(), lr=PpoConfig().lr)
            opt.load_state_dict(ck["optimizer"])
            if not all(
                v.isfinite().all() for state in opt.state.values() for v in state.values() if torch.is_tensor(v)
            ):
                raise ValueError("Nonfinite Adam state")
            if ck["updates"] and len(opt.state) != len(list(policy.parameters())):
                raise ValueError("Incomplete Adam state")
            for param, state in opt.state.items():
                if any(state[k].shape != param.shape for k in ("exp_avg", "exp_avg_sq")):
                    raise ValueError("Invalid Adam moment shape")
            rng = ck["generator_state"]
            walking = ck["identity"].get("walking_people", False)
            if args.walking_people is not None and args.walking_people != walking:
                raise ValueError("Changing walking people on resume requires a fresh run using --warm-start")
            args.walking_people = walking
            if ck["identity"].get("people"):
                args.people = True
                state = ck.get("people_rng_state")
                if not torch.is_tensor(state) or state.dtype != torch.uint8 or state.shape != (16,):
                    raise ValueError("Expected CUDA generator state for people")
            camera_rng = ck.get("tof_rng_state")
            if (rng.dtype != torch.uint8 or rng.shape != (16,) or not torch.is_tensor(camera_rng)
                    or camera_rng.dtype != rng.dtype or camera_rng.shape != rng.shape):
                raise ValueError("Expected CUDA generator states for Planner and ToF")
            if ck["control_transitions"] != CONTROLS_PER_STEP * ck["planner_decisions"] or not (
                0 <= ck["ppo_samples"] <= ck["planner_decisions"] and ck["updates"] >= 0
            ):
                raise ValueError("Inconsistent Planner counters")
            report.update(adam_states=len(opt.state), generator_bytes=ck["generator_state"].numel())
    args.tracker_dr = _pitch_dr(ck["identity"] if args.source else None)
    report["tracker_dr"] = args.tracker_dr
    report["payload_kg"] = tracker_dr.resolve(True, args.tracker_dr).get("payload_kg")
    if args.mode == "train":
        from shoumen.learning.keeper_interception import interception_identity
        from shoumen.learning.goal_aim import aim_identity
        from shoumen.learning.keeper_execution import execution_identity
        from shoumen.learning.selection import selection_identity
        from shoumen.learning.save_objective import objective_identity

        report["selection_reward"] = selection_identity(args.selection_reward, ck if args.resume else None)
        report["interception_reward"] = interception_identity(
            args.interception_reward, report["selection_reward"], ck if args.resume else None
        )
        report["goal_aim"] = aim_identity(
            getattr(args, "goal_aim", None), report["selection_reward"], report["interception_reward"],
            ck if args.resume else None,
        )
        report["keeper_execution"] = execution_identity(
            args, report["goal_aim"], ck if args.resume else None
        )
        report["save_reward"] = objective_identity(
            args.save_reward, report["interception_reward"], ck if args.resume else None
        )
        report.update(
            start_update=ck["updates"] if args.resume else 0,
            rollout_steps=args.rollout_steps,
            updates=args.updates,
            samples_per_update=args.num_envs * args.rollout_steps,
        )
    else:
        report["tof_profile"] = args.tof_profile
    report["people"] = args.people
    report["walking_people"] = bool(args.walking_people)
    if args.smoke:
        from shoumen.ego_smoke import smoke

        report.update(smoke(args, policy))
        if is_lab31():
            from isaaclab.app.sim_launcher import validate_launch

            cfg = configure_headless(_environment_cfg(args))
            _, kit_sources = validate_launch(cfg, {"device": "cuda:0", "visualizer": []})
            if kit_sources or cfg.sim.visualizer_cfgs:
                raise RuntimeError(f"Unexpected Kit or visualizer dependency in headless Keeper: {kit_sources}")
            report["headless_config_checked"] = True
    return report


def _environment_cfg(args):
    from isaaclab_tasks.utils import parse_env_cfg

    # Importing shoumen.learning.planner already registers the local tasks.
    # A source checkout on PYTHONPATH does not need an installed entry point.
    cfg = parse_env_cfg(runner.planner_task("relative-depth"), device="cuda:0", num_envs=args.num_envs)
    cfg.seed, cfg.vision_mode, cfg.planner_reward = args.seed, "relative-depth", "catch_v2"
    cfg.randomize, cfg.allow_legacy_skills = True, False
    cfg.tracker_dr = args.tracker_dr
    cfg.require_depth_cnn = cfg.require_depth_32 = True
    cfg.predictor_path = str(args.predictor)
    cfg.low_level_dir, cfg.calibration = str(args.low_level_dir), str(args.calibration)
    return cfg


def launch(args, command):
    import gymnasium as gym

    with open_ego_scene(lambda: _environment_cfg(args), args.num_envs) as (cfg, app):
        task = runner.planner_task("relative-depth")
        # Limit the training camera substitution to construction of this scene.
        original = ego_camera.EgoDepthCamera
        try:
            ego_camera.EgoDepthCamera = FmnCamera
            env = gym.make(task, cfg=cfg).unwrapped
        finally:
            ego_camera.EgoDepthCamera = original
        try:
            if not isinstance(env._camera, FmnCamera) or not env._track.pooled:
                raise RuntimeError("Expected the Dot ToF camera and frozen pool32 predictor")
            # Never patch the 50 Hz controller with Dot's 15-window Grip V1 adapter.
            from shoumen.sim.grip_v2 import PreparedGripEnv
            if not isinstance(env.core, PreparedGripEnv) or env.core.obs_dim != 438:
                raise RuntimeError("The Planner requires the prepared 50 Hz Keeper skills")
            if app is None:
                app = env.sim
                from shoumen.perception.ego_depth import EGO

                if tuple(env._camera.depth.shape) != (env.num_envs, 1, EGO.height, EGO.width):
                    raise RuntimeError("Expected one full-resolution axial ToF image per pitch")
                if app.has_gui or app.is_rendering:
                    raise RuntimeError("Expected a headless Newton simulation with only the native ToF sensor")
            env._camera.training_chunk = args.tof_batch
            if args.people:
                env._camera.enable_people(env.scene.env_origins, args.seed)
                env._camera.people.walking = bool(args.walking_people)
                env._camera.people.mix_with_clear = args.mode == "train"
            if args.mode == "train":
                runner.train(env, app, args, command)
            else:
                from shoumen.ego_paired import play

                play(env, app, args)
        finally:
            env.close()
