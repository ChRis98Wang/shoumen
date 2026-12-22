"""Single-card adapter for the frozen ToF and IMU experiment."""

from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version

import torch

from shoumen import planner_run as runner
from shoumen.learning.planner import SKILLS, make_policy
from shoumen.learning.policy import PpoConfig
from shoumen.learning.shot_reward import catch_identity
from shoumen.perception import ego_camera
from shoumen.perception.ego_tof import FmnCamera
from shoumen.sim.ego_control import install_local


PROFILE = "ego-tof-gyro-20261222"


@torch.inference_mode()
def verify_replay(policy, obs, diagnostics):
    from shoumen.onboard import _Actor

    ready = (obs[..., 158] > .5) & (obs[..., 186] > .5)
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
    obs, action, log_prob, value, latent = rollout[:5]
    if obs.shape[-1] != 205 or action.shape != (*obs.shape[:2], 14) or latent.shape != (*obs.shape[:2], 13):
        raise ValueError("Expected [T,N,205] observations and [T,N,14] actions")
    if value.shape != log_prob.shape or value.shape != obs.shape[:2] or diagnostics["invalid_transitions"]:
        raise FloatingPointError("Invalid transition or scalar layout, discarding rollout")
    ready = (obs[..., 158] > 0.5) & (obs[..., 186] > 0.5)
    chosen = action[..., 0] != 0
    if (chosen & ~ready).any() or (action[~chosen][:, 1:] != 0).any():
        raise ValueError("Conditional command violated the relative forecast gate")
    diagnostics["decision_counts"] = dict(
        eligible=int(ready.sum()),
        commits=int(chosen.sum()),
        left=int(((action[..., 5] >= 0) & chosen).sum()),
        skills=torch.bincount(action[..., 0].long().flatten(), minlength=4).tolist(),
    )


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def preflight(args):
    """Strict, CPU-only load before creating a run or starting Kit."""
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    policy = make_policy(SKILLS["all"], ego_depth=True)
    report = dict(
        profile=PROFILE,
        profile_seed=54672,
        tof_batch=args.tof_batch,
        num_envs=args.num_envs,
        seed=args.seed,
        mode=args.mode,
        versions=runner._versions(),
    )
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
        if "ego_profile" in ck["identity"]:
            expected.update(ego_profile=PROFILE)
            if args.resume:
                expected.update(tof_batch=args.tof_batch)
        else:
            report["legacy_profile_unverified"] = True
        if args.resume:
            expected.update(
                seed=args.seed,
                rollout_steps=args.rollout_steps,
                device="cuda:0",
                randomize=True,
                ppo=asdict(PpoConfig()),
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
            if rng.dtype != torch.uint8 or rng.shape != (16,):
                raise ValueError("Expected the 16-byte CUDA generator state")
            if ck["control_transitions"] != 3 * ck["planner_decisions"] or not (
                0 <= ck["ppo_samples"] <= ck["planner_decisions"] and ck["updates"] >= 0
            ):
                raise ValueError("Inconsistent Planner counters")
            report.update(adam_states=len(opt.state), generator_bytes=ck["generator_state"].numel())
    if args.mode == "train":
        report.update(
            rollout_steps=args.rollout_steps,
            updates=args.updates,
            samples_per_update=args.num_envs * args.rollout_steps,
        )
    if args.smoke:
        from shoumen.ego_smoke import smoke

        report.update(smoke(args, policy))
    return report


def launch(args, command):
    from shoumen.kit_process import open_native_kit

    if version("isaaclab") != "3.0.0" or version("isaacsim") != "6.2.0.0":
        raise RuntimeError("Run with Isaac Lab 3.0.0 / Isaac Sim 6.2.0.0 Kit Python")
    kit_args = (
        "--/app/settings/persistent=0 --/exts/omni.kit.registry.nucleus/registries/0/enabled=false "
        "--/app/extensions/registryEnabled=false"
    )
    with open_native_kit("cuda:0", True, num_envs=args.num_envs, physics="newton", kit_args=kit_args) as app:
        import gymnasium as gym
        from isaaclab.cli import load_external_tasks
        from isaaclab_tasks.utils import parse_env_cfg

        load_external_tasks()
        task = runner.planner_task("relative-depth")
        cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.num_envs)
        cfg.seed, cfg.vision_mode, cfg.planner_reward = args.seed, "relative-depth", "catch_v2"
        cfg.randomize, cfg.allow_legacy_skills = True, False
        cfg.require_depth_cnn = cfg.require_depth_32 = True
        cfg.predictor_path = str(args.predictor)
        cfg.low_level_dir, cfg.calibration = args.low_level_dir, args.calibration
        # PlannerEnv imports the camera inside its constructor. Preserve the original
        # reward fingerprint and restore the default for all other environments.
        original = ego_camera.EgoDepthCamera
        try:
            ego_camera.EgoDepthCamera = FmnCamera
            env = gym.make(task, cfg=cfg).unwrapped
        finally:
            ego_camera.EgoDepthCamera = original
        try:
            if not isinstance(env._camera, FmnCamera) or not env._track.pooled:
                raise RuntimeError("Expected the 12/22 camera and frozen pool32 predictor")
            install_local(env)
            env._camera.training_chunk = args.tof_batch
            if args.mode == "train":
                runner.train(env, app, args, command)
            else:
                from shoumen.ego_paired import play

                play(env, app, args)
        finally:
            env.close()
