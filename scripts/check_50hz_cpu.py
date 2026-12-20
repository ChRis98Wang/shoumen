"""Exercise a fresh 50 Hz policy update on each skill, using cached T1 USD and CPU Newton.

Use the Isaac Lab Python and a preconverted T1 USD cache. This check uses the
registered batched task and native RSL-RL networks, without CUDA timers, training
checkpoints or a Kit graphics session.
"""

from argparse import ArgumentParser
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Let tests run on workstations where only the project cache is writable.
os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".cache/warp"))

from shoumen.learning.grip_v2 import GripRewardV2, score_window
from shoumen.learning.imitation import KEEPER_V1
from shoumen.learning.keeper_motion import keeper_reference
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, SKILL_NAMES
from shoumen.learning.reward_profiles import FIFTY_HZ, clock_identity
from shoumen.rsl_runner import _SharedRollout, _SkillView, _get_config, _policy_observations
from shoumen.sim.gpu_task import INVALID_FIELD_NAMES
from shoumen.sim import tracker_dr
from shoumen.tasks.goalkeeper_direct.config.t1 import NEWTON_BATCH_TASK_ID
from shoumen.timing import PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL, WAIT_MAX_STEPS

SKILLS = (SIDESTEP, DIVE, JUMP)
ENVS_PER_PAIR = 2 * len(SKILLS)
# Include early and late starts, with a left/right command for each skill.
SEED = 3090


def check_update(alg, final):
    with torch.no_grad():
        alg.compute_returns(_policy_observations(final))
    for tensor in (alg.storage.returns, alg.storage.advantages, alg.storage.actions_log_prob, alg.storage.values):
        if not tensor.isfinite().all():
            raise FloatingPointError("Nonfinite PPO rollout")

    modules = {"actor": alg.actor.mlp, "critic": alg.critic.mlp}
    before = {name: torch.nn.utils.parameters_to_vector(net.parameters()).detach() for name, net in modules.items()}
    losses = alg.update()
    deltas = {}
    for name, net in modules.items():
        if any(p.grad is None or not p.grad.isfinite().all() for p in getattr(alg, name).parameters()):
            raise FloatingPointError(f"Missing or nonfinite {name} gradient")
        delta = (torch.nn.utils.parameters_to_vector(net.parameters()).detach() - before[name]).norm()
        if not delta.isfinite() or delta <= 0:
            raise FloatingPointError(f"Invalid {name} parameter update")
        deltas[name] = float(delta)
    if not all(torch.isfinite(torch.as_tensor(x)) for x in losses.values()):
        raise FloatingPointError("Nonfinite PPO losses")
    return dict(losses=losses, parameter_delta_l2=deltas)


def check(env, seed, updates, policy_seed):
    num_envs = env.num_envs
    prior = keeper_reference()
    torch.testing.assert_close(env.core._pose_table, torch.tensor(prior.table))
    if env.physics_dt != 0.002 or env.step_dt != 0.02 or env.max_episode_length != 500:
        raise ValueError("Expected 500 Hz physics, 50 Hz control and ten-second episodes")
    batch, _ = env.reset(seed=seed, options={"side": torch.tensor([1, -1] * (num_envs // 2))})
    obs = batch["policy"]
    if obs.shape != (num_envs, 438) or not obs.isfinite().all():
        raise ValueError("Invalid initial 50 Hz observations")

    cfg = _get_config(None, NEWTON_BATCH_TASK_ID)
    cfg["device"] = "cpu"
    horizon = cfg["num_steps_per_env"]
    lanes = env.core.skill_slices
    agents = {}
    for skill in SKILLS:
        torch.manual_seed(policy_seed + skill)
        view = _SkillView(obs[lanes[skill]], env.cfg)
        agents[skill] = OnPolicyRunner(view, deepcopy(cfg), log_dir=None, device="cpu").alg

    scorer = GripRewardV2(num_envs, "cpu")
    stages = torch.zeros((num_envs, 3), dtype=torch.long)
    drive_fields = ("grip_drive_saturation", "grip_drive_overspeed", "grip_support_duty")
    duty = torch.zeros((num_envs, len(drive_fields)))
    peaks = torch.zeros(num_envs, 3)
    signals = ("grip_front_slip_mps", "grip_torque_streak_ms", "grip_speed_streak_ms")
    width = PHYSICS_STEPS_PER_CONTROL + 1
    lag = torch.zeros(2 * width, dtype=torch.long)
    ends = torch.zeros(num_envs, dtype=torch.long)
    failures = torch.zeros((num_envs, 5), dtype=torch.long)
    for update in range(updates):
        with torch.no_grad():
            for step in range(horizon):
                actions = torch.cat([alg.act(_policy_observations(obs[lanes[s]])) for s, alg in agents.items()])
                if actions.shape != (num_envs, 12) or not actions.abs().le(1).all():
                    raise ValueError("Expected twelve bounded actions per T1")
                ticks = env._sim_step_counter
                before = env.body._tick.clone()
                delays = tracker_dr.action_delay_ticks(env.core, env.body)
                lag += torch.bincount(env.core._delay.long() * width + delays, minlength=lag.numel())
                batch, _, terminated, truncated, info = env.step(actions)
                measurements = torch.stack([info[k] for k in drive_fields], 1)
                if not ((measurements >= 0) & (measurements <= 1)).all():
                    raise FloatingPointError("Invalid drive or contact evidence")
                duty += measurements
                extra = torch.stack([info[k] for k in signals], dim=1)
                if not torch.isfinite(extra).all() or (extra < 0).any():
                    raise FloatingPointError("Invalid contact or per-joint streak evidence")
                torch.maximum(peaks, extra, out=peaks)
                obs = batch["policy"]
                invalid = info["simulation_invalid"]
                bad = invalid | ~obs.isfinite().all(dim=1)
                if bad.any():
                    masks = info["invalid_fields"].tolist()
                    faults = {i: [name for bit, name in enumerate(INVALID_FIELD_NAMES) if masks[i] & (1 << bit)]
                              for i in bad.nonzero().flatten().tolist()}
                    raise FloatingPointError(f"Seed {seed}, control {update * horizon + step + 1}, "
                                             f"invalid rows {faults}, invalid_fields={masks}")
                done = terminated | truncated
                ends += done.long()
                failures += torch.nn.functional.one_hot(info["failure"].long(), num_classes=5)
                ticks_per_action = env._sim_step_counter - ticks
                expected = (before + PHYSICS_STEPS_PER_CONTROL).masked_fill(done, 0)
                if ticks_per_action != PHYSICS_STEPS_PER_CONTROL or not torch.equal(env.body._tick, expected):
                    raise RuntimeError("Simulated ticks and explicit PD applications differ from the 50 Hz clock")
                reward, _ = score_window(scorer, info, env.core.skill_ids, terminated, truncated, invalid)
                if reward.shape != (num_envs,) or not reward.isfinite().all():
                    raise FloatingPointError("Invalid Keeper reward")
                stages += torch.nn.functional.one_hot(info["stage"], num_classes=3)
                for skill, alg in agents.items():
                    rows = lanes[skill]
                    bootstrap = torch.zeros_like(reward[rows])
                    timeout = truncated[rows] & ~terminated[rows]
                    if timeout.any():
                        final = _policy_observations(info["final_observation"][rows][timeout])
                        bootstrap[timeout] = alg.critic(final).flatten()
                    _SharedRollout._process_step(alg, step, obs[rows], reward[rows], done[rows],
                                                 invalid[rows], invalid[rows], bootstrap)

        metrics = {s: check_update(alg, obs[lanes[s]]) for s, alg in agents.items()}
        print(f"PPO {update + 1}/{updates} | {num_envs * (update + 1) * horizon} valid samples", flush=True)

    results = {}
    for skill in agents:
        rows = lanes[skill]
        counts = stages[rows].sum(dim=0)
        if not counts[1] and horizon * updates > WAIT_MAX_STEPS:
            raise RuntimeError(f"{SKILL_NAMES[skill]} never entered the skill window")
        results[SKILL_NAMES[skill]] = dict(
            stages=dict(zip(("wait", "skill", "recover"), counts.tolist(), strict=True)),
            mean_duty=dict(zip(drive_fields, (duty[rows].mean(0) / (updates * horizon)).tolist(), strict=True)),
            peak_signals=dict(zip(signals, peaks[rows].amax(0).tolist(), strict=True)),
            episodes_ended=int(ends[rows].sum()),
            failures=dict(zip(("fall", "self_contact", "tracking_error", "invalid"),
                              failures[rows, 1:].sum(dim=0).tolist(), strict=True)),
            last_update=metrics[skill],
        )
    return dict(status="pass", device="cpu", seed=seed, policy_seed=policy_seed, **clock_identity(),
                prior_sha256=prior.fingerprint, wheel_damping=env.body.versions["wheel_damping_nm_s_per_rad"],
                randomize=env.cfg.randomize, tracker_dr=env.cfg.tracker_dr,
                action_delay_ms=[1000 * t / PHYSICS_HZ for t in range(width)],
                sensor_by_actuation_ticks=lag.view(2, width).tolist(),
                environments=num_envs, horizon=horizon, ppo_updates=updates,
                observation_shape=list(obs.shape), action_shape=list(actions.shape), control_steps_per_env=updates * horizon,
                transitions=num_envs * horizon * updates, invalid=0, skills=results)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--usd-cache", type=Path, default=ROOT / ".cache/isaaclab-newton-kit-t1-usd")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--policy-seed", type=int, default=40, help="Base seed plus skill ID initializes each policy")
    parser.add_argument("--updates", type=int, default=1, help="13 updates cover 520 control steps per lane")
    parser.add_argument("--pairs", type=int, default=1, help="Left/right pairs per skill (six environments per pair)")
    tracker_dr.add_arguments(parser)
    options = parser.parse_args()
    if options.pairs < 1:
        parser.error("--pairs must be positive")
    num_envs = ENVS_PER_PAIR * options.pairs
    if options.updates <= 0:
        parser.error("--updates must be positive")
    if not (options.usd_cache / ".asset_hash").is_file():
        parser.error("Provide the preconverted Isaac Lab T1 USD directory with --usd-cache")
    torch.set_num_threads(1)
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(NEWTON_BATCH_TASK_ID, device="cpu", num_envs=num_envs, use_fabric=False)
    cfg.skills, cfg.seed, cfg.randomize = SKILLS, options.seed, True
    cfg.tracker_dr = tracker_dr.request(options.dr_preset or tracker_dr.DEFAULT_PRESET, options.dr_disable)
    cfg.imitation_mode, cfg.reward_profile = KEEPER_V1, FIFTY_HZ
    with TemporaryDirectory(prefix="shoumen-usd-") as cache:
        # Conversion validation can write metadata. Keep the supplied cache intact.
        shutil.copytree(options.usd_cache, cache, dirs_exist_ok=True)
        cfg.scene.robot.spawn.usd_dir = cache
        cfg.scene.robot.spawn.force_usd_conversion = False
        with launch_simulation(cfg.sim, dict(headless=True, visualizer=[], device="cpu")):
            with gym.make(NEWTON_BATCH_TASK_ID, cfg=cfg) as task:
                result = check(task.unwrapped, options.seed, options.updates, options.policy_seed)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
