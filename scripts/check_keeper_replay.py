"""Compare native Newton and CPU shadow commands on identical received samples."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import gymnasium as gym
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".cache/warp"))

from shoumen.assets.t1_joints import LEG_JOINTS
from shoumen.keeper_export import SKILLS, _actor, restore_actors
from shoumen.learning.front_pair import decode_gap
from shoumen.low_level_replay import KeeperReplay
from shoumen.perception.relative_memory import front_toes
from shoumen.play_skills import load_skill_actors
from shoumen.sim import tracker_dr
from shoumen.tasks.goalkeeper_direct.config.t1 import NEWTON_BATCH_TASK_ID
from shoumen.timing import CONTROL_HZ, PHYSICS_STEPS_PER_CONTROL, PREPARATION_STEPS


def _gap(feet):
    return (feet[:, 0] - feet[:, 1]).norm(dim=-1)


@torch.no_grad()
def check(env, actors, exported, seed):
    """Verify I/O through first termination only. Physical outcomes are reported separately."""
    env.reset(seed=seed)
    core, body = env.core, env.body
    if (tuple(body.robot.joint_names[i] for i in body._leg_ids) != LEG_JOINTS
            or tuple(body._body_names[i] for i in body._toe_ids) != ("FL_FOOT_Link", "FR_FOOT_Link")):
        raise ValueError("T1 encoder order or foot center links changed")
    launch = 5
    core._start.fill_(launch + PREPARATION_STEPS)
    coeff = torch.zeros(6, 4, 3)
    coeff[:, 1, 1] = torch.tensor([.05, -.05] * 3)
    coeff[:, 2:, 1] = torch.tensor([-.8, .8] * 3)[:, None]
    coeff[:, :, 2] = -.75
    core._side, core._points = core._decode_curves(coeff)
    gap = torch.linspace(-1., 1., 6)
    core._gap_command = decode_gap(gap)
    request = torch.cat([core.skill_ids[:, None], coeff.flatten(1), gap[:, None]], 1)
    replay = [KeeperReplay(exported) for _ in range(6)]
    for shadow, sample in zip(replay, core._sensors[:, -1], strict=True):
        shadow.reset(0., q=sample[:12], rpy=sample[12:])
    lag = tracker_dr.action_delay_ticks(core, body).clone()
    wide = body.dr["preset"].startswith("deploy-wide")
    live = torch.ones(6, dtype=torch.bool)
    windows, failures = torch.zeros(6, dtype=torch.int), torch.zeros(6, dtype=torch.int)
    previous = core._stance.repeat(6, 1)
    errors = {}

    def record(label, difference):
        errors[label] = max(errors.get(label, 0.), float(difference.abs().max()))

    for t in range(140):
        if not live.any():
            break
        feedback = body.feedback()
        gap_true = _gap(feedback.toe_positions[live])
        record("fk_gap_m", _gap(front_toes(feedback.q[live])) - gap_true)
        record("sensor_gap_m", _gap(front_toes(core._sensors[live, -1, :12])) - gap_true)
        obs = core._observation()
        actions = torch.cat([actor(obs[rows]) for actor, rows in zip(actors, core.skill_slices.values(), strict=True)])
        predictions = {}
        # t=0 is the primed stance. The first measurement is delivered at 20 ms.
        if t:
            for i in live.nonzero().flatten().tolist():
                sample = core._sensors[i, -1]
                predictions[i] = replay[i].control(t / CONTROL_HZ, q=sample[:12], rpy=sample[12:],
                                                    request=request[i] if t == launch else None)
                record("observation", predictions[i].observation - obs[i])
        _, _, term, trunc, info = env.step(actions)
        done = term | trunc
        if (info["simulation_invalid"] & live).any():
            raise FloatingPointError("Invalid Newton sample")
        failures[live & done] = info["failure"][live & done].int()
        live &= ~done
        for i, step in predictions.items():
            if not live[i]:
                continue  # automatic reset has already replaced that row
            record("target_rad", step.target - env._control.target[i])
            record("filtered_rad", step.filtered - core._filtered[i])
            # By the last PD tick, partial delays have delivered the current target.
            expected = previous[i] if lag[i] == PHYSICS_STEPS_PER_CONTROL else step.filtered
            delivered = body._delivered_target[i] if wide else env._control.filtered[i]
            record("transport_rad", expected - delivered)
            previous[i] = step.filtered
            windows[i] += 1
    print(json.dumps(dict(windows=windows.tolist(), failure_ids=failures.tolist(), max_error=errors,
                          command_delay_ticks=lag.tolist()), allow_nan=False), flush=True)
    if (windows < launch).any():
        raise ValueError("Insufficient samples in one or more lanes")
    if max(errors[k] for k in ("observation", "target_rad", "filtered_rad", "transport_rad")) > 1e-5:
        raise ValueError("Shadow replay differs from native Newton commands")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--exported", type=Path, help="Output of export_keeper.py for the same checkpoint")
    parser.add_argument("--seed", type=int, default=482901)
    parser.add_argument("--usd-cache", type=Path, default=ROOT / ".cache/isaaclab-newton-kit-t1-usd")
    tracker_dr.add_arguments(parser, evaluation=True)
    args = parser.parse_args()
    if bool(args.checkpoint_dir) != bool(args.exported):
        parser.error("Supply both checkpoint and export, or neither for an untrained check")
    torch.set_num_threads(1)
    if args.checkpoint_dir:
        _, actors, meta = load_skill_actors(args.checkpoint_dir, fingerprint=True)
        exported = restore_actors(torch.load(args.exported, map_location="cpu", weights_only=True),
                                  low_level_sha256={key: meta[key]["sha256"] for key in SKILLS})
    else:
        print("Untrained Actors for parity testing only")
        torch.manual_seed(42)
        actors = exported = tuple(_actor() for _ in SKILLS)
    from isaaclab.app import launch_simulation
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg(NEWTON_BATCH_TASK_ID, device="cpu", num_envs=6, use_fabric=False)
    cfg.skills, cfg.seed, cfg.randomize = (1, 2, 3), args.seed, True
    cfg.tracker_dr = tracker_dr.request(args.dr_preset or tracker_dr.DEFAULT_PRESET, args.dr_disable, evaluation=True)
    with TemporaryDirectory(prefix="keeper-replay-") as cache:
        shutil.copytree(args.usd_cache, cache, dirs_exist_ok=True)
        cfg.scene.robot.spawn.usd_dir = cache
        cfg.scene.robot.spawn.force_usd_conversion = False
        with launch_simulation(cfg.sim, dict(headless=True, visualizer=[], device="cpu")):
            with gym.make(NEWTON_BATCH_TASK_ID, cfg=cfg) as task:
                check(task.unwrapped, actors, exported, args.seed)


if __name__ == "__main__":
    main()
