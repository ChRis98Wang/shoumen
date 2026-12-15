"""Train or evaluate the optional Grip V3 residual on frozen Grip V2 skills."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".runtime/warp"))
os.environ.setdefault("OMP_NUM_THREADS", "1")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int, default=576, help="Multiple of 9 for three skills x three widths")
    p.add_argument("--seed", type=int, default=1044)
    p.add_argument("--updates", type=int, default=1, help="Additional PPO updates")
    p.add_argument("--recovery-steps", type=int, default=60)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--low-level-dir", type=Path, default=ROOT /
                   "runs/leg50_kd1/paper_newton_gpu4096_grip_v2/milestones/update_0013910")
    p.add_argument("--usd-cache", type=Path, help="Headless CPU path to a locally converted T1 USD")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--evaluate", type=Path, help="Compare a checkpoint with the zero-residual baseline")
    args = p.parse_args()
    if args.num_envs < 9 or args.num_envs % 9 or args.updates < 1 or not 1 <= args.recovery_steps < 279:
        p.error("Require num-envs a positive multiple of nine, updates positive and recovery-steps 1–278")
    if args.device == "cpu":
        args.usd_cache = args.usd_cache or ROOT / ".cache/isaaclab-newton-kit-t1-usd"
    elif args.usd_cache:
        p.error("--usd-cache requires --device cpu")
    return args


def run(env, app, args, command):
    import torch
    from shoumen.learning.grip_residual import GripResidual, collect, load_residual, residual_identity, update
    from shoumen.learning.policy import PpoConfig
    from shoumen.planner_run import _lock_output, _record_launch
    from shoumen.train import _append_metric, _save_checkpoint

    torch.manual_seed(args.seed)
    rng = torch.Generator(device=env.device).manual_seed(args.seed)
    cfg = PpoConfig()
    out = args.out_dir
    checkpoint = out / "latest.pt"
    config = {"seed": args.seed, "num_envs": env.num_envs, "device": str(env.device),
              "recovery_steps": args.recovery_steps, "ppo": asdict(cfg)}
    identity = residual_identity(env)
    with _lock_output(out):
        if not args.resume and any((out / f).exists() for f in ("latest.pt", "run.json", "metrics.jsonl")):
            raise FileExistsError("Choose a new output directory or pass --resume")
        previous = 0
        run_id = uuid4().hex
        source = checkpoint if args.resume else args.evaluate
        if source is None:
            model = GripResidual().to(env.device)
        else:
            model, saved = load_residual(env, source)
            if args.resume:
                if saved["config"] != config:
                    raise ValueError("Incompatible residual trainer settings")
                previous, run_id = saved["updates"], saved["run_id"]
                rng.set_state(saved["rng"])
            elif saved["config"]["seed"] == args.seed:
                raise ValueError("Choose a separate evaluation seed")
        training = dict(identity, **config, calibration_sha256=None)
        _record_launch(out / "run.json", run_id, training, source, env,
                       args.seed + previous, command, args.usd_cache,
                       checkpoint_format=identity["protocol"], entry_script="scripts/train_grip_residual.py")
        if args.evaluate:
            report = {}
            for name in ("baseline", "residual"):
                rng.manual_seed(args.seed)
                _, report[name] = collect(env, model.eval(), rng, args.recovery_steps, args.seed,
                                          deterministic=True, baseline=name == "baseline")
            (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(json.dumps(report), flush=True)
            return

        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        if args.resume:
            opt.load_state_dict(saved["optimizer"])
        frozen = tuple(env.low_level_actors.parameters())
        if not frozen or any(p.requires_grad for p in frozen):
            raise ValueError("All three base actors must be frozen")
        base_weights = [p.detach().clone() for p in frozen]
        for step in range(previous, previous + args.updates):
            if not app.is_running():
                break
            before = [head.weight.detach().clone() for head in model.mean]
            rollout, metrics = collect(env, model, rng, args.recovery_steps, args.seed + step)
            stats = update(model, opt, rollout, cfg, rng)
            if any(not torch.equal(p, old) or p.grad is not None for p, old in zip(frozen, base_weights)):
                raise RuntimeError("Grip V2 was modified")
            changed = [not torch.equal(head.weight, old) for head, old in zip(model.mean, before)]
            if not changed[0] or (stats["recovery_steps"] and not changed[1]):
                raise RuntimeError("Expected residual head did not update")
            row = dict(updates=step + 1, **stats, **metrics, frozen_unchanged=True, updated_heads=changed)
            _save_checkpoint(checkpoint, dict(identity=identity, run_id=run_id, updates=step + 1,
                                             residual=model.state_dict(), optimizer=opt.state_dict(),
                                             rng=rng.get_state(), config=config))
            _append_metric(out / "metrics.jsonl", row)
            print(json.dumps(row, allow_nan=False), flush=True)


def main():
    args = parse_args()
    command = [sys.executable, *sys.argv]
    sys.argv[:] = sys.argv[:1]
    from shoumen.planner_modes import PRIVILEGED_BALL
    from shoumen.planner_session import planner_session

    with planner_session(args.device, True, args.num_envs, args.usd_cache) as (app, cfg):
        import gymnasium as gym
        from isaaclab_tasks.utils import parse_env_cfg
        from shoumen.planner_run import planner_task
        task = planner_task(PRIVILEGED_BALL)
        if cfg is None:
            cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
        cfg.randomize = False
        cfg.seed = args.seed
        cfg.low_level_dir = str(args.low_level_dir.resolve())
        env = gym.make(task, cfg=cfg).unwrapped
        try:
            run(env, app, args, command)
        finally:
            env.close()


if __name__ == "__main__":
    main()
