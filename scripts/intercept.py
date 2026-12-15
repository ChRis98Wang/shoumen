"""Train or evaluate the separate simulation-only interception teacher."""

from argparse import ArgumentParser
from datetime import datetime
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_args(argv):
    p = ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("train", "resume", "eval", "smoke"))
    p.add_argument("--out-dir", type=Path)
    p.add_argument("--eval-dir", type=Path)
    p.add_argument("--low-level-dir", type=Path, default=ROOT / "runs/leg50_kd1/paper_newton_gpu4096_grip_v2/milestones/update_0013910")
    p.add_argument("--residual", type=Path)
    p.add_argument("--num-envs", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--save-every", type=int, default=25)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--updates", type=int, help="Additional updates")
    budget.add_argument("--ppo-samples", type=int, help="Cumulative valid transitions (default 10M)")
    p.add_argument("--device")
    p.add_argument("--usd-cache", type=Path)
    p.add_argument("--paper", action="store_true", help="Evaluate a paper baseline with the same fixture")
    p.add_argument("--uniform", action="store_true", help="Disable training curriculum")
    a = p.parse_args(argv)
    smoke, evaluation = a.mode == "smoke", a.mode == "eval"
    if a.paper and (not evaluation or a.residual):
        p.error("--paper requires eval without a residual")
    a.resume = a.mode == "resume"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if a.num_envs is None:
        a.num_envs = 6 if smoke else 200 if evaluation else 1024
    if a.seed is None:
        a.seed = 482901 if evaluation else 1044
    if not 0 <= a.seed < 2**31 or any(v is not None and v < 1 for v in
            (a.num_envs, a.rollout_steps, a.save_every, a.updates, a.ppo_samples)):
        p.error("Choose a valid 31-bit seed and positive sizes")
    if smoke and a.ppo_samples is None and a.updates is None:
        a.updates = 1
    if a.ppo_samples is None and a.updates is None:
        a.ppo_samples = 10_000_000
    a.out_dir = (a.out_dir or ROOT / "runs/planner" / (f"smoke_intercept_{stamp}" if smoke else "intercept_v2")).resolve()
    a.eval_dir = (a.eval_dir or ROOT / "runs/eval" / f"intercept_{stamp}").resolve()
    a.device = a.device or ("cpu" if smoke else "cuda:0")
    if a.device == "cpu":
        a.usd_cache = (a.usd_cache or ROOT / ".cache/isaaclab-newton-kit-t1-usd").resolve()
        if not (a.usd_cache / ".asset_hash").is_file():
            p.error("Headless CPU needs a preconverted T1 --usd-cache")
    elif a.usd_cache or not a.device.startswith("cuda"):
        p.error("Use CUDA or --device cpu with a T1 USD cache")
    if (evaluation or a.resume) and not (a.out_dir / "latest.pt").is_file():
        p.error("Missing latest.pt in --out-dir")
    if a.residual and not a.residual.is_file():
        p.error("Missing --residual checkpoint")
    return a


def main():
    args = parse_args(sys.argv[1:])
    command = [sys.executable, *sys.argv]
    sys.argv[:] = sys.argv[:1]
    os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".runtime/warp"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from shoumen.planner_session import planner_session
    from shoumen.planner_modes import INTERCEPT_TASK_ID

    task = None if args.paper else INTERCEPT_TASK_ID
    with planner_session(args.device, True, args.num_envs, args.usd_cache, task_id=task) as (app, cfg):
        import gymnasium as gym
        from isaaclab_tasks.utils import parse_env_cfg
        from shoumen.intercept_run import evaluate_teacher, train

        if args.paper:
            from shoumen.planner_run import planner_task
            task = planner_task("privileged-ball")
        if cfg is None:
            cfg = parse_env_cfg(task, device=args.device, num_envs=args.num_envs)
        if not args.paper:
            cfg.adaptive_shots = args.mode != "eval" and not args.uniform
        cfg.seed = args.seed
        cfg.low_level_dir = str(args.low_level_dir.resolve())
        env = gym.make(task, cfg=cfg).unwrapped
        try:
            if args.residual:
                from shoumen.learning.grip_residual import install_residual
                install_residual(env, args.residual)
            if args.mode == "eval":
                evaluate_teacher(env, args)
            else:
                train(env, app, args, command)
        finally:
            env.close()


if __name__ == "__main__":
    main()
