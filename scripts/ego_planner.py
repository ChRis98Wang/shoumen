"""December 22 T1 egocentric Planner. Use train --smoke for CPU validation."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train", help="Run the frozen sensor profile and high-level PPO")
    play = modes.add_parser("play", help="Record one paired evaluation arm")
    for mode in (train, play):
        mode.add_argument("--low-level-dir", type=Path, default=Path("private/ego/low_level"))
        mode.add_argument("--predictor", type=Path, default=Path("private/ego/predictor.pt"))
        mode.add_argument("--calibration", type=Path, default=Path("private/ego/head_camera.json"))
        mode.add_argument("--smoke", action="store_true", help="CPU asset and network test, no Kit or output")
    train.add_argument("--out-dir", type=Path, default=Path("runs/planner/ego"))
    train.add_argument("--num-envs", type=int, default=5120)
    train.add_argument("--rollout-steps", type=int, default=16)
    train.add_argument("--tof-batch", type=int, help="Detector batch, default min(4096, num_envs)")
    train.add_argument("--updates", type=int, default=987, help="Additional PPO updates")
    train.add_argument("--seed", type=int, default=1044)
    start = train.add_mutually_exclusive_group()
    start.add_argument("--warm-start", type=Path, help="Load local actor and critic only, reset Adam and counters")
    start.add_argument("--resume", type=Path, help="Restore full compatible PPO state into a new directory")
    play.add_argument("--out-dir", type=Path, required=True)
    play.add_argument("--seed", type=int, required=True, choices=(202612220, 202612221))
    play.add_argument("--checkpoint", type=Path, required=True)
    play.add_argument("--reference", type=Path)
    play.set_defaults(num_envs=256, tof_batch=256, steps=60, warm_start=None, resume=None)
    args = parser.parse_args(argv)
    if args.tof_batch is None:
        args.tof_batch = min(4096, args.num_envs)
    if not 1 <= args.tof_batch <= args.num_envs or not 0 <= args.seed < 2**31:
        parser.error("Expected 1 <= tof-batch <= num-envs and 0 <= seed < 2^31")
    if args.mode == "train":
        if min(args.rollout_steps, args.updates) < 1 or args.rollout_steps * args.num_envs < 4:
            parser.error("Positive rollout and updates required, with at least four samples per update")
    for name, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, name, path.expanduser().resolve())
    args.source = args.warm_start or args.resume or getattr(args, "checkpoint", None)
    if args.source and not args.source.is_file():
        parser.error("Expected an existing trusted local checkpoint file")
    args.skills, args.save_every, args.ego_profile = "all", 1, True
    return args


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    if args.smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    from shoumen.ego_assets import check_assets
    from shoumen.ego_training import launch, preflight

    assets = check_assets(args.low_level_dir, args.predictor, args.calibration)
    report = preflight(args)
    print(json.dumps(dict(assets=assets, **report), ensure_ascii=False, allow_nan=False), flush=True)
    if args.smoke:
        return
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        raise SystemExit("CUDA disabled. Use --smoke for CPU checks.")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "ego.json").write_text(
        json.dumps(dict(args=vars(args), assets=assets, **report), default=str, indent=2, allow_nan=False)
    )
    command = [sys.executable, str(Path(__file__).resolve()), *argv]
    sys.argv[:] = sys.argv[:1]
    launch(args, command)


if __name__ == "__main__":
    main()
