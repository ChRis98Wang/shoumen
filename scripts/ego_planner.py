"""Dot egocentric Planner for frozen T1 Keeper skills (10/50/500 Hz). Use train --smoke for CPU validation."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _set_defaults(args):
    """Prefer the interrupted run's recorded settings and archived camera pair.

    Explicit CLI paths win. The normal preflight still validates all identities
    against the actual checkpoint before Kit starts.
    """
    from shoumen.ego_assets import DEFAULT_CALIBRATION, DEFAULT_LOW_LEVEL, DEFAULT_PREDICTOR

    defaults = dict(low_level_dir=DEFAULT_LOW_LEVEL, predictor=DEFAULT_PREDICTOR, calibration=DEFAULT_CALIBRATION,
                    num_envs=5120, rollout_steps=16, seed=1044)
    if args.resume:
        root = args.resume.expanduser().resolve().parent
        record = root / "run.json"
        if record.is_file():
            run = json.loads(record.read_text(encoding="utf-8"))
            launch = run["launches"][-1]
            defaults.update({k: run["training"][k] for k in ("seed", "num_envs", "rollout_steps", "tof_batch")})
            defaults.update(low_level_dir=Path(launch["low_level_directory"]), predictor=root / "predictor.pt",
                            calibration=(root / launch["source_snapshot"]).with_name("calibration.json"))
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train", help="Run the frozen sensor profile and high-level PPO")
    play = modes.add_parser("play", help="Record one paired evaluation arm")
    for mode in (train, play):
        mode.add_argument("--low-level-dir", type=Path)
        mode.add_argument("--predictor", type=Path)
        mode.add_argument("--calibration", type=Path)
        mode.add_argument("--smoke", action="store_true", help="CPU asset and network test, no Kit or output")
    train.add_argument("--prepare-if-missing", action="store_true",
                       help="Build the default 50 Hz predictor on the server before new PPO training")
    train.add_argument("--out-dir", type=Path, default=Path("runs/planner/ego-50hz"))
    train.add_argument("--num-envs", type=int)
    train.add_argument("--rollout-steps", type=int)
    train.add_argument("--tof-batch", type=int, help="Detector batch, default min(4096, num_envs)")
    train.add_argument("--updates", type=int, default=987, help="Additional PPO updates")
    train.add_argument("--seed", type=int)
    train.add_argument("--selection-reward", action=argparse.BooleanOptionalAction, default=None,
                       help="Reward matching the forecast to skill and side. On for new runs. "
                            "Use --selection-reward to opt in when resuming an older checkpoint.")
    start = train.add_mutually_exclusive_group()
    start.add_argument("--init-dot-actor", type=Path,
                       help="Initialize only the actor and action heads from a 30 Hz Dot V4 training checkpoint")
    start.add_argument("--warm-start", type=Path, help="Load local actor and critic only, reset Adam and counters")
    start.add_argument("--resume", type=Path, help="Restore PPO and use adjacent run.json defaults in a new directory")
    play.add_argument("--out-dir", type=Path, required=True)
    play.add_argument("--seed", type=int, required=True, choices=(202612220, 202612221))
    play.add_argument("--checkpoint", type=Path, required=True)
    play.add_argument("--reference", type=Path)
    play.set_defaults(init_dot_actor=None, num_envs=256, tof_batch=256, steps=60, warm_start=None, resume=None)
    args = parser.parse_args(argv)
    try:
        _set_defaults(args)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(f"Cannot read resume settings from run.json: {exc}")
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
    if any(path and not path.is_file() for path in (args.source, args.init_dot_actor)):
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
    from shoumen.ego_assets import DEFAULT_PREDICTOR, check_assets, check_robot, check_skills
    from shoumen.ego_training import launch, preflight

    if not args.smoke and args.out_dir.exists():
        raise SystemExit(f"Choose a fresh --out-dir. Already exists: {args.out_dir}")
    if (args.mode == "train" and args.prepare_if_missing and not args.predictor.exists()
            and args.predictor == DEFAULT_PREDICTOR.resolve() and not args.smoke and not args.source):
        # Fail before collecting images if a stale, missing or mixed milestone is supplied.
        import subprocess

        try:
            check_skills(args.low_level_dir)
            check_robot()
        except ValueError as exc:
            raise SystemExit(f"Planner preflight failed: {exc}") from exc
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            raise SystemExit("CUDA is required to prepare the forecast model.")
        build = [sys.executable, "-B", "-u", str(ROOT / "scripts/prepare_ego_predictor_50hz.py"),
                 "--output-dir", str(args.predictor.parent)]
        if args.calibration.is_file():
            build.extend(("--calibration", str(args.calibration)))
        elif args.calibration != DEFAULT_PREDICTOR.resolve().with_name("head_camera.json"):
            raise SystemExit(f"Missing camera calibration: {args.calibration}")
        subprocess.run(build, cwd=ROOT, check=True)
    try:
        assets = check_assets(args.low_level_dir, args.predictor, args.calibration)
    except ValueError as exc:
        raise SystemExit(f"Planner preflight failed: {exc}") from exc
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
