"""Dot egocentric Planner for frozen T1 Keeper skills. Use train --smoke for CPU validation."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shoumen.ego_clock import PLANNER_HZ


def _set_defaults(args):
    """Reuse recorded settings and archived sensors for resume or a fresh comparison.

    Explicit CLI paths win. The normal preflight still validates all identities
    against the checkpoint or the recorded frozen assets before Kit starts.
    """
    from shoumen.ego_assets import DEFAULT_CALIBRATION, DEFAULT_LOW_LEVEL, DEFAULT_PREDICTOR

    defaults = dict(low_level_dir=DEFAULT_LOW_LEVEL, predictor=DEFAULT_PREDICTOR, calibration=DEFAULT_CALIBRATION,
                    num_envs=5120, rollout_steps=round(1.6 * PLANNER_HZ), seed=1044)
    if args.resume or args.assets_from:
        root = args.resume.expanduser().resolve().parent if args.resume else args.assets_from.expanduser().resolve()
        record = root / "run.json"
        if args.assets_from or record.is_file():
            run = json.loads(record.read_text(encoding="utf-8"))
            launch = run["launches"][-1]
            defaults.update({k: run["training"][k] for k in ("seed", "num_envs", "rollout_steps", "tof_batch")})
            if args.assets_from and run["training"].get("planner_hz", PLANNER_HZ) != PLANNER_HZ:
                # Preserve elapsed rollout time when reusing e.g. fast10 sensors with reactive.
                defaults["rollout_steps"] = round(defaults["rollout_steps"] * PLANNER_HZ / run["training"]["planner_hz"])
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
        mode.add_argument("--people", action=argparse.BooleanOptionalAction, default=None,
                          help="Add visual distractors to the ToF pitch. --no-people selects a clear GUI replay.")
        mode.add_argument("--low-level-dir", type=Path)
        mode.add_argument("--predictor", type=Path)
        mode.add_argument("--calibration", type=Path)
        mode.add_argument("--smoke", action="store_true", help="CPU asset and network test, no Kit or output")
    train.add_argument("--walking-people", action=argparse.BooleanOptionalAction, default=None,
                       help="Mix 70%% walking pitches with 30%% clear pitches. Inherited on resume.")
    train.add_argument("--require-people-training", action="store_true",
                       help="Require both the detector and the predictor to have trained with people")
    train.add_argument("--prepare-if-missing", action="store_true",
                       help="Build the default 50 Hz predictor on the server before new PPO training")
    train.add_argument("--lab31-probe", action="store_true",
                       help="Require two real Lab 3.1 updates and verify non-empty perception metrics")
    train.add_argument("--out-dir", type=Path, default=Path("runs/planner/ego-50hz"))
    train.add_argument("--num-envs", type=int)
    train.add_argument("--rollout-steps", type=int)
    train.add_argument("--tof-batch", type=int, help="Detector batch, default min(4096, num_envs)")
    train.add_argument("--updates", type=int, default=987, help="Additional PPO updates")
    train.add_argument("--seed", type=int)
    train.add_argument("--selection-reward", action=argparse.BooleanOptionalAction, default=None,
                       help="Reward matching the forecast to skill and side. On for new runs. "
                            "Use --selection-reward to opt in when resuming an older checkpoint.")
    train.add_argument("--goal-aim", action=argparse.BooleanOptionalAction, default=None,
                       help="Train key Y/Z against reliable forecasts. On for new goal180 selection runs.")
    train.add_argument("--jump-timing", action=argparse.BooleanOptionalAction, default=None,
                       help="Train 50 Hz high-ball WAIT/JUMP timing, reach and measured airborne interception.")
    train.add_argument("--steady-roll", action=argparse.BooleanOptionalAction, default=None,
                       help="Penalize rapid repeated front-leg reversals on rolling shots.")
    train.add_argument("--interception-reward", action=argparse.BooleanOptionalAction, default=None,
                       help="Train timing, mirrored selection and bilateral capture. Inherited on resume.")
    train.add_argument("--save-reward", choices=("timing", "clearance", "capture", "timing-clearance", "combined"),
                       help="Add selected physical save objectives to catch_v2. Off for new runs, inherited on resume.")
    start = train.add_mutually_exclusive_group()
    start.add_argument("--assets-from", type=Path,
                       help="Reuse only the recorded frozen skills, sensors and sampling settings from a run directory")
    start.add_argument("--init-dot-actor", type=Path,
                       help="Initialize only the actor and action heads from a 30 Hz Dot V4 training checkpoint")
    start.add_argument("--init-keeper-actor", type=Path,
                       help="Transfer only actor and action heads across decision clocks with matching or verified goal180 child skills")
    start.add_argument("--warm-start", type=Path, help="Load local actor and critic only, reset Adam and counters")
    start.add_argument("--resume", type=Path, help="Restore PPO and use adjacent run.json defaults in a new directory")
    play.add_argument("--walking-people", action=argparse.BooleanOptionalAction, default=None,
                      help="One or two random walkers in both the viewer and ToF. Default for GUI playback.")
    play.add_argument("--people-ab-arm", choices=("clear", "people"), help=argparse.SUPPRESS)
    play.add_argument("--out-dir", type=Path, required=True)
    play.add_argument("--seed", type=int, required=True, choices=range(202612220, 202612228))
    play.add_argument("--checkpoint", type=Path, required=True)
    play.add_argument("--fixed-gap-m", type=float, help="Override the committed gap during evaluation only")
    play.add_argument("--reference", type=Path)
    play.add_argument("--gui", action=argparse.BooleanOptionalAction, default=False,
                      help="Show the 50 Hz first-shot replay in a Newton desktop window (Lab 3.1)")
    play.add_argument("--gui-env", type=int, default=0, help="Initial pitch in the GUI, 0 to 255")
    play.add_argument("--gui-speed", type=float, default=1.0, help="Initial playback rate, 0.1 to 1.0")
    play.add_argument("--tof-profile", choices=("light", "full"), default="light")
    play.set_defaults(assets_from=None, init_dot_actor=None, init_keeper_actor=None, num_envs=256, tof_batch=256,
                      steps=6 * PLANNER_HZ, warm_start=None, resume=None)
    args = parser.parse_args(argv)
    if args.mode == "play":
        if args.walking_people is None:
            args.walking_people = args.gui and args.people is not False
        if args.walking_people and args.people is False:
            parser.error("--walking-people cannot be used with --no-people")
        args.people = bool(args.people or args.walking_people)
        if args.people_ab_arm and not args.people:
            parser.error("--people-ab-arm requires --people")
        if args.fixed_gap_m is not None and not .20 <= args.fixed_gap_m <= .30:
            parser.error("--fixed-gap-m must be in [0.20, 0.30]")
        if not 0 <= args.gui_env < args.num_envs:
            parser.error("--gui-env must be in 0..255")
        if not 0.1 <= args.gui_speed <= 1.0:
            parser.error("--gui-speed must be in 0.1..1.0")
        if not args.gui and (args.gui_env != 0 or args.gui_speed != 1.0):
            parser.error("Use --gui with --gui-env or --gui-speed")
    try:
        _set_defaults(args)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.error(f"Cannot read training settings from run.json: {exc}")
    if args.tof_batch is None:
        args.tof_batch = min(4096, args.num_envs)
    if not 1 <= args.tof_batch <= args.num_envs or not 0 <= args.seed < 2**31:
        parser.error("Expected 1 <= tof-batch <= num-envs and 0 <= seed < 2^31")
    if args.mode == "train":
        if args.walking_people and args.people is False:
            parser.error("--walking-people cannot be used with --no-people")
        args.people = bool(args.people or args.walking_people)
        if args.lab31_probe and (args.smoke or args.updates != 2):
            parser.error("--lab31-probe requires --updates 2 without --smoke")
        if args.save_reward and args.interception_reward:
            parser.error("Use only one of --save-reward and --interception-reward")
        if args.interception_reward and args.selection_reward is False:
            parser.error("--interception-reward requires the skill and direction reward")
        if min(args.rollout_steps, args.updates) < 1 or args.rollout_steps * args.num_envs < 4:
            parser.error("Positive rollout and updates required, with at least four samples per update")
    for name, path in vars(args).items():
        if isinstance(path, Path):
            setattr(args, name, path.expanduser().resolve())
    args.source = args.warm_start or args.resume or getattr(args, "checkpoint", None)
    if any(path and not path.is_file() for path in (args.source, args.init_dot_actor, args.init_keeper_actor)):
        parser.error("Expected an existing trusted local checkpoint file")
    args.skills, args.save_every, args.ego_profile = "all", 1, True
    return args


def _verify_assets(root, assets):
    expected = json.loads((root / "run.json").read_text(encoding="utf-8"))["training"]
    actual = dict(low_level_sha256={k: v["sha256"] for k, v in assets["low_level"].items()},
                  predictor_sha256=assets["predictor"]["sha256"],
                  calibration_sha256=assets["predictor"]["calibration_sha256"])
    for name, digest in actual.items():
        if expected.get(name) != digest:
            raise ValueError(f"Frozen asset mismatch against {root / 'run.json'} for {name}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    if args.smoke:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    from shoumen.ego_assets import DEFAULT_PREDICTOR, check_assets, check_robot, check_skills, check_training_sensor
    from shoumen.ego_training import launch, preflight
    from shoumen.lab_runtime import runtime_info

    if args.mode == "train" and args.lab31_probe:
        os.environ["SHOUMEN_EGO_LAB"] = "3.1"
    if not args.smoke or os.environ.get("SHOUMEN_EGO_LAB"):
        runtime_info()  # before optional predictor collection or any output

    if args.mode == "play" and args.gui and not args.smoke:
        from shoumen.ego_gui import check_desktop

        check_desktop()
    if not args.smoke and args.out_dir.exists():
        raise SystemExit(f"Choose a fresh --out-dir. Already exists: {args.out_dir}")
    if (args.mode == "train" and args.prepare_if_missing and not args.predictor.exists()
            and args.predictor == DEFAULT_PREDICTOR.resolve() and not args.smoke and not args.source
            and not args.assets_from):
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
        if args.people:
            build.append("--people")
        if args.walking_people:
            build.append("--walking-people")
        if args.calibration.is_file():
            build.extend(("--calibration", str(args.calibration)))
        elif args.calibration != DEFAULT_PREDICTOR.resolve().with_name("head_camera.json"):
            raise SystemExit(f"Missing camera calibration: {args.calibration}")
        subprocess.run(build, cwd=ROOT, check=True)
    try:
        assets = check_assets(args.low_level_dir, args.predictor, args.calibration)
        from shoumen.learning.goal_curve import CURVE_PROFILE

        if args.mode == "train" and any(skill.get("curve_profile", "legacy") != CURVE_PROFILE
                                        for skill in assets["low_level"].values()):
            raise ValueError("Evaluate the old skills with scripts/eval.py, then fine-tune a matching "
                             "goal180 milestone before starting Planner PPO")
        if args.assets_from:
            _verify_assets(args.assets_from, assets)
    except ValueError as exc:
        raise SystemExit(f"Planner preflight failed: {exc}") from exc
    report = preflight(args, skills=assets["low_level"])
    if getattr(args, "require_people_training", False):
        try:
            check_training_sensor(assets["predictor"], walking=args.walking_people, curve_profile=CURVE_PROFILE)
        except ValueError as exc:
            raise SystemExit(f"Planner sensor preflight failed: {exc}") from exc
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
    if args.mode == "play" and args.gui:
        # Score once the viewer and simulator have released their resources.
        # Headless paired evaluation manages its own analysis directory.
        from shoumen.ego_motion import print_motion
        from shoumen.ego_score import score

        output = args.out_dir / "analysis"
        summary = score(args.out_dir, args.reference, output)
        print_motion(summary["motion"])
        print(output / "summary.json", flush=True)
    if args.mode == "train" and args.lab31_probe:
        from shoumen.lab_runtime import verify_probe

        verify_probe(args.out_dir)
        print(f"Lab 3.1 probe passed: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
