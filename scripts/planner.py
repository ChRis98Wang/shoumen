"""Train or play the Primebot T1 high-level planner in native Newton."""

from argparse import ArgumentParser, ArgumentTypeError
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _positive(value):
    number = int(value)
    if number < 1:
        raise ArgumentTypeError("must be positive")
    return number


def _seed(value):
    number = int(value)
    if not 0 <= number < 2 ** 31:
        raise ArgumentTypeError("must be between 0 and 2147483647")
    return number


def _path(value):
    return Path(value).expanduser().resolve()


def _parse_args(argv):
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train", help="Train high-level PPO with frozen low-level actors")
    play = modes.add_parser("play", help="Play a learned planner or explicitly select the visual demo")
    for mode, num_envs, headless in ((train, 2048, True), (play, 1, False)):
        mode.add_argument("--num-envs", type=_positive, default=num_envs, help=f"Parallel environments (default {num_envs})")
        mode.add_argument("--device", default="cuda:0", help="Isaac Lab and PyTorch device (default cuda:0)")
        mode.add_argument("--seed", type=_seed, default=1044, help="Rollout and environment seed (default 1044)")
        mode.add_argument("--low-level-dir", type=_path, help="Frozen milestone containing sidestep.pt, dive.pt and jump.pt")
        mode.add_argument("--vision-mode", choices=("ego-depth", "relative-depth", "depth", "oracle"),
                          help="ego-depth uses a fixed ground frame (default). relative-depth uses the toe-relative GRU. "
                               "Use depth for historical RGB-D weights or oracle for ground-truth debugging.")
        mode.add_argument("--predictor", type=_path, help="Relative GRU checkpoint, including its depth CNN when trained with one")
        mode.add_argument("--require-depth-cnn", action="store_true",
                          help="Require the pixel CNN and 52-channel GRU. Reject earlier predictor protocols.")
        mode.add_argument("--require-depth-32", action="store_true",
                          help="Require 32x32 before the first convolution. Also requires the depth CNN.")
        mode.add_argument("--calibration", type=_path, help="Head camera calibration JSON")
        mode.add_argument("--planner-reward", choices=("shot_v1", "catch_v2"),
                          help="Reward and skill handoff. Auto-detect from a checkpoint or default to shot_v1.")
        mode.add_argument("--nominal", action="store_true", help="Disable environment randomization")
        mode.add_argument("--legacy-baseline", action="store_true", help="Explicit legacy run allowing 436-input actors without gap control")
        mode.add_argument("--skills", choices=("all", "jump", "jump-sidestep"),
                          help="Allowed save skills. Stand is always available. Learned playback uses the checkpoint mask by default.")
        mode.add_argument("--kit-python", type=Path, help="Python executable of the Isaac Lab 3.0 / Isaac Sim 6.2 Kit installation")
        display = mode.add_mutually_exclusive_group()
        display.add_argument("--headless", action="store_true", help="Run without a GUI")
        display.add_argument("--gui", dest="headless", action="store_false", help="Run with an active Isaac Sim viewport")
        mode.set_defaults(headless=headless)

    train.add_argument("--out-dir", type=_path, required=True, help="Run directory for latest.pt, metrics.jsonl and run.json")
    train.add_argument("--resume", type=_path, help="Continue from a compatible high-level checkpoint")
    budget = train.add_mutually_exclusive_group()
    budget.add_argument("--updates", type=_positive, help="Additional PPO updates (default 1)")
    budget.add_argument("--ppo-samples", type=_positive, help="Cumulative valid 10 Hz transitions, across all lanes")
    train.add_argument("--save-every", type=_positive, default=250,
                       help="Save every N updates, at exit, and on a graceful stop (default 250)")
    train.add_argument("--rollout-steps", type=_positive, default=32, help="10 Hz steps per environment per update (default 32)")

    playback = play.add_mutually_exclusive_group(required=True)
    playback.add_argument("--checkpoint", type=_path, help="Trained high-level checkpoint, for example runs/planner/latest.pt")
    playback.add_argument("--demo", action="store_true", help="Visual heuristic for a demonstration without high-level weights")
    play.add_argument("--steps", type=_positive, help="Stop after this many 10 Hz steps per environment")
    play.add_argument("--no-traces", dest="traces", action="store_false",
                      help="Hide the 30 Hz trajectory and foot guides during playback")

    args = parser.parse_args(argv)
    if args.mode == "train" and args.updates is None and args.ppo_samples is None:
        args.updates = 1
    if args.require_depth_32:
        args.require_depth_cnn = True
    if args.vision_mode is None:
        checkpoint = args.resume if args.mode == "train" else args.checkpoint
        relative = args.require_depth_cnn or args.predictor is not None or (checkpoint and checkpoint.with_name("predictor.pt").is_file())
        args.vision_mode = "relative-depth" if relative else "ego-depth"
    if args.vision_mode == "relative-depth":
        if args.planner_reward not in (None, "catch_v2") or args.legacy_baseline or getattr(args, "demo", False):
            parser.error("relative-depth uses trained catch_v2 skills and requires learned playback")
        args.planner_reward = "catch_v2"
        if args.mode == "train" and args.resume is None and args.predictor is None:
            parser.error("New relative-depth training requires --predictor")
    elif args.predictor is not None or args.require_depth_cnn:
        parser.error("--predictor and --require-depth-cnn need relative-depth")
    for name in ("checkpoint", "resume", "calibration", "predictor"):
        path = getattr(args, name, None)
        if path is not None and not path.is_file():
            parser.error(f"--{name} file does not exist: {path}")
    if args.low_level_dir is not None and not args.low_level_dir.is_dir():
        parser.error(f"--low-level-dir directory does not exist: {args.low_level_dir}")
    return parser, args


def _select_kit_python(parser, option, argv):
    from shoumen.kit_process import _kit_environment, native_lab_python

    current = Path(sys.executable).absolute()
    try:
        paired = version("isaaclab") == "3.0.0" and version("isaacsim") == "6.2.0.0"
    except PackageNotFoundError:
        paired = False
    requested = option or os.environ.get("SHOUMEN_ISAACSIM_PYTHON")
    # Preserve the venv path. Resolving its symlink selects the interpreter's base installation.
    kit = Path(requested).expanduser().absolute() if requested else current if paired else native_lab_python(ROOT)
    if not kit.is_file() or (kit == current and not paired):
        parser.error("Planner requires Isaac Lab 3.0.0 with Isaac Sim 6.2.0.0. Set --kit-python to its Python executable.")
    if kit != current:
        os.execve(str(kit), [str(kit), "-u", str(Path(__file__).resolve()), *argv], _kit_environment())


def main(argv=None):
    from shoumen.kit_process import open_native_kit

    argv = list(sys.argv[1:] if argv is None else argv)
    parser, args = _parse_args(argv)
    _select_kit_python(parser, args.kit_python, argv)
    command = [sys.executable, str(Path(__file__).resolve()), *argv]
    sys.argv[:] = sys.argv[:1]

    with open_native_kit(args.device, args.headless, num_envs=args.num_envs, physics="newton") as app:
        import gymnasium as gym
        from isaaclab.cli import load_external_tasks
        from isaaclab_tasks.utils import parse_env_cfg

        load_external_tasks()

        from shoumen.planner_run import frozen_directory_for_launch, launch_reward, play, train
        from shoumen.planner_run import planner_task, predictor_for_launch

        task_id = planner_task(args.vision_mode)

        cfg = parse_env_cfg(task_id, device=args.device, num_envs=args.num_envs)
        cfg.seed = args.seed
        cfg.vision_mode = args.vision_mode
        cfg.randomize = not args.nominal
        cfg.allow_legacy_skills = args.legacy_baseline
        checkpoint = args.resume if args.mode == "train" else args.checkpoint
        if args.vision_mode == "relative-depth":
            cfg.predictor_path = predictor_for_launch(args.predictor, checkpoint)
            cfg.require_depth_cnn = args.require_depth_cnn
            cfg.require_depth_32 = args.require_depth_32
        cfg.low_level_dir = frozen_directory_for_launch(args.low_level_dir, checkpoint)
        cfg.planner_reward = launch_reward(args.planner_reward, checkpoint)
        if args.calibration is not None:
            cfg.calibration = args.calibration
        env = gym.make(task_id, cfg=cfg).unwrapped
        try:
            if args.mode == "train":
                train(env, app, args, command)
            else:
                play(env, app, args)
        finally:
            env.close()


if __name__ == "__main__":
    main()
