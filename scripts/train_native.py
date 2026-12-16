"""Train Keeper policies at 50 Hz with native Newton physics at 500 Hz."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    from shoumen.kit_process import _kit_environment, native_lab_python, open_native_kit

    arguments = sys.argv[1:]
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physics", choices=("newton",))
    parser.add_argument("--reward-profile", choices=("50hz",))
    parser.add_argument("--imitation-mode", choices=("keeper_v1",))
    parser.add_argument("--num_envs", "--num-envs", type=int, default=4096)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--gui", action="store_true")
    display.add_argument("--headless", action="store_false", dest="gui", default=False)
    args, _ = parser.parse_known_args(arguments)

    physics = "newton"
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.physics is None:
        arguments = [*arguments, "--physics", physics]

    kit = Path(os.environ.get("SHOUMEN_ISAACSIM_PYTHON", native_lab_python(ROOT))).expanduser().absolute()
    if not kit.is_file():
        parser.error("Install the Isaac Lab Kit release or set SHOUMEN_ISAACSIM_PYTHON to its Python executable")
    # The venv path identifies the release environment even when its Python
    # executable is a symlink to a shared installation.
    if kit != Path(sys.executable).absolute():
        os.execve(str(kit), [str(kit), "-u", str(Path(__file__).resolve()), *arguments], _kit_environment())

    if "-h" in arguments or "--help" in arguments:
        from shoumen.rsl_cli import main as train

        train(arguments, native_kit=True)
        return

    from shoumen.learning.keeper_motion import keeper_reference
    from shoumen.learning.reward_profiles import FIFTY_HZ, clock_identity

    try:
        ref = keeper_reference()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Keeper {FIFTY_HZ} | {clock_identity()} | prior {ref.fingerprint}", flush=True)
    sys.argv[:] = sys.argv[:1]
    with open_native_kit(args.device, not args.gui, num_envs=args.num_envs, physics=physics):
        from shoumen.rsl_cli import main as train

        train(arguments, native_kit=True)


if __name__ == "__main__":
    main()
