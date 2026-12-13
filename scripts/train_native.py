"""Train the native Newton or PhysX task inside the Isaac Lab Kit process."""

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
    parser.add_argument("--physics", choices=("newton", "physx"))
    parser.add_argument("--task")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=8192)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--gui", action="store_true")
    display.add_argument("--headless", action="store_false", dest="gui", default=False)
    args, _ = parser.parse_known_args(arguments)

    task_backend = None
    if args.task:
        task_backend = "physx" if "physx" in args.task.lower().split("-") else "newton"
    physics = args.physics or task_backend or "newton"
    if task_backend is not None and task_backend != physics:
        parser.error("The selected task and physics backend differ")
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

    sys.argv[:] = sys.argv[:1]
    with open_native_kit(args.device, not args.gui, num_envs=args.num_envs, physics=physics):
        from shoumen.rsl_cli import main as train

        train(arguments, native_kit=True)


if __name__ == "__main__":
    main()
