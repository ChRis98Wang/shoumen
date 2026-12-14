"""Train the native Newton or PhysX task inside the Isaac Lab Kit process."""

from argparse import ArgumentParser
import sys


def main(argv=None):
    from shoumen.kit_process import ensure_kit, open_native_kit

    arguments = sys.argv[1:] if argv is None else list(argv)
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

    if "-h" in arguments or "--help" in arguments:
        from shoumen.rsl_cli import main as train

        return train(arguments)

    try:
        ensure_kit("shoumen.train_native", arguments)
    except ValueError as exc:
        parser.error(str(exc))
    sys.argv[:] = sys.argv[:1]
    with open_native_kit(args.device, not args.gui, num_envs=args.num_envs, physics=physics):
        from shoumen.rsl_cli import main as train

        return train(arguments)


if __name__ == "__main__":
    main()
