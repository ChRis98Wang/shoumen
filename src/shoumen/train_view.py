"""Follow live GPU training environments in the native Isaac Sim viewport."""

from argparse import ArgumentParser, SUPPRESS
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
from tempfile import mkdtemp
from time import monotonic, sleep
from uuid import uuid4

from shoumen.timing import CONTROL_HZ


ROOT = Path(__file__).resolve().parents[2]

SKILLS = ("sidestep", "dive", "jump")
STARTUP_TIMEOUT = 30
DEFAULT_RUNS = tuple(ROOT / "runs" / "leg50_kd1" / name for name in ("rsl_rl_gpu8192", "gpu8192"))


def _alive(pid):
    if type(pid) is not int or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def _metadata(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _check_run(run, skill, index):
    path = run / "run.json"
    options = _metadata(path)
    if not options:
        raise RuntimeError(f"No GPU training configuration found at {path}")
    skills = options.get("skills")
    num_envs = options.get("num_envs")
    asset = options.get("urdf")
    if (not isinstance(skills, list) or not skills or not all(isinstance(name, str) for name in skills)
            or type(num_envs) is not int or num_envs < len(skills) or not isinstance(asset, str)):
        raise RuntimeError(f"Incomplete GPU training configuration at {path}")
    if skill is not None:
        if skill not in skills:
            raise RuntimeError(f"{run} is not training {skill}. Available skills are {', '.join(skills)}.")
        count, remainder = divmod(num_envs, len(skills))
        pool_size = count + int(skills.index(skill) < remainder)
        if index >= pool_size:
            raise RuntimeError(f"{skill} has {pool_size} environments. Use --env-index between 0 and {pool_size - 1}.")
    urdf = Path(asset).expanduser()
    if not urdf.is_file():
        raise RuntimeError(f"The training URDF cannot be read at {urdf}")
    return urdf, num_envs


def _producer_active(run, all_envs):
    marker = _metadata(run / "training_view.json")
    active = marker.get("protocol") == 1 and _alive(marker.get("producer_pid"))
    if active and all_envs and marker.get("all_envs") is not True:
        raise RuntimeError("The running GPU trainer only supports one environment per viewer. "
                           "Stop the old trainer with Ctrl+C and start it again from this checkout.")
    return active


def _wait_for_producer(run, all_envs):
    if _producer_active(run, all_envs):
        return
    print(f"Waiting up to {STARTUP_TIMEOUT} seconds for a GPU training pose publisher at {run}", flush=True)
    deadline = monotonic() + STARTUP_TIMEOUT
    while monotonic() < deadline:
        sleep(0.2)
        if _producer_active(run, all_envs):
            return
    raise RuntimeError(
        f"No active training pose publisher at {run}. Use the --output directory of a running GPU trainer."
    )


def _wait_for_stream(stream, run):
    import numpy as np

    deadline = monotonic() + STARTUP_TIMEOUT
    while monotonic() < deadline:
        try:
            with np.load(stream, allow_pickle=False) as data:
                valid = data["valid"] if "valid" in data else None
                return data["names"].tolist(), data["poses"], valid
        except FileNotFoundError:
            sleep(0.1)
    raise RuntimeError(f"The training pose publisher at {run} did not send a frame within {STARTUP_TIMEOUT} seconds.")


def _send_command(runs, command, skill, index, all_envs, *, camera=False):
    from shoumen.kit_view import _atomic_text

    sessions = []
    for run in runs:
        for request in (run / "viewers").glob("*/request.json"):
            try:
                info = _metadata(request)
                if (not _alive(info.get("pid"))
                        or all_envs and info.get("all_envs") is not True
                        or skill is not None and info.get("skill") != skill
                        or index is not None and info.get("env_index") != index
                        or camera and (not info.get("camera_controls") or info.get("headless"))):
                    continue
                visible = not info.get("headless", False)
                sessions.append((visible, request.stat().st_mtime_ns, request))
            except FileNotFoundError:
                continue
        if sessions:
            break
    if not sessions:
        if camera:
            return False
        raise RuntimeError(f"No matching training viewer is open in {', '.join(map(str, runs))}")
    _, _, request = max(sessions)
    if not request.is_file():
        raise RuntimeError(f"The selected training viewer at {request.parent} is closing")
    path = request.with_name("camera_command.txt" if camera else "command.txt")
    payload = f"{uuid4().hex} {command}" if camera else command
    _atomic_text(path, payload + "\n", create_parent=False)
    print(f"Sent {command} to {request.parent}", flush=True)
    return True


def _open_session(run, all_envs):
    pointer = run / "viewers" / uuid4().hex
    pointer.parent.mkdir(parents=True, exist_ok=True)
    if all_envs:
        for directory in filter(None, (os.environ.get("XDG_RUNTIME_DIR"), "/dev/shm")):
            session = None
            try:
                session = Path(mkdtemp(prefix="shoumen-view-", dir=directory))
                pointer.symlink_to(session, target_is_directory=True)
                return pointer, session
            except OSError:
                if session is not None:
                    session.rmdir()
    pointer.mkdir()
    return pointer, pointer


def _launch(args, run):
    from shoumen.crowd_view import write_crowd_stage
    from shoumen.kit_view import _atomic_text
    from shoumen.perception.d435i import D435I_PROFILE
    from shoumen.perception.usd_replay import write_replay
    from shoumen.kit_process import _finish_viewer, _kit_environment, _kit_python, native_lab_python

    skill = None if args.all_envs else (args.skill or "dive")
    index = 0 if args.env_index is None else args.env_index
    urdf, num_envs = _check_run(run, skill, index)
    _wait_for_producer(run, args.all_envs)
    native = args.camera != "head"
    kit_default = native_lab_python(ROOT) if native else ROOT / ".runtime/isaac-sim/bin/python"
    kit_option = args.kit_python
    if kit_option is None and not os.environ.get("SHOUMEN_ISAACSIM_PYTHON") and kit_default.is_file():
        kit_option = kit_default
    kit = _kit_python(kit_option)
    pointer, session = _open_session(run, args.all_envs)
    request = session / "request.json"
    stream = session / "poses.npz"
    control = session / "timeline.txt"
    stage = session / "t1.usdc"
    process = None
    try:
        _atomic_text(control, "pause\n")
        settings = {"pid": os.getpid(), "headless": args.headless_smoke}
        if args.all_envs:
            settings.update(all_envs=True, camera_controls=True)
            selection = f"all {num_envs:,} training environments"
        else:
            settings.update(skill=skill, env_index=index)
            selection = f"{skill} environment {index}"
        _atomic_text(request, json.dumps(settings) + "\n")
        print(f"Waiting for {selection} at {pointer}", flush=True)
        names, poses, valid = _wait_for_stream(stream, run)
        if native:
            import numpy as np
            if not args.all_envs:
                poses = poses[None]
                valid = np.atleast_1d(valid) if valid is not None else None
            elif poses.ndim != 3 or poses.shape[0] != num_envs:
                raise ValueError(f"The training pose publisher sent {poses.shape} poses for {num_envs} worlds")
            write_crowd_stage(stage, urdf, names, poses, valid)
            command = [str(kit), "-u", str(ROOT / "scripts/inspect_joints.py"), "--urdf", str(urdf),
                       "--crowd-stage", str(stage), "--stream", str(stream), "--control", str(control)]
            if args.overview:
                command.append("--overview")
            elif getattr(args, "follow", None) is not None:
                command.extend(("--follow", str(args.follow)))
            if args.headless_smoke:
                command.extend(("--headless", "--steps", "3"))
        else:
            write_replay(stage, urdf, names, poses[None], fps=CONTROL_HZ, camera_profile=D435I_PROFILE)
            command = [str(kit), str(Path(__file__).with_name("kit_view.py")),
                       "--stage", str(stage), "--stream", str(stream), "--control", str(control),
                       "--calibration", str(args.calibration.expanduser().resolve()), "--camera", "head",
                       "--training-env", str(index)]
            if args.headless_smoke:
                command.append("--headless-smoke")
        process = subprocess.Popen(command, env=_kit_environment())
        if code := process.wait():
            raise RuntimeError(f"Isaac Sim exited with code {code}")
    finally:
        try:
            if process is not None:
                _finish_viewer(process)
        finally:
            if pointer != session:
                pointer.unlink(missing_ok=True)
            closed = session.with_name(f".{session.name}.closed")
            session.rename(closed)
            shutil.rmtree(closed)


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Training output directory (defaults to the active 8192-world run)")
    parser.add_argument("--skill", choices=SKILLS, help="Training skill group (defaults to dive)")
    parser.add_argument("--env-index", type=int, help="Index within the skill group (defaults to 0)")
    parser.add_argument("--all-envs", action="store_true", help="Show every environment from the training run")
    parser.add_argument("--camera", choices=("overview", "head"), default="overview")
    parser.add_argument("--calibration", type=Path, default=ROOT / "runs" / "calibration" / "head_camera.json")
    parser.add_argument("--kit-python", type=Path, help="Python from the Isaac Sim installation")
    parser.add_argument("--headless-smoke", action="store_true", help="Verify three frames in Kit and exit")
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--follow", type=int, nargs="?", default=SUPPRESS, metavar="WORLD",
                          help="Follow a robot in the full grid (default: middle world), using the open viewer")
    commands.add_argument("--overview", action="store_true", help="Frame the full grid in the open viewer")
    for command in ("pause", "resume", "toggle"):
        commands.add_argument(f"--{command}", dest="command", action="store_const", const=command,
                              help=f"{command.capitalize()} the newest matching viewer, preferring desktop windows")
    args = parser.parse_args()
    camera_action = hasattr(args, "follow") or args.overview
    if camera_action:
        args.all_envs = True
        if args.headless_smoke:
            parser.error("Use --all-envs --headless-smoke to check the default crowd viewer")
    if args.env_index is not None and args.env_index < 0:
        parser.error("--env-index must be nonnegative")
    if args.all_envs and (args.skill is not None or args.env_index is not None or args.camera == "head"):
        parser.error("Full-grid controls require the full training scene. Omit --skill, --env-index and --camera head.")
    runs = (args.run.expanduser().resolve(),) if args.run is not None else DEFAULT_RUNS
    signal.signal(signal.SIGTERM, _interrupt)
    try:
        if args.command:
            _send_command(runs, args.command, args.skill, args.env_index, args.all_envs)
        else:
            preferred = next((run for run in runs if (run / "run.json").is_file()), runs[0])
            run = next((run for run in runs if _producer_active(run, False)), preferred)
            if camera_action:
                _, count = _check_run(run, None, 0)
                camera_command = "overview"
                if hasattr(args, "follow"):
                    if args.follow is None:
                        args.follow = count // 2
                    if not 0 <= args.follow < count:
                        parser.error(f"--follow requires a world index between 0 and {count - 1}")
                    camera_command = f"follow {args.follow}"
                if _send_command((run,), camera_command, None, None, True, camera=True):
                    return 0
            _launch(args, run)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
