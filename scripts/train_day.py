"""Continue original CUDA PPO checkpoints in batches to a deadline or update count."""

import argparse
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from train_stage import ROOT, SKILLS, _checkpoint, _cuda_device, _read_json, _utc_now, _write_status


HORIZON = 256


def _deadline(value):
    try:
        deadline = datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use ISO time with a UTC offset, e.g. 2026-12-05T23:59:59+08:00") from exc
    if deadline.utcoffset() is None:
        raise argparse.ArgumentTypeError("The deadline must include a UTC offset")
    return deadline


def _stage_result(directory, total, config):
    path = directory / "status.json"
    if not path.is_file():
        return None
    status = _read_json(path)
    if status.get("stage") != "complete":
        return None
    evaluation = status["evaluation"]
    if (status["total_updates"] != total or status["horizon"] != HORIZON
            or evaluation["status"] != "complete" or evaluation["seed"] != config["eval_seed"]
            or evaluation["episodes_per_side"] != config["episodes_per_side"]):
        raise RuntimeError(f"Completed stage does not match the day plan: {directory}")
    if status.get("trainer") == "gpu_batch" and any(status[key] != config[key] for key in ("num_envs", "device")):
        raise RuntimeError(f"Completed stage has a different CUDA configuration: {directory}")
    result = _read_json(directory / "evaluation.json")
    accepted = result["all_three_controllers_accepted"]
    if type(accepted) is not bool or set(result["skills"]) != set(SKILLS):
        raise RuntimeError(f"Invalid evaluation report: {directory}")
    return accepted


def _run(args, output, lock, stop_reason):
    source = args.input.resolve()
    if source == output:
        raise ValueError("--input and --output must be different directories")
    path = output / "day_status.json"
    config = {
        "input": str(source), "updates_per_stage": args.updates_per_stage,
        "horizon": HORIZON, "eval_seed": args.eval_seed, "episodes_per_side": args.episodes_per_side,
        "num_envs": args.num_envs, "device": args.device,
    }
    if path.is_file():
        status = _read_json(path)
        if any(config.get(key) != value for key, value in status["config"].items()):
            raise ValueError(f"The existing day plan has different arguments: {path}")
        status["config"] = config
    else:
        if any(output.glob("stage_*")):
            raise ValueError(f"Stage directories already exist without a day plan: {output}")
        status = {"config": config, "base_updates": None, "completed_stages": 0,
                  "active_stage": None, "latest_completed_stage": None, "accepted": False}
    status.update(pid=os.getpid(), until=args.until.isoformat() if args.until else None,
                  total_updates=args.total_updates, started_at=_utc_now())
    if "completed_updates" not in status:
        base = status["base_updates"]
        status["completed_updates"] = (
            None if base is None else base + status["completed_stages"] * args.updates_per_stage
        )

    with (output / "day.log").open("a", encoding="utf-8", buffering=1) as log:
        def record(state, **fields):
            status.update(state=state, **fields)
            _write_status(path, status)
            print(f"[{_utc_now()}] {state} {fields}", file=log)

        def finish():
            reason = stop_reason()
            if reason:
                if reason == "deadline_reached":
                    record(reason)
                else:
                    record("interrupted", signal=reason)
            return reason

        record("starting", error=None, signal=None, stage_pid=None)
        try:
            while True:
                if status["base_updates"] is None:
                    if finish():
                        return 0
                    updates = {_checkpoint(source / f"{skill}.pt", skill)["updates"] for skill in SKILLS}
                    if len(updates) != 1:
                        raise ValueError("Starting checkpoints must have equal update counts")
                    status["base_updates"] = updates.pop()
                    status["completed_updates"] = status["base_updates"]
                completed = status["completed_updates"]
                if args.total_updates is None and status["accepted"]:
                    record("accepted")
                    return 0
                if args.total_updates is not None and completed >= args.total_updates:
                    record("target_reached")
                    return 0

                number = status["completed_stages"] + 1
                batch = output / f"stage_{number:04d}"
                base = status["base_updates"]
                total = completed + args.updates_per_stage - (completed - base) % args.updates_per_stage
                if args.total_updates is not None:
                    total = min(total, args.total_updates)
                if status["active_stage"] == str(batch):
                    # Keep the target already assigned to a resumable batch.
                    total = status["target_updates"]
                accepted = _stage_result(batch, total, config)
                if accepted is None:
                    if finish():
                        return 0
                    previous = status["latest_completed_stage"] or source
                    command = [
                        sys.executable, str(ROOT / "scripts" / "train_stage.py"),
                        "--input", str(previous), "--output", str(batch),
                        "--total-updates", str(total), "--horizon", str(HORIZON),
                        "--num-envs", str(args.num_envs), "--device", args.device,
                        "--eval-seed", str(args.eval_seed), "--episodes-per-side", str(args.episodes_per_side),
                    ]
                    record("running", active_stage=str(batch), target_updates=total)
                    print(f"[{_utc_now()}] {command}", file=log)
                    # Keep the lock with the stage if the supervisor dies unexpectedly.
                    child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                             pass_fds=(lock,))
                    try:
                        record("running", stage_pid=child.pid)
                        while child.poll() is None and stop_reason() is None:
                            time.sleep(0.2)
                    finally:
                        if child.poll() is None:
                            # train_stage shuts down its CUDA trainer or evaluator process group.
                            child.terminate()
                        child.wait()
                    status["stage_pid"] = None
                    accepted = _stage_result(batch, total, config)
                    if accepted is None:
                        if finish():
                            return 0
                        raise RuntimeError(f"Stage exited with code {child.returncode}: {batch}")
                record("stage_complete", completed_stages=number, completed_updates=total, active_stage=None,
                       latest_completed_stage=str(batch), accepted=accepted)
        except Exception as exc:
            record("failed", error=str(exc))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/low_level_47"))
    parser.add_argument("--output", type=Path, required=True)
    goal = parser.add_mutually_exclusive_group(required=True)
    goal.add_argument("--until", type=_deadline)
    goal.add_argument("--total-updates", type=int, help="Cumulative PPO updates per skill")
    parser.add_argument("--updates-per-stage", type=int, default=32)
    parser.add_argument("--num-envs", "--num_envs", type=int, default=4096)
    parser.add_argument("--device", type=_cuda_device, default="cuda:0")
    parser.add_argument("--eval-seed", type=int, default=31415)
    parser.add_argument("--episodes-per-side", type=int, default=2)
    args = parser.parse_args()
    if (min(args.updates_per_stage, args.episodes_per_side) < 1 or args.eval_seed < 0
            or (args.total_updates is not None and args.total_updates < 1)):
        parser.error("Updates and episodes must be positive. The evaluation seed must be nonnegative.")
    if args.num_envs < len(SKILLS):
        parser.error("CUDA training needs at least one environment per skill")

    received_signal = None

    def stop(signum, _frame):
        nonlocal received_signal
        received_signal = signal.Signals(signum).name

    def stop_reason():
        if received_signal:
            return received_signal
        if args.until is not None and datetime.now(timezone.utc) >= args.until:
            return "deadline_reached"
        return None

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, stop)
    if signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signal.signal(signal.SIGHUP, stop)
    output = args.output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=True)
        lock = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another training day is active in {output}") from exc
            return _run(args, output, lock, stop_reason)
        finally:
            os.close(lock)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
