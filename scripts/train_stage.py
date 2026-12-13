"""Continue original CUDA PPO checkpoints, then independently evaluate them."""

import argparse
from contextlib import suppress
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]
SKILLS = {"sidestep": 1, "dive": 2, "jump": 3}


class StageStopped(Exception):
    pass


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_status(path, status):
    status["updated_at"] = _utc_now()
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".status.", delete=False,
                                     mode="w", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(status, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoint(path, skill):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)
    infos = payload.get("infos")
    if isinstance(infos, dict) and infos.get("trainer") == "rsl_rl":
        raise ValueError("Resume RSL-RL checkpoints with scripts/train.py")
    if (payload["skill_id"] != SKILLS[skill] or payload["obs_dim"] != 436
            or payload["updates"] < 0 or payload["sample_steps"] < 0):
        raise ValueError(f"Invalid low-level checkpoint for {skill}: {path}")
    info = path.stat()
    return {key: int(payload[key]) for key in ("updates", "sample_steps", "seed")} | {
        "mtime_ns": info.st_mtime_ns, "size_bytes": info.st_size, "urdf": payload.get("urdf"),
    }


def _seed_checkpoint(source, destination):
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            with source.open("rb") as original:
                shutil.copyfileobj(original, stream)
            stream.flush()
            os.fsync(stream.fileno())
            # Link publishes the complete file without replacing a newer checkpoint.
            os.link(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def _process_env():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[variable] = "1"
    env.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime"))
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _cpu_env():
    return {**_process_env(), "CUDA_VISIBLE_DEVICES": ""}


def _cuda_device(value):
    if not re.fullmatch(r"cuda(?::[0-9]+)?", value):
        raise argparse.ArgumentTypeError("Training requires a CUDA device, for example cuda:0")
    return value


def _spawn(module, arguments, log_path, env):
    command = [sys.executable, "-m", module, *map(str, arguments)]
    with log_path.open("ab", buffering=0) as stream:
        stream.write((f"\n[{_utc_now()}] {json.dumps(command, ensure_ascii=False)}\n").encode())
        return subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)


def _stop_children(children):
    active = [child for child in children.values() if child.poll() is None]
    # The evaluator's spawned workers share its process group. The group can
    # outlive its leader when evaluation fails or is interrupted.
    for child in children.values():
        with suppress(ProcessLookupError):
            os.killpg(child.pid, signal.SIGTERM)
    deadline = time.monotonic() + 8.0
    for child in active:
        try:
            child.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def run_stage(args):
    source_dir, output = args.input.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another training stage is active in {output}") from exc
        return _run_locked(args, source_dir, output)
    finally:
        os.close(lock)


def _run_locked(args, source_dir, output):
    status_path = output / "status.json"
    previous = {}
    if status_path.is_file():
        with suppress(json.JSONDecodeError):
            previous = _read_json(status_path)
    status = {"stage": "preparing", "pid": os.getpid(), "started_at": _utc_now(),
              "total_updates": args.total_updates, "horizon": args.horizon, "skills": {},
              "trainer": "gpu_batch", "num_envs": args.num_envs, "device": args.device}
    children = {}
    trainer = None
    pending_signal = None

    def signal_handler(signum, _frame):
        nonlocal pending_signal
        pending_signal = signum

    def check_signal():
        if pending_signal is not None:
            raise StageStopped(signal.Signals(pending_signal).name)

    previous_handlers = {signum: signal.signal(signum, signal_handler)
                         for signum in (signal.SIGINT, signal.SIGTERM)}
    temporary_report = output / f".evaluation.{os.getpid()}.json"
    try:
        _write_status(status_path, status)
        plans = {}
        for skill in SKILLS:
            target = output / f"{skill}.pt"
            source = target if target.is_file() else source_dir / target.name
            info = _checkpoint(source, skill)
            if args.eval_seed == info["seed"]:
                raise ValueError(f"Evaluation seed must differ from {skill}'s training seed")
            plans[skill] = source, target, info
        check_signal()
        urdf_args = ["--urdf", args.urdf.resolve()] if args.urdf else []
        status["stage"] = "training"

        log = output / "training.log"
        for skill, (source, target, info) in plans.items():
            check_signal()
            if source != target:
                _seed_checkpoint(source, target)
            remaining = max(0, args.total_updates - info["updates"])
            status["skills"][skill] = {
                "status": "complete" if not remaining else "training", "pid": None,
                "updates": info["updates"], "sample_steps": info["sample_steps"], "added_updates": remaining,
                "resume_from": str(source), "checkpoint": str(target), "log": str(log),
            }
        training_records = [record for record in status["skills"].values() if record["added_updates"]]
        if training_records:
            trainer = children["training"] = _spawn(
                "shoumen.train_gpu", ["--skill", "all", "--total-updates", args.total_updates,
                                      "--horizon", args.horizon, "--num-envs", args.num_envs,
                                      "--device", args.device, "--output", output, *urdf_args],
                log, _process_env(),
            )
            for record in training_records:
                record["pid"] = trainer.pid
            _write_status(status_path, status)
            progress_path = output / "progress.json"
            while trainer.poll() is None:
                check_signal()
                if progress_path.is_file():
                    changed = False
                    for skill, progress in _read_json(progress_path)["skills"].items():
                        record = status["skills"][skill]
                        if progress["updates"] > record["updates"]:
                            record.update(updates=progress["updates"], sample_steps=progress["sample_steps"])
                            changed = True
                    if changed:
                        _write_status(status_path, status)
                time.sleep(0.2)
            check_signal()
            for record in training_records:
                record.update(status="complete" if trainer.returncode == 0 else "failed",
                              returncode=trainer.returncode)
            if trainer.returncode != 0:
                raise RuntimeError(f"CUDA training exited with code {trainer.returncode}. See {log}")

        check_signal()
        fingerprint = {}
        for skill, (_, target, _) in plans.items():
            meta = _checkpoint(target, skill)
            status["skills"][skill].update(updates=meta["updates"], sample_steps=meta["sample_steps"])
            if meta["updates"] < args.total_updates:
                raise RuntimeError(f"{skill} did not reach update {args.total_updates}")
            fingerprint[skill] = meta

        if not urdf_args:
            assets = {meta["urdf"] for meta in fingerprint.values()}
            if len(assets) == 1 and (asset := assets.pop()) and Path(asset).is_file():
                urdf_args = ["--urdf", asset]
        evaluation_path = output / "evaluation.json"
        evaluation = status["evaluation"] = {
            "status": "running", "pid": None, "checkpoints": fingerprint,
            "seed": args.eval_seed, "episodes_per_side": args.episodes_per_side,
            "urdf": str(urdf_args[-1]) if urdf_args else None, "report": str(evaluation_path),
            "log": str(output / "evaluation.log"),
        }
        prior_eval = previous.get("evaluation", {})
        identity = ("checkpoints", "seed", "episodes_per_side", "urdf")
        reusable = (prior_eval.get("status") == "complete" and evaluation_path.is_file()
                    and all(evaluation[key] == prior_eval.get(key) for key in identity))
        if reusable:
            try:
                result = _read_json(evaluation_path)
                reusable = set(result["skills"]) == set(SKILLS) and isinstance(result["all_three_controllers_accepted"], bool)
            except (KeyError, TypeError, json.JSONDecodeError):
                reusable = False

        if not reusable:
            status["stage"] = "evaluating"
            child = _spawn("shoumen.evaluate_skills",
                           [output, "--workers", 3, "--episodes-per-side", args.episodes_per_side,
                            "--seed", args.eval_seed, "--output", temporary_report, *urdf_args],
                           output / "evaluation.log", _cpu_env())
            children["evaluation"] = child
            evaluation["pid"] = child.pid
            _write_status(status_path, status)
            while child.poll() is None:
                check_signal()
                time.sleep(0.2)
            check_signal()
            evaluation["returncode"] = child.returncode
            if child.returncode != 0:
                raise RuntimeError("Evaluation exited nonzero. See evaluation.log")
            result = _read_json(temporary_report)
            if set(result["skills"]) != set(SKILLS) or not isinstance(result["all_three_controllers_accepted"], bool):
                raise ValueError("Evaluation report is missing skill results or its acceptance field")
            os.replace(temporary_report, evaluation_path)

        evaluation.update(status="complete", reused=reusable,
                          all_three_controllers_accepted=result["all_three_controllers_accepted"])
        status["stage"] = "complete"
        _write_status(status_path, status)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        _stop_children(children)
        status["stage"] = "interrupted" if isinstance(exc, (StageStopped, KeyboardInterrupt)) else "failed"
        status["error"] = str(exc)
        for record in status["skills"].values():
            if record["status"] == "training" and trainer is not None:
                record.update(status=status["stage"], returncode=trainer.returncode)
        if (evaluation := status.get("evaluation")) and evaluation["status"] == "running":
            evaluation["status"] = status["stage"]
        _write_status(status_path, status)
        print(f"{status['stage']}: {exc}", file=sys.stderr)
        return 128 + (pending_signal or signal.SIGINT) if status["stage"] == "interrupted" else 1
    finally:
        temporary_report.unlink(missing_ok=True)
        for signum, previous_handler in previous_handlers.items():
            signal.signal(signum, previous_handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/pilot"))
    parser.add_argument("--output", type=Path, default=Path("runs/development"))
    parser.add_argument("--total-updates", type=int, default=39)
    parser.add_argument("--horizon", type=int, default=256)
    parser.add_argument("--num-envs", "--num_envs", type=int, default=4096)
    parser.add_argument("--device", type=_cuda_device, default="cuda:0")
    parser.add_argument("--episodes-per-side", type=int, default=2)
    parser.add_argument("--eval-seed", type=int, default=31415)
    parser.add_argument("--urdf", type=Path)
    args = parser.parse_args()
    if min(args.total_updates, args.horizon, args.episodes_per_side) < 1 or args.eval_seed < 0:
        parser.error("Updates, horizon and episodes must be positive. The evaluation seed must be nonnegative.")
    if args.num_envs < len(SKILLS):
        parser.error("CUDA training needs at least one environment per skill")
    return run_stage(args)


if __name__ == "__main__":
    sys.exit(main())
