"""Export GPU training metrics and independently evaluate immutable checkpoints on CPU."""
import argparse
from contextlib import ExitStack, suppress
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ("sidestep", "dive", "jump")
TRAIN_FIELDS = {
    "mean_step_reward": "mean_step_reward", "mean_episode_return": "mean_episode_return",
    "sample_steps": "cumulative_control_sample_count", "samples_this_update": "samples_this_update",
    "samples_per_second": "samples_per_second", "collected_transitions": "collected_transitions",
    "simulation_invalid_transitions": "simulation_invalid_transitions",
    "num_envs": "num_envs", "update_seconds": "update_seconds", "sim_seconds": "sim_seconds",
    "ppo_seconds": "ppo_seconds", "policy_loss": "policy_loss", "value_loss": "value_loss",
    "approx_kl": "approx_kl", "entropy": "entropy", "clip_fraction": "clip_fraction",
    "completed_episodes": "completed_episode_count", "completed_skill_trajectories": "completed_skill_trajectory_count",
    "successful_recoveries": "successful_recovery_count", "skill_tracking_step_denominator": "skill_tracking_step_count",
}


def _cpu_env():
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                     "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[variable] = "1"
    env.setdefault("XDG_CACHE_HOME", str(ROOT / ".runtime"))
    env["PYTHONUNBUFFERED"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _write_status(path, status):
    status["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".status.", delete=False,
                                     mode="w", encoding="utf-8") as stream:
        temporary = Path(stream.name)
        try:
            json.dump(status, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def episode_metrics(row):
    values = {"train/" + name: row.get(key) for key, name in TRAIN_FIELDS.items()}
    for field, count in row.get("simulation_invalid_fields", {}).items():
        values["train/invalid_field/" + field] = count
    if row.get("skill_tracking_step_denominator", 0):
        values["train/skill_tracking_error_m"] = row.get("skill_tracking_error_mean_m")
    return values


def evaluation_metrics(report, skill):
    values = {}
    for side in report["table"]:
        if side["skill"] != skill:
            continue
        prefix = "eval/" + side["side"] + "/"
        count = side["episodes"]
        values.update({
            prefix + "episode_count": count,
            prefix + "episode_pass_rate": side["accepted_episodes"] / count,
            prefix + "motion_pass_episode_count": side["motion_pass_episodes"],
            prefix + "recovered_episode_count": side["recovered_episodes"],
            prefix + "airborne_episode_count": side["airborne_episodes"],
        })
        if side["tracking_step_denominator"]:
            values[prefix + "tracking_error_m"] = side["tracking_error_mean_m"]
    return values


class Metrics:
    """Append each committed skill/update once, including after an observer restart."""

    def __init__(self, directory, logdir, stack):
        self.directory = directory
        self.offsets = dict.fromkeys(SKILLS, 0)
        self.seen = set()
        self.writers = {}
        for skill in SKILLS:
            target = logdir / skill
            for eventfile in sorted(target.glob("events.out.tfevents.*")):
                for event in LegacyEventFileLoader(str(eventfile)).Load():
                    if event.HasField("summary") and event.summary.value:
                        prefix = event.summary.value[0].tag.split("/", 1)[0]
                        self.seen.add((skill, prefix, event.step))
            writer = EventFileWriter(str(target), flush_secs=3)
            self.writers[skill] = writer
            stack.callback(writer.close)

    def write(self, skill, category, step, wall_time, values):
        key = skill, category, step
        if key in self.seen:
            return
        scalars = [Summary.Value(tag=tag, simple_value=value) for tag, value in values.items()
                   if isinstance(value, (int, float)) and math.isfinite(value)]
        if not scalars:
            return
        self.writers[skill].add_event(Event(step=step, wall_time=wall_time, summary=Summary(value=scalars)))
        self.seen.add(key)

    def update(self):
        for skill in SKILLS:
            path = self.directory / f"{skill}.jsonl"
            if not path.is_file():
                continue
            with path.open("rb") as stream:
                stream.seek(self.offsets[skill])
                for line in iter(stream.readline, b""):
                    if not line.endswith(b"\n"):
                        break
                    row = json.loads(line)
                    if row.get("sim_seconds") is not None:  # omit inherited CPU metrics
                        self.write(skill, "train", row["updates"], row.get("wall_time_unix", path.stat().st_mtime),
                                   episode_metrics(row))
                    self.offsets[skill] = stream.tell()
            self.writers[skill].flush()

    def evaluation(self, path, report):
        for skill, result in report["skills"].items():
            self.write(skill, "eval", result["checkpoint_metadata"]["updates"],
                       path.stat().st_mtime, evaluation_metrics(report, skill))
            self.writers[skill].flush()


class Evaluations:
    """One CPU evaluation at a time; the GPU producer never waits for this queue."""

    def __init__(self, directory, seed, trials, workers):
        self.directory = directory
        self.seed = seed
        self.trials = trials
        self.workers = workers
        self.job = None

    def start(self, milestone):
        manifest = json.loads((milestone / "manifest.json").read_text())
        run = json.loads((self.directory / "run.json").read_text())
        skills = list(manifest["skills"])
        if not skills or set(skills) - set(SKILLS):
            raise ValueError(f"Invalid skills in {milestone}")
        output = milestone / "evaluation.json"
        tmp = tempfile.NamedTemporaryFile(dir=milestone, prefix=".evaluation-", suffix=".json", delete=False)
        tmp.close()
        try:
            with (milestone / "evaluation.log").open("a") as log:
                cmd = [sys.executable, "-m", "shoumen.evaluate_skills", str(milestone),
                       "--skills", *skills, "--workers", str(self.workers), "--seed", str(self.seed),
                       "--episodes-per-side", str(self.trials), "--urdf", run["urdf"], "--output", tmp.name]
                if not run["randomize"]:
                    cmd.append("--nominal")
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=_cpu_env(),
                                        start_new_session=True)
        except BaseException:
            Path(tmp.name).unlink(missing_ok=True)
            raise
        self.job = proc, Path(tmp.name), output
        print(f"Evaluating {milestone.name} on CPU (PID {proc.pid})", flush=True)

    def poll(self):
        if self.job is None:
            return
        proc, tmp, output = self.job
        code = proc.poll()
        if code is None:
            return
        self.job = None
        if code:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"CPU evaluation exited {code}, see {output.parent / 'evaluation.log'}")
        return output, self.record(output, tmp)

    def record(self, output, temporary=None):
        result = json.loads((temporary or output).read_text())
        manifest = json.loads((output.parent / "manifest.json").read_text())
        skills = manifest["skills"]
        if set(result["skills"]) != set(skills) or any(
            evaluation["checkpoint_metadata"][counter] != skills[skill][counter]
            for skill, evaluation in result["skills"].items()
            for counter in ("updates", "sample_steps")
        ):
            raise RuntimeError(f"Evaluation disagrees with {output.parent / 'manifest.json'}")
        if temporary is not None:
            temporary.replace(output)
        latest = self.directory / "latest_evaluation.json"
        complete = manifest.get("complete", False)
        generation = sum(skill["updates"] for skill in skills.values())
        previous = json.loads(latest.read_text()) if latest.is_file() else {"updates": -1}
        previous_generation = previous.get("generation", previous["updates"] * len(skills))
        preferred = complete and generation == previous_generation and output.parent == _preferred_milestone(self.directory)
        if preferred or (generation, complete) > (previous_generation, previous.get("complete", False)):
            _write_status(latest, {"updates": manifest["updates"], "generation": generation, "complete": complete,
                                   "directory": str(output.parent.resolve()),
                                   "accepted": result["all_three_controllers_accepted"]})
        return result

    def close(self):
        if self.job is not None:
            proc, tmp, _ = self.job
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            tmp.unlink(missing_ok=True)


def _preferred_milestone(directory):
    progress = directory / "progress.json"
    if progress.is_file():
        final = json.loads(progress.read_text()).get("final_milestone")
        if final is not None:
            return directory / final
    run = directory / "run.json"
    if run.is_file():
        target = json.loads(run.read_text()).get("total_updates")
        if target is not None:
            return directory / "milestones" / f"update_{target:07d}"
    return None


def _checkpoint_counters(milestone):
    skills = json.loads((milestone / "manifest.json").read_text())["skills"]
    return {skill: (info["sample_steps"], info["updates"]) for skill, info in skills.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--logdir", type=Path, help="TensorBoard log directory; defaults to RUN/tensorboard")
    parser.add_argument("--eval-seed", type=int, default=31415)
    parser.add_argument("--episodes-per-side", type=int, default=2)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    directory = args.run.resolve()
    if not directory.is_dir() or args.episodes_per_side < 1 or args.eval_seed < 0:
        parser.error("Provide an existing run directory, nonnegative seed and positive number of trials")
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with ExitStack() as stack:
        lock = stack.enter_context((directory / ".observer.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metrics = Metrics(directory, args.logdir or directory / "tensorboard", stack)
        evaluations = Evaluations(directory, args.eval_seed, args.episodes_per_side, args.workers)
        stack.callback(evaluations.close)
        reported = set()
        while not stopping:
            metrics.update()
            completed = evaluations.poll()
            if completed is not None:
                report, result = completed
                metrics.evaluation(report, result)
                reported.add(report.parent)
            final = _preferred_milestone(directory) if evaluations.job is None else None
            covered = _checkpoint_counters(final) if final in reported and (final / "evaluation.json").is_file() else None
            milestones = (directory / "milestones").glob("update_*")
            for milestone in sorted(milestones, key=lambda path: (path != final, path.name)):
                if not (milestone / "manifest.json").is_file() or milestone in reported:
                    continue
                report = milestone / "evaluation.json"
                if report.is_file():
                    metrics.evaluation(report, evaluations.record(report))
                    reported.add(milestone)
                    if milestone == final:
                        covered = _checkpoint_counters(final)
                elif evaluations.job is None:
                    if covered is not None and _checkpoint_counters(milestone) == covered:
                        reported.add(milestone)
                    else:
                        evaluations.start(milestone)
            time.sleep(2)


if __name__ == "__main__":
    main()
