"""Rollout diagnostics and durable publication shared by the three RSL-RL runners."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.learning.imitation import saved_imitation_identity
from shoumen.learning.reward_profiles import saved_reward_identity
from shoumen.train import SKILL_STEPS, _append_metric, _reconcile_metrics


_STAGES = ("wait", "skill", "recover")
_REWARD_TERMS = ("tracking", "imitation", "smoothing")
_INFO_FIELDS = ("stage", "tracking_error_m", *_REWARD_TERMS, "recovered", "failure",
                "physics_steps", "simulation_invalid", "invalid_fields")
_FAILURE_CODES = {"fall": 1, "self_contact": 2, "tracking_error": 3, "simulation_invalid": 4}


def _seed_for(*values):
    digest = sha256(repr(values).encode()).digest()
    return int.from_bytes(digest[:4], "little")


class RolloutMetrics:
    """Per-window telemetry without allocating a second PPO rollout."""

    def __init__(self, horizon, num_envs, device):
        self.rewards = torch.empty((horizon, num_envs), device=device)
        self.terminated, self.truncated = torch.empty((2, horizon, num_envs), dtype=torch.bool, device=device)
        self.info = {}

    def record(self, step, rows, reward, terminated, truncated, info):
        self.rewards[step].copy_(reward[rows])
        self.terminated[step].copy_(terminated[rows])
        self.truncated[step].copy_(truncated[rows])
        for name, values in info.items():
            if name not in self.info:
                self.info[name] = torch.empty(self.rewards.shape, dtype=values.dtype, device=values.device)
            self.info[name][step].copy_(values[rows] if values.ndim else values)

    def summarize(self):
        done = self.terminated | self.truncated
        info = self.info
        invalid = info.get("simulation_invalid", torch.zeros_like(done))
        valid = ~invalid
        accepted = valid.sum().clamp_min(1)
        values = {
            "mean_step_reward": torch.where(valid, self.rewards, 0).sum() / accepted,
            "simulation_invalid_transitions": invalid.sum(),
            "completed_episodes": done.sum(),
            "true_terminal_count": self.terminated.sum(),
            "time_limit_count": (self.truncated & ~self.terminated).sum(),
            "episode_return_sum": torch.where(done, info["episode_return"], 0).sum(),
            "episode_length_sum": torch.where(done, info["episode_length"], 0).sum(),
        }
        if "recovered" in info:
            values["successful_recoveries"] = (done & ~self.terminated & info["recovered"].bool()).sum()
        if "physics_steps" in info:
            values["physics_steps_this_update"] = info["physics_steps"].sum()
        if "skill_steps" in info:
            values["completed_skill_trajectories"] = (done & (info["skill_steps"] == SKILL_STEPS)).sum()
        if "failure" in info:
            for reason, code in _FAILURE_CODES.items():
                values[f"failure_{reason}"] = (done & (info["failure"] == code)).sum()
        for term in _REWARD_TERMS:
            if term in info:
                values[f"{term}_reward_mean"] = torch.where(valid, info[term], 0).sum() / accepted
        if "stage" in info:
            for code, stage in enumerate(_STAGES):
                mask = valid & (info["stage"] == code)
                values[stage] = mask.sum()
                values[f"{stage}_total"] = torch.where(mask, self.rewards, 0).sum()
                for term in _REWARD_TERMS:
                    if term in info:
                        values[f"{stage}_{term}"] = torch.where(mask, info[term], 0).sum()
            if "tracking_error_m" in info:
                tracking = valid & (info["stage"] == 1)
                values["tracking_error_sum"] = torch.where(tracking, info["tracking_error_m"], 0).sum()

        summary = dict(zip(values, torch.stack(tuple(values.values())).tolist(), strict=True))
        for key, value in values.items():
            if not value.is_floating_point():
                summary[key] = int(summary[key])
        completed = summary["completed_episodes"]
        for field in ("return", "length"):
            total = summary.pop(f"episode_{field}_sum")
            summary[f"mean_episode_{field}"] = total / completed if completed else None
        if "stage" in info:
            stage_steps = {stage: summary.pop(stage) for stage in _STAGES}
            summary["stage_steps"] = stage_steps
            stage_rewards = {}
            for stage, count in stage_steps.items():
                totals = {
                    term: summary.pop(f"{stage}_{term}")
                    for term in ("total", *_REWARD_TERMS) if f"{stage}_{term}" in summary
                }
                stage_rewards[stage] = {term: total / count if count else None for term, total in totals.items()}
            summary["reward_by_stage"] = stage_rewards
            if "tracking_error_sum" in summary:
                tracking = summary.pop("tracking_error_sum")
                summary["skill_tracking_step_denominator"] = stage_steps["skill"]
                summary["skill_tracking_error_mean_m"] = tracking / stage_steps["skill"] if stage_steps["skill"] else None
        if "failure" in info:
            failures = {reason: summary.pop(f"failure_{reason}") for reason in _FAILURE_CODES}
            summary["failure_reasons"] = {reason: count for reason, count in failures.items() if count}
        if summary["simulation_invalid_transitions"] and "invalid_fields" in info:
            from shoumen.sim.gpu_task import INVALID_FIELD_NAMES

            masks = info["invalid_fields"][invalid].tolist()
            summary["simulation_invalid_fields"] = {
                name: count for bit, name in enumerate(INVALID_FIELD_NAMES)
                if (count := sum(bool(mask & (1 << bit)) for mask in masks))
            }
        return summary


def _write_json(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", mode="w",
                                     encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, allow_nan=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _sync_dir(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _install_checkpoint(source, target):
    temporary = target.with_name(f".{target.name}.link")
    temporary.unlink(missing_ok=True)
    try:
        os.link(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _publish_checkpoint(output, name, source, payload, *, recover):
    _install_checkpoint(source, output / f"{name}.pt")
    metrics = output / f"{name}.jsonl"
    if recover:
        _reconcile_metrics(metrics, payload)
    else:
        _append_metric(metrics, payload["last_metric"])


def _publish_milestone(output, name, manifest):
    root = output / "milestones"
    root.mkdir(exist_ok=True)
    snapshot = root / name
    if not snapshot.exists():
        temporary = Path(tempfile.mkdtemp(dir=root, prefix=".pending."))
        try:
            for info in manifest["skills"].values():
                checkpoint = info["checkpoint"]
                os.link(output / checkpoint, temporary / checkpoint)
            _write_json(temporary / "manifest.json", manifest)
            _sync_dir(temporary)
            os.rename(temporary, snapshot)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
        _sync_dir(root)
    elif json.loads((snapshot / "manifest.json").read_text(encoding="utf-8")) != manifest:
        raise ValueError(f"Published milestone metadata differs at {snapshot}")


def _publish_round(output, lanes, options, target, *, steps_per_skill=None, force_milestone=False):
    counts = {lane.updates for lane in lanes}
    updates = min(counts)
    progress = {
        **saved_imitation_identity(options),
        **saved_reward_identity(options),
        **({"tracker_dr": options["tracker_dr"]} if "tracker_dr" in options else {}),
        "updates": updates, "skills": {lane.name: lane.metadata() for lane in lanes},
        "all_skills_at_update": len(counts) == 1,
    }
    base, interval = options["milestone_base"], options["milestone_every"]
    update_name = f"update_{updates:07d}"
    milestone = updates == target or updates > base and (updates - base) % interval == 0
    if len(counts) == 1 and (milestone or force_milestone):
        _publish_milestone(output, update_name, progress)
    elif force_milestone and len(counts) > 1:
        generation = sum(lane.updates for lane in lanes)
        _publish_milestone(output, f"{update_name}_g{generation:07d}", {**progress, "checkpoint_generation": generation})
    if steps_per_skill is not None:
        complete = all(lane.sample_steps >= steps_per_skill for lane in lanes)
        progress.update(steps_per_skill=steps_per_skill, complete=complete)
        for lane in lanes:
            delta = steps_per_skill - lane.sample_steps
            progress["skills"][lane.name].update(
                sample_steps_remaining=max(0, delta), sample_steps_overshoot=max(0, -delta),
            )
        if complete:
            # Include the sum of the updates to distinguish finalized generations
            # with the same minimum update after a later budget change.
            generation = sum(lane.updates for lane in lanes)
            name = f"{update_name}_steps_{steps_per_skill:012d}_g{generation:07d}"
            progress["final_milestone"] = str(Path("milestones") / name)
            _publish_milestone(output, name, progress)
    _write_json(output / "progress.json", progress)
    _sync_dir(output)
    return progress


def _simulator_settings(checkpoints, nominal, urdf):
    saved = [checkpoint for checkpoint in checkpoints if checkpoint is not None]
    if nominal is None and len({checkpoint["randomize"] for checkpoint in saved}) > 1:
        raise ValueError("Checkpoint randomization settings disagree. Use --nominal or --randomize")
    randomize = not nominal if nominal is not None else (saved[0]["randomize"] if saved else True)
    prior = Path(saved[0]["urdf"]) if saved else DEFAULT_URDF
    asset = Path(urdf or (prior if prior.is_file() else DEFAULT_URDF)).expanduser().resolve()
    fingerprint = sha256(asset.read_bytes()).hexdigest()
    for checkpoint in saved:
        previous = Path(checkpoint["urdf"])
        expected = checkpoint.get("urdf_sha256")
        if expected is None and previous.is_file():
            expected = sha256(previous.read_bytes()).hexdigest()
        if expected != fingerprint and (expected is not None or previous.resolve() != asset):
            raise ValueError(f"Resume requires the original model or identical URDF contents at {asset}")
    return randomize, asset, fingerprint
