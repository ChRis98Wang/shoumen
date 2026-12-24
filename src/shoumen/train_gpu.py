"""Train independent T1 controllers in one batched CUDA simulation."""

from argparse import ArgumentParser
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from hashlib import sha256
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter, time

import torch
from torch import Tensor

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.learning.imitation import saved_imitation_identity, verify_imitation_identity
from shoumen.learning.policy import Policy, PpoConfig, compute_gae, ppo_update
from shoumen.learning.reward_profiles import saved_reward_identity
from shoumen.sim.gym_env import task_id
from shoumen.tasks.goalkeeper_direct.config.t1 import GPU_TASK_ID
from shoumen.train import (
    ACTION_DIM, OBS_DIM, SKILL_NAMES, SKILL_STEPS, TRAINABLE_SKILLS,
    _append_metric, _reconcile_metrics, _save_checkpoint,
)


_SKILLS = {SKILL_NAMES[skill]: skill for skill in TRAINABLE_SKILLS}
_STAGES = ("wait", "skill", "recover")
_REWARD_TERMS = ("tracking", "imitation", "smoothing")
_INFO_FIELDS = ("stage", "tracking_error_m", *_REWARD_TERMS, "recovered", "failure",
                "physics_steps", "simulation_invalid", "invalid_fields")
_FAILURE_CODES = {"fall": 1, "self_contact": 2, "tracking_error": 3, "simulation_invalid": 4}


def _seed_for(*values):
    digest = sha256(repr(values).encode()).digest()
    return int.from_bytes(digest[:4], "little")


@dataclass
class Lane:
    skill: int
    seed: int
    policy: Policy
    optimizer: torch.optim.Adam
    rng: torch.Generator
    cpu_rng: Tensor
    config: PpoConfig
    updates: int
    sample_steps: int
    completed_episodes: int
    resumed: bool

    @property
    def name(self):
        return SKILL_NAMES[self.skill]

    @classmethod
    def create(cls, skill, seed, device, checkpoint):
        seed = checkpoint["seed"] if checkpoint is not None else seed
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(_seed_for(seed, skill, "weights"))
            policy = Policy(OBS_DIM)
            cpu_rng = torch.get_rng_state()
        policy.to(device)
        config = PpoConfig() if checkpoint is None else PpoConfig(**checkpoint["ppo_config"])
        fused = device.type == "cuda"
        optimizer = torch.optim.Adam(policy.parameters(), lr=config.lr, fused=fused)
        rng = torch.Generator(device=device)
        if checkpoint is None:
            rng.manual_seed(_seed_for(seed, skill, "policy"))
            return cls(skill, seed, policy, optimizer, rng, cpu_rng, config, 0, 0, 0, False)

        policy.load_state_dict(checkpoint["policy"], strict=True)
        state = checkpoint["optimizer"]
        groups = [{**group, "fused": fused} for group in state["param_groups"]]
        optimizer.load_state_dict({**state, "param_groups": groups})
        cpu_rng = checkpoint["torch_rng_state"]
        saved_rng = checkpoint.get("policy_rng_state")
        if saved_rng is not None and checkpoint["policy_rng_device"] == device.type:
            rng.set_state(saved_rng)
        elif device.type == "cpu" and saved_rng is None:
            rng.set_state(cpu_rng)
        else:
            source_rng = saved_rng if saved_rng is not None else cpu_rng
            fingerprint = sha256(bytes(source_rng.tolist())).hexdigest()
            rng.manual_seed(_seed_for(seed, skill, checkpoint["updates"], fingerprint))
        return cls(
            skill, seed, policy, optimizer, rng, cpu_rng, config,
            checkpoint["updates"], checkpoint["sample_steps"], checkpoint["completed_episodes"], True,
        )

    def metadata(self):
        return {
            "updates": self.updates, "sample_steps": self.sample_steps,
            "seed": self.seed, "checkpoint": f"{self.name}.pt",
        }

    def checkpoint(self, metric, asset, urdf_hash, randomize, simulator):
        return {
            "format_version": 1, "trainer": "gpu_batch",
            "policy": self.policy.state_dict(), "optimizer": self.optimizer.state_dict(),
            "ppo_config": asdict(self.config), "torch_rng_state": self.cpu_rng,
            "policy_rng_state": self.rng.get_state(), "policy_rng_device": self.rng.device.type,
            "skill_id": self.skill, "obs_dim": OBS_DIM,
            "sample_steps": self.sample_steps, "updates": self.updates, "seed": self.seed,
            "completed_episodes": self.completed_episodes, "urdf": str(asset),
            "urdf_sha256": urdf_hash, "randomize": randomize, "last_metric": metric,
            "torch_version": str(torch.__version__), "simulator": simulator,
        }


class Rollout:
    def __init__(self, horizon, num_envs, device):
        shape = (horizon, num_envs)
        self.observations = torch.empty((*shape, OBS_DIM), device=device)
        self.actions = torch.empty((*shape, ACTION_DIM), device=device)
        self.latents = torch.empty_like(self.actions)
        self.log_probs, self.values, self.rewards, self.next_values = torch.empty((4, *shape), device=device)
        self.terminated, self.truncated = torch.empty((2, *shape), dtype=torch.bool, device=device)
        self.successor_finite = torch.empty_like(self.terminated)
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

    def optimize(self, lane, rejected):
        config = lane.config
        rewards, values = self.rewards, self.values
        terminated, truncated = self.terminated, self.truncated
        included = slice(None)
        if rejected:
            invalid = self.info["simulation_invalid"]
            if rejected == invalid.numel():
                raise FloatingPointError(f"{lane.name} update {lane.updates + 1}: all transitions failed simulation")
            if bool((invalid & ~terminated).any()):
                raise ValueError(f"{lane.name}: an invalid simulation transition must terminate its environment")
            included = ~invalid.flatten()
            # Stop the previous transition's trace at its valid successor. The
            # invalid action has no reward or target for the optimizer to learn.
            truncated = truncated.clone()
            truncated[:-1] |= invalid[1:]
            rewards = rewards.masked_fill(invalid, 0)
            values = values.masked_fill(invalid, 0)
        try:
            advantages, returns = compute_gae(
                rewards, values, self.next_values, terminated, truncated,
                gamma=config.gamma, gae_lambda=config.gae_lambda,
            )
            metrics = ppo_update(
                lane.policy, lane.optimizer, self.observations.flatten(0, 1)[included],
                self.actions.flatten(0, 1)[included], self.log_probs.flatten()[included],
                self.values.flatten()[included], advantages.flatten()[included], returns.flatten()[included],
                config, pre_tanh=self.latents.flatten(0, 1)[included], generator=lane.rng,
            )
        except FloatingPointError as error:
            suspect = {
                "reward": ~self.rewards.isfinite(),
                "observation": ~self.observations.isfinite().all(dim=-1),
                "successor_observation": ~self.successor_finite,
                "critic_value": ~self.values.isfinite(),
                "bootstrap_value": ~self.next_values.isfinite() & ~self.terminated,
                "actor_log_probability": ~self.log_probs.isfinite(),
            }
            for field in (*_REWARD_TERMS, "tracking_error_m"):
                if field in self.info:
                    suspect[field] = ~self.info[field].isfinite()
            if "failure" in self.info:
                suspect["terminal_without_failure"] = self.terminated & (self.info["failure"] == 0)
            details = {
                name: {"count": len(indices), "first_step_env": indices[:5]}
                for name, invalid in suspect.items()
                if (indices := invalid.nonzero().tolist())
            }
            raise FloatingPointError(
                f"{lane.name} update {lane.updates + 1}: {error}. Rollout diagnostics {details}"
            ) from error
        _validate_optimizer(lane)
        return metrics


@torch.no_grad()
def _validate_optimizer(lane):
    parameters = list(lane.policy.parameters())
    moments = [value for state in lane.optimizer.state.values() for value in state.values()
               if isinstance(value, Tensor)]
    finite = torch.stack([value.isfinite().all() for value in (*parameters, *moments)])
    if not bool(finite.all()):
        raise FloatingPointError(f"{lane.name} update {lane.updates + 1}: non-finite policy or Adam state")


class Sampler:
    def __init__(self, env, lanes, observations, horizon):
        self.env, self.observations = env, observations
        self.actions = observations.new_zeros((len(observations), ACTION_DIM))
        self.episode_return = observations.new_zeros(len(observations))
        self.episode_length = torch.zeros_like(self.episode_return, dtype=torch.int32)
        self.skill_steps = torch.zeros_like(self.episode_length)
        self.rows = env.skill_slices
        self.horizon = horizon
        self.rollouts = {
            lane.skill: Rollout(horizon, self.rows[lane.skill].stop - self.rows[lane.skill].start, observations.device)
            for lane in lanes
        }
        self.event_pairs = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(horizon)
        ] if observations.is_cuda else []

    @torch.no_grad()
    def collect(self, lanes):
        observations = self.observations
        self.actions.zero_()
        active = [(lane, self.rows[lane.skill], self.rollouts[lane.skill]) for lane in lanes]
        sim_seconds = 0.0
        for index in range(self.horizon):
            for lane, rows, rollout in active:
                inputs = observations[rows]
                rollout.observations[index].copy_(inputs)
                actions, log_probs, values, latents = lane.policy.act_with_latent(inputs, generator=lane.rng)
                self.actions[rows].copy_(actions)
                rollout.actions[index].copy_(actions)
                rollout.latents[index].copy_(latents)
                rollout.log_probs[index].copy_(log_probs)
                rollout.values[index].copy_(values)

            if self.event_pairs:
                self.event_pairs[index][0].record()
            else:
                started = perf_counter()
            observations, rewards, terminated, truncated, info = self.env.step(self.actions)
            if self.event_pairs:
                self.event_pairs[index][1].record()
            else:
                sim_seconds += perf_counter() - started

            # The successor is recorded before an automatic reset. GAE masks true terminals.
            successors = info["final_observation"]
            fields = {key: torch.as_tensor(info[key], device=rewards.device) for key in _INFO_FIELDS if key in info}
            invalid = fields.get("simulation_invalid")
            if invalid is None:
                self.episode_return.add_(rewards)
                self.episode_length.add_(1)
            else:
                self.episode_return.add_(rewards.masked_fill(invalid, 0))
                self.episode_length.add_(~invalid)
            fields.update(episode_return=self.episode_return, episode_length=self.episode_length)
            if "stage" in info:
                active_skill = info["stage"] == 1
                self.skill_steps.add_(active_skill if invalid is None else active_skill & ~invalid)
                fields["skill_steps"] = self.skill_steps
            for lane, rows, rollout in active:
                rollout.record(index, rows, rewards, terminated, truncated, fields)
                successor = successors[rows]
                rollout.successor_finite[index].copy_(successor.isfinite().all(dim=-1))
                rollout.next_values[index].copy_(lane.policy.value(successor))
            done = terminated | truncated
            self.episode_return.masked_fill_(done, 0)
            self.episode_length.masked_fill_(done, 0)
            self.skill_steps.masked_fill_(done, 0)

        self.observations = observations
        if self.event_pairs:
            torch.cuda.synchronize(observations.device)
            sim_seconds = sum(start.elapsed_time(end) for start, end in self.event_pairs) / 1000
        return sim_seconds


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


def _restore_committed(output):
    # An interrupted save can leave exactly one fully written generation to replay.
    pending, committed = output / ".pending", output / ".committed"
    generation = {}
    for checkpoint in sorted(committed.glob("*.pt")):
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        verify_imitation_identity(payload, {}, checkpoint)
        generation[checkpoint] = payload
    if pending.exists():
        shutil.rmtree(pending)
    if committed.exists():
        for checkpoint, payload in generation.items():
            _publish_checkpoint(output, checkpoint.stem, checkpoint, payload, recover=True)
        _sync_dir(output)
        shutil.rmtree(committed)
        _sync_dir(output)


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
        **({"soft_landing": options["soft_landing"]} if "soft_landing" in options else {}),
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


def _load_source(output, source, skill, seed):
    name = SKILL_NAMES[skill]
    path = output / f"{name}.pt"
    candidate = path if source is None or path.is_file() else source / path.name
    if not candidate.is_file() and source is None:
        if (output / f"{name}.jsonl").exists():
            raise FileNotFoundError(f"Missing checkpoint for existing {name} metrics in {output}")
        return None

    payload = torch.load(candidate, map_location="cpu", weights_only=True)
    verify_imitation_identity(payload, {}, candidate)
    if (payload["format_version"], payload["skill_id"], payload["obs_dim"]) != (1, skill, OBS_DIM):
        raise ValueError(f"Checkpoint {candidate} does not match this skill and low-level policy format")
    if seed is not None and payload["seed"] != seed:
        raise ValueError(f"--seed must match {name}'s checkpoint")
    if min(payload["updates"], payload["sample_steps"], payload["completed_episodes"]) < 0:
        raise ValueError(f"Invalid progress in checkpoint {candidate}")
    return payload


def _run_options(output, lanes, num_envs, horizon, total_updates, randomize, asset, fingerprint,
                 milestone_base, milestone_every):
    path = output / "run.json"
    prior = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if milestone_base is None:
        milestone_base = prior.get("milestone_base", max(lane.updates for lane in lanes))
    options = {
        "trainer": "gpu_batch", "skills": [lane.name for lane in lanes],
        "num_envs": num_envs, "horizon": horizon, "randomize": randomize,
        "urdf": str(asset), "urdf_sha256": fingerprint,
        "milestone_base": milestone_base, "milestone_every": milestone_every,
        "total_updates": total_updates,
    }
    if prior and any(prior.get(key) != value for key, value in options.items() if key != "total_updates"):
        raise ValueError(f"Settings differ from the existing GPU run at {path}")
    _write_json(path, options)
    _sync_dir(output)
    return options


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


def _train_locked(skills, output, source, *, total_updates, num_envs, horizon, device,
                  seed, nominal, urdf, milestone_base, milestone_every, env_factory, view_skill=None):
    run_path = output / "run.json"
    if run_path.is_file():
        verify_imitation_identity(json.loads(run_path.read_text(encoding="utf-8")), {}, run_path)
    _restore_committed(output)
    checkpoints = [_load_source(output, source, skill, seed) for skill in skills]
    randomize, asset, fingerprint = _simulator_settings(checkpoints, nominal, urdf)
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("high")
    lanes = [Lane.create(skill, 42 if seed is None else seed, device, checkpoint)
             for skill, checkpoint in zip(skills, checkpoints, strict=True)]
    if any(lane.updates > total_updates for lane in lanes):
        raise ValueError("Requested total updates is below an existing checkpoint")
    for lane, checkpoint in zip(lanes, checkpoints, strict=True):
        if checkpoint is not None:
            path = output / f"{lane.name}.pt"
            if not path.exists():
                _save_checkpoint(path, checkpoint)
            _reconcile_metrics(output / f"{lane.name}.jsonl", checkpoint)

    options = _run_options(output, lanes, num_envs, horizon, total_updates, randomize, asset,
                           fingerprint, milestone_base, milestone_every)
    progress = _publish_round(output, lanes, options, total_updates)
    if progress["updates"] == total_updates:
        return progress

    if env_factory is None:
        from shoumen.tasks.goalkeeper_direct.config.t1.gpu_env import open_gpu_task

        env_factory = open_gpu_task
    environment_seed = _seed_for(tuple((lane.seed, lane.skill, lane.updates, lane.sample_steps) for lane in lanes))
    pending, committed = output / ".pending", output / ".committed"
    with ExitStack() as stack:
        env = stack.enter_context(env_factory(num_envs, skills=skills, seed=environment_seed,
                                              randomize=randomize, urdf=asset, device=str(device)))
        publisher = None
        if hasattr(env, "view_publisher"):
            from shoumen.training_view import TrainingViewPublisher

            publisher = TrainingViewPublisher(output, asset)
            env.view_publisher = publisher
        viewer = None
        if view_skill is not None:
            from shoumen.play import _finish_viewer

            if publisher is None:
                raise RuntimeError("The selected environment cannot publish live poses")
            viewer = subprocess.Popen([sys.executable, "-m", "shoumen.train_view", "--run", str(output),
                                       "--skill", view_skill], start_new_session=True)
            stack.callback(_finish_viewer, viewer)
            print(f"Opening Isaac Sim for {view_skill}. Pause the viewport to freeze the picture. "
                  "Press Ctrl+C in this terminal to stop training.", flush=True)
        sampler = Sampler(env, lanes, env.reset(), horizon)
        simulator = getattr(env, "versions", {})
        while progress["updates"] < total_updates:
            if viewer is not None and viewer.poll() not in (None, 0):
                raise RuntimeError(f"Isaac Sim viewer exited with status {viewer.returncode}. "
                                   f"Training checkpoints are in {output}")
            started = perf_counter()
            active = [lane for lane in lanes if lane.updates == progress["updates"]]
            if publisher is not None:
                publisher.set_progress({lane.name: (lane.updates, lane.sample_steps) for lane in lanes})
            sim_seconds = sampler.collect(active)
            rollout_seconds = perf_counter() - started
            metrics = {}
            for lane in active:
                rollout = sampler.rollouts[lane.skill]
                row = rollout.summarize()
                rejected = row["simulation_invalid_transitions"]
                ppo_started = perf_counter()
                row.update(rollout.optimize(lane, rejected))
                ppo_seconds = perf_counter() - ppo_started
                collected = rollout.rewards.numel()
                count = collected - rejected
                lane.updates += 1
                lane.sample_steps += count
                lane.completed_episodes += row["completed_episodes"]
                row.update(
                    trainer="gpu_batch", skill=lane.name, skill_id=lane.skill,
                    updates=lane.updates, sample_steps=lane.sample_steps, seed=lane.seed,
                    environment_seed=environment_seed, randomize=randomize, horizon=horizon,
                    num_envs=rollout.rewards.shape[1], total_num_envs=num_envs, samples_this_update=count,
                    collected_transitions=collected,
                    cumulative_completed_episodes=lane.completed_episodes,
                    resumed_with_fresh_episode=lane.resumed,
                    sim_seconds=sim_seconds, ppo_seconds=ppo_seconds, rollout_seconds=rollout_seconds,
                    wall_time_unix=time(),
                )
                lane.resumed = False
                metrics[lane.name] = row

            update_seconds = perf_counter() - started
            for row in metrics.values():
                row.update(update_seconds=update_seconds, samples_per_second=row["samples_this_update"] / update_seconds)
            lines = {name: json.dumps(row, sort_keys=True, allow_nan=False) for name, row in metrics.items()}
            pending.mkdir()
            for lane in active:
                row = metrics[lane.name]
                _save_checkpoint(pending / f"{lane.name}.pt",
                                 lane.checkpoint(row, asset, fingerprint, randomize, simulator))
            _sync_dir(pending)
            os.rename(pending, committed)
            _sync_dir(output)
            for lane in active:
                path = committed / f"{lane.name}.pt"
                row = metrics[lane.name]
                _publish_checkpoint(output, lane.name, path, {"last_metric": row}, recover=False)
                print(lines[lane.name], flush=True)
            progress = _publish_round(output, lanes, options, total_updates)
            shutil.rmtree(committed)
            _sync_dir(output)
    return progress


def train_gpu(skills=TRAINABLE_SKILLS, *, output, source=None, total_updates, num_envs=8192,
              horizon=24, device="cuda:0", seed=None, nominal=None, urdf=None,
              milestone_base=None, milestone_every=32, env_factory=None, view_skill=None):
    skills = tuple(skills)
    if not skills or len(skills) != len(set(skills)) or any(skill not in TRAINABLE_SKILLS for skill in skills):
        raise ValueError("Choose one or more distinct moving skills")
    if view_skill is not None and _SKILLS.get(view_skill) not in skills:
        raise ValueError("Choose a viewer skill included in the training run")
    if total_updates < 1 or horizon < 1 or milestone_every < 1 or num_envs < len(skills):
        raise ValueError("Use positive updates, horizon and milestone interval, with an environment per skill")
    if (seed is not None and seed < 0) or (milestone_base is not None and milestone_base < 0):
        raise ValueError("Seed and milestone base must be non-negative")
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda:0")
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Batched T1 training requires a CUDA device")
    output = Path(output).expanduser().resolve()
    source = Path(source).expanduser().resolve() if source is not None else None
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for name in (".gpu.lock", *(f".{SKILL_NAMES[skill]}.lock" for skill in skills)):
            lock = locks.enter_context((output / name).open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another trainer owns {name} in {output}") from exc
        return _train_locked(skills, output, source, total_updates=total_updates, num_envs=num_envs,
                             horizon=horizon, device=device, seed=seed, nominal=nominal, urdf=urdf,
                             milestone_base=milestone_base, milestone_every=milestone_every,
                             env_factory=env_factory, view_skill=view_skill)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    tasks = {GPU_TASK_ID: TRAINABLE_SKILLS} | {task_id(skill): (skill,) for skill in TRAINABLE_SKILLS}
    selection.add_argument("--task", choices=tasks)
    selection.add_argument("--skill", choices=["all", *_SKILLS], default="all")
    parser.add_argument("--gui", action="store_true", help="Open an Isaac Sim overview of the live GPU training")
    parser.add_argument("--view-skill", choices=list(_SKILLS), help="Skill to display in Isaac Sim")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=8192)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--total-updates", type=int, default=10000, help="Absolute cumulative PPO update target")
    parser.add_argument("--horizon", type=int, default=24, help="Control transitions per environment per PPO update")
    parser.add_argument("--output", type=Path, default=Path("runs/leg50_kd1/gpu8192"),
                        help="Run directory, automatically resumes its committed checkpoints")
    parser.add_argument("--input", dest="source", type=Path, help="Directory of source checkpoints")
    parser.add_argument("--seed", type=int)
    randomization = parser.add_mutually_exclusive_group()
    randomization.add_argument("--nominal", action="store_true", default=None)
    randomization.add_argument("--randomize", action="store_false", dest="nominal")
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--milestone-base", type=int, help="Reference update for milestone cadence")
    parser.add_argument("--milestone-every", type=int, default=32, help="Publish frozen checkpoints every N updates")
    args = vars(parser.parse_args(argv))
    task, name = args.pop("task"), args.pop("skill")
    skills = tasks[task] if task else TRAINABLE_SKILLS if name == "all" else (_SKILLS[name],)
    gui = args.pop("gui")
    if args["view_skill"] and not gui:
        parser.error("--view-skill requires --gui")
    if gui and args["view_skill"] is None:
        args["view_skill"] = "dive" if _SKILLS["dive"] in skills else SKILL_NAMES[skills[0]]
    try:
        device = torch.device(args["device"])
    except RuntimeError as exc:
        parser.error(str(exc))
    if device.type != "cuda":
        parser.error("T1 training requires --device cuda:0 or another CUDA device")
    train_gpu(skills, **args)


if __name__ == "__main__":
    main()
