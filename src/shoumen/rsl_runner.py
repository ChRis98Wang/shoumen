"""Synchronize the native RSL-RL runners over a single batched T1 simulation."""

from contextlib import ExitStack, contextmanager
from copy import copy, deepcopy
from dataclasses import dataclass
import fcntl
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
from time import perf_counter, time

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from shoumen.learning import goal_curve
from shoumen.learning.front_pair import GAP_OBS_DIM
from shoumen.learning.grip_v2 import GripRewardV2, score_window
from shoumen.learning.imitation import (
    KEEPER_V1, VIDEO_V1, imitation_identity, imitation_mode_from, saved_imitation_identity, verify_imitation_identity,
)
from shoumen.learning.keeper_compat import (
    is_deploy_parent, verify_deploy_parent, verify_runtime_imitation_identity,
)
from shoumen.learning.reward_profiles import (
    BEZIER_V2, FIFTY_HZ, GRIP_PROFILES, GRIP_V1, GRIP_V2, MIGRATION_PARENTS, PAPER_V1, policy_observation_dim,
    legacy_curve_reward, reward_file_digest, reward_identity, reward_profile_from,
    saved_reward_identity, verify_reward_identity,
)
from shoumen.learning.symmetry import keeper_symmetry_cfg
from shoumen.rsl_budget import active_lanes, resolve_target
from shoumen.rsl_checkpoints import (
    DEFAULT_SAVE_INTERVAL, discard_uncheckpointed_metrics, scheduled_save, stop_at_update_boundary,
)
from shoumen.tasks.goalkeeper_direct.config.t1 import GPU_TASK_ID, NEWTON_BATCH_TASK_ID, PHYSX_BATCH_TASK_ID
from shoumen.train import ACTION_DIM, OBS_DIM, SKILL_NAMES, TRAINABLE_SKILLS, _append_metric, _reconcile_metrics
from shoumen.train_gpu import (
    Rollout, _INFO_FIELDS, _install_checkpoint, _publish_checkpoint, _publish_round, _seed_for,
    _simulator_settings, _sync_dir, _write_json,
)


DEFAULT_OUTPUT = Path("runs/50-recovery-realign")
TRAINER = "rsl_rl"


def _policy_observations(observations):
    return TensorDict({"policy": observations}, batch_size=[len(observations)], device=observations.device)


def _unpack_observations(observations):
    return observations if torch.is_tensor(observations) else observations["policy"]


class _SkillView(VecEnv):
    """Expose one slice to the runner constructor. The coordinator owns stepping."""

    def __init__(self, observations, cfg):
        from shoumen.sim.low_level import EPISODE_STEPS

        self.observations = observations
        self.num_envs = len(observations)
        self.num_actions = ACTION_DIM
        self.device = observations.device
        self.cfg = cfg
        self.max_episode_length = EPISODE_STEPS
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def get_observations(self):
        return _policy_observations(self.observations)

    def step(self, actions):
        raise RuntimeError("All skill actions must be submitted in one shared T1 step")


@dataclass
class _Lane:
    skill: int
    seed: int
    runner: OnPolicyRunner
    config: dict
    device: torch.device
    rows: slice
    cpu_rng: torch.Tensor
    cuda_rng: torch.Tensor
    origin: dict
    updates: int = 0
    sample_steps: int = 0
    completed_episodes: int = 0
    rsl_updates: int = 0
    rsl_sample_steps: int = 0
    last_metric: dict | None = None
    resumed: bool = False

    @property
    def name(self):
        return SKILL_NAMES[self.skill]

    @property
    def algorithm(self):
        return self.runner.alg

    @contextmanager
    def policy_rng(self):
        with torch.random.fork_rng(devices=[self.device.index]):
            torch.set_rng_state(self.cpu_rng)
            torch.cuda.set_rng_state(self.cuda_rng, self.device)
            yield
            self.cpu_rng = torch.get_rng_state()
            self.cuda_rng = torch.cuda.get_rng_state(self.device)

    @classmethod
    def create(cls, skill, config, device, rows, observations, env_cfg, output, checkpoint):
        name, seed = SKILL_NAMES[skill], config["seed"]
        with torch.random.fork_rng(devices=[device.index]):
            torch.random.default_generator.manual_seed(_seed_for(seed, skill, "rsl_weights"))
            runner = OnPolicyRunner(_SkillView(observations[rows], env_cfg), deepcopy(config),
                                    log_dir=str(output / "tensorboard" / name), device=str(device))
        algorithm = runner.alg
        if type(algorithm) is not PPO or algorithm.actor.is_recurrent or algorithm.critic.is_recurrent:
            raise ValueError("Shared T1 training requires the native feedforward RSL-RL PPO")
        if algorithm.symmetry and (observations.shape[-1] != GAP_OBS_DIM or algorithm.symmetry.use_data_augmentation):
            raise ValueError("Keeper mirror loss requires 438 inputs and unmodified PPO samples")
        if runner.is_distributed or algorithm.rnd:
            raise ValueError("Shared T1 training uses one GPU and the native PPO actor and critic")
        cpu_rng = torch.Generator().manual_seed(_seed_for(seed, skill, "rsl_cpu")).get_state()
        cuda_rng = torch.Generator(device=device).manual_seed(_seed_for(seed, skill, "rsl_cuda")).get_state()
        lane = cls(skill, seed, runner, config, device, rows, cpu_rng, cuda_rng, {"kind": "fresh"})
        if checkpoint is not None:
            path, metadata, native = checkpoint
            lane.updates, lane.sample_steps, lane.completed_episodes = (
                metadata[key] for key in ("updates", "sample_steps", "completed_episodes")
            )
            if native:
                saved = torch.load(path, map_location="cpu", weights_only=True)
                restored = _native_infos(saved, path, skill)
                algorithm.load(saved, None, strict=True)
                runner.current_learning_iteration = saved["iter"]
                lane.cpu_rng = restored["torch_rng_state"]
                lane.cuda_rng = restored["cuda_rng_state"]
                lane.rsl_updates, lane.rsl_sample_steps = restored["rsl_updates"], restored["rsl_sample_steps"]
                lane.origin, lane.last_metric = restored["origin"], restored["last_metric"]
            else:
                if metadata.get("trainer") == TRAINER:
                    weights = torch.load(path, map_location=device, weights_only=True)
                    algorithm.load(weights, {"actor": True, "critic": True}, strict=True)
                else:
                    from shoumen.learning.rsl_models import load_legacy_rsl_policy
                    load_legacy_rsl_policy(runner, metadata["policy"])
                lane.origin = {
                    "kind": "policy_transfer" if metadata.get("trainer") == TRAINER else "legacy_checkpoint",
                    "checkpoint": str(path),
                    "trainer": metadata.get("trainer"), "updates": lane.updates,
                    "sample_steps": lane.sample_steps,
                    "restored": ["actor", "critic", "exploration", "training_counters"],
                    "initialized": ["optimizer", "policy_rng", "environment_rng", "episodes"],
                }
            lane.resumed = True
        algorithm.train_mode()
        _validate_model(lane)
        return lane

    def metadata(self):
        return {
            "checkpoint": f"{self.name}.pt", "seed": self.seed,
            "updates": self.updates, "sample_steps": self.sample_steps,
            "rsl_updates": self.rsl_updates, "rsl_sample_steps": self.rsl_sample_steps,
        }

    def checkpoint(self, directory, asset, fingerprint, randomize, simulator, identity):
        path = directory / f"{self.name}.pt"
        self.runner.current_learning_iteration = self.rsl_updates - 1
        infos = {
            **self.metadata(), **identity, "format_version": 1, "trainer": TRAINER, "skill_id": self.skill,
            "obs_dim": policy_observation_dim(identity), "completed_episodes": self.completed_episodes,
            "origin": self.origin,
            "torch_rng_state": self.cpu_rng, "cuda_rng_state": self.cuda_rng,
            "agent_cfg": self.config, "last_metric": self.last_metric, "urdf": str(asset),
            "urdf_sha256": fingerprint, "randomize": randomize, "simulator": simulator,
            "rsl_rl_version": version("rsl_rl_lib"), "torch_version": str(torch.__version__),
        }
        self.runner.save(str(path), infos=infos)
        with path.open("rb") as stream:
            os.fsync(stream.fileno())


@torch.no_grad()
def _validate_model(lane):
    algorithm = lane.algorithm
    state = [*algorithm.actor.state_dict().values(), *algorithm.critic.state_dict().values()]
    state.extend(value for values in algorithm.optimizer.state.values()
                 for value in values.values() if torch.is_tensor(value))
    finite = torch.stack([tensor.isfinite().all().to(lane.device) for tensor in state])
    if not bool(finite.all()):
        raise FloatingPointError(f"{lane.name} update {lane.updates + 1}: non-finite RSL-RL model or optimizer state")


class _RolloutMetrics(Rollout):
    """Reuse training telemetry without allocating a second algorithm rollout."""

    def __init__(self, horizon, num_envs, device):
        self.rewards = torch.empty((horizon, num_envs), device=device)
        self.terminated, self.truncated = torch.empty((2, horizon, num_envs), dtype=torch.bool, device=device)
        self.info = {}

    def summarize(self):
        summary = super().summarize()
        summary["rejected_transitions"] = summary.pop("simulation_invalid_transitions")
        summary["simulation_invalid_transitions"] = int(self.info["physics_invalid"].sum().item())
        summary["numerical_invalid_transitions"] = (
            summary["rejected_transitions"] - summary["simulation_invalid_transitions"]
        )
        summary["numerical_invalid_fields"] = {}
        for name in ("observation_invalid", "policy_invalid", "feedback_invalid", "timeout_value_invalid"):
            count = int(self.info[name].sum().item())
            if count:
                summary["numerical_invalid_fields"][name] = count
        if "paper_v1_total" in self.info:
            valid = ~self.info["simulation_invalid"]
            paper = self.info["paper_v1_total"]
            paper_mean = torch.where(valid, paper, 0).sum() / valid.sum().clamp_min(1)
            stage_rewards = summary["reward_by_stage"]
            stage_sums = [torch.where(valid & (self.info["stage"] == code), paper, 0).sum()
                          for code in range(len(stage_rewards))]
            mean, *totals = torch.stack((paper_mean, *stage_sums)).tolist()
            summary["paper_v1_reward_mean"] = mean
            pair = self.info.get("pair_gap_total", torch.zeros_like(paper))
            pair_mean = (torch.where(valid, pair, 0).sum() / valid.sum().clamp_min(1)).item()
            additions = {key: x for key, x in self.info.items()
                         if key.startswith("grip_") and key.endswith(("_bonus", "_penalty"))}
            extra = sum(additions.values(), torch.zeros_like(paper))
            extra_mean = (torch.where(valid, extra, 0).sum() / valid.sum().clamp_min(1)).item()
            summary["bezier_v2_reward_delta_mean"] = summary["mean_step_reward"] - mean - pair_mean - extra_mean
            if additions:
                summary["grip_v2_delta_mean"] = extra_mean
                summary["grip_v2_component_sums"] = {
                    key: torch.where(valid, x, 0).sum().item() for key, x in additions.items()
                }
            for (stage, terms), total in zip(stage_rewards.items(), totals, strict=True):
                count = summary["stage_steps"][stage]
                terms["paper_v1_total"] = total / count if count else None
                bezier_stage = self.info["stage"] == ("wait", "skill", "recover").index(stage)
                pair_stage = torch.where(valid & bezier_stage, pair, 0).sum() / max(count, 1)
                additional = (torch.where(valid & bezier_stage, extra, 0).sum() / max(count, 1)).item()
                if additions:
                    terms["grip_v2_delta"] = additional if count else None
                terms["bezier_v2_delta"] = (
                    terms["total"] - terms["paper_v1_total"] - pair_stage.item() - additional if count else None
                )
        if "grip_drive_saturation" in self.info:
            from shoumen.learning.grip_v2 import GRIP
            from shoumen.timing import ACTION_STEPS
            age = self.info["grip_age"]
            valid = ~self.info["simulation_invalid"]
            moving = valid & (age > -GRIP.preparation_steps) & (age <= ACTION_STEPS + GRIP.landing_steps)
            recovery = valid & (self.info["stage"] == 2)
            # Keep long stretches of idle stance from diluting actuator stress.
            fields = {"drive_saturation": moving, "drive_overspeed": moving, "support_duty": recovery,
                      "base_speed_xy": recovery}
            if "grip_front_slip_mps" in self.info:
                landing = recovery & (age <= ACTION_STEPS + GRIP.landing_steps)
                fields.update(front_slip_mps=landing, yaw_abs_rad=recovery,
                              torque_streak_ms=moving, speed_streak_ms=moving)
            counts = torch.stack([mask.sum() for mask in fields.values()])
            sums = torch.stack([torch.where(mask, self.info[f"grip_{key}"], 0).sum()
                                for key, mask in fields.items()])
            means = (sums / counts.clamp_min(1)).tolist()
            summary["deployment"] = {k: v if n else None for k, v, n in zip(fields, means, counts.tolist(), strict=True)}
        if "pair_gap_total" in self.info:
            active = (self.info["stage"] == 1) & ~self.info["simulation_invalid"]
            summary["front_pair_active_means"] = {
                name: torch.where(active, data, 0).sum().item() / max(summary["stage_steps"]["skill"], 1)
                if summary["stage_steps"]["skill"] else None
                for name, data in self.info.items() if name.startswith("pair_gap_")
            }
        return summary


def _safe_policy_observations(observations):
    return _policy_observations(torch.nan_to_num(observations, nan=0, posinf=0, neginf=0))


class _SharedRollout:
    def __init__(self, env, lanes, observations, horizon, *, reward_profile=PAPER_V1, soft_landing=False):
        self.observations = observations
        self.step = getattr(env, "step_with_terminations", env.step)
        self.actions = observations.new_zeros((len(observations), ACTION_DIM))
        self.episode_return = observations.new_zeros(len(observations))
        self.episode_length = torch.zeros_like(self.episode_return, dtype=torch.int32)
        self.skill_steps = torch.zeros_like(self.episode_length)
        self.metrics = {
            lane.skill: _RolloutMetrics(horizon, lane.runner.env.num_envs, observations.device) for lane in lanes
        }
        self.return_observations = {}
        self.rewarder = None
        self.landing = None
        if soft_landing:
            from shoumen.learning.soft_landing import landing_terms
            from shoumen.sim.landing_contact import LandingMonitor

            self.landing = LandingMonitor(len(observations), observations.device, env.physics_diagnostics)
            env.physics_diagnostics = self.landing
            self.landing_terms = landing_terms
            self.landing_peak = observations.new_zeros(len(observations))
        self.grip = reward_profile in GRIP_PROFILES
        if reward_profile in (BEZIER_V2, *GRIP_PROFILES):
            from shoumen.learning.bezier_reward import BezierReward

            scorer = GripRewardV2 if reward_profile == GRIP_V2 else BezierReward
            self.rewarder = scorer(len(observations), observations.device)
            self.skill_ids = getattr(env, "core", env).skill_ids
        self.events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                       for _ in range(horizon)]

    @torch.no_grad()
    def collect(self, lanes):
        self.actions.zero_()
        observations = self.observations
        for step, (start, stop) in enumerate(self.events):
            current_invalid = ~observations.isfinite().all(dim=-1)
            policy_invalid = torch.zeros_like(current_invalid)
            for lane in lanes:
                algorithm, rows = lane.algorithm, lane.rows
                with lane.policy_rng():
                    action = algorithm.act(_safe_policy_observations(observations[rows]))
                transition = algorithm.transition
                failed = (~action.isfinite().all(dim=-1) | ~transition.values.isfinite().squeeze(-1)
                          | ~transition.actions_log_prob.isfinite())
                for parameter in transition.distribution_params:
                    failed |= ~parameter.isfinite().all(dim=-1)
                policy_invalid[rows] = failed
                self.actions[rows].copy_(action.masked_fill((current_invalid[rows] | failed)[:, None], 0))

            start.record()
            observations, reward, terminated, truncated, info = self.step(self.actions)
            stop.record()
            observations = _unpack_observations(observations)
            terminated, truncated = terminated.bool(), truncated.bool()
            timeouts = truncated & ~terminated
            done = terminated | truncated
            physics_invalid = info.get("simulation_invalid", torch.zeros_like(done)).bool()
            fields = {key: torch.as_tensor(info[key], device=reward.device) for key in _INFO_FIELDS if key in info}
            if self.grip:
                fields.update({key: values for key, values in info.items() if key.startswith(("pair_gap_", "grip_"))})
            feedback_invalid = ~reward.isfinite() | (~observations.isfinite().all(dim=-1) & ~done)
            if self.landing is not None:
                self.landing.check_complete()
                weight = self.landing.weight_n
                feedback_invalid |= ~weight.isfinite() | (weight <= 0)
                fields["grip_foot_load_bw"] = self.landing.peak_force_n / weight.clamp_min(1.e-6)
                fields["grip_descent_mps"] = self.landing.down_speed_mps
                fields["grip_braking_dv_mps"] = self.landing.braking_dv_mps
            if step + 1 == len(self.events):
                # A finite simulator input can still overflow a critic. Sanitize
                # the final native GAE input while rejecting affected continuations.
                for lane in lanes:
                    rows = lane.rows
                    final = _safe_policy_observations(observations[rows])
                    value_invalid = ~lane.algorithm.critic(final).isfinite().squeeze(-1)
                    feedback_invalid[rows] |= value_invalid & ~done[rows]
                    final["policy"].masked_fill_(value_invalid[:, None], 0)
                    self.return_observations[lane.skill] = final
            for field, values in fields.items():
                if values.is_floating_point():
                    feedback_invalid |= ~values.isfinite()
                    fields[field] = torch.nan_to_num(values, nan=0, posinf=0, neginf=0)
            bootstrap = torch.zeros_like(reward)
            timeout_value_invalid = torch.zeros_like(done)
            if bool(timeouts.any()):
                self._timeout_bootstrap(lanes, info, timeouts, bootstrap, timeout_value_invalid)
            invalid = current_invalid | policy_invalid | physics_invalid | feedback_invalid | timeout_value_invalid
            if self.rewarder is not None:
                fields["paper_v1_total"] = reward.masked_fill(invalid, 0)
                # Native extras describe the old episode's last step even when
                # the observations have already reset. Rejected actions cannot
                # qualify the same episode for whole-curve or recovery credit.
                reward, extra = score_window(self.rewarder, info, self.skill_ids, terminated, truncated, invalid)
                fields.update(extra)
                if self.landing is not None:
                    costs, self.landing_peak = self.landing_terms(
                        self.skill_ids, info["grip_age"], fields["grip_foot_load_bw"],
                        fields["grip_descent_mps"], fields["grip_braking_dv_mps"], self.landing_peak, ~invalid, done,
                    )
                    reward = reward + sum(costs.values())
                    fields.update(costs)
                feedback_invalid |= ~reward.isfinite()
                invalid |= feedback_invalid
            reward = reward.masked_fill(invalid, 0)
            self.episode_return.add_(reward)
            self.episode_length.add_(~invalid)
            fields.update(
                episode_return=self.episode_return, episode_length=self.episode_length, simulation_invalid=invalid,
                physics_invalid=physics_invalid, observation_invalid=current_invalid, policy_invalid=policy_invalid,
                feedback_invalid=feedback_invalid & ~physics_invalid, timeout_value_invalid=timeout_value_invalid,
            )
            if "recovered" in fields:
                fields["recovered"] = fields["recovered"].bool() & ~invalid
            if "stage" in fields:
                self.skill_steps.add_((fields["stage"] == 1) & ~invalid)
                fields["skill_steps"] = self.skill_steps
            for lane in lanes:
                rows = lane.rows
                self.metrics[lane.skill].record(step, rows, reward, terminated, truncated, fields)
                self._process_step(lane.algorithm, step, observations[rows], reward[rows], done[rows],
                                   invalid[rows], current_invalid[rows], bootstrap[rows])
            self.episode_return.masked_fill_(done, 0)
            self.episode_length.masked_fill_(done, 0)
            self.skill_steps.masked_fill_(done, 0)
        self.observations = observations
        torch.cuda.synchronize(observations.device)
        return sum(start.elapsed_time(stop) for start, stop in self.events) / 1000

    @staticmethod
    def _timeout_bootstrap(lanes, info, timeouts, bootstrap, invalid):
        final = _unpack_observations(info["final_observation"])
        for lane in lanes:
            rows = lane.rows
            selected = timeouts[rows].nonzero(as_tuple=True)[0]
            if selected.numel() == 0:
                continue
            observation = final[rows][selected]
            value = lane.algorithm.critic(_safe_policy_observations(observation)).squeeze(-1)
            bad = ~observation.isfinite().all(dim=-1) | ~value.isfinite()
            invalid[rows][selected] = bad
            bootstrap[rows][selected] = value.masked_fill(bad, 0)

    @staticmethod
    def _process_step(algorithm, step, observations, reward, done, invalid, current_invalid, bootstrap):
        transition, storage = algorithm.transition, algorithm.storage
        value = transition.values.squeeze(-1)
        if step:
            # The bad transition cannot extend the preceding valid eligibility trace.
            # Its finite current value still describes the preceding transition's successor.
            gap = invalid & ~storage.dones[step - 1, :, 0].bool()
            value_valid = ~current_invalid & value.isfinite()
            storage.rewards[step - 1, :, 0].add_(algorithm.gamma * value.masked_fill(~(gap & value_valid), 0))
            storage.dones[step - 1, :, 0] |= gap
        transition.values = transition.values.masked_fill(invalid[:, None], 0)
        # RSL-RL's time_outs hook uses V(s_t). Supply the correct pre-reset
        # V(s_{t+1}) in the reward and let done terminate the native GAE trace.
        adjusted_reward = reward + algorithm.gamma * bootstrap.masked_fill(invalid, 0)
        algorithm.process_env_step(_safe_policy_observations(observations), adjusted_reward, done | invalid, {})

    def optimize(self, lane, summary):
        algorithm = lane.algorithm
        metrics = self.metrics[lane.skill]
        excluded = metrics.info["simulation_invalid"]
        accepted = excluded.numel() - summary["rejected_transitions"]
        if accepted < 2:
            raise FloatingPointError(f"{lane.name} update {lane.updates + 1}: only {accepted} valid T1 transitions")
        with torch.no_grad():
            algorithm.compute_returns(self.return_observations[lane.skill])
        storage, minibatches = algorithm.storage, algorithm.num_mini_batches
        # The native generator uses equal-sized minibatches and silently omits a
        # remainder. Randomize the omitted rows so a world or timestep is not biased.
        minimum_size = 2 if algorithm.normalize_advantage_per_mini_batch else 1
        algorithm.num_mini_batches = min(minibatches, accepted // minimum_size)
        used = accepted - accepted % algorithm.num_mini_batches
        try:
            with lane.policy_rng():
                if used != excluded.numel():
                    algorithm.storage = _pack_rollout(algorithm, excluded, used, accepted)
                checked = algorithm.storage
                tensors = (checked.returns, checked.advantages, checked.actions, checked.actions_log_prob,
                           checked.observations["policy"], *checked.distribution_params)
                if not bool(torch.stack([value.isfinite().all() for value in tensors]).all()):
                    raise FloatingPointError(f"{lane.name} update {lane.updates + 1}: non-finite RSL-RL rollout data")
                loss = algorithm.update()
        finally:
            algorithm.storage = storage
            algorithm.num_mini_batches = minibatches
            storage.clear()
        _validate_model(lane)
        if any(not math.isfinite(value) for value in loss.values()):
            raise FloatingPointError(f"{lane.name} update {lane.updates + 1}: non-finite RSL-RL loss")
        summary.update(rollout_trimmed_transitions=accepted - used, samples_this_update=used)
        return loss


@torch.no_grad()
def _pack_rollout(algorithm, excluded, used, accepted):
    """Compact accepted rollout data for the unmodified native storage generator."""
    original = algorithm.storage
    indices = (~excluded).flatten().nonzero(as_tuple=True)[0]
    if used < accepted:
        indices = indices[torch.randperm(accepted, device=indices.device)[:used]]

    def select(tensor):
        return tensor.flatten(0, 1)[indices].unsqueeze(0)

    packed = copy(original)
    packed.num_transitions_per_env, packed.num_envs = 1, used
    for name in ("observations", "actions", "values", "returns", "actions_log_prob", "advantages"):
        setattr(packed, name, select(getattr(original, name)))
    packed.distribution_params = tuple(select(param) for param in original.distribution_params)
    if not algorithm.normalize_advantage_per_mini_batch:
        raw = packed.returns - packed.values
        packed.advantages = (raw - raw.mean()) / (raw.std() + 1e-8)
    return packed


def _native_infos(payload, path, skill):
    infos = payload.get("infos") or {}
    if (infos.get("trainer"), infos.get("format_version"), infos.get("skill_id"), infos.get("obs_dim")) != (
        TRAINER, 1, skill, policy_observation_dim(infos)
    ):
        raise ValueError(f"Checkpoint {path} is not a native RSL-RL checkpoint for {SKILL_NAMES[skill]}")
    if not 0 <= infos["rsl_updates"] <= infos["updates"] or not 0 <= infos["rsl_sample_steps"] <= infos["sample_steps"]:
        raise ValueError(f"Invalid cumulative counters in {path}")
    if payload["iter"] != infos["rsl_updates"] - 1 or infos["completed_episodes"] < 0:
        raise ValueError(f"Invalid native iteration or episode counters in {path}")
    return infos


def _read_native(path, skill):
    return _native_infos(torch.load(path, map_location="cpu", weights_only=True), path, skill)


def _saved_physics(metadata):
    simulator = metadata.get("simulator", {})
    if "backend" in simulator:
        return simulator["backend"]
    if simulator.get("solver") == "PhysX":
        return "physx"
    if simulator.get("solver") == "XPBD":
        return "newton-legacy" if simulator.get("cuda_graph") else "newton"
    return None


def _read_source(path, skill, *, resume_physics=None, require_ppo_state=False):
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Import a frozen milestone containing manifest.json, got {path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    name = SKILL_NAMES[skill]
    entry = manifest["skills"].get(name)
    target = manifest.get("steps_per_skill")
    complete_budget = (
        manifest.get("complete") is True and type(target) is int and target > 0
        and all(info.get("sample_steps", -1) >= target for info in manifest["skills"].values())
    )
    counts = [info["updates"] for info in manifest["skills"].values()]
    mixed_generation = (counts and manifest.get("checkpoint_generation") == sum(counts)
                        and manifest["updates"] == min(counts))
    if entry is None or entry.get("checkpoint") != f"{name}.pt" or not (
        manifest["all_skills_at_update"] or complete_budget or mixed_generation
    ):
        raise ValueError(f"Frozen milestone {path} does not contain a committed checkpoint for {name}")
    checkpoint = path / entry["checkpoint"]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    native = (saved.get("infos") or {}).get("trainer") == TRAINER
    payload = _native_infos(saved, checkpoint, skill) if native else saved
    verify_imitation_identity(payload, saved_imitation_identity(manifest), checkpoint)
    verify_reward_identity(payload, saved_reward_identity(manifest), checkpoint)
    if payload.get("soft_landing") != manifest.get("soft_landing"):
        raise ValueError(f"Frozen milestone and checkpoint disagree on soft landing at {checkpoint}")
    if reward_profile_from(payload) == FIFTY_HZ and payload.get("tracker_dr") != manifest.get("tracker_dr"):
        raise ValueError(f"Frozen milestone and checkpoint disagree on Tracker DR at {checkpoint}")
    if resume_physics is not None and (not native or _saved_physics(payload) != resume_physics):
        raise ValueError(f"--resume-from requires a native RSL-RL checkpoint for {resume_physics}: {checkpoint}")
    expected_dim = policy_observation_dim(payload) if native else OBS_DIM
    if (payload.get("format_version"), payload.get("skill_id"), payload.get("obs_dim")) != (1, skill, expected_dim):
        raise ValueError(f"Invalid legacy policy format in {checkpoint}")
    fields = {"updates", "sample_steps", "seed"} | ({"rsl_updates", "rsl_sample_steps"} & entry.keys())
    if ((manifest["all_skills_at_update"] and manifest["updates"] != payload["updates"])
            or any(entry.get(key) != payload.get(key) for key in fields)):
        raise ValueError(f"Frozen milestone manifest disagrees with {checkpoint}")
    if min(payload["updates"], payload["sample_steps"], payload["completed_episodes"], payload["seed"]) < 0:
        raise ValueError(f"Invalid cumulative counters in {checkpoint}")
    curve_parent = (goal_curve.CURVE_PROFILE == "goal180" and reward_profile_from(payload) == FIFTY_HZ
                    and "curve_profile" not in payload)
    if resume_physics is not None and (is_deploy_parent(payload) or curve_parent):
        require_ppo_state = True
        optimizer = saved.get("optimizer_state_dict") or {}
        parameters = {p for group in optimizer.get("param_groups", ()) for p in group["params"]}
        if (not saved.get("actor_state_dict") or not saved.get("critic_state_dict")
                or not parameters or parameters != set(optimizer.get("state", {}))
                or not {"origin", "last_metric", "agent_cfg"} <= payload.keys()):
            raise ValueError(f"Expected a complete 50 Hz Keeper PPO checkpoint at {checkpoint}")
    if require_ppo_state or (resume_physics is not None and "soft_landing" in payload):
        optimizer = saved.get("optimizer_state_dict", {})
        rng = [payload.get(key) for key in ("torch_rng_state", "cuda_rng_state")]
        if (not native or payload["rsl_updates"] < 1 or not optimizer.get("state")
                or any(not torch.is_tensor(state) or state.dtype != torch.uint8 or state.ndim != 1
                       or not state.numel() for state in rng)):
            raise ValueError(f"The reward migration requires the trained optimizer and policy RNG states in {checkpoint}")
    return checkpoint, payload, resume_physics is not None


def default_grip_mode(profile):
    """A fresh run must use the same motion prior on every workstation."""
    return {GRIP_V1: VIDEO_V1, GRIP_V2: KEEPER_V1}[profile]


def _reward_migration(source, skills, checkpoints, imitation, profile):
    parent = MIGRATION_PARENTS[profile]
    expected = reward_identity(parent)
    if imitation_mode_from(imitation) != VIDEO_V1:
        raise ValueError(f"The {profile} reward migration requires a video_v1 source")
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    updates = manifest["updates"]
    names = {SKILL_NAMES[skill] for skill in skills}
    if (manifest["all_skills_at_update"] is not True or set(manifest["skills"]) != names
            or type(updates) is not int or updates < 1):
        raise ValueError(f"The {profile} reward migration requires one frozen generation for the selected skills")
    if any(checkpoint is None or not checkpoint[2] or checkpoint[0].parent != source for checkpoint in checkpoints):
        raise ValueError(f"The {profile} reward migration requires all native PPO states from --resume-from")
    verify_imitation_identity(manifest, imitation, manifest_path)
    verify_reward_identity(manifest, expected, manifest_path)
    hashes = {}
    for path in (manifest_path, *(checkpoint[0] for checkpoint in checkpoints)):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Expected a fixed regular parent checkpoint file at {path}")
        hashes[path.name] = reward_file_digest(path)
    return {
        "source": str(source), "updates": updates, "reward_profile": parent,
        "reward_profile_sha256": expected.get("reward_profile_sha256", imitation["imitation_reward_sha256"]),
        "manifest_sha256": hashes.pop("manifest.json"),
        "checkpoint_sha256": hashes,
    }


def _keeper_transfer(source, output, skills, checkpoints, imitation, reward, *, curve=False):
    """Pin the exact three PPO states used to initialize the new recovery run."""
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    names = {SKILL_NAMES[s] for s in TRAINABLE_SKILLS}
    if (set(skills) != set(TRAINABLE_SKILLS) or set(manifest["skills"]) != names
            or manifest["all_skills_at_update"] is not True):
        raise ValueError("Keeper transfer requires one synchronized three-skill milestone")
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Use a separate --output for Keeper transfer")
    hashes = {}
    for path, parent, native in checkpoints:
        if not native or path.parent != source or parent["updates"] != manifest["updates"]:
            raise ValueError(f"Expected one frozen native PPO generation at {source}")
        if curve:
            verify_runtime_imitation_identity(parent, imitation, path)
            verify_reward_identity(parent, legacy_curve_reward(), path)
        else:
            verify_deploy_parent(parent, imitation, reward, path)
        hashes[path.name] = reward_file_digest(path)
    return {
        "source": str(source), "updates": manifest["updates"],
        "manifest_sha256": reward_file_digest(manifest_path), "checkpoint_sha256": hashes,
        **saved_imitation_identity(manifest), **saved_reward_identity(manifest),
    }


def _publish_generation(output, directory, *, recover, metrics_logged=False):
    for checkpoint in sorted(directory.glob("*.pt")):
        if metrics_logged:
            _install_checkpoint(checkpoint, output / checkpoint.name)
            continue
        skill = next(skill for skill in TRAINABLE_SKILLS if SKILL_NAMES[skill] == checkpoint.stem)
        metadata = _read_native(checkpoint, skill)
        if metadata["last_metric"] is None:
            _install_checkpoint(checkpoint, output / checkpoint.name)
        else:
            _publish_checkpoint(output, checkpoint.stem, checkpoint, metadata, recover=recover)
    _sync_dir(output)
    shutil.rmtree(directory)
    _sync_dir(output)


def _commit_generation(output, lanes, asset, fingerprint, randomize, simulator, identity, *, metrics_logged=False):
    pending, committed = output / ".pending", output / ".committed"
    pending.mkdir()
    for lane in lanes:
        lane.checkpoint(pending, asset, fingerprint, randomize, simulator, identity)
    _sync_dir(pending)
    pending.rename(committed)
    _sync_dir(output)
    _publish_generation(output, committed, recover=False, metrics_logged=metrics_logged)


def _get_config(agent_cfg, task_id, *, reward_profile=FIFTY_HZ):
    if agent_cfg is None:
        from isaaclab_tasks.utils import load_cfg_from_registry

        agent_cfg = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point")
    agent_cfg = deepcopy(agent_cfg)
    if hasattr(agent_cfg, "to_dict"):
        from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg

        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl_rl_lib")).to_dict()
    else:
        # A caller may have serialized the Isaac Lab config before version migration.
        for name in ("actor", "critic"):
            model = agent_cfg[name]
            if "distribution_cfg" in model:
                for key in ("stochastic", "init_noise_std", "noise_std_type", "state_dependent_std"):
                    model.pop(key, None)
    # The registry also serves 436-input tasks. Keep their algorithms unchanged.
    if task_id == NEWTON_BATCH_TASK_ID and reward_profile == FIFTY_HZ:
        if agent_cfg["algorithm"].get("symmetry_cfg") is None:
            agent_cfg["algorithm"]["symmetry_cfg"] = keeper_symmetry_cfg()
    return agent_cfg


def _lane_configs(skills, checkpoints, agent_cfg, device, horizon, seed, skill_seeds, milestone_every, task_id,
                  *, reward_profile):
    expected_symmetry = keeper_symmetry_cfg() if reward_profile == FIFTY_HZ else None
    default_cfg = None
    configs = {}
    for skill, checkpoint in zip(skills, checkpoints, strict=True):
        metadata = checkpoint[1] if checkpoint else {}
        if checkpoint and (checkpoint[2] or metadata.get("trainer") == TRAINER) and agent_cfg is None:
            config = deepcopy(metadata["agent_cfg"])
        else:
            if default_cfg is None:
                default_cfg = _get_config(agent_cfg, task_id, reward_profile=reward_profile)
            config = deepcopy(default_cfg)
            if checkpoint and not checkpoint[2] and agent_cfg is None:
                from shoumen.tasks.goalkeeper_direct.config.t1.agents.rsl_rl_ppo_cfg import make_ppo_algorithm_cfg
                from shoumen.tasks.goalkeeper_direct.config.t1.agents.shoumen_ppo_cfg import PpoConfig

                config["algorithm"] = make_ppo_algorithm_cfg(PpoConfig(**metadata["ppo_config"])).to_dict()
        name = SKILL_NAMES[skill]
        if config.get("algorithm", {}).get("symmetry_cfg") != expected_symmetry:
            raise ValueError(f"Incompatible {name} mirror loss configuration for {reward_profile}")
        configured_seed = skill_seeds[skill] if skill_seeds is not None else seed
        if "seed" in metadata and configured_seed is not None and metadata["seed"] != configured_seed:
            raise ValueError(f"Requested seed must match {name}'s checkpoint")
        config.update(
            seed=metadata.get("seed", config.get("seed", 42) if configured_seed is None else configured_seed),
            device=str(device), num_steps_per_env=horizon, save_interval=milestone_every, run_name=name,
        )
        if config.get("logger", "tensorboard") != "tensorboard":
            raise ValueError("Shared T1 training writes native RSL-RL metrics to the local TensorBoard")
        configs[name] = json.loads(json.dumps(config, allow_nan=False))
    return configs


def _log_update(lane, row, losses, start_updates, total_updates):
    logger, stats, iteration = lane.runner.logger, lane.algorithm, lane.rsl_updates - 1
    metrics = {
        "T1/mean_step_reward": row["mean_step_reward"], "T1/samples_this_update": row["samples_this_update"],
        "T1/rejected_transitions": row["rejected_transitions"], "T1/global_update": lane.updates,
        "T1/physics_invalid_transitions": row["simulation_invalid_transitions"],
        "T1/skill_steps_this_update": row["skill_tracking_step_denominator"],
    }
    if row["skill_tracking_error_mean_m"] is not None:
        metrics["T1/skill_tracking_error_m"] = row["skill_tracking_error_mean_m"]
    if "paper_v1_reward_mean" in row:
        metrics["T1/paper_v1_reward_mean"] = row["paper_v1_reward_mean"]
        metrics["T1/bezier_v2_reward_delta_mean"] = row["bezier_v2_reward_delta_mean"]
    for name, mean in row.get("front_pair_active_means", {}).items():
        if mean is not None:
            metrics[f"T1/{name}"] = mean
    for name, mean in row.get("deployment", {}).items():
        if mean is not None:
            metrics[f"T1/deployment/{name}"] = mean
    logger.ep_extras.append(metrics)
    logger.log(
        it=iteration, start_it=start_updates, total_it=start_updates + total_updates,
        collect_time=row["rollout_seconds"], learn_time=row["ppo_seconds"], loss_dict=losses,
        learning_rate=stats.learning_rate, action_std=stats.get_policy().output_std, rnd_weight=None,
    )


def _train_locked(skills, output, source, *, resume_from, total_updates, steps_per_skill, num_envs, horizon, device,
                  seed, skill_seeds, nominal, urdf,
                  milestone_base, milestone_every, env_factory, view_skill, agent_cfg, physics, imitation_mode,
                  reward_profile=None, tracker_dr=None, soft_landing=None):
    run_path = output / "run.json"
    prior = json.loads(run_path.read_text(encoding="utf-8")) if run_path.exists() else {}
    if prior and prior.get("trainer") != TRAINER:
        raise ValueError(f"Use a separate output directory for RSL-RL, {output} contains {prior.get('trainer')} data")
    saved_profile = reward_profile_from(prior) if prior else FIFTY_HZ
    profile = saved_profile if reward_profile is None else reward_profile_from({"reward_profile": reward_profile})
    if prior and profile != saved_profile:
        raise ValueError(f"Reward profile differs at {run_path}. Use a separate output directory for a new reward.")
    if not prior and any((output / name).exists() for name in (".pending", ".committed")):
        raise ValueError(f"Unrecognized checkpoint journal in {output}")
    pending, committed = output / ".pending", output / ".committed"
    if source is None and resume_from is None:
        if prior.get("resume_from"):
            resume_from = Path(prior["resume_from"])
        elif prior.get("source"):
            source = Path(prior["source"])
    if profile == FIFTY_HZ:
        if physics != "newton" or source is not None:
            raise ValueError("50hz requires native Newton and never imports legacy weights")
        if imitation_mode not in (None, KEEPER_V1):
            raise ValueError("50hz requires the Keeper prior from the first rollout")
        if not prior and any((output / f"{SKILL_NAMES[s]}.pt").exists() for s in skills):
            raise ValueError("Unlabelled weight files in 50hz output. Choose an empty directory.")
    if profile in MIGRATION_PARENTS:
        if physics != "newton" or resume_from is None or source is not None:
            raise ValueError(f"{profile} requires native Newton and a frozen video_v1 parent supplied with --resume-from")
        if not prior:
            training_paths = {"run.json", "progress.json", "milestones", "tensorboard", "initialization"}
            if (output.is_relative_to(resume_from) or resume_from.is_relative_to(output)
                    or any(path.name in training_paths or path.suffix in (".pt", ".jsonl") for path in output.iterdir())):
                raise ValueError(f"The {profile} reward migration requires a separate output directory without training data")
    if profile == GRIP_V1 and (physics != "newton" or source is not None or resume_from is not None):
        raise ValueError("grip_v1 starts a new native Newton run and resumes from its own output directory")

    checkpoints = []
    for skill in skills:
        name = SKILL_NAMES[skill]
        path = output / f"{name}.pt"
        journal = committed / path.name
        if journal.is_file() or path.exists():
            metadata = _read_native(journal if journal.is_file() else path, skill)
            checkpoint = (path, metadata, True)
        else:
            if (output / f"{name}.jsonl").exists():
                raise FileNotFoundError(f"Missing native checkpoint for existing {name} metrics in {output}")
            if resume_from is not None:
                require_state = profile in MIGRATION_PARENTS or bool(soft_landing) or "soft_landing" in prior
                checkpoint = _read_source(resume_from, skill, resume_physics=physics, require_ppo_state=require_state)
            else:
                checkpoint = _read_source(source, skill) if source is not None else None
        checkpoints.append(checkpoint)

    payloads = [checkpoint[1] if checkpoint else None for checkpoint in checkpoints]
    if imitation_mode is None:
        if not prior and profile in GRIP_PROFILES:
            imitation_mode = default_grip_mode(profile)
        else:
            saved = prior or next((payload for payload in payloads if payload), {})
            imitation_mode = imitation_mode_from(saved)
    if (profile == FIFTY_HZ) != (imitation_mode == KEEPER_V1):
        raise ValueError("50hz and keeper_v1 must be used together")
    if profile in GRIP_PROFILES and imitation_mode not in (VIDEO_V1, KEEPER_V1):
        raise ValueError(f"{profile} does not support the legacy reference")
    imitation = imitation_identity(imitation_mode)
    if run_path.exists():
        imitation = verify_runtime_imitation_identity(prior, imitation, run_path)
    local = [checkpoint for checkpoint in checkpoints if checkpoint is not None and checkpoint[0].parent == output]
    if profile == FIFTY_HZ:
        if local and len(local) != len(skills):
            raise ValueError(f"Incomplete 50hz checkpoint generation in {output}")
        if prior and not local and (output / "progress.json").is_file():
            raise ValueError(f"Missing 50hz checkpoint generation in {output}")
    importing = profile == FIFTY_HZ and resume_from is not None and not local
    from shoumen.learning.soft_landing import resolve_landing

    landing = resolve_landing(soft_landing, prior, payloads, importing=importing)
    if landing and profile != FIFTY_HZ:
        raise ValueError("Soft landing requires 50hz Keeper and native Newton")
    transfer = prior.get("keeper_transfer") if local else None
    changing_curve = importing and goal_curve.CURVE_PROFILE == "goal180" and "curve_profile" not in payloads[0]
    changing_recovery = importing and goal_curve.CURVE_PROFILE == "legacy" and is_deploy_parent(payloads[0])
    transferring = changing_recovery or changing_curve
    if transferring:
        if agent_cfg is not None:
            raise ValueError("Use the saved PPO configuration for Keeper transfer")
        transfer = _keeper_transfer(resume_from, output, skills, checkpoints, imitation, reward_identity(profile),
                                    curve=changing_curve)
    else:
        if importing and prior.get("keeper_transfer"):
            raise ValueError("The Keeper transfer source changed before the first local checkpoint")
        # _read_source already required each frozen skill to match its manifest.
        # Only the import boundary may cross the reviewed DR-only revision.
        verify = verify_runtime_imitation_identity if importing else verify_imitation_identity
        for checkpoint in checkpoints:
            if checkpoint is not None:
                verify(checkpoint[1], imitation, checkpoint[0])

    migration = None
    if profile in MIGRATION_PARENTS:
        if local:
            if len(local) != len(skills):
                raise ValueError(f"Incomplete {profile} checkpoint generation in {output}")
            migration = saved_reward_identity(prior)["reward_migration"]
        else:
            migration = _reward_migration(resume_from, skills, checkpoints, imitation, profile)
    # Preserve the exact original three-skill hashes across local restarts
    # and same-curve imports. A fresh goal180 run has no eligible ancestor.
    parent_hashes = None
    if changing_curve:
        parent_hashes = {Path(k).stem: v for k, v in transfer["checkpoint_sha256"].items()}
    elif profile == FIFTY_HZ:
        parent_hashes = (prior or payloads[0] or {}).get("curve_parent_sha256")
    reward_metadata = reward_identity(profile, migration, curve_parent_sha256=parent_hashes)
    if run_path.exists():
        verify_reward_identity(prior, reward_metadata, run_path)
    for checkpoint in checkpoints:
        if checkpoint is not None and not transferring:
            expected = reward_identity(MIGRATION_PARENTS[profile]) if migration is not None and not local else reward_metadata
            verify_reward_identity(checkpoint[1], expected, checkpoint[0])
    identity = {**imitation, **reward_metadata}
    if landing:
        identity["soft_landing"] = landing
    # Validate the entire committed generation before publishing any of its files.
    for path in committed.glob("*.pt"):
        skill = SKILL_NAMES.index(path.stem)
        metadata = _read_native(path, skill)
        verify_imitation_identity(metadata, imitation, path)
        verify_reward_identity(metadata, reward_metadata, path)
        if metadata.get("soft_landing") != landing:
            raise ValueError(f"Soft-landing objective differs in journal at {path}")
    if total_updates is not None and any(payload and payload["updates"] > total_updates for payload in payloads):
        raise ValueError("Requested total updates is below an existing checkpoint")
    randomize, asset, fingerprint = _simulator_settings(payloads, nominal, urdf)
    from shoumen.sim import tracker_dr as dr
    # If startup stopped just after writing run.json, the imported weights
    # still carry the parent's preset. Only local weights must match this run.
    tracker_dr = dr.training_spec(tracker_dr, prior, [] if importing and prior else payloads, randomize, physics)
    if tracker_dr:
        identity["tracker_dr"] = tracker_dr
    if migration is not None and not local and (agent_cfg is not None
            or any(payload["randomize"] != randomize or payload["agent_cfg"]["num_steps_per_env"] != horizon
                   for payload in payloads)):
        raise ValueError(f"The {profile} reward migration requires the parent PPO settings, horizon and randomization")
    if milestone_every is None:
        milestone_every = prior.get("milestone_every", DEFAULT_SAVE_INTERVAL)
    if milestone_base is None:
        milestone_base = prior.get("milestone_base", 0)
    task_id = {"newton": NEWTON_BATCH_TASK_ID, "physx": PHYSX_BATCH_TASK_ID, "newton-legacy": GPU_TASK_ID}[physics]
    configs = _lane_configs(skills, checkpoints, agent_cfg, device, horizon, seed, skill_seeds, milestone_every, task_id,
                            reward_profile=profile)
    options = {
        **identity,
        "trainer": TRAINER, "rsl_rl_version": version("rsl_rl_lib"),
        "skills": [SKILL_NAMES[skill] for skill in skills], "num_envs": num_envs, "horizon": horizon,
        "randomize": randomize, "urdf": str(asset), "urdf_sha256": fingerprint,
        "milestone_base": milestone_base, "milestone_every": milestone_every, "total_updates": total_updates,
        "steps_per_skill": steps_per_skill, "checkpoint_interval": milestone_every,
        "source": str(source) if source is not None else None, "agent_cfgs": configs,
        "resume_from": str(resume_from) if resume_from is not None else None,
    }
    if transfer is not None:
        options["keeper_transfer"] = transfer
    if profile == GRIP_V2:
        from shoumen.learning.grip_v2 import reward_settings

        options["skill_settings"] = reward_settings()
    if physics != "newton-legacy":
        options["physics"] = physics
    if prior:
        changed = [key for key, value in options.items()
                   if key not in ("total_updates", "steps_per_skill", "checkpoint_interval") and prior.get(key) != value]
        if changed:
            raise ValueError(f"Settings differ from the existing RSL-RL run at {run_path}: {', '.join(changed)}")
    if pending.exists():
        shutil.rmtree(pending)
    if committed.exists():
        _publish_generation(output, committed, recover=True)
    for skill, checkpoint in zip(skills, checkpoints, strict=True):
        name = SKILL_NAMES[skill]
        if checkpoint is not None and checkpoint[0] == output / f"{name}.pt":
            metadata = checkpoint[1]
            if prior.get("checkpoint_interval"):
                discard_uncheckpointed_metrics(output / f"{name}.jsonl", metadata)
            if metadata["last_metric"] is not None:
                _reconcile_metrics(output / f"{name}.jsonl", metadata)
    _write_json(run_path, options)
    _sync_dir(output)

    if env_factory is None:
        if physics == "newton":
            from shoumen.tasks.goalkeeper_direct.config.t1.native_train_env import open_native_newton_task

            env_factory = open_native_newton_task
        else:
            from shoumen.tasks.goalkeeper_direct.config.t1.gpu_env import open_rsl_task

            env_factory = open_rsl_task
    environment_seed = _seed_for(tuple(
        (configs[SKILL_NAMES[skill]]["seed"], skill, metadata["updates"], metadata["sample_steps"])
        if metadata else (configs[SKILL_NAMES[skill]]["seed"], skill, 0, 0)
        for skill, metadata in zip(skills, payloads, strict=True)
    ))
    with ExitStack() as stack:
        mode_options = {"imitation_mode": imitation_mode} if imitation else {}
        if profile in GRIP_PROFILES:
            mode_options["reward_profile"] = profile
        if tracker_dr:
            mode_options["tracker_dr"] = tracker_dr
        env = stack.enter_context(env_factory(num_envs, skills=skills, seed=environment_seed,
                                              randomize=randomize, urdf=asset, device=str(device), **mode_options))
        core = getattr(env, "core", env)
        reset = env.reset()
        initial = _unpack_observations(reset[0] if isinstance(reset, tuple) else reset)
        if physics == "newton" and hasattr(getattr(env, "body", None), "dr"):
            start = {path.name: {"path": str(path), "sha256": reward_file_digest(path), "updates": meta["updates"]}
                     for path, meta, _ in filter(None, checkpoints)}
            dr.record(output, env, role="train", spec=tracker_dr, checkpoint=start or "scratch",
                      asset={"urdf": str(asset), "urdf_sha256": fingerprint},
                      seeds={"environment": environment_seed, "skills": {k: v["seed"] for k,v in configs.items()}},
                      generation=sum(m["updates"] for m in payloads if m))
        obs_dim = policy_observation_dim(identity)
        if initial.shape != (num_envs, obs_dim) or initial.device != device:
            raise ValueError(f"T1 observations must have shape [{num_envs}, {obs_dim}] on {device}")
        lanes = [
            _Lane.create(skill, configs[SKILL_NAMES[skill]], device, core.skill_slices[skill], initial,
                         getattr(env, "cfg", {"num_envs": num_envs}), output, checkpoint)
            for skill, checkpoint in zip(skills, checkpoints, strict=True)
        ]
        simulator = {**getattr(core, "versions", {}), "backend": physics}
        initial_lanes = [lane for lane, checkpoint in zip(lanes, checkpoints, strict=True)
                         if checkpoint is None or checkpoint[0] != output / f"{lane.name}.pt"]
        if importing:
            # The runner reloads the models after simulator setup. Never commit
            # a different checkpoint than the generation validated at startup.
            if transferring and transfer != _keeper_transfer(
                resume_from, output, skills, checkpoints, imitation, reward_metadata, curve=changing_curve
            ):
                raise ValueError("Keeper transfer source changed while loading PPO states")
            for lane, (path, parent, _) in zip(lanes, checkpoints, strict=True):
                new_landing = parent.get("soft_landing") != landing
                if (new_landing or transferring or parent.get("tracker_dr") != tracker_dr or parent["randomize"] != randomize
                        or parent["imitation_controller_sha256"] != imitation["imitation_controller_sha256"]):
                    # Do not publish the parent's last measurements under the new preset.
                    lane.last_metric = None
                    lane.origin = {
                        "kind": ("curve_transfer" if changing_curve else "soft_landing" if new_landing
                                 else "keeper_transfer" if changing_recovery else "tracker_resume"),
                        "checkpoint": str(path), "updates": lane.updates,
                        "reward_profile_sha256": parent["reward_profile_sha256"],
                        "tracker_dr": parent.get("tracker_dr"), "randomize": parent["randomize"],
                        "imitation_controller_sha256": parent["imitation_controller_sha256"],
                    }
        if migration is not None:
            for lane in initial_lanes:
                lane.origin = {
                    "kind": "reward_migration", "checkpoint": str(resume_from / f"{lane.name}.pt"),
                    "updates": lane.updates, "sample_steps": lane.sample_steps,
                    "restored": ["actor", "critic", "exploration", "optimizer", "policy_rng", "training_counters"],
                    "initialized": ["environment_rng", "episodes", "reward_state"],
                }
                lane.last_metric = None
        if initial_lanes:
            _commit_generation(output, initial_lanes, asset, fingerprint, randomize, simulator, identity)
        initial_video_milestone = bool(imitation) and all(lane.updates == 0 for lane in lanes)
        migration_milestone = migration is not None and all(lane.updates == migration["updates"] for lane in lanes)
        progress = _publish_round(output, lanes, options, total_updates, steps_per_skill=steps_per_skill,
                                  force_milestone=initial_video_milestone or migration_milestone)
        budget = dict(total_updates=total_updates, steps_per_skill=steps_per_skill)
        active = active_lanes(lanes, **budget)
        if not active:
            return progress

        publisher = viewer = None
        if physics == "newton-legacy" and hasattr(core, "view_publisher"):
            from shoumen.training_view import TrainingViewPublisher

            publisher = TrainingViewPublisher(output, asset)
            core.view_publisher = publisher
        if view_skill is not None and physics == "newton-legacy":
            from shoumen.training_view import open_training_view

            if publisher is None:
                raise RuntimeError("The selected environment cannot publish live poses")
            viewer = open_training_view(stack, output, view_skill)
        if physics != "newton-legacy" and view_skill not in (None, "all"):
            from shoumen.training_camera import follow_training_world

            selected = next(lane for lane in lanes if lane.name == view_skill)
            stack.enter_context(follow_training_world(env.sim, env.robot, selected.rows.start))
        start_updates = {lane.skill: lane.rsl_updates for lane in lanes}
        for lane in lanes:
            logger = lane.runner.logger
            lane.runner.add_git_repo_to_log(__file__)
            logger.init_logging_writer()
            if hasattr(logger.writer, "close"):
                stack.callback(logger.writer.close)
            stack.callback(logger.stop_logging_writer)

        sampler = _SharedRollout(env, lanes, initial, horizon, reward_profile=profile, soft_landing=bool(landing))
        stop_requested = stack.enter_context(stop_at_update_boundary())
        while active:
            if viewer is not None and viewer.poll() not in (None, 0):
                print(f"Isaac Sim viewer exited with status {viewer.returncode}. GPU training continues.", flush=True)
                viewer = None
            started = perf_counter()
            if publisher is not None:
                publisher.set_progress({lane.name: (lane.updates, lane.sample_steps) for lane in lanes})
            sim_seconds = sampler.collect(active)
            rollout_seconds = perf_counter() - started
            losses = {}
            for lane in active:
                telemetry = sampler.metrics[lane.skill]
                row = telemetry.summarize()
                ppo_started = perf_counter()
                loss = sampler.optimize(lane, row)
                ppo_seconds = perf_counter() - ppo_started
                losses[lane.skill] = loss
                lane.updates += 1
                lane.rsl_updates += 1
                lane.sample_steps += row["samples_this_update"]
                lane.rsl_sample_steps += row["samples_this_update"]
                lane.completed_episodes += row["completed_episodes"]
                row.update(
                    **lane.metadata(), **identity, trainer=TRAINER, skill=lane.name, skill_id=lane.skill, horizon=horizon,
                    environment_seed=environment_seed, randomize=randomize, value_loss=loss["value"],
                    policy_loss=loss["surrogate"], entropy=loss["entropy"], learning_rate=lane.algorithm.learning_rate,
                    loss=(loss["surrogate"] + lane.algorithm.value_loss_coef * loss["value"]
                          - lane.algorithm.entropy_coef * loss["entropy"]),
                    num_envs=telemetry.rewards.shape[1], total_num_envs=num_envs, collected_transitions=telemetry.rewards.numel(),
                    cumulative_completed_episodes=lane.completed_episodes, resumed_with_fresh_episode=lane.resumed,
                    sim_seconds=sim_seconds, ppo_seconds=ppo_seconds, rollout_seconds=rollout_seconds,
                    wall_time_unix=time(),
                )
                if lane.algorithm.symmetry:
                    row["symmetry_loss"] = loss["symmetry"]
                    row["loss"] += lane.algorithm.symmetry.mirror_loss_coeff * loss["symmetry"]
                lane.last_metric, lane.resumed = row, False
            update_seconds = perf_counter() - started
            for lane in active:
                row = lane.last_metric
                row.update(update_seconds=update_seconds, samples_per_second=row["samples_this_update"] / update_seconds)
                _append_metric(output / f"{lane.name}.jsonl", row)
            following = active_lanes(lanes, **budget)
            for lane in active:
                telemetry = sampler.metrics[lane.skill]
                done = telemetry.terminated | telemetry.truncated
                logger = lane.runner.logger
                logger.rewbuffer.extend(telemetry.info["episode_return"][done][-100:].tolist())
                logger.lenbuffer.extend(telemetry.info["episode_length"][done][-100:].tolist())
                start = start_updates[lane.skill]
                if steps_per_skill is not None:
                    pending_steps = max(0, steps_per_skill - lane.sample_steps)
                    future_updates = math.ceil(pending_steps / lane.last_metric["samples_this_update"])
                    remaining_updates = lane.rsl_updates - start + future_updates
                else:
                    remaining_updates = lane.rsl_updates - start + total_updates - lane.updates
                _log_update(lane, lane.last_metric, losses[lane.skill], start, remaining_updates)
                print(f"{lane.name}: {lane.sample_steps:,} cumulative control samples", flush=True)
            stopping = stop_requested()
            if stopping or not following or scheduled_save(active, milestone_base, milestone_every):
                _commit_generation(output, lanes, asset, fingerprint, randomize, simulator, identity, metrics_logged=True)
                progress = _publish_round(output, lanes, options, total_updates, steps_per_skill=steps_per_skill,
                                          force_milestone=True)
                print(f"Checkpoint saved to {output} at {[(lane.name, lane.updates) for lane in lanes]}", flush=True)
            if stopping:
                break
            active = following
        return progress


def train_rsl_gpu(skills=TRAINABLE_SKILLS, *, output=DEFAULT_OUTPUT, source=None, resume_from=None,
                  total_updates=None, steps_per_skill=None,
                  num_envs=4096, horizon=40, device="cuda:0", seed=None, nominal=None, urdf=None,
                  milestone_base=None, milestone_every=None, env_factory=None, view_skill=None, agent_cfg=None,
                  physics="newton", imitation_mode=KEEPER_V1, skill_seeds=None, reward_profile=FIFTY_HZ, tracker_dr=None,
                  soft_landing=None):
    """Train independent official PPO agents over one CUDA control clock."""
    skills = tuple(skills)
    if not skills or len(skills) != len(set(skills)) or any(skill not in TRAINABLE_SKILLS for skill in skills):
        raise ValueError("Choose one or more distinct moving skills")
    if view_skill not in (None, "all", *(SKILL_NAMES[skill] for skill in skills)):
        raise ValueError("Choose a viewer skill included in the training run")
    total_updates, steps_per_skill = resolve_target(total_updates, steps_per_skill)
    if horizon < 1 or (milestone_every is not None and milestone_every < 1) or num_envs < len(skills):
        raise ValueError("Use positive horizon and milestone interval, with an environment per skill")
    if (seed is not None and seed < 0) or (milestone_base is not None and milestone_base < 0):
        raise ValueError("Seed and milestone base must be non-negative")
    if skill_seeds is not None and (seed is not None or set(skill_seeds) != set(skills)
                                    or any(type(value) is not int or value < 0 for value in skill_seeds.values())):
        raise ValueError("Provide one non-negative integer seed per selected skill or one common seed")
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Batched T1 training requires a CUDA device")
    if device.index is None:
        device = torch.device("cuda:0")
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    output = Path(output).expanduser().resolve()
    source = Path(source).expanduser().resolve() if source is not None else None
    resume_from = Path(resume_from).expanduser().resolve() if resume_from is not None else None
    if source is not None and resume_from is not None:
        raise ValueError("Choose either --input or --resume-from")
    if output in (source, resume_from):
        raise ValueError("Import the frozen checkpoint into a separate RSL-RL run")
    if resume_from is not None and reward_profile in MIGRATION_PARENTS:
        parent = resume_from.parent.parent if resume_from.parent.name == "milestones" else resume_from
        if output.is_relative_to(parent) or parent.is_relative_to(output):
            raise ValueError("Migrate rewards outside the parent training directory")
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        for name in (".gpu.lock", *(f".{SKILL_NAMES[skill]}.lock" for skill in skills)):
            lock = locks.enter_context((output / name).open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another trainer owns {name} in {output}") from exc
        if (reward_profile == FIFTY_HZ and physics == "newton" and tracker_dr is None and not nominal
                and source is None and resume_from is None and not (output / "run.json").is_file()):
            from shoumen.sim import tracker_dr as dr

            tracker_dr = dr.request(dr.DEFAULT_PRESET)
        return _train_locked(
            skills, output, source, resume_from=resume_from, total_updates=total_updates,
            steps_per_skill=steps_per_skill, num_envs=num_envs, horizon=horizon, device=device,
            seed=seed, skill_seeds=skill_seeds, nominal=nominal, urdf=urdf,
            milestone_base=milestone_base, milestone_every=milestone_every,
            env_factory=env_factory, view_skill=view_skill, agent_cfg=agent_cfg, physics=physics,
            imitation_mode=imitation_mode, reward_profile=reward_profile, tracker_dr=tracker_dr,
            soft_landing=soft_landing,
        )
