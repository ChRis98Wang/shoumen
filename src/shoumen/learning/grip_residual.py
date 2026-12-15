"""Opt-in, phase-specific adjustments to three immutable 438-D Grip V2 actors."""

from hashlib import file_digest
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Normal

from shoumen.learning.bezier_reward import ACTION_STEPS, KEY_STEPS
from shoumen.learning.front_pair import ALIGNMENT_TOLERANCE_M, GAP_TOLERANCE_M
from shoumen.learning.grip_v2 import GRIP
from shoumen.learning.motion import SIDESTEP, SKILL_NAMES
from shoumen.learning.policy import _sample_normal, _squashed_log_prob
from shoumen.learning.reward_profiles import GRIP_V2

FORMAT = "shoumen-grip-residual-v1"
FRONT_SCALE, RECOVER_SCALE = 0.12, 0.35


def residual_identity(env):
    if env.cfg.reward_profile != GRIP_V2 or len(env.low_level_actors) != 3:
        raise ValueError("Residuals require the three frozen Grip V2 actors")
    with Path(__file__).open("rb") as stream:
        source = file_digest(stream, "sha256").hexdigest()
    return {
        "protocol": FORMAT, "source_sha256": source, "observation_dim": 438,
        "frozen_sha256": {s: env.low_level_metadata[s]["sha256"] for s in SKILL_NAMES[1:]},
        "heads": [6, 12], "scales": [FRONT_SCALE, RECOVER_SCALE], "hidden": [128, 64],
    }


def features(obs, skill_code):
    """Keep the tracker input unchanged. Give the residual centimetre-scale contrast."""
    return torch.cat((obs[:, :436], (obs[:, 436:] - 0.25) / 0.05, skill_code), dim=1)


def _encoder():
    return nn.Sequential(nn.Linear(441, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU())


class GripResidual(nn.Module):
    """Two disjoint output heads; pre-recovery likelihood ignores all rear joints."""

    obs_dim = 441
    action_dim = continuous_action_dim = 12
    skill_head = None

    def __init__(self):
        super().__init__()
        self.actor = _encoder()
        self.mean = nn.ModuleList([nn.Linear(64, 6), nn.Linear(64, 12)])
        self.log_std = nn.Parameter(torch.full((18,), -1.5))
        self.critic = nn.Sequential(_encoder(), nn.Linear(64, 1))
        for head in self.mean:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def _means(self, obs):
        hidden = self.actor(obs)
        grip = nn.functional.pad(self.mean[0](hidden), (0, 6))
        return torch.where(obs[:, 15:16] >= 1, self.mean[1](hidden), grip)

    def _normal(self, obs):
        sigma = self.log_std.clamp(-5, 0).exp()
        grip = nn.functional.pad(sigma[:6], (0, 6), value=1.)
        std = torch.where(obs[:, 15:16] >= 1, sigma[6:], grip)
        return Normal(self._means(obs), std, validate_args=False)

    @staticmethod
    def _logp(dist, latent, obs):
        front_dist = Normal(dist.loc[:, :6], dist.scale[:, :6], validate_args=False)
        return torch.where(obs[:, 15] >= 1, _squashed_log_prob(dist, latent),
                           _squashed_log_prob(front_dist, latent[:, :6]))

    @staticmethod
    def combine(base, obs, residual):
        recovery = obs[:, 15:16] >= 1
        front = nn.functional.pad(residual[:, :6], (0, 6))
        delta = torch.where(recovery, RECOVER_SCALE * residual, FRONT_SCALE * front)
        return (base + delta).clamp(-1., 1.)

    def forward(self, base, obs):
        return self.combine(base, obs, self._means(obs).tanh())

    @torch.no_grad()
    def sample(self, obs, generator, deterministic=False):
        dist = self._normal(obs)
        latent = dist.loc if deterministic else _sample_normal(dist, generator)
        latent = torch.where(obs[:, 15:16] >= 1, latent, nn.functional.pad(latent[:, :6], (0, 6)))
        return latent.tanh(), self._logp(dist, latent, obs), self.critic(obs).squeeze(-1), latent

    def evaluate_actions(self, obs, actions, pre_tanh, generator=None):
        dist = self._normal(obs)
        sample = _sample_normal(dist, generator) if generator is not None else dist.rsample()
        return self._logp(dist, pre_tanh, obs), -self._logp(dist, sample, obs), self.critic(obs).squeeze(-1)


class _CorrectedTracker(nn.Module):
    def __init__(self, tracker, residual, skill_code):
        super().__init__()
        self.tracker = tracker
        self.residual = residual
        self.register_buffer("skill_code", skill_code)

    def forward(self, obs):
        encoded = features(obs, self.skill_code.expand(obs.shape[0], -1))
        return self.residual(self.tracker(obs), encoded)


def load_residual(env, checkpoint_path):
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if saved.get("identity") != residual_identity(env):
        raise ValueError("Residual checkpoint and frozen Grip V2/source fingerprints differ")
    model = GripResidual().to(env.device)
    model.load_state_dict(saved["residual"])
    if not all(p.isfinite().all().item() for p in model.parameters()):
        raise ValueError("Non-finite Grip residual weights")
    return model, saved


def install_residual(env, checkpoint_path):
    """Install once after gym.make; the high-level run must bind the residual file hash."""
    if any(isinstance(actor, _CorrectedTracker) for actor in env.low_level_actors):
        raise ValueError("A Grip residual is already installed")
    model, _ = load_residual(env, checkpoint_path)
    codes = torch.eye(3, device=env.device)
    actors = nn.ModuleList(_CorrectedTracker(base, model, codes[i])
                           for i, base in enumerate(env.low_level_actors))
    env.low_level_actors = actors.eval().requires_grad_(False)
    return env.low_level_actors


def paired_commands(n, generator):
    """Three widths for every common skill/curve. Use nominal dynamics for matching."""
    if n < 9 or n % 9:
        raise ValueError("num_envs must be a positive multiple of nine")
    device = generator.device
    action = torch.empty((n, 14), device=device)
    action[:, 0] = torch.arange(1, 4, device=device).repeat_interleave(n // 3)
    curves = torch.rand((n // 3, 12), device=device, generator=generator) * 2 - 1
    action[:, 1:13] = curves.repeat_interleave(3, dim=0)
    action[:, 13] = torch.arange(-1, 2, device=device).repeat(n // 3)
    return action


def aligned_pair(info, key):
    tolerance = torch.where(key == KEY_STEPS[SIDESTEP], .09, ALIGNMENT_TOLERANCE_M)
    return (info["pair_gap_signed_lateral_m"] > 0) & (info["pair_gap_misalignment_m"] <= tolerance)


def reward(info, key, residual, failed):
    age = info["grip_age"]
    hit = ((age == key) & aligned_pair(info, key)).float()
    gap = (1 + (info["pair_gap_error_m"] / .02).square()).reciprocal()
    midpoint = (1 + (info["tracking_error_m"] / .10).square()).reciprocal()
    motion = (.6 * midpoint + (1 + 2 * hit) * gap + .4 * info["pair_gap_total"])
    stable = info["recovered"] & info["grip_facing"]
    recovery = .4 * info["grip_landing"] + .6 * info["grip_stance"] + stable.float()
    score = torch.where(age > ACTION_STEPS, recovery, motion * (age > 0))
    return score - .02 * residual.square().mean(1) - 3 * failed, stable


@torch.no_grad()
def collect(env, model, generator, recovery_steps, seed, *, deterministic=False, baseline=False):
    """One synchronized rollout, from preparation to landing. Never splice reset states."""
    from shoumen.sim.gpu_physics import T1GPUStep

    n, device = env.num_envs, env.device
    if recovery_steps < 1 or recovery_steps + GRIP.preparation_steps + ACTION_STEPS >= 300:
        raise ValueError("Choose a recovery window within the low-level episode")
    env.reset(seed=seed)
    env.reset_ball(torch.arange(n, device=device))
    command = paired_commands(n, generator)
    env._submit(command)
    core = env.core
    key = torch.tensor(KEY_STEPS, device=device)[core.skill_ids]
    codes = torch.eye(3, device=device)[core.skill_ids - 1]
    alive = torch.ones(n, dtype=torch.bool, device=device)
    reached = torch.zeros_like(alive)
    pair_hit = torch.zeros_like(alive)
    gap_error = torch.zeros(n, device=device)
    midpoint_error = torch.zeros_like(gap_error)
    streak = torch.zeros_like(key)
    rows = []
    invalid = torch.zeros_like(alive)
    for _ in range(GRIP.preparation_steps + ACTION_STEPS + recovery_steps):
        obs = core._observation()
        encoded = features(obs, codes)
        residual, logp, value, latent = model.sample(encoded, generator, deterministic)
        # Skill-contiguous rows avoid a GPU synchronization for each boolean gather.
        base = torch.cat([actor(x) for actor, x in zip(env.low_level_actors, obs.chunk(3))])
        action = base if baseline else model.combine(base, encoded, residual)
        control = core.begin_control(action.masked_fill(~alive[:, None], 0))
        # Match the native skill evaluator. A transient collision can end before
        # the last tick of this 33/34 ms window. Support uses the final tick.
        collision = torch.zeros_like(alive)
        airborne = torch.zeros_like(alive)
        for _ in range(control.substeps):
            torque = env.step_physics(control.filtered, ticks=1)
            contacts = env.body.contacts()
            collision |= contacts.self_contact
            airborne |= ~(contacts.loaded.any(1) | contacts.nonfoot_ground)
        env._ticks += control.substeps
        window = T1GPUStep(env.body.feedback(), torque, contacts.loaded, collision, airborne)
        _, failed, _, info = core.finish_control(control, window)
        invalid |= info["simulation_invalid"]
        score, stable = reward(info, key, residual, failed)
        rows.append((encoded, residual, latent, logp, value, score * alive, alive))
        alive = alive & ~failed
        at_key = alive & (info["grip_age"] == key)
        reached |= at_key
        pair_hit |= at_key & aligned_pair(info, key) & (info["pair_gap_error_m"] <= GAP_TOLERANCE_M)
        gap_error = torch.where(at_key, info["pair_gap_error_m"].abs(), gap_error)
        midpoint_error = torch.where(at_key, info["tracking_error_m"], midpoint_error)
        streak = torch.where(alive & stable & (info["grip_age"] > ACTION_STEPS), streak + 1, 0)
    if invalid.any():
        raise FloatingPointError("Invalid Newton transition; rejecting the rollout")
    # All per-lane diagnostics transferred together after the rollout.
    diagnostics = torch.stack((reached, gap_error, midpoint_error, alive, streak >= 30, pair_hit), dim=1).cpu()
    metrics = {"failed": int((diagnostics[:, 3] == 0).sum()), "stable_last_second":
               int(diagnostics[:, 4].sum()) if recovery_steps >= 30 else None, "groups": {}}
    for skill, group in zip(SKILL_NAMES[1:], diagnostics.chunk(3)):
        for index, width in enumerate((20, 25, 30)):
            subset = group[index::3]
            measured = subset[subset[:, 0] > 0]
            metrics["groups"][f"{skill}_{width}"] = {
                "count": len(subset), "reached": len(measured), "pair_hit": int(subset[:, 5].sum()),
                "gap_mae_m": measured[:, 1].mean().item() if len(measured) else None,
                "midpoint_mae_m": measured[:, 2].mean().item() if len(measured) else None,
                "stable": int(subset[:, 4].sum()) if recovery_steps >= 30 else None,
            }
    return tuple(torch.stack(field) for field in zip(*rows)), metrics


def update(model, optimizer, rollout, cfg, generator):
    from shoumen.learning.policy import compute_gae, ppo_update

    obs, action, latent, logp, value, score, valid = rollout
    # Failure and finite horizon both end the residual task; no return after death.
    done = ~valid.roll(-1, 0)
    done[-1] = True
    advantage, target = compute_gae(score, value, value.roll(-1, 0), done,
                                    torch.zeros_like(done), cfg.gamma, cfg.gae_lambda)
    stats = ppo_update(model, optimizer, obs[valid], action[valid], logp[valid], value[valid],
                       advantage[valid], target[valid], cfg, pre_tanh=latent[valid], generator=generator)
    return dict(stats, valid_steps=int(valid.sum()), recovery_steps=int((valid & (obs[..., 15] >= 1)).sum()))
