"""A wait decision or one skill with its own launch delay, curve and grip."""

import torch
from torch import Tensor, nn
from torch.distributions import Categorical, Normal

from shoumen.learning.planner import INTERCEPT_VALID, LAST_SKILL
from shoumen.learning.policy import _mlp, _sample_normal, _squashed_log_prob


def _choose(distribution: Categorical, generator, deterministic: bool) -> Tensor:
    if deterministic:
        return distribution.logits.argmax(-1)
    p = distribution.probs
    return torch.multinomial(p.reshape(-1, p.shape[-1]), 1, generator=generator).reshape(p.shape[:-1])


def _branch(values: Tensor, skill: Tensor) -> Tensor:
    # Wait uses a placeholder branch. Neither its command nor its density is used.
    index = (skill - 1).clamp_min(0)[..., None, None].expand(*skill.shape, 1, values.shape[-1])
    return values.gather(-2, index).squeeze(-2)


class InterceptPolicy(nn.Module):
    """Feed-forward actor and separate critic for simulation or sensor observations."""

    action_dim = 15
    continuous_action_dim = 13

    def __init__(self, obs_dim: int = 214):
        super().__init__()
        if obs_dim not in (205, 214):
            raise ValueError("Expected 214 teacher or 205 student inputs")
        self.obs_dim = obs_dim
        self.actor = _mlp(obs_dim, (256, 128))
        self.critic = nn.Sequential(_mlp(obs_dim, (256, 128)), nn.Linear(128, 1))
        self.skill_head = nn.Linear(128, 4)
        self.delay_head = nn.Linear(128, 3 * 3)
        self.mean = nn.Linear(128, 3 * 13)
        self.log_std = nn.Parameter(torch.full((3, 13), -0.5))
        self.prediction_head = nn.Linear(128, 5 * 3)
        for head in (self.skill_head, self.delay_head, self.mean):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    @staticmethod
    def eligible(obs: Tensor) -> Tensor:
        return (obs[..., INTERCEPT_VALID] > 0.5) & (obs[..., LAST_SKILL] > 0.5)

    def value(self, obs: Tensor) -> Tensor:
        return self.critic(obs).squeeze(-1)

    def heads(self, obs: Tensor):
        """Unmasked parameters for all branches, also used for distillation."""
        features = self.actor(obs)
        skill = self.skill_head(features)
        delay = self.delay_head(features).unflatten(-1, (3, 3))
        mean = self.mean(features).unflatten(-1, (3, 13))
        log_std = self.log_std.clamp(-5, 2).expand_as(mean)
        predictions = self.prediction_head(features).unflatten(-1, (5, 3))
        return skill, delay, mean, log_std, predictions

    def _distributions(self, obs: Tensor):
        skill, delay, mean, log_std, predictions = self.heads(obs)
        active = skill[..., 1:].masked_fill(~self.eligible(obs).unsqueeze(-1), -torch.inf)
        skills = Categorical(logits=torch.cat((skill[..., :1], active), -1), validate_args=False)
        return skills, delay, mean, log_std.exp(), predictions

    @staticmethod
    def _command(skill, delay_logits, mean, std):
        delay = Categorical(logits=_branch(delay_logits, skill), validate_args=False)
        continuous = Normal(_branch(mean, skill), _branch(std, skill), validate_args=False)
        return delay, continuous

    @staticmethod
    def _log_prob(skills, skill, delay, offset, continuous, latent):
        wait = skill == 0
        conditional = delay.log_prob(offset.masked_fill(wait, 0))
        conditional = conditional + _squashed_log_prob(continuous, latent.masked_fill(wait[..., None], 0.))
        return skills.log_prob(skill) + conditional.masked_fill(wait, 0.)

    @torch.no_grad()
    def act_with_latent(self, obs: Tensor, generator=None, deterministic: bool = False):
        skills, delay_logits, mean, std, _ = self._distributions(obs)
        skill = _choose(skills, generator, deterministic)
        delay, continuous = self._command(skill, delay_logits, mean, std)
        offset = _choose(delay, generator, deterministic).masked_fill(skill == 0, 0)
        latent = continuous.mean if deterministic else _sample_normal(continuous, generator)
        latent = latent.masked_fill((skill == 0).unsqueeze(-1), 0.)
        action = torch.cat((skill[..., None].to(obs.dtype), latent.tanh(), offset[..., None].to(obs.dtype)), -1)
        log_prob = self._log_prob(skills, skill, delay, offset, continuous, latent)
        return action, log_prob, self.value(obs), latent

    def act(self, obs: Tensor, deterministic: bool = False, *, generator=None):
        return self.act_with_latent(obs, generator=generator, deterministic=deterministic)[:3]

    def evaluate_actions(self, obs: Tensor, actions: Tensor, pre_tanh: Tensor, generator=None):
        skills, delay_logits, mean, std, predictions = self._distributions(obs)
        skill, offset = actions[..., 0].long(), actions[..., -1].long()
        delay, continuous = self._command(skill, delay_logits, mean, std)
        log_prob = self._log_prob(skills, skill, delay, offset, continuous, pre_tanh)

        # H(skill) + E_skill[H(delay | skill) + H(tanh(command) | skill)].
        # Draw an independent reparameterized entropy sample for every non-wait branch.
        delays = Categorical(logits=delay_logits, validate_args=False)
        commands = Normal(mean, std, validate_args=False)
        sample = _sample_normal(commands, generator)
        conditional = delays.entropy() - _squashed_log_prob(commands, sample)
        entropy = skills.entropy() + (skills.probs[..., 1:] * conditional).sum(-1)
        return log_prob, entropy, self.value(obs), predictions
