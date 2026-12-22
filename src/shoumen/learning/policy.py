"""PyTorch policies and PPO for the two goalkeeper training stages."""

import math

import torch
from torch import Tensor, nn
from torch.distributions import Categorical, Normal
from torch.nn import functional as F

from shoumen.tasks.goalkeeper_direct.config.t1.agents.shoumen_ppo_cfg import PpoConfig


_CONTINUOUS_ACTION_DIM = 12
_SKILL_COUNT = 4


def _mlp(input_dim: int, widths: tuple[int, ...]) -> nn.Sequential:
    layers = []
    for width in widths:
        layers.extend((nn.Linear(input_dim, width), nn.ELU()))
        input_dim = width
    return nn.Sequential(*layers)


def _squashed_log_prob(distribution: Normal, latent: Tensor) -> Tensor:
    # log(1 - tanh(z)^2) evaluated without subtracting numbers close to one.
    log_jacobian = 2 * (math.log(2) - latent - F.softplus(-2 * latent))
    return (distribution.log_prob(latent) - log_jacobian).sum(dim=-1)


def _sample_normal(distribution: Normal, generator: torch.Generator) -> Tensor:
    noise = torch.randn(
        distribution.mean.shape, device=distribution.mean.device,
        dtype=distribution.mean.dtype, generator=generator,
    )
    return distribution.mean + distribution.stddev * noise


class Policy(nn.Module):
    """Separate actor and critic with batched observations and actions."""

    # In a conditional planner, the continuous command exists only for a
    # nonzero skill. The original planner and motor policies remain joint.
    conditional_command = False

    def __init__(
        self,
        obs_dim: int,
        planner: bool = False,
        allowed_skills: tuple[int, ...] = (0, 1, 2, 3),
        *,
        continuous_action_dim: int = _CONTINUOUS_ACTION_DIM,
    ) -> None:
        super().__init__()
        if obs_dim < 1:
            raise ValueError("obs_dim must be positive")
        if continuous_action_dim < 1:
            raise ValueError("continuous_action_dim must be positive")
        self.obs_dim = obs_dim
        self.planner = planner
        self.continuous_action_dim = continuous_action_dim
        self.action_dim = continuous_action_dim + int(planner)
        self.allowed_skills = tuple(allowed_skills)
        if planner and (
            not self.allowed_skills
            or any(skill not in range(_SKILL_COUNT) for skill in self.allowed_skills)
        ):
            raise ValueError("allowed_skills must be a non-empty selection of skill IDs 0–3")
        # Keep masks with the module device while allowing checkpoint weights to
        # be reused with a different mask supplied by the evaluator.
        self.register_buffer(
            "_skill_mask",
            torch.tensor([skill in self.allowed_skills for skill in range(_SKILL_COUNT)]),
            persistent=False,
        )
        widths = (256, 128) if planner else (512, 256, 128)
        self.actor = _mlp(obs_dim, widths)
        self.critic = nn.Sequential(_mlp(obs_dim, widths), nn.Linear(widths[-1], 1))
        self.mean = nn.Linear(widths[-1], continuous_action_dim)
        self.skill_head = nn.Linear(widths[-1], _SKILL_COUNT) if planner else None
        # The paper does not specify exploration scales. The initial scale and
        # forward bounds here are local defaults in normalized action space.
        self.log_std = nn.Parameter(torch.full((continuous_action_dim,), -0.5))
        nn.init.orthogonal_(self.mean.weight, gain=0.01)
        nn.init.zeros_(self.mean.bias)
        if self.skill_head is not None:
            nn.init.orthogonal_(self.skill_head.weight, gain=0.01)
            nn.init.zeros_(self.skill_head.bias)

    def value(self, obs: Tensor) -> Tensor:
        return self.critic(obs).squeeze(-1)

    def _available_skills(self, obs: Tensor) -> Tensor:
        return self._skill_mask

    def _distributions(self, obs: Tensor) -> tuple[Normal, Categorical | None]:
        features = self.actor(obs)
        # CUDA PPO checks finite rollouts and losses without synchronizing inside each distribution.
        validate = False if obs.is_cuda else None
        continuous = Normal(self.mean(features), self.log_std.clamp(-5, 2).exp(), validate_args=validate)
        if self.skill_head is None:
            return continuous, None
        logits = self.skill_head(features).masked_fill(~self._available_skills(obs), -torch.inf)
        return continuous, Categorical(logits=logits, validate_args=validate)

    @torch.no_grad()
    def act_with_latent(
        self, obs: Tensor, deterministic: bool = False, *, generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return action, joint log probability, value, and pre-tanh action."""
        continuous, categorical = self._distributions(obs)
        if deterministic:
            latent = continuous.mean
        elif generator is None:
            latent = continuous.sample()
        else:
            latent = _sample_normal(continuous, generator)
        action = latent.tanh()
        log_prob = _squashed_log_prob(continuous, latent)
        if categorical is not None:
            if deterministic:
                skill = categorical.logits.argmax(dim=-1)
            elif generator is None:
                skill = categorical.sample()
            else:
                probabilities = categorical.probs
                skill = torch.multinomial(
                    probabilities.reshape(-1, probabilities.shape[-1]),
                    1, generator=generator,
                ).reshape(probabilities.shape[:-1])
            if self.conditional_command:
                action = action.masked_fill((skill == 0).unsqueeze(-1), 0.)
                log_prob = log_prob.masked_fill(skill == 0, 0.)
            action = torch.cat((skill.unsqueeze(-1).to(action.dtype), action), dim=-1)
            log_prob = log_prob + categorical.log_prob(skill)
        return action, log_prob, self.value(obs), latent

    def act(self, obs: Tensor, deterministic: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        """Return normalized actions, joint log probabilities, and values."""
        action, log_prob, value, _ = self.act_with_latent(obs, deterministic)
        return action, log_prob, value

    def evaluate_actions(
        self, obs: Tensor, actions: Tensor, pre_tanh: Tensor | None = None,
        *, generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return joint log probability, entropy estimate, and value."""
        continuous, categorical = self._distributions(obs)
        if pre_tanh is None:
            bounded = actions[..., -self.continuous_action_dim:]
            epsilon = torch.finfo(bounded.dtype).eps
            pre_tanh = torch.atanh(bounded.clamp(-1 + epsilon, 1 - epsilon))
        log_prob = _squashed_log_prob(continuous, pre_tanh)
        # Draw from the current policy to estimate its transformed entropy.
        entropy_sample = continuous.rsample() if generator is None else _sample_normal(continuous, generator)
        entropy = -_squashed_log_prob(continuous, entropy_sample)
        if categorical is not None:
            if self.conditional_command:
                log_prob = log_prob.masked_fill(actions[..., 0] == 0, 0.)
                entropy = (1. - categorical.probs[..., 0]) * entropy
            log_prob = log_prob + categorical.log_prob(actions[..., 0].long())
            entropy = entropy + categorical.entropy()
        return log_prob, entropy, self.value(obs)


def _check_finite(name: str, *tensors: Tensor) -> None:
    checks = torch.stack([tensor.isfinite().all() for tensor in tensors])
    if not bool(checks.all()):
        raise FloatingPointError(f"Non-finite {name}")


@torch.no_grad()
def compute_gae(
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[Tensor, Tensor]:
    """Compute GAE from [time, env] tensors of consecutive transitions.

    next_values contains V of each successor before any autoreset, including
    the final observation on a time limit. A true terminal overrides a time
    limit when both flags are set. Both flags break the advantage trace.
    """
    shape = rewards.shape
    if rewards.ndim != 2 or not rewards.numel() or any(
        tensor.shape != shape for tensor in (values, next_values, terminated, truncated)
    ):
        raise ValueError("GAE expects equally shaped non-empty [time, env] tensors")
    if not 0 <= gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must lie in [0, 1]")
    terminated = terminated.bool()
    last = terminated | truncated.bool()
    bootstrap = torch.where(terminated, 0, next_values)
    _check_finite("GAE inputs", rewards, values, bootstrap)
    deltas = rewards + gamma * bootstrap - values
    advantages = torch.empty_like(deltas)
    trace = torch.zeros_like(deltas[-1])
    for step in range(shape[0] - 1, -1, -1):
        trace = deltas[step] + gamma * gae_lambda * torch.where(last[step], 0, trace)
        advantages[step] = trace
    returns = advantages + values
    _check_finite("advantages or returns", advantages, returns)
    return advantages, returns


def ppo_update(
    policy: Policy,
    optimizer: torch.optim.Optimizer,
    obs: Tensor,
    actions: Tensor,
    old_log_probs: Tensor,
    old_values: Tensor,
    advantages: Tensor,
    returns: Tensor,
    config: PpoConfig | None = None,
    *,
    pre_tanh: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    """Optimize flattened rollout data, shuffling samples before each epoch.

    Provide the latents from act_with_latent to recover the exact likelihood
    even if the normalized action has rounded to -1 or 1.
    """
    config = PpoConfig() if config is None else config
    if config.epochs < 1 or config.minibatches < 1:
        raise ValueError("epochs and minibatches must be positive")
    if config.clip <= 0 or config.max_grad_norm <= 0:
        raise ValueError("clip and max_grad_norm must be positive")
    batch_size = obs.shape[0]
    if not batch_size or obs.shape != (batch_size, policy.obs_dim):
        raise ValueError("obs must have shape [samples, obs_dim]")
    action_dim = policy.action_dim
    if actions.shape != (batch_size, action_dim):
        raise ValueError(f"actions must have shape [samples, {action_dim}]")
    scalars = (old_log_probs, old_values, advantages, returns)
    if any(tensor.shape != (batch_size,) for tensor in scalars):
        raise ValueError("old_log_probs, old_values, advantages and returns must be [samples]")
    if pre_tanh is not None and pre_tanh.shape != (batch_size, policy.continuous_action_dim):
        raise ValueError(f"pre_tanh must have shape [samples, {policy.continuous_action_dim}]")
    data = (obs, actions, *scalars)
    _check_finite("PPO rollout data", *data, *((pre_tanh,) if pre_tanh is not None else ()))
    obs, actions, old_log_probs, old_values, advantages, returns = (
        tensor.detach() for tensor in data
    )
    if pre_tanh is not None:
        pre_tanh = pre_tanh.detach()
    advantages = (advantages - advantages.mean()) / advantages.std(unbiased=False).clamp_min(1e-8)

    actor_parameters = [*policy.actor.parameters(), *policy.mean.parameters(), policy.log_std]
    if policy.skill_head is not None:
        actor_parameters.extend(policy.skill_head.parameters())
    critic_parameters = list(policy.critic.parameters())
    auxiliary = getattr(policy, "ppo_auxiliary_loss", None)
    totals = obs.new_zeros(6)
    if auxiliary is not None:
        auxiliary_total = obs.new_zeros(())
    minibatches = min(config.minibatches, batch_size)

    for _ in range(config.epochs):
        samples = torch.randperm(batch_size, device=obs.device, generator=generator)
        for batch in samples.tensor_split(minibatches):
            latents = pre_tanh[batch] if pre_tanh is not None else None
            log_prob, entropy, value = policy.evaluate_actions(
                obs[batch], actions[batch], latents, generator=generator,
            )
            log_ratio = log_prob - old_log_probs[batch]
            ratio = log_ratio.exp()
            gain = ratio * advantages[batch]
            clipped_gain = ratio.clamp(1 - config.clip, 1 + config.clip) * advantages[batch]
            policy_loss = -torch.minimum(gain, clipped_gain).mean()

            target = returns[batch]
            squared_error = (value - target).square()
            if config.value_clip is not None:
                previous = old_values[batch]
                clipped_value = previous + (value - previous).clamp(-config.value_clip, config.value_clip)
                squared_error = torch.maximum(squared_error, (clipped_value - target).square())
            value_loss = squared_error.mean() * 0.5
            mean_entropy = entropy.mean()
            loss = policy_loss + config.value_coef * value_loss - config.entropy * mean_entropy
            if auxiliary is not None:
                extra = auxiliary(policy, obs[batch], actions[batch])
                loss = loss + extra
                auxiliary_total.add_(extra.detach() * batch.numel())
            _check_finite("PPO predictions, probability ratios or loss", log_prob, ratio, loss)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(actor_parameters, config.max_grad_norm, error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(critic_parameters, config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1) - log_ratio).mean()
                clip_fraction = ((ratio - 1).abs() > config.clip).float().mean()
                stats = torch.stack((loss, policy_loss, value_loss, mean_entropy, approx_kl, clip_fraction))
                totals += stats * batch.numel()

    _check_finite("PPO statistics", totals)
    names = ("loss", "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
    result = dict(zip(names, (totals / (batch_size * config.epochs)).tolist()))
    if auxiliary is not None:
        result["auxiliary_loss"] = float(auxiliary_total / (batch_size * config.epochs))
    return result
