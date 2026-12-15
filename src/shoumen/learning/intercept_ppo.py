"""Decision-only PPO for a single commitment followed by forced waiting."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from shoumen.learning.policy import PpoConfig, _check_finite, compute_gae


AUX_COEF = 0.1


class Rollout(NamedTuple):
    observations: Tensor
    actions: Tensor
    log_probs: Tensor
    values: Tensor
    latents: Tensor
    next_values: Tensor
    rewards: Tensor
    terminated: Tensor
    truncated: Tensor
    valid: Tensor
    targets: Tensor
    target_valid: Tensor


@torch.no_grad()
def future_targets(trace: Tensor, trace_valid: Tensor, done: Tensor, valid: Tensor):
    """Map [T,B,3,3] post-control positions to horizons +13 through +17.

    Trace element 0 is one control AFTER the decision. Each horizon has its
    own mask so a later collision cannot discard an earlier clean target.
    """
    steps, lanes = done.shape
    if trace.shape != (steps, lanes, 3, 3) or trace_valid.shape != trace.shape[:-1]:
        raise ValueError("Expected three post-control positions and flags per decision")
    xyz = trace.transpose(1, 2).reshape(3 * steps, lanes, 3)
    good = trace_valid & valid.unsqueeze(-1) & trace.isfinite().all(-1)
    # Count invalid controls from each decision through each candidate label.
    # Compare episode numbers separately so an autoreset only affects links
    # that cross the reset, not decisions in the next episode.
    bad = (~good.transpose(1, 2).reshape(3 * steps, lanes)).cumsum(0)
    episodes = done.long().cumsum(0) - done.long()
    start = torch.arange(steps, device=trace.device)[:, None] * 3
    index = start + torch.arange(12, 17, device=trace.device)
    end = index.clamp_max(3 * steps - 1)
    before = F.pad(bad, (0, 0, 1, 0))[start]
    usable = ((index < 3 * steps).unsqueeze(-1) & (bad[end] == before)
              & (episodes[end // 3] == episodes[:, None]))
    target = xyz[end].masked_fill(~usable.unsqueeze(-1), 0)
    return target.transpose(1, 2), usable.transpose(1, 2)


@torch.no_grad()
def collect_rollout(env, policy, obs: Tensor, steps: int, generator: torch.Generator):
    """Keep full trajectories for return computation, including forced waits."""
    if steps < 1 or obs.ndim != 2 or obs.shape[1] != 214:
        raise ValueError("Expected positive rollout steps and [B,214] teacher observations")
    shape = (steps, obs.shape[0])
    observations = obs.new_empty((*shape, 214))
    actions = obs.new_empty((*shape, 15))
    latents = obs.new_empty((*shape, 13))
    log_probs, values, next_values, rewards = (obs.new_empty(shape) for _ in range(4))
    terminated, truncated, valid = (obs.new_empty(shape, dtype=torch.bool) for _ in range(3))
    trace = obs.new_empty((*shape, 3, 3))
    trace_valid = obs.new_empty((*shape, 3), dtype=torch.bool)
    totals = {}
    for t in range(steps):
        observations[t].copy_(obs)
        actions[t], log_probs[t], values[t], latents[t] = policy.act_with_latent(obs, generator=generator)
        observation, rewards[t], terminated[t], truncated[t], info = env.step(actions[t])
        valid[t] = ~info["invalid_transition"]
        trace[t] = info["ball_trace"]
        trace_valid[t] = info["ball_trace_valid"]
        obs = observation["policy"]
        timeout = truncated[t] & ~terminated[t]
        successor = torch.where(timeout[:, None], info["terminal_observation"], obs)
        next_values[t] = policy.value(successor)
        for name, value in info.get("metrics", {}).items():
            totals[name] = totals.get(name, 0.) + value

    targets, target_valid = future_targets(trace, trace_valid, terminated | truncated, valid)
    rollout = Rollout(observations, actions, log_probs, values, latents, next_values, rewards,
                      terminated, truncated, valid, targets, target_valid)
    diagnostics = {
        "reward_mean": (rewards.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)).item(),
        "terminated_episodes": (terminated & valid).sum().item(),
        "truncated_episodes": (truncated & ~terminated & valid).sum().item(),
        "valid_ppo_samples": valid.sum().item(),
        "invalid_transitions": (~valid).sum().item(),
        "environment_metrics_mean": {name: (value / steps).item() for name, value in totals.items()},
    }
    return obs, rollout, diagnostics


@torch.no_grad()
def _advantages(data, config):
    # As in the baseline, bootstrap at the last good successor, then break
    # the trace before a numerical fault. Its own invalid reward is ignored.
    invalid = ~data.valid
    trace_end = data.truncated.clone()
    trace_end[:-1] |= invalid[1:]
    return compute_gae(data.rewards.masked_fill(invalid, 0.), data.values.masked_fill(invalid, 0.),
                       data.next_values, data.terminated | invalid, trace_end, config.gamma, config.gae_lambda)


def update_policy(policy, optimizer, rollout: Rollout, config: PpoConfig, generator: torch.Generator):
    """Shuffle decision and value datasets independently. Count each transition once per epoch."""
    if config.epochs < 1 or config.minibatches < 1:
        raise ValueError("Expected positive epochs and minibatches")
    data = Rollout(*(x.detach() for x in rollout))
    valid = data.valid
    if not valid.any():
        raise FloatingPointError("No valid physics transitions in this planner update")
    advantages, returns = _advantages(data, config)
    obs = data.observations[valid]
    returns, old_values = returns[valid], data.values[valid]
    # All valid rows train the critic. A choice to wait still trains the actor.
    decision = valid & policy.eligible(data.observations.flatten(0, 1)).reshape_as(valid)
    states, actions, latents = data.observations[decision], data.actions[decision], data.latents[decision]
    old_log_probs, adv = data.log_probs[decision], advantages[decision]
    targets, masks = data.targets[decision], data.target_valid[decision]
    _check_finite("intercept rollout", obs, actions, latents, old_log_probs, targets)
    n_actor, n_value = states.shape[0], obs.shape[0]
    if n_actor > 1:
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    n_aux = masks.sum()
    n_batches = min(config.minibatches, n_value)
    critic_params = list(policy.critic.parameters())
    critic_ids = {id(c) for c in critic_params}
    actor_params = [p for p in policy.parameters() if id(p) not in critic_ids]
    actor_sums = obs.new_zeros(5)
    value_sum = obs.new_zeros(())
    for _ in range(config.epochs):
        critic_order = torch.randperm(n_value, device=obs.device, generator=generator)
        actor_order = torch.randperm(n_actor, device=obs.device, generator=generator)
        for v, a in zip(critic_order.tensor_split(n_batches), actor_order.tensor_split(n_batches)):
            value = policy.value(obs[v])
            error = (value - returns[v]).square()
            if config.value_clip is not None:
                delta = (value - old_values[v]).clamp(-config.value_clip, config.value_clip)
                error = torch.maximum(error, (old_values[v] + delta - returns[v]).square())
            value_loss = 0.5 * error.mean()
            value_sum += value_loss.detach() * v.numel()
            loss = config.value_coef * value_loss
            if a.numel():
                log_prob, entropy, _, predicted = policy.evaluate_actions(
                    states[a], actions[a], latents[a], generator=generator,
                )
                log_ratio = log_prob - old_log_probs[a]
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1. - config.clip, 1. + config.clip)
                policy_loss = -torch.minimum(ratio * adv[a], clipped * adv[a]).mean()
                # Normalize by the rollout's supervised count. A single sparse
                # minibatch must not give one target the weight of a full batch.
                xyz_loss = F.smooth_l1_loss(predicted, targets[a], reduction="none").mean(-1)
                aux = xyz_loss.masked_fill(~masks[a], 0.).sum() / n_aux.clamp_min(1)
                aux = aux * (n_actor / a.numel())
                loss = loss + policy_loss - config.entropy * entropy.mean() + AUX_COEF * aux
                with torch.no_grad():
                    kl = (ratio - 1. - log_ratio).mean()
                    clipped_fraction = ((ratio - 1.).abs() > config.clip).float().mean()
                    actor_sums += torch.stack((policy_loss, entropy.mean(), aux, kl, clipped_fraction)) * a.numel()
            _check_finite("intercept PPO objective", loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(critic_params, config.max_grad_norm, error_if_nonfinite=True)
            if a.numel():
                nn.utils.clip_grad_norm_(actor_params, config.max_grad_norm, error_if_nonfinite=True)
            optimizer.step()

    _check_finite("intercept PPO statistics", actor_sums, value_sum)
    pi, entropy, aux, kl, clipped = (actor_sums / (config.epochs * max(1, n_actor))).tolist()
    value = (value_sum / (config.epochs * n_value)).item()
    return {
        "loss": pi + config.value_coef * value - config.entropy * entropy + AUX_COEF * aux,
        "policy_loss": pi, "value_loss": value, "entropy": entropy, "aux_loss": aux,
        "approx_kl": kl, "clip_fraction": clipped,
        "decision_samples": n_actor, "committed_samples": int((actions[:, 0] != 0).sum().item()),
        "auxiliary_samples": n_aux.item(),
    }
