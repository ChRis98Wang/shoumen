"""Run focused CPU regressions for the goalkeeper policy and PPO."""

import math

import torch
from torch.distributions import TanhTransform

from shoumen.learning.policy import Policy, PpoConfig, compute_gae, ppo_update


def check_gae() -> None:
    rewards = torch.tensor([[1.0], [2.0], [50.0]])
    values = torch.tensor([[1.0], [2.0], [3.0]])
    next_values = torch.tensor([[2.0], [10.0], [float("nan")]])
    terminated = torch.tensor([[False], [False], [True]])
    truncated = torch.tensor([[False], [True], [True]])
    advantages, returns = compute_gae(
        rewards, values, next_values, terminated, truncated, gamma=0.5, gae_lambda=0.5
    )
    # The cut transition uses V=10, ignores the following episode, and the
    # true terminal removes the unused bootstrap even when both flags are set.
    torch.testing.assert_close(advantages, torch.tensor([[2.25], [5.0], [47.0]]))
    torch.testing.assert_close(returns, torch.tensor([[3.25], [7.0], [50.0]]))


def check_policy(planner: bool) -> dict[str, float]:
    # Current/previous motor feedback, asynchronous ball detections and phase
    # are assembled by the task; this test exercises their full input widths.
    obs_dim = 205 if planner else 438
    continuous = 13 if planner else 12
    policy = Policy(obs_dim, planner=planner, allowed_skills=(0, 3), continuous_action_dim=continuous)
    obs = torch.randn(17, obs_dim)
    actions, log_prob, values, latents = policy.act_with_latent(obs)
    assert actions.shape == (17, 14 if planner else 12)
    assert log_prob.shape == values.shape == (17,)
    torch.testing.assert_close(actions[:, -continuous:], latents.tanh())
    if planner:
        assert set(actions[:, 0].tolist()) <= {0, 3}
    actual_log_prob, entropy, actual_values = policy.evaluate_actions(obs, actions, latents)
    torch.testing.assert_close(log_prob, actual_log_prob)
    torch.testing.assert_close(values, actual_values)
    assert entropy.isfinite().all()

    # Verify density via PyTorch's transform using a saturated positive and
    # negative pre-tanh coordinate. Inverting the action alone loses them.
    saturated = latents.clone()
    saturated[:, :2] = torch.tensor([30.0, -30.0])
    saturated_actions = actions.clone()
    saturated_actions[:, -continuous:] = saturated.tanh()
    normal, categorical = policy._distributions(obs)
    jacobian = TanhTransform().log_abs_det_jacobian(saturated, saturated.tanh())
    expected_log_prob = (normal.log_prob(saturated) - jacobian).sum(dim=-1)
    if categorical is not None:
        expected_log_prob += categorical.log_prob(actions[:, 0])
    actual_log_prob, _, _ = policy.evaluate_actions(obs, saturated_actions, saturated)
    torch.testing.assert_close(actual_log_prob, expected_log_prob)

    config = PpoConfig(epochs=2)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.lr)
    before_actor = policy.mean.weight.detach().clone()
    before_critic = policy.critic[-1].weight.detach().clone()
    advantages = torch.linspace(-0.5, 0.8, 17)
    stats = ppo_update(
        policy, optimizer, obs, actions, log_prob, values, advantages,
        values + advantages, config, pre_tanh=latents,
    )
    assert all(math.isfinite(number) for number in stats.values())
    assert not torch.equal(before_actor, policy.mean.weight)
    assert not torch.equal(before_critic, policy.critic[-1].weight)
    return stats


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(14)
    check_gae()
    print("GAE passed")
    print("Low-level PPO", check_policy(planner=False))
    print("Planner PPO", check_policy(planner=True))
