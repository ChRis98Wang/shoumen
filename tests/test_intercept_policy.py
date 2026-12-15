"""Contract tests for conditional interception commands and their PPO densities."""

import pytest
import torch
from torch.distributions import Categorical, Normal

from shoumen.learning.intercept_policy import InterceptPolicy


def _observations(batch, width=214):
    obs = torch.randn(batch, width, generator=torch.Generator().manual_seed(15))
    obs[:, [158, 186]] = 1
    return obs


@pytest.mark.parametrize("width", [205, 214])
def test_intercept_sampling_replay_and_update(width):
    policy = InterceptPolicy(width)
    obs = _observations(64, width)
    obs[0, 158] = obs[1, 186] = 0
    params = dict(policy.named_parameters())
    before = {name: p.detach().clone() for name, p in params.items()}
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)
    assert [id(p) for p in optimizer.param_groups[0]["params"]] == [id(p) for p in params.values()]

    def sample():
        return policy.act_with_latent(obs, generator=torch.Generator().manual_seed(17))

    actions, old_logp, old_v, z = sample()
    for a, b in zip((actions, old_logp, old_v, z), sample(), strict=True):
        torch.testing.assert_close(a, b)
        assert not a.requires_grad
    assert actions.shape == (64, 15) and z.shape == (64, 13)
    assert set(actions[:, 0].tolist()) == {0, 1, 2, 3}
    assert set(actions[:, -1].tolist()) == {0, 1, 2}
    torch.testing.assert_close(actions[:, 1:14], z.tanh())
    assert not actions[actions[:, 0] == 0].any()
    assert not actions[:2].any()
    logp, entropy, v, future = policy.evaluate_actions(obs, actions, z)
    assert logp.shape == v.shape == entropy.shape == (64,)
    assert future.shape == (64, 5, 3)
    assert not logp[:2].any() and not entropy[:2].any()
    torch.testing.assert_close(old_logp, logp)
    torch.testing.assert_close(old_v, v)

    loss = -logp.mean() - .005 * entropy.mean() + .5 * v.square().mean() + .1 * future.square().mean()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in params.values())
    optimizer.step()
    assert all(not torch.equal(p, before[name]) for name, p in params.items())


@torch.no_grad()
def test_deterministic_branches_select_matching_delay_and_gap():
    policy = InterceptPolicy()
    obs = _observations(1)
    for p in policy.parameters():
        p.zero_()
    offsets = torch.tensor([-0.8, 0.0, 0.8])
    policy.mean.bias.view(3, 13)[:, -1].copy_(offsets)
    policy.delay_head.bias.view(3, 3).fill_diagonal_(2.)
    for index in range(3):
        policy.skill_head.bias.zero_()
        policy.skill_head.bias[index + 1] = 1.
        action, *_ = policy.act_with_latent(obs, deterministic=True)
        assert action[0, 0] == index + 1
        assert action[0, -1] == index
        torch.testing.assert_close(action[0, 13], offsets[index].tanh())


def test_log_probability_ignores_wait_and_other_branches():
    policy = InterceptPolicy()
    obs = _observations(2)
    obs[1, 186] = 0
    actions = torch.zeros(2, 15)
    actions[:, -1] = 2.
    z = torch.full((2, 13), 25.)
    logp, *_ = policy.evaluate_actions(obs, actions, z)
    skill = policy.heads(obs)[0]
    torch.testing.assert_close(logp[0], skill.log_softmax(-1)[0, 0])
    assert logp[1] == 0.
    logp.sum().backward()
    assert not policy.mean.weight.grad.any()
    assert not policy.delay_head.bias.grad.any()
    assert not policy.log_std.grad.any()

    policy.zero_grad()
    actions[0, 0] = 2
    logp, *_ = policy.evaluate_actions(obs, actions, z)
    assert logp.isfinite().all()
    logp.sum().backward()
    for grad in (policy.mean.bias.grad, policy.delay_head.bias.grad, policy.log_std.grad):
        branches = grad.reshape(3, -1)
        assert branches[1].any() and not branches[[0, 2]].any()


def test_entropy_sums_over_non_wait_skill_probabilities():
    policy = InterceptPolicy().double()
    obs = _observations(6).double()
    with torch.no_grad():
        policy.skill_head.bias.copy_(torch.tensor([1., -3., 2., .5]))
        policy.delay_head.bias[4] = 1.3
        policy.log_std[0].fill_(-2.)
    logits, delays, mean, log_std, _ = policy.heads(obs)
    noise = torch.randn(mean.shape, dtype=mean.dtype, generator=torch.Generator().manual_seed(21))
    latent = mean + log_std.exp() * noise
    normal = Normal(mean, log_std.exp())
    command_h = (torch.log1p(-latent.tanh().square()) - normal.log_prob(latent)).sum(-1)
    skills = Categorical(logits=logits)
    expected = skills.entropy() + (skills.probs[:, 1:] * (Categorical(logits=delays).entropy() + command_h)).sum(-1)
    actions = torch.zeros(6, 15, dtype=obs.dtype)
    _, actual, _, _ = policy.evaluate_actions(
        obs, actions, actions[:, 1:14], generator=torch.Generator().manual_seed(21)
    )
    torch.testing.assert_close(actual, expected)


def test_predictions_and_value_have_separate_gradient_paths():
    policy = InterceptPolicy()
    obs = _observations(5)
    policy.heads(obs)[-1].sum().backward()
    assert policy.actor[0].weight.grad.abs().sum() > 0
    assert policy.prediction_head.weight.grad.abs().sum() > 0
    assert policy.mean.weight.grad is None and policy.skill_head.weight.grad is None
    assert all(p.grad is None for p in policy.critic.parameters())
    policy.zero_grad()
    policy.value(obs).sum().backward()
    assert all(p.grad is None for p in policy.actor.parameters())
