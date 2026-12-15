"""Tests for temporal labels, post-commit credit and actor sampling."""

import math

import pytest
import torch

from shoumen.learning.intercept_policy import InterceptPolicy
from shoumen.learning.intercept_ppo import _advantages, collect_rollout, future_targets, update_policy
from shoumen.learning.policy import PpoConfig


def test_future_positions_mask_per_horizon_and_lane():
    # Label each post-control sample with its 1-based control number.
    xyz = torch.arange(1., 25).view(8, 3)[:, None, :, None].expand(-1, 5, -1, 3).clone()
    good = torch.ones(8, 5, 3, dtype=torch.bool)
    valid = torch.ones(8, 5, dtype=torch.bool)
    done = torch.zeros_like(valid)
    done[1, 1] = True              # Reset lane 1 between controls 6 and 7.
    good[4, 2, 2] = False         # Control 15 is a contact.
    valid[1, 3] = False           # Invalid input before any horizon.
    xyz[5, 4, 1, :] = torch.nan   # Bad label at control 17.
    targets, mask = future_targets(xyz, good, done, valid)
    assert targets.shape == (8, 5, 5, 3) and mask.shape == (8, 5, 5)
    torch.testing.assert_close(targets[0, 0, :, 0], torch.arange(13., 18))
    torch.testing.assert_close(targets[2, 1, :, 0], torch.arange(19., 24))
    assert mask[3, 0].tolist() == [True, True, True, False, False]
    assert not mask[4:].any() and not mask[:2, 1].any()
    assert mask[0, 2].tolist() == [True, True, False, False, False]
    assert not mask[:2, 3].any() and mask[2, 3].all()
    assert mask[0, 4].tolist() == [True] * 4 + [False]
    assert targets.isfinite().all() and not targets[~mask].any()


class _Env:
    """Four lanes, one eligible decision at the beginning of each episode."""

    def __init__(self):
        self.tick = 0

    def obs(self):
        obs = torch.zeros(4, 214)
        obs[:, 158] = 1
        obs[:, 186 if self.tick == 0 else 187] = 1
        obs[:, 0] = torch.arange(4)
        return obs

    def step(self, actions):
        assert actions.shape == (4, 15) and not actions.requires_grad
        self.tick += 1
        timeout = torch.zeros(4, dtype=torch.bool)
        reward = torch.zeros(4)
        if self.tick == 8:
            timeout[0] = True
            reward[1] = 1.
        info = dict(terminal_observation=self.obs() + 1., invalid_transition=torch.zeros_like(timeout),
                    ball_trace=torch.ones(4, 3, 3), ball_trace_valid=torch.ones(4, 3, dtype=torch.bool))
        return {"policy": self.obs()}, reward, torch.zeros_like(timeout), timeout, info


def test_rollout_decision_update_and_no_adam_drift_on_locked_rows():
    torch.manual_seed(21)
    policy = InterceptPolicy()
    gen = torch.Generator().manual_seed(300)
    cfg = PpoConfig(epochs=1, minibatches=2)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    env = _Env()
    obs, data, metrics = collect_rollout(env, policy, env.obs(), 8, gen)
    assert data.observations.shape == (8, 4, 214) and data.latents.shape == (8, 4, 13)
    assert all(not t.requires_grad for t in data)
    assert metrics["valid_ppo_samples"] == 32 and metrics["truncated_episodes"] == 1
    torch.testing.assert_close(data.next_values[-1, 0], policy.value(obs + 1.)[0])
    # Even a locked reward seven steps later must change the initial advantage.
    advantage, _ = _advantages(data, cfg)
    no_reward, _ = _advantages(data._replace(rewards=torch.zeros_like(data.rewards)), cfg)
    torch.testing.assert_close(advantage[0, 1] - no_reward[0, 1], torch.tensor((cfg.gamma * cfg.gae_lambda)**7))

    def snapshot():
        return {name: p.detach().clone() for name, p in policy.named_parameters()}

    before = snapshot()
    stats = update_policy(policy, optimizer, data, cfg, gen)
    assert all(math.isfinite(x) for x in stats.values())
    assert stats["decision_samples"] == 4 and stats["auxiliary_samples"] == 20
    assert stats["committed_samples"] == (data.actions[..., 0] != 0).sum().item()
    assert stats["aux_loss"] > 0
    for module in ("actor", "critic", "prediction_head", "skill_head", "mean", "delay_head"):
        assert any(not torch.equal(p, before[n]) for n, p in policy.named_parameters() if n.startswith(module))
    assert all(p.grad is not None and p.grad.isfinite().all() for p in policy.parameters())

    # Preserve Adam momentum, verify no optimizer step is applied to the actor.
    before = snapshot()
    _, locked, _ = collect_rollout(env, policy, obs, 8, gen)
    stats = update_policy(policy, optimizer, locked, cfg, gen)
    assert stats["decision_samples"] == stats["auxiliary_samples"] == stats["committed_samples"] == 0
    assert stats["policy_loss"] == stats["entropy"] == stats["aux_loss"] == 0
    assert stats["value_loss"] > 0
    assert all(torch.equal(before[n], p) for n, p in policy.named_parameters() if not n.startswith("critic"))
    assert any(not torch.equal(before[n], p) for n, p in policy.named_parameters() if n.startswith("critic"))
    with pytest.raises(FloatingPointError, match="No valid"):
        update_policy(policy, optimizer, locked._replace(valid=~locked.valid), cfg, gen)


def test_active_wait_is_not_dropped_and_short_rollout_has_no_future_labels():
    torch.manual_seed(31)
    policy = InterceptPolicy()
    with torch.no_grad():
        policy.skill_head.bias[0] = 100.
    env = _Env()
    gen = torch.Generator().manual_seed(31)
    _, data, _ = collect_rollout(env, policy, env.obs(), 2, gen)
    assert not data.actions.any()
    stats = update_policy(policy, torch.optim.Adam(policy.parameters()), data, PpoConfig(epochs=1), gen)
    assert stats["decision_samples"] == 4
    assert stats["committed_samples"] == stats["auxiliary_samples"] == stats["aux_loss"] == 0


def test_invalid_transition_cuts_gae_but_preserves_previous_bootstrap():
    policy = InterceptPolicy()
    env = _Env()
    gen = torch.Generator().manual_seed(88)
    _, data, _ = collect_rollout(env, policy, env.obs(), 4, gen)
    data.valid[1, 1] = False
    for tensor in (data.values, data.next_values, data.rewards):
        tensor[1, 1] = torch.nan
    data.rewards[2, :] = 10.
    cfg = PpoConfig(epochs=1)
    advantages, returns = _advantages(data, cfg)
    assert advantages.isfinite().all() and returns.isfinite().all()
    torch.testing.assert_close(returns[0, 1], cfg.gamma * data.next_values[0, 1])
    assert returns[0, 0] > 5.
    # Locked frames have no policy distribution to replay.
    data.log_probs[1:] = torch.nan
    stats = update_policy(policy, torch.optim.Adam(policy.parameters()), data, cfg, gen)
    assert all(math.isfinite(x) for x in stats.values())
