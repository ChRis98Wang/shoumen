from types import SimpleNamespace

import pytest
import torch
from torch import nn

from shoumen.learning.grip_residual import (
    GripResidual, features, install_residual, paired_commands, residual_identity, reward, update,
)
from shoumen.learning.motion import SKILL_NAMES
from shoumen.learning.policy import PpoConfig


def test_matched_triplets():
    commands = paired_commands(54, torch.Generator().manual_seed(41)).view(-1, 3, 14)
    torch.testing.assert_close(commands[:, :, :13], commands[:, :1, :13].expand(-1, 3, -1))
    torch.testing.assert_close(commands[:, :, 13], torch.tensor([-1., 0., 1.]).expand(18, 3))
    assert commands[:, 0, 0].long().bincount().tolist() == [0, 6, 6, 6]
    with pytest.raises(ValueError, match="multiple"):
        paired_commands(10, torch.Generator())


def test_zero_start_front_only_and_recovery_limits():
    model = GripResidual()
    obs = torch.zeros(2, 438)
    obs[:, -2:] = torch.tensor([.20, .30])
    obs[:, 15] = torch.tensor([.8, 1.])
    x = features(obs, torch.eye(3)[:2])
    base = torch.zeros(2, 12)
    torch.testing.assert_close(x[0, 436:438], torch.tensor([-1., 1.]))
    torch.testing.assert_close(model(base, x), base)
    with torch.no_grad():
        for head in model.mean:
            head.bias.fill_(10.)
    adjusted = model(base, x)
    torch.testing.assert_close(adjusted[0, :6], torch.full((6,), .12))
    torch.testing.assert_close(adjusted[0, 6:], torch.zeros(6))
    torch.testing.assert_close(adjusted[1], torch.full((12,), .35))
    torch.testing.assert_close(model(torch.ones_like(base), x), torch.ones_like(base))


def test_ppo_masks_rear_likelihood_and_updates_both_heads():
    rng = torch.Generator().manual_seed(123)
    model = GripResidual()
    obs = torch.randn((24, 441), generator=rng)
    obs[:, 15] = torch.arange(24) // 12
    actions, logp, value, latent = model.sample(obs, rng)
    assert not actions[:12, 6:].any()
    other = latent.clone()
    other[:12, 6:] = 90.
    recomputed, _, _ = model.evaluate_actions(obs, actions, other, generator=rng)
    torch.testing.assert_close(recomputed, logp)
    valid = torch.ones((6, 4), dtype=torch.bool)
    valid[-2:, 0] = False
    rollout = tuple(x.view(6, 4, -1) for x in (obs, actions, latent)) + (
        logp.view(6, 4), value.view(6, 4), torch.randn((6, 4), generator=rng), valid,
    )
    opt = torch.optim.Adam(model.parameters(), lr=3.e-4)
    stats = update(model, opt, rollout, PpoConfig(), rng)
    assert (stats["valid_steps"], stats["recovery_steps"]) == (22, 10)
    assert all(head.weight.abs().sum() > 0 for head in model.mean)
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_installed_controller_is_frozen_and_bound_to_base(tmp_path):
    env = SimpleNamespace(
        device="cpu", cfg=SimpleNamespace(reward_profile="grip_v2"),
        low_level_metadata={s: {"sha256": s * 3} for s in SKILL_NAMES[1:]},
        low_level_actors=nn.ModuleList(nn.Sequential(nn.Linear(438, 12), nn.Tanh()) for _ in range(3)),
    )
    file = tmp_path / "correction.pt"
    torch.save(dict(identity=residual_identity(env), residual=GripResidual().state_dict()), file)
    env.low_level_metadata["dive"]["sha256"] = "invalid"
    with pytest.raises(ValueError, match="fingerprints"):
        install_residual(env, file)
    env.low_level_metadata["dive"]["sha256"] = "dive" * 3
    trackers = env.low_level_actors
    installed = install_residual(env, file)
    for old, new in zip(trackers, installed):
        obs = torch.zeros((3, 438))
        torch.testing.assert_close(new(obs), old(obs))
        assert new(obs[:0]).shape == (0, 12)
    assert all(not param.requires_grad for param in installed.parameters())
    with pytest.raises(ValueError, match="already"):
        install_residual(env, file)


def test_stability_reward_only_after_skill_and_distance_at_key():
    info = {k: torch.zeros(4) for k in ("pair_gap_error_m", "tracking_error_m", "pair_gap_total",
                                        "grip_stance", "grip_landing")}
    info.update(pair_gap_signed_lateral_m=torch.ones(4), pair_gap_misalignment_m=torch.zeros(4),
                grip_age=torch.tensor([8, 8, 16, 16]), recovered=torch.tensor([True, True, False, True]),
                grip_facing=torch.ones(4, dtype=torch.bool))
    info["pair_gap_error_m"][[1, 3]] = .04
    scores, _ = reward(info, torch.full((4,), 8), torch.zeros(4, 12), torch.zeros(4, dtype=torch.bool))
    torch.testing.assert_close(scores, torch.tensor([3.6, 1.2, 0., 1.]))
    info["pair_gap_signed_lateral_m"][0] = -1.
    info["pair_gap_misalignment_m"][1] = .11
    misaligned, _ = reward(info, torch.full((4,), 8), torch.zeros(4, 12), torch.zeros(4, dtype=torch.bool))
    torch.testing.assert_close(misaligned[:2], torch.tensor([1.6, .8]))
