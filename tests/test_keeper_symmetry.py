"""Check the physical reflection and the native PPO training path on CPU."""

from copy import deepcopy
import json
import math

import pytest
import torch
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.storage import RolloutStorage

from shoumen.learning.front_pair import append_gap_observation
from shoumen.learning.observations import skill_observation
from shoumen.learning.reward_profiles import FIFTY_HZ, PAPER_V1
from shoumen.learning.symmetry import keeper_symmetry_cfg, mirror_keeper
from shoumen.rsl_runner import (
    NEWTON_BATCH_TASK_ID, _SkillView, _get_config, _lane_configs, _pack_rollout, _policy_observations,
)


def test_keeper_reflects_every_frame_once():
    def joints(x):
        return (x.unflatten(-1, (4, 3))[..., [1, 0, 3, 2], :] * x.new_tensor([-1, 1, 1])).flatten(-2)

    points = torch.randn(3, 5, 3)
    phase = torch.tensor([-0.5, 0.2, 1.])
    angles, rpy, targets = torch.randn(3, 16, 12), torch.randn(3, 16, 3), torch.randn(3, 15, 12)
    actions = torch.randn(3, 12, requires_grad=True)
    original = append_gap_observation(skill_observation(points, phase, angles, rpy, targets), .25, .33)
    expected = append_gap_observation(skill_observation(
        points * torch.tensor([1, -1, 1]), phase, joints(angles), rpy * torch.tensor([-1, 1, -1]), joints(targets)
    ), .25, .33)
    both, means = mirror_keeper(None, _policy_observations(original), actions)
    torch.testing.assert_close(both["policy"], torch.cat([original, expected]))
    torch.testing.assert_close(means, torch.cat([actions, joints(actions)]))
    assert not means.requires_grad
    twice, twice_actions = mirror_keeper(None, both[3:], means[3:])
    torch.testing.assert_close(twice["policy"][3:], original)
    torch.testing.assert_close(twice_actions[3:], actions)
    with pytest.raises(ValueError, match="438"):
        mirror_keeper(None, _policy_observations(original[:, :436]))


def test_only_keeper_uses_mirror_and_resume_checks_settings():
    cfg = _get_config(None, NEWTON_BATCH_TASK_ID, reward_profile=PAPER_V1)
    assert cfg["algorithm"]["symmetry_cfg"] is None
    kwargs = dict(skills=(1,), device="cpu", horizon=2, seed=13, skill_seeds=None, milestone_every=1,
                  task_id=NEWTON_BATCH_TASK_ID, reward_profile=FIFTY_HZ)
    fresh = _lane_configs(checkpoints=[None], agent_cfg=cfg, **kwargs)["sidestep"]
    assert fresh["algorithm"]["symmetry_cfg"] == keeper_symmetry_cfg()
    assert cfg["algorithm"]["symmetry_cfg"] is None
    restored = json.loads(json.dumps(fresh))
    saved = [(None, {"agent_cfg": restored, "seed": 13}, True)]
    assert _lane_configs(checkpoints=saved, agent_cfg=None, **kwargs)["sidestep"] == fresh
    restored["algorithm"]["symmetry_cfg"]["use_data_augmentation"] = True
    with pytest.raises(ValueError, match="mirror loss"):
        _lane_configs(checkpoints=saved, agent_cfg=None, **kwargs)


def test_native_mirror_gradients_and_masked_ppo_update(tmp_path):
    cfg = _get_config(None, NEWTON_BATCH_TASK_ID)
    cfg.update(device="cpu", num_steps_per_env=2)
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=1)
    first = torch.randn(4, 438)
    runner = OnPolicyRunner(_SkillView(first, {}), deepcopy(cfg), log_dir=None, device="cpu")
    alg = runner.alg
    assert alg.symmetry.use_mirror_loss and not alg.symmetry.use_data_augmentation
    assert alg.symmetry.mirror_loss_coeff == .05
    obs = _policy_observations(first)
    batch = RolloutStorage.Batch(observations=obs)
    alg.symmetry.augment_batch(batch, 4)
    assert batch.observations.batch_size == (4,)
    loss = alg.symmetry.compute_loss(alg.actor, batch, 4)
    prediction = alg.actor(batch.observations[4:])
    target = mirror_keeper(None, actions=alg.actor(obs))[1][4:]
    expected = (prediction - target).square().mean()
    torch.testing.assert_close(loss, expected)
    ref_grad = torch.autograd.grad(expected, alg.actor.mlp[-1].weight)[0]
    loss.backward()
    assert torch.isfinite(ref_grad).all() and ref_grad.norm() > 0
    torch.testing.assert_close(alg.actor.mlp[-1].weight.grad, ref_grad, atol=1e-7, rtol=1e-5)
    assert all(p.grad is None for p in alg.critic.parameters())
    assert all(p.grad is None for p in alg.actor.distribution.parameters())
    alg.optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        for _ in range(2):
            alg.act(obs)
            obs = _policy_observations(torch.randn_like(first))
            alg.process_env_step(obs, torch.randn(4), torch.zeros(4, dtype=torch.bool), {})
        alg.compute_returns(obs)
    # Poison one rejected observation before compaction. The auxiliary loss must
    # only see the seven remaining samples, just like the PPO objective.
    invalid = torch.zeros(2, 4, dtype=torch.bool)
    invalid[0, 1] = True
    alg.storage.observations["policy"][invalid] = torch.nan
    alg.storage = _pack_rollout(alg, invalid, used=7, accepted=7)
    before = [model.mlp[-1].weight.detach().clone() for model in (alg.actor, alg.critic)]
    values = alg.update()
    assert all(math.isfinite(v) for v in values.values()) and values["symmetry"] > 0
    assert alg.storage.observations.batch_size == (1, 7)
    for model, weight in zip((alg.actor, alg.critic), before, strict=True):
        assert not torch.equal(weight, model.mlp[-1].weight)
    assert json.loads(json.dumps(cfg))["algorithm"]["symmetry_cfg"] == keeper_symmetry_cfg()

    # RSL-RL injects the environment into the runtime symmetry config. The
    # checkpoint must retain the serializable version used by the coordinator.
    path = tmp_path / "sidestep.pt"
    runner.save(str(path), infos={"agent_cfg": cfg})
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored = OnPolicyRunner(_SkillView(first, {}), saved["infos"]["agent_cfg"], log_dir=None, device="cpu")
    restored.alg.load(saved, None, strict=True)
    torch.testing.assert_close(restored.alg.actor(obs), alg.actor(obs), atol=0, rtol=0)
    assert len(restored.alg.optimizer.state) == len(alg.optimizer.state) > 0
