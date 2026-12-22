"""Keeper selection shaping must only use the pre-decision egocentric signal."""

from types import SimpleNamespace

import pytest
import torch

from scripts.ego_planner import parse_args
from shoumen.learning.planner import SKILLS, make_policy
from shoumen.learning.selection import SelectionObjective, selection_identity
from shoumen.onboard import _load_actor
from shoumen.perception.ego_tof import FmnCamera
from shoumen.planner_run import _load_checkpoint, train
from test_planner_ppo import FakePlannerEnv


def scenes():
    # Low and close, far lateral, high. Repeat on the other side.
    xyz = torch.tensor([[.04, .15, .08], [.10, .65, .33], [.20, .15, .76]]).repeat(2, 1)
    xyz[3:, 1].neg_()
    obs = torch.zeros(6, 205)
    obs[:, 186] = 1
    for j in (93, 124, 155):
        obs[:, j:j + 3] = xyz
        obs[:, j + 3] = 1
    action = torch.zeros(6, 14)
    action[:, 0] = torch.tensor([1, 2, 3, 1, 2, 3])
    action[:, 5] = torch.tensor([.3, .3, .3, -.3, -.3, -.3])
    return obs, action


def shaped(obs, action, valid=None):
    if valid is None:
        valid = torch.ones(len(obs), dtype=torch.bool)
    reward = torch.zeros(1, len(obs))
    row = dict(reward_mean=0.)
    rollout = obs[None], action[None], None, None, None, None, reward, None, None, valid[None]
    SelectionObjective("cpu").shape_rollout(rollout, row)
    return reward[0], row


def test_key_times_and_symmetric_skill_and_side_credit():
    obs, actions = scenes()
    reward, row = shaped(obs, actions)
    assert row["base_reward_mean"] == 0 and row["reward_mean"] == pytest.approx(reward.mean().item())
    diag = row["selection"]
    assert diag["preferred_skills"] == [2, 2, 2] and diag["matched"] == 6
    assert diag["correct_left"] == diag["correct_right"] == 3
    assert (reward > 0).all() and (reward <= .340001).all()
    torch.testing.assert_close(reward[:3], reward[3:])
    wrong = actions.clone()
    wrong[:, 5].neg_()
    assert (shaped(obs, wrong)[0] < 0).all()
    wrong = actions.clone()
    wrong[:, 0] = (wrong[:, 0] % 3) + 1
    assert (shaped(obs, wrong)[0] < reward).all()
    # Ensure each skill uses only its own forecast time for fitness.
    for idx, j in enumerate((124, 155, 93)):
        x = obs.clone()
        x[:, j] = 3.
        assert shaped(x, actions)[0][idx] <= 0


def test_no_credit_when_waiting_locked_invalid_or_outside_forecast_window():
    obs, actions = scenes()
    actions[0] = 0
    obs[1, 186] = 0
    obs[2, 158] = 0
    obs[3, [93, 124, 155]] = 2.
    obs[4, [93, 124, 155]] = -.2
    r, row = shaped(obs, actions, torch.tensor([True] * 5 + [False]))
    assert not r.any() and row["selection"]["scored"] == 0
    assert not shaped(obs, torch.zeros_like(actions))[0].any()
    p = make_policy(SKILLS["all"], ego_depth=True)
    loss = SelectionObjective("cpu").auxiliary_loss(p, obs, torch.zeros_like(actions))
    assert loss.item() == 0
    loss.backward()
    assert not p.skill_head.bias.grad.any()


def test_no_side_bias_for_center_or_crossing_forecasts():
    obs, actions = scenes()
    obs[:, [94, 125, 156]] = .05
    obs[3:, [94, 125, 156]] = torch.tensor([.15, .15, -.15])
    reward, row = shaped(obs, actions)
    assert row["selection"]["left_targets"] == row["selection"]["right_targets"] == 0
    actions[:, 5].neg_()
    torch.testing.assert_close(shaped(obs, actions)[0], reward)


def test_saturated_jump_still_gets_gradients_for_alternatives_and_mirror():
    policy = make_policy(SKILLS["all"], ego_depth=True)
    obj = SelectionObjective("cpu")
    obs, actions = scenes()
    actions[:, 0] = 3
    with torch.no_grad():
        policy.skill_head.weight.zero_()
        policy.skill_head.bias.copy_(torch.tensor([0., -30., -30., 30.]))
        policy.mean.weight.zero_()
    for rows, sign in ((slice(0, 2), 1), (slice(3, 5), -1)):
        policy.zero_grad(set_to_none=True)
        with torch.no_grad():
            policy.mean.bias[4] = -10. * sign
        loss = obj.auxiliary_loss(policy, obs[rows], actions[rows])
        loss.backward()
        grad = policy.skill_head.bias.grad
        assert grad[0] == 0 and (grad[1:3] < 0).all() and grad[3] > 0
        assert policy.mean.bias.grad[4] * sign < 0
        assert policy.mean.bias.grad.count_nonzero() == 1
        assert policy.log_std.grad is None and all(p.grad is None for p in policy.critic.parameters())
    with torch.no_grad():
        policy.mean.bias[4] = .5
    policy.zero_grad(set_to_none=True)
    obj.auxiliary_loss(policy, obs[:2], actions[:2]).backward()
    assert not policy.mean.bias.grad.any()


def test_explicit_migration_resume_and_export(tmp_path):
    env = FakePlannerEnv(tmp_path)
    env.cfg.tracker_dr = {"preset": "deploy", "disable": []}
    env._camera.dot_profile = FmnCamera.dot_profile
    env._camera.steps = torch.zeros(2)
    env._camera.profile_rng = torch.Generator().manual_seed(54672)
    reset = env.reset

    def with_forecast(seed):
        result = reset(seed)
        env.obs.copy_(scenes()[0][:2])
        return result

    env.reset = with_forecast
    app = SimpleNamespace(is_running=lambda: True)

    def run(name, *opts):
        out = tmp_path / name
        cli = ["train", "--out-dir", str(out), "--updates", "1", *opts]
        train(env, app, parse_args(cli), cli)
        return _load_checkpoint(out / "latest.pt")

    old = run("old", "--no-selection-reward", "--num-envs", "2", "--rollout-steps", "8")
    assert "selection_reward" not in old["identity"] and "selection" not in old["last_metric"]
    assert selection_identity(None, old) is None
    moved = run("new", "--resume", str(tmp_path / "old/latest.pt"), "--selection-reward")
    inherited = run("continued", "--resume", str(tmp_path / "new/latest.pt"))
    assert moved["identity"]["selection_reward"] == inherited["identity"]["selection_reward"]
    assert old["identity"]["catch_sha256"] == inherited["identity"]["catch_sha256"]
    assert moved["updates"] == 2 and inherited["updates"] == 3
    for ck in (moved, inherited):
        assert ck["last_metric"]["selection"]["scored"] > 0
        assert ck["last_metric"]["ppo"]["auxiliary_loss"] > 0
        assert ck["last_metric"]["first_update_verification"]["low_level_frozen_and_unchanged"]
        assert ck["policy"].keys() == old["policy"].keys()
        onboard = _load_actor(ck, env._track, "cpu")
        policy = make_policy(SKILLS["all"], ego_depth=True)
        policy.load_state_dict(ck["policy"])
        x = scenes()[0]
        torch.testing.assert_close(onboard(x), policy.act(x, deterministic=True)[0])
    with pytest.raises(ValueError, match="selection_reward"):
        selection_identity(False, moved)
    moved["identity"]["selection_reward"]["skill_gain"] = 1.
    with pytest.raises(ValueError, match="selection_reward"):
        selection_identity(None, moved)
