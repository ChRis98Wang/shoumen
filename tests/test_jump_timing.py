"""Causal Jump deadlines, including high shots that the old policy would ignore."""

import json
from types import SimpleNamespace

import pytest
import torch

from shoumen.learning import goal_curve, keeper_execution
from shoumen.learning.goal_aim import GoalAimObjective
from shoumen.learning.jump_timing import JumpTimingObjective
from shoumen.learning.motion import DIVE, JUMP
from shoumen.learning.planner import SKILLS, make_policy
from shoumen.soccer.shooting import GRAVITY
from test_keeper_timing import _rollout


@pytest.fixture
def objective(monkeypatch):
    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", "goal180")
    return JumpTimingObjective("cpu")


def incoming(objective, offsets_ms, *, speed=5., y=-.54, z=1.02):
    obs = _rollout([0.] * len(offsets_ms), skill=JUMP)[0][0]
    rows = obs[:, :186].reshape(-1, 6, 31)
    time = torch.cat((-rows[:1, 2, :2].flatten(), objective.timing.horizons))
    t = time[None] - objective.timing.horizons[0] - torch.tensor(offsets_ms)[:, None] / 1000.
    slots = [0, 1, 3, 4, 5]
    x = (objective.low[JUMP - 1, 0] + objective.high[JUMP - 1, 0]) / 2
    rows[:, slots, 0] = x - speed * t
    rows[:, slots, 1] = y + .6 * t
    rows[:, slots, 2] = z - .8 * t - .5 * GRAVITY * t.square()
    return obs


@pytest.mark.parametrize("speed", [4., 6., 8.])
def test_20ms_timing_boundary_and_crossing_reconstruction(objective, speed):
    offsets = [110., 100., 60., 40., 31., 30., 20., 0., -40., -41.]
    obs = incoming(objective, offsets, speed=speed)
    use, due, yz, tau = objective._window(obs, torch.zeros(len(obs), 13))
    assert use.tolist() == [False] + [True] * 8 + [False]
    assert due.tolist() == [False] * 5 + [True] * 5
    torch.testing.assert_close(tau * 1000, torch.tensor(offsets), atol=.001, rtol=0)
    torch.testing.assert_close(yz, torch.tensor([-.54/.90, 2*(1.02-.32)/.88-1]).expand_as(yz))


@pytest.mark.parametrize("prior", [0, DIVE, JUMP])
def test_high_ball_teaches_wait_then_jump_and_height_even_if_never_sampled(objective, prior):
    obs = incoming(objective, [60., 20.])
    policy = make_policy(SKILLS["all"], ego_depth=True)
    with torch.no_grad():
        policy.mean.weight.zero_()
        policy.mean.bias.zero_()
        policy.mean.bias[5] = -5.
        policy.skill_head.bias[prior] = 6.
    actions = torch.zeros(2, 14)
    actions[:, 0] = prior
    for i, desired in enumerate((0, JUMP)):
        policy.zero_grad(set_to_none=True)
        loss = objective.auxiliary_loss(policy, obs[i:i+1], actions[i:i+1])
        loss.backward()
        assert loss.isfinite()
        assert policy.skill_head.bias.grad[desired] < 0
        grad = policy.mean.bias.grad
        if desired == JUMP:
            assert grad[4] > 0 and grad[5] < 0 and grad.count_nonzero() == 2
        else:
            assert not grad.any()
        assert policy.log_std.grad is None and all(p.grad is None for p in policy.critic.parameters())


def test_invalid_missing_rolling_stale_outside_locked_and_conflicting_rows_unchanged(objective):
    obs = incoming(objective, [20.] * 8)
    obs[0, 158] = 0.
    obs[1, 186] = 0.
    obs[2, 63] = .8
    obs[3, 0] = obs[3, 31] - .3
    obs[4] = incoming(objective, [20.], z=.07)[0]
    obs[5] = incoming(objective, [20.], y=1.1)[0]
    obs[6] = incoming(objective, [20.], z=1.31)[0]
    obs[7, 125] = .7
    assert not objective._window(obs, torch.zeros(len(obs), 13))[0].any()
    policy = make_policy(SKILLS["all"], ego_depth=True)
    for x in (obs, obs[:0], obs[:1]):
        actions = torch.zeros(len(x), 14)
        loss = objective.auxiliary_loss(policy, x, actions)
        assert loss.item() == 0.
        loss.backward()
        assert not policy.skill_head.bias.grad.any()
        actions[:, 0] = 2
        args = policy, x, actions
        torch.testing.assert_close(objective.auxiliary_loss(*args), GoalAimObjective("cpu").auxiliary_loss(*args))


def test_counts_exclude_invalid_ppo_samples_and_do_not_rewrite_actions(objective):
    rollout = _rollout([0.] * 5)
    rollout[0][0] = incoming(objective, [60., 20., 20., 20., 20.])
    rollout[1][0] = 0
    rollout[1][0, :, 0] = torch.tensor([3, 0, 2, 3, 3])
    rollout[-1][0, -1] = False
    before = rollout[1].clone()
    diagnostics = dict(reward_mean=0.)
    policy = make_policy(SKILLS["all"], ego_depth=True)
    with torch.no_grad():
        policy.mean.weight.zero_()
        policy.mean.bias.zero_()
    objective.shape_rollout(rollout, diagnostics, policy=policy)
    assert diagnostics["jump_timing"] == dict(early_frames=1, early_commits=1, due_frames=3,
                                               due_waits=1, due_jumps=1)
    assert torch.equal(rollout[1], before)
    json.dumps(diagnostics, allow_nan=False)


def test_execution_fingerprint_and_ablations(monkeypatch):
    fn = keeper_execution.execution_identity
    bare = SimpleNamespace()
    both = SimpleNamespace(jump_timing=True, steady_roll=True)
    monkeypatch.setattr(keeper_execution, "PLANNER_HZ", 10)
    assert fn(bare, None) is None
    with pytest.raises(ValueError, match="50 Hz"):
        fn(both, {})
    monkeypatch.setattr(keeper_execution, "PLANNER_HZ", 50)
    with pytest.raises(ValueError, match="goal-aim"):
        fn(both, None)
    profile = fn(both, {})
    previous = dict(identity=dict(keeper_execution=profile))
    assert fn(bare, {}, previous) == profile
    with pytest.raises(ValueError, match="resume"):
        fn(SimpleNamespace(steady_roll=False), {}, previous)
    with pytest.raises(ValueError, match="resume"):
        fn(both, {}, dict(identity={}))
    assert not fn(SimpleNamespace(steady_roll=True), {})["jump_timing"]
    assert not fn(SimpleNamespace(jump_timing=True), {})["steady_roll"]


def test_forward_reach_shifts_deadline_without_timing_gradients_on_x(objective):
    obs = incoming(objective, [40., 40.], speed=5.)
    mean = torch.zeros(2, 13)
    mean[:, [0, 3, 6, 9]] = torch.tensor([[-2.], [2.]])
    use, due, _, tau = objective._window(obs, mean.requires_grad_())
    assert use.all() and due.tolist() == [False, True]
    assert not tau.requires_grad and tau[0] > .05 and tau[1] < .03
