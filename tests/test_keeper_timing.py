"""Causal time-of-commit estimates, independent of the simulator and ball truth."""

import json

import numpy as np
import pytest
import torch

from shoumen.learning.bezier import bezier
from shoumen.learning.front_pair import decode_midpoint_curve
from shoumen.learning.keeper_timing import KeeperTiming, timing_identity
from shoumen.learning.selection import SelectionObjective


def _rollout(errors_ms, *, speed=5., skill=1, wait=False):
    """A linear egocentric trajectory crossing the selected key point once."""
    shape = (2 if wait else 1, len(errors_ms))
    obs = torch.zeros(*shape, 205)
    actions = torch.zeros(*shape, 14)
    for i, err in enumerate(errors_ms):
        action = actions[-1, i]
        action[0] = skill
        action[1:13] = torch.linspace(-.7, .7, 12) * (-1 if i % 2 else 1)
        key = (0, 13, 15, 12)[skill]
        _, points = decode_midpoint_curve(skill, action[1:13].numpy(), np.zeros((2, 3)))
        target = torch.tensor(bezier(points, key / 25)[0])
        crossing_s = .2 + key / 50 - err / 1000
        for step in range(shape[0]):
            f = obs[step, i, :186].view(6, 31)
            f[:, 3] = 1.
            f[2, :2] = torch.tensor([.2, .1])
            for row, t in zip([0, 1, 3, 4, 5], [-.2, -.1, .44, .46, .50], strict=True):
                f[row, :3] = target
                f[row, 0] += speed * (crossing_s + (shape[0] - step - 1) / 10 - t)
            obs[step, i, 186] = 1.
    return (obs, actions, None, None, None, None, torch.zeros(shape), torch.zeros(shape, dtype=torch.bool),
            torch.zeros(shape, dtype=torch.bool), torch.ones(shape, dtype=torch.bool))


def _apply(rollout):
    diagnostics = {"reward_mean": 0.}
    KeeperTiming("cpu").shape_rollout(rollout, diagnostics)
    json.dumps(diagnostics, allow_nan=False)
    return rollout[6], diagnostics["timing"]


@pytest.mark.parametrize("skill", [1, 2, 3])
@pytest.mark.parametrize("speed", [3., 8.])
def test_estimated_time_uses_selected_bezier_key_x_and_speed(skill, speed):
    r, m = _apply(_rollout([-250., -100., 0., 100., 250.], speed=speed, skill=skill, wait=True))
    assert (m["early"], m["on_time"], m["late"], m["late_exempt"]) == (2, 1, 2, 0)
    assert m["key_minus_estimate_ms"] == pytest.approx(0., abs=.001)
    assert m["mean_abs_error_ms"] == pytest.approx(140., abs=.001)
    assert not r[0].any()
    assert r[1, 0].item() == pytest.approx(-.2, abs=.001)
    assert r[1, 2].item() == pytest.approx(.2, abs=.001)
    assert r[1, 4].item() == pytest.approx(-.08, abs=.001)
    assert r[1, 0] < r[1, 1] < r[1, 2] > r[1, 3] > r[1, 4]


def test_late_penalty_requires_a_known_same_shot_wait():
    r, m = _apply(_rollout([200.], speed=8.))
    assert m["late"] == m["late_exempt"] == 1
    assert r.min() >= 0
    rollout = _rollout([200.] * 6, speed=8., wait=True)
    obs, actions, *_, terminated, truncated, valid = rollout
    obs[0, 0, 158] = 0.
    terminated[0, 1] = truncated[0, 2] = True
    valid[0, 3] = False
    actions[0, 4, 0] = 1
    r, m = _apply(rollout)
    # The extra action on row zero is itself late without any known wait.
    assert m["late_exempt"] == 6 and m["late"] == 7
    assert (r[1, :5] >= 0).all() and r[1, 5] < 0


def test_no_reward_on_wait_invalid_locked_stale_or_inconsistent_inputs():
    rollout = _rollout([0.] * 10)
    obs, actions = rollout[:2]
    actions[0, 0, 0] = 0.
    rollout[-1][0, 1] = False
    obs[0, 2, 186] = 0.
    obs[0, 3, 158] = 0.
    obs[0, 4, 3] = 0.  # missing first detection
    obs[0, 5, 62:64] = torch.tensor([.4, .3])  # stale exposures
    obs[0, 6, 31] += 1.  # receding
    obs[0, 7, 124] = obs[0, 7, 93]  # non-monotone forecasts
    obs[0, 8, 124] = torch.nan
    obs[0, 9, [93, 124, 155]] -= 4.  # predicted crossing in the past
    r, m = _apply(rollout)
    assert not r.any()
    assert m["commits"] == m["unscored"] == 6 and m["scored"] == 0
    assert m["key_minus_estimate_ms"] is None
    actions.zero_()
    r, m = _apply(rollout)
    assert not r.any() and m["commits"] == 0


def test_cross_goal_miss_and_selection_accounting():
    rollout = _rollout([0., 0., -200.])
    rollout[0][0, 1, [94, 125, 156]] += 1.
    diagnostics = {"reward_mean": 0.}
    SelectionObjective("cpu").shape_rollout(rollout, diagnostics)
    base = rollout[6].clone()
    KeeperTiming("cpu").shape_rollout(rollout, diagnostics)
    assert diagnostics["base_reward_mean"] == 0.
    assert diagnostics["reward_mean"] == pytest.approx(rollout[6].mean().item())
    assert diagnostics["timing"]["key_minus_estimate_ms"] == pytest.approx(-200. / 3, abs=.001)
    assert (rollout[6] - base)[0, 1] < .002
    assert "selection" in diagnostics
    assert timing_identity()["name"] == "keeper-timing-v1"
