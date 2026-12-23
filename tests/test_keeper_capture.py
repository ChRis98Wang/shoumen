"""Synthetic CPU batches for the Keeper training-only capture supplement."""

import json
import math

import pytest
import torch

from shoumen.learning.keeper_capture import CAPTURE, KeeperCaptureReward, capture_identity
from shoumen.soccer.shooting import BALL
from shoumen.timing import CONTROL_HZ, PHYSICS_HZ


def _frame(n=1, *, approach=5., distance=0., touched=False, ticks=0):
    ball = torch.tensor([.45, .1, .4]).repeat(n, 1)
    half = CAPTURE.target_gap_m / 2
    return dict(
        ball=ball, feet=ball[:, None] + torch.tensor([[-distance, half, 0.], [-distance, -half, 0.]]),
        ball_relative_velocity=torch.tensor([-float(approach), 0., 0.]).repeat(n, 1),
        heading_rad=torch.zeros(n), committed=torch.ones(n, dtype=torch.bool),
        robot_touch_tick=torch.full((n,), 200 if touched else 0), bilateral_ticks=torch.full((n,), ticks),
        valid=torch.ones(n, dtype=torch.bool), fell=torch.zeros(n, dtype=torch.bool),
        scored=torch.zeros(n, dtype=torch.bool),
    )


def test_two_toe_geometry_at_approach_is_ordered_local_and_uses_worse_toe():
    data = _frame(6)
    feet = data["feet"]
    feet[1, 1, 2] += .08
    feet[2, 1, 2] += .17
    feet[3, 1, 1] = feet[3, 0, 1]
    feet[4] = feet[4].flip(0)
    data["heading_rad"][5] = math.pi / 2
    data["feet"][5] = data["ball"][5] + torch.tensor([[-.11, 0., 0.], [.11, 0., 0.]])
    reward = KeeperCaptureReward(6, "cpu")
    score = reward.step(**data)
    assert score[0] == pytest.approx(.25)
    assert 0 < score[1] < score[0]
    assert not score[2:5].any()
    assert score[5] == pytest.approx(score[0])
    assert not reward.step(**data).any()


def test_trailing_toe_gets_dense_feedback_but_a_single_contact_cannot_claim_braking():
    reward = KeeperCaptureReward(2, "cpu")
    assert not reward.step(**_frame(2, distance=.4)).any()
    data = _frame(2, approach=.1, touched=True)
    data["feet"][0, 1, 2] += .4
    data["feet"][1, 1, 2] += .10
    first = reward.step(**data)
    assert first[0] == 0 and 0 < first[1] < CAPTURE.geometry_gain
    data["feet"][1, 1, 2] -= .10
    improved = reward.step(**data)
    assert improved[1] > 0 and first[1] + improved[1] == pytest.approx(CAPTURE.geometry_gain)
    for _ in range(CAPTURE.follow_through_steps - 2):
        assert not reward.step(**data).any()
    data["feet"][0, 1, 2] -= .4
    assert not reward.step(**data).any()


def test_speed_credit_requires_real_slowing_and_current_bilateral_force():
    reward = KeeperCaptureReward(4, "cpu")
    pre = _frame(4, distance=.3)
    pre["ball_relative_velocity"][3, 0] = -1.
    assert not reward.step(**pre).any()
    impact = _frame(4, touched=True, ticks=10)
    impact["ball_relative_velocity"][:, 0] = torch.tensor([5., 1., .1, 1.])
    score = reward.step(**impact)
    assert score[2] > score[1] > score[0] > CAPTURE.geometry_gain
    assert score[3] == pytest.approx(score[0])
    # A fast rebound followed by low speed in free flight cannot combine
    # the old contact duration with the new speed.
    assert not reward.step(**_frame(4, touched=True, approach=0.)).any()


def test_duration_caps_at_100_ms_and_repeated_contacts_do_not_farm_reward():
    reward = KeeperCaptureReward(2, "cpu")
    assert CAPTURE.sustained_ticks == PHYSICS_HZ // 10
    assert CAPTURE.follow_through_steps == CONTROL_HZ // 10
    total = reward.step(**_frame(2))
    for ticks in (1, 11, 21, 31, 41, 50):
        extra = reward.step(**_frame(2, approach=.15, touched=True, ticks=ticks))
        assert (extra > 0).all()
        total += extra
    torch.testing.assert_close(total, torch.full_like(total, 1.15))
    for ticks in (60, 0, 1, 50):
        assert not reward.step(**_frame(2, approach=0., touched=True, ticks=ticks)).any()
    reward.reset(torch.tensor([1]))
    assert reward.step(**_frame(2)).tolist() == pytest.approx([0., CAPTURE.geometry_gain])


def test_passive_touch_late_commit_stationary_and_invalid_rows_are_excluded():
    reward = KeeperCaptureReward(8, "cpu")
    data = _frame(8)
    data["committed"][0] = False
    data["robot_touch_tick"][1] = 5
    data["ball_relative_velocity"][2, 0] = 0.
    data["valid"][3] = False
    data["scored"][4] = True
    data["fell"][5] = True
    data["ball"][6, 0] = BALL.radius - .01
    data["feet"][7, 0, 0] = torch.nan
    assert not reward.step(**data).any()
    assert not reward.step(**_frame(8, touched=True, approach=.1, ticks=50)).any()
    reward.reset(slice(None))
    assert (reward.step(**_frame(8)) > 0).all()
    identifier = json.loads(json.dumps(capture_identity()))
    assert len(identifier["sha256"]) == 64
