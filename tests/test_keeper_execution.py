"""Physical lift versus front-only reach, rapid rolling-shot reversals and censoring."""

import json

import numpy as np
import pytest
import torch

from shoumen.ego_gui import _status
from shoumen.ego_motion import motion_summary, motion_trace
from shoumen.ego_score import score, stats
from shoumen.learning import keeper_execution
from shoumen.learning.keeper_execution import ExecutionReward, ExecutionRewardMixin, SETTINGS
from shoumen.soccer.shooting import BALL
from test_ego_paired_50hz import _fixture, _read
from test_keeper_save import TrainingPitch


def test_only_sustained_unsupported_high_intercept_earns_one_peak():
    n = 11
    model = ExecutionReward(n, "cpu", jump_timing=True, steady_roll=True)
    z = torch.full((n,), .3)
    z[9] = BALL.radius
    model.reset(torch.arange(n), z)
    active = torch.ones(n).bool()
    active[6] = False
    support = torch.tensor([0, 4, 8, 12, 16, 0, 0, 0, 0, 0, 0])
    rise = torch.full((n,), .08)
    rise[5] = .02
    ball = torch.tensor([[.5, -.1, .9]]).repeat(n, 1)
    velocity = torch.tensor([[-5., 0., 0.]]).repeat(n, 1)
    velocity[7, 0] = 1.
    ball[8, 2] = .1
    mid = ball + .020 * velocity
    clean = torch.ones(n).bool()
    clean[10] = False
    failed = torch.zeros_like(clean)
    args = active, support, rise, ball, velocity, mid, clean, failed
    assert not model.jump(*args).any()
    payout = model.jump(*args)
    assert payout[0] == SETTINGS.jump_bonus and not payout[1:].any()
    assert not model.jump(*args).any()
    failed[0] = True
    assert torch.equal(model.jump(*args), -payout)
    assert not model.jump(*args).any()


def test_rolling_separates_feedback_and_targets_waives_impact_and_caps_each_lane():
    model = ExecutionReward(6, "cpu", jump_timing=False, steady_roll=True)
    model.reset(torch.arange(6), torch.tensor([BALL.radius] * 5 + [.22]))
    clean = torch.tensor([0, 0, 0, 0, 38, 0])
    active = torch.ones(6).bool()
    def step(i):
        # Actual chatter, command chatter, normal reach, tiny ripple, impact, aerial shot.
        q = torch.zeros(6, 6)
        target = torch.zeros_like(q)
        q[[0, 4, 5], 0] = (i % 2) * .05
        target[1, 3] = (i % 2) * .05
        q[2, 2] = min(i, 2) * .08
        q[3, 0] = (i % 2) * .004
        return model.roll(active, q, target, torch.full((6,), 10 * (i + 1)), clean)
    for i in range(3):
        assert not step(i).any()
    cost = -step(3)
    assert cost[0] > cost[1] > 0 and not cost[2:].any()
    for i in range(4, 30):
        step(i)
    assert model.cost[0] == model.cost[1] == model.cost[4] == pytest.approx(SETTINGS.max_roll_cost)
    assert not model.cost[[2, 3, 5]].any()
    model.reset(torch.tensor([0]), torch.tensor([.25]))
    assert not model.history[0].any() and model.cost[0] == 0 and not model.rolling[0]
    assert model.cost[1] > 0 and model.history[1].any()


def test_reward_composes_with_save_profile_without_changing_the_actors_observation(monkeypatch):
    class Combined(ExecutionRewardMixin, TrainingPitch):
        pass
    env = Combined()
    env.enable_save_reward("combined")
    env.enable_execution_reward(dict(steady_roll=True, jump_timing=True))
    env.core._previous_q = torch.zeros(1, 12)
    env.core._targets = torch.zeros(1, 15, 12)
    env.core._actual_feet = torch.zeros(1, 2, 3)
    env.core._initial_height = torch.tensor([5.2])
    env.ball_position = env._previous_ball
    monkeypatch.setattr(keeper_execution, "ground_mask", lambda b: torch.tensor([12]))
    obs, reward, _, _, info = env.step(None)
    metrics = info["metrics"]
    assert obs == {} and metrics["jump_reward_sum"] == metrics["roll_reward_sum"] == 0
    torch.testing.assert_close(reward.sum(), metrics["save_reward_sum"])


def test_recorded_support_is_distinct_from_a_raised_front_pair_and_unknown_if_censored():
    count = 30
    data = dict(support=np.full((count, 2), 12), feet=np.zeros((count, 2, 2, 3)), pose=np.zeros((count, 2, 7)))
    data["support"][9:12, 0] = 0
    data["support"][8, 0] = 16  # The body is still grounded.
    data["feet"][7:17, :, :, 2] = 1.02
    row = dict(submit_ms=100, first_active_ms=200, observation_stop_ms=560, key_ms=440,
               empty_on_target=True, empty_goal_line_xyz_m=[0., .5, .94], skill_name="jump", rolling=False)
    air, ground = (motion_trace(data, i, row) for i in range(2))
    assert air["first_air_ms"] == 200 and air["flight_by_key"] and not air["rear_loaded_through_key"]
    assert ground["rear_loaded_through_key"] and not ground["flight_by_key"]
    assert air["peak_front_z_m"] == ground["peak_front_z_m"] == 1.02
    assert ground["front_z_at_key_m"] == 0.
    short = motion_trace(data, 0, dict(row, observation_stop_ms=219))
    assert all(short[k] is None for k in ("first_air_ms", "flight_by_key", "rear_loaded_through_key", "front_z_at_key_m"))
    summary = motion_summary([dict(row, **info) for info in (air, ground, short)] + [dict(row, skill_name="dive")], stats)
    assert summary["high_n"] == 4 and summary["high_jumps"] == 3
    assert summary["support_known_to_key"] == 2 and summary["support_unknown_to_key"] == 1
    assert summary["rear_loaded_through_key"] == summary["flight_by_key"] == 1


def test_gui_marks_rear_support_and_control_end_at_key():
    fields = dict.fromkeys(("goal", "fell", "held", "invalid"), torch.zeros(2))
    row = dict(**fields, skill=torch.tensor([3, 3]), start=torch.tensor([5, 5]), frame=torch.tensor([16, 15]),
               front=torch.zeros(2, 2), support=torch.tensor([12, 0]), feet=torch.ones(2, 2, 3), key_z=torch.tensor([1.1, .90]))
    status = _status(row)
    assert status[:, 7:].tolist() == [[12, 12, 1000, 1100], [0, 11, 1000, 900]]


def test_rolling_archive_reports_joint_chatter_and_legacy_absence(tmp_path):
    _fixture(tmp_path)
    score(tmp_path, None, tmp_path / "old")
    old = json.loads((tmp_path / "old/shots.json").read_text())["A"][0]
    assert old["rear_loaded_through_key"] is old["rolling_q_reversal_rad"] is None
    controls = _read(tmp_path / "A_controls.npz")
    n = len(controls["tick"])
    q = np.zeros((n, 1, 6))
    q[12:16, 0, 4] = [0, .03, 0, .03]
    q[33:37, 0, 4] = [0, .15, 0, .15]  # First impact at 700 ms.
    controls.update(support=np.full((n, 1), 12), front_q=q, front_target=.5*q)
    np.savez(tmp_path / "A_controls.npz", **controls)
    score(tmp_path, None, tmp_path / "new")
    row = json.loads((tmp_path / "new/shots.json").read_text())["A"][0]
    assert row["rear_loaded_through_key"] and row["outcome"] == old["outcome"] == "save"
    assert row["rolling_q_reversal_rad"] == pytest.approx(.03)
    summary = json.loads((tmp_path / "new/summary.json").read_text())["motion"]
    assert summary["rolling_n"] == 1 and summary["rolling_target_reversal_rad"]["p90"] == .015
    del controls["support"]
    np.savez(tmp_path / "A_controls.npz", **controls)
    with pytest.raises(ValueError, match="missing fields"):
        score(tmp_path, None, tmp_path / "bad")


def test_40ms_reversals_survive_one_plateau_and_exclude_prior_waiting():
    from shoumen.ego_motion import _reversals

    model = ExecutionReward(1, "cpu", jump_timing=False, steady_roll=True)
    model.reset(torch.tensor([0]), torch.tensor([BALL.radius]))
    values = [.05, .05, 0., 0., .05, .05, 0., 0., .05, .05]
    for i, value in enumerate(values):
        q = torch.full((1, 6), value)
        result = model.roll(torch.tensor([i >= 2]), q, q, torch.tensor([(i + 1) * 10]), torch.tensor([0]))
        assert (result.item() < 0) == (i >= 8)
    q = np.array(values[2:])[:, None]
    times = np.arange(len(q)) * 20 + 20
    assert _reversals(q, times, None) == pytest.approx(.05)
    assert _reversals(q, times, 100) == 0
