"""Regression cases for the 10 Hz decision to 30 Hz skill handoff."""

import numpy as np
import pytest

from scripts.eval_planner import ready_for_command, summarize
from shoumen.eval_metrics import heading_stats


def test_relative_forecast_and_waiting_required_even_with_visible_ball():
    import torch
    from shoumen.learning.planner import INTERCEPT_VALID, LAST_SKILL, OBS_DIM

    obs = torch.zeros(3, OBS_DIM)
    obs[1:, INTERCEPT_VALID] = 1
    obs[:2, LAST_SKILL] = 1
    obs[2, LAST_SKILL + 2] = 1
    visible = torch.zeros(3, 6, dtype=torch.bool)
    visible[[0, 2], -2:] = True
    assert ready_for_command("relative-depth", obs, visible).tolist() == [False, True, False]
    for mode in ("depth", "ego-depth", "oracle"):
        with pytest.raises(ValueError, match="protocol"):
            ready_for_command(mode, obs, visible)


def test_first_shot_uses_physical_key_after_preparation_and_first_contact():
    n = 2
    t = 30
    data = {key: np.zeros((t, n), dtype=bool) for key in
            ("end", "fell", "invalid", "goal", "visible", "ready", "touch", "held")}
    data.update({key: np.zeros((t, n), dtype=int) for key in
                 ("skill", "side", "age", "touch_tick", "bilateral_ticks")})
    data["front_tick"] = np.zeros((t, n, 2), dtype=int)
    for key in ("gap", "target_gap", "midpoint_error"):
        data[key] = np.full((t,n), 0.2)
    data["skill"][6:] = 3
    data["age"][6:] = np.arange(-5, t-11)[:, None]
    data["side"][6:] = -1
    data["visible"][3:] = True
    data["ready"][6:] = True
    data["end"][-1] = True
    data["goal"][16, 0] = True
    data["touch_tick"][17:] = 580
    data["front_tick"][18:, :, 1] = 610
    data["touch"][17:] = True
    data["midpoint_error"][18] = 0.02
    data["held"][23] = True
    rows, stats = summarize(data, 6)
    assert not rows[0]["key_reached"] and rows[0]["first_touch_tick"] is None
    assert rows[1]["key_hit"] and rows[1]["first_ready_decision"] == 2
    assert rows[1]["first_touch_tick"] == 580 and rows[1]["first_front_tick"] == 610
    assert stats["overall"]["held"] == 1 and stats["overall"]["retained_at_timeout"] == 0
    assert stats["overall"]["committed_without_gate"] == 0
    with pytest.raises(ValueError, match="decision boundary"):
        summarize(data, 0)


def test_heading_is_wrapped_and_must_hold_for_the_entire_last_second():
    yaw = np.deg2rad(np.full(50, -177.))
    initial = np.deg2rad(179.)
    result = heading_stats(yaw, initial, True, True)
    assert result["terminal_yaw_error_deg"] == pytest.approx(4.0)
    assert result["strict_facing_pass"]
    yaw[-30] = 0.
    assert not heading_stats(yaw, initial, True, True)["stable_facing_last_second"]
    assert heading_stats(yaw, initial, True, True, invalid=True)["terminal_yaw_error_deg"] is None
