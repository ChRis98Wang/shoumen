"""The ball-truth evaluator reads only the checkpoint's own observation protocol."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.eval_planner import _configure_observation, ready_for_command, summarize
from shoumen.learning.planner import INTERCEPT_VALID, LAST_SKILL, OBS_DIM


def test_truth_gate_needs_current_position_and_uncommitted_skill():
    obs = torch.zeros(3, OBS_DIM)
    obs[:2, INTERCEPT_VALID] = 1
    obs[[0, 2], LAST_SKILL] = 1
    obs[1, LAST_SKILL + 3] = 1
    assert ready_for_command("privileged-ball", obs).tolist() == [True, False, False]


def test_truth_configuration_has_no_camera_dependency(tmp_path):
    cfg = SimpleNamespace()
    identity = dict(vision_mode="privileged-ball", planner_reward="paper", preparation_steps=6)
    args = SimpleNamespace(predictor=None, calibration=None)
    assert _configure_observation(cfg, identity, args, tmp_path) == 6
    assert vars(cfg) == dict(vision_mode="privileged-ball", planner_reward="paper")
    assert not list(tmp_path.iterdir())
    for setting in ("predictor", "calibration"):
        with pytest.raises(ValueError, match="simulator truth"):
            _configure_observation(cfg, identity, SimpleNamespace(**(vars(args) | {setting: tmp_path})), tmp_path)


def test_camera_evaluation_still_copies_the_paired_predictor(tmp_path):
    cfg = SimpleNamespace()
    identity = dict(vision_mode="relative-depth", planner_reward="catch_v2", catch=dict(preparation_steps=6))
    out = tmp_path / "eval"
    out.mkdir()
    args = SimpleNamespace(predictor=None, calibration=tmp_path / "camera.json", checkpoint=tmp_path / "latest.pt")
    args.calibration.write_text("{}")
    with pytest.raises(ValueError, match="predictor"):
        _configure_observation(cfg, identity, args, out)
    (tmp_path / "predictor.pt").write_bytes(b"pair")
    assert _configure_observation(cfg, identity, args, out) == 6
    assert (out / "predictor.pt").read_bytes() == b"pair"
    assert cfg.predictor_path == str(out / "predictor.pt")
    assert cfg.calibration == str(args.calibration)


def test_gap_mae_only_counts_measured_key_windows():
    # The first two jumps reach their key at control 13. One lane ends early,
    # one reports invalid physics at the key, and one never commits.
    shape = (15, 5)
    data = {k: np.zeros(shape, dtype=bool)
            for k in ("end", "fell", "invalid", "goal", "visible", "ready", "touch", "held")}
    data.update({k: np.zeros(shape, dtype=int)
                 for k in ("skill", "side", "age", "touch_tick", "bilateral_ticks")})
    data["front_tick"] = np.zeros((*shape, 2), dtype=int)
    data["midpoint_error"] = np.zeros(shape)
    data["skill"][:, :4] = 3
    data["age"][:, :4] = np.arange(-5, 10)[:, None]
    data["target_gap"] = np.full(shape, .25)
    data["gap"] = np.full(shape, .5)
    data["gap"][12, :2] = [.23, .29]
    data["goal"][11, 2] = True
    data["invalid"][12, 3] = True
    data["end"][-1] = True
    rows, stats = summarize(data, 6)
    assert [r["key_gap_m"] for r in rows] == [.23, .29, None, None, None]
    for result in (stats["overall"], stats["skills"]["jump"]):
        assert result["key_gap_samples"] == 2
        assert result["key_gap_mae_m"] == pytest.approx(.03)
        assert result["key_gap_ok"] == 1
    assert stats["skills"]["stand"]["key_gap_mae_m"] is None
    assert stats["skills"]["dive"]["key_gap_samples"] == 0
