"""CPU-only checks for paired Keeper evaluation under the final camera curriculum."""

import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import eval_ego_pair
from shoumen.ego_paired import _reset_camera_profile
from shoumen.ego_score import bilateral_evidence, counts, pair_shots
from shoumen.perception.ego_tof import RAMP_CONTROLS


def test_paired_camera_restarts_both_arms_from_same_draw():
    cam = SimpleNamespace(profile_rng=torch.Generator().manual_seed(104), steps=torch.ones(4))
    initial = cam.profile_rng.get_state()
    for profile, expected in (("light", 0), ("full", RAMP_CONTROLS)):
        draws = []
        for _ in range(2):
            assert _reset_camera_profile(cam, initial, profile) == expected
            assert cam.steps.tolist() == [expected] * 4
            draws.append(torch.rand(4, generator=cam.profile_rng))
            cam.steps.add_(5)
        assert torch.equal(*draws)


def test_bilateral_uses_consecutive_ticks_strictly_before_goal():
    # Alternating FL and FR never gives a simultaneous contact.
    assert not bilateral_evidence(np.array([9, 17] * 50), None)["bilateral_before_goal"]
    ticks = np.array([25] * 3 + [9] + [25] * 50)
    whole = bilateral_evidence(ticks, None)
    assert whole == dict(bilateral_before_goal=True, bilateral_100ms=True, first_bilateral_ms=2,
                         longest_bilateral_ms=100, total_bilateral_ms=106)
    scored = bilateral_evidence(ticks, 108)
    assert scored["total_bilateral_ms"] == 104
    assert scored["longest_bilateral_ms"] == 98 and not scored["bilateral_100ms"]
    assert not bilateral_evidence(ticks, 2)["bilateral_before_goal"]


def test_direction_and_timing_use_unblocked_ball_at_commit_plane():
    # A yaw of pi reverses lateral direction. Ignore the deadband and late submissions.
    rows = [dict(target_m=[1., 0., 0.], submit_ms=submit, submission_estimate_ms=3., key_ms=4.,
                 first_within_10cm_ms=1, commit_mid_m=[0., 0., 0.], commit_yaw_rad=yaw,
                 command_direction="left", touch_before_goal=True, non_goal_evidence="stationary",
                 goal=False, fall=False, invalid=False) for yaw, submit in ((0., 0), (math.pi, 0), (0., 0), (0., 3))]
    empty = [dict(observation_stop_ms=4, goal=True, goal_ms=4, goal_line_cross_xyz_m=None) for _ in rows]
    pos = np.array([[2., y, 0.] for y in (.3, .3, .07, -.3)])
    ball = np.stack((pos - [1, 0, 0], pos - [2, 0, 0]))
    pair_shots(rows, empty, dict(pos=pos), dict(ball=ball))
    summary = counts(rows)
    assert summary["directions"] == {"left": {"n": 1, "correct": 1}, "right": {"n": 1, "correct": 0}}
    assert summary["timing"]["key_minus_empty_ms"]["median"] == 2
    assert summary["timing"]["arrival_minus_empty_ms"]["median"] == -1
    assert summary["timing"]["estimate_minus_empty_ms"]["n"] == 3


@pytest.mark.parametrize("extra,expected", [([], "light"), (["--tof-profile", "full"], "full")])
def test_pair_cli_forwards_camera_profile_to_each_arm(tmp_path, monkeypatch, extra, expected):
    asset = tmp_path / "asset"
    asset.touch()
    out = tmp_path / "eval"
    monkeypatch.setattr(sys, "argv", ["eval_ego_pair.py", "--baseline", str(asset), "--candidate", str(asset),
                                     "--predictor", str(asset), "--calibration", str(asset),
                                     "--low-level-dir", str(tmp_path), "--out-dir", str(out), *extra])
    captures = []

    def capture(seed_dir, seed, arm, checkpoint, assets, reference=None):
        captures.append((seed, arm, assets[assets.index("--tof-profile") + 1]))
        row = dict.fromkeys(eval_ego_pair.SCORE_FIELDS, False)
        row.update(empty_on_target=True, empty_goal_ms=900, target_yz_m=[.2, .3], shot_side="left",
                   high=False, outcome="unresolved", unresolved=True)
        if arm == "candidate":
            row.update(bilateral_before_goal=True, bilateral_100ms=True, longest_bilateral_ms=104)
        return [dict(row, lane=i + 1) for i in range(eval_ego_pair.N_ENVS)]

    monkeypatch.setattr(eval_ego_pair, "_capture", capture)
    eval_ego_pair.main()
    assert captures == [(s, a, expected) for s in eval_ego_pair.SEEDS for a in ("baseline", "candidate")]
    result = json.loads((out / "comparison.json").read_text())
    assert result["tof_profile"] == expected
    assert result["empty_on_target"]["on_target_delta"]["bilateral_100ms"]["delta"] == 512
    assert result["empty_on_target"]["candidate"]["longest_bilateral_ms_when_present"]["median"] == 104
    assert result["empty_on_target"]["baseline"]["longest_bilateral_ms_when_present"]["n"] == 0
