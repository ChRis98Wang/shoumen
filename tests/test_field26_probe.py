from hashlib import sha256
import json

import pytest
import torch

from scripts.probe_field26 import Outcomes, checkpoint, confirmed_visibility


def test_confirmation_requires_two_visible_finite_points_within_ten_cm():
    point = torch.zeros(6, 3)
    other = point.clone()
    other[:, 0] = torch.tensor([.10, .1001, .01, .02, float("nan"), .08])
    other[5, 1] = .08
    seen = torch.tensor([True, True, False, True, True, True])
    other_seen = torch.tensor([True, True, True, False, True, True])
    assert confirmed_visibility(point, seen, other, other_seen).tolist() == [True] + [False] * 5
    assert seen.tolist() == [True, True, False, True, True, True]
    assert point.eq(0).all()


def test_count_once_per_scene_by_first_nonzero_command():
    result = Outcomes(4)
    result.record(torch.tensor([0, 1, 0, 2]))
    result.record(torch.tensor([0, 3, 1, 3]))
    people = torch.tensor([False, True, True, True])
    assert result.summary(people)["by_skill"] == [0, 2, 1, 0]
    assert result.summary(people)["command"] == 3
    assert result.summary(~people)["command"] == 0


def test_replay_requires_field_clock_camera_and_matching_checkpoint(tmp_path):
    camera = tmp_path / "camera.json"
    camera.write_bytes(b"test calibration")
    identity = dict(forecast_steps=[13, 14, 15], planner_hz=10, control_hz=30,
                    calibration_sha256=sha256(camera.read_bytes()).hexdigest())
    dr = dict(name="field", exposure_hz=50, publish_hz=10, policy_hz=10)
    weights = tmp_path / "latest.pt"

    def save():
        torch.save(dict(identity=identity, dec26_dr=dr, updates=2052), weights)
        manifest = dict(run="field26", iteration=2052, sha256=sha256(weights.read_bytes()).hexdigest())
        (tmp_path / "checkpoint.json").write_text(json.dumps(manifest))

    save()
    assert checkpoint(tmp_path, camera)[0]["identity"] == identity
    camera.write_bytes(b"different camera")
    with pytest.raises(ValueError, match="calibration"):
        checkpoint(tmp_path, camera)
    camera.write_bytes(b"test calibration")
    dr["exposure_hz"] = 10
    save()
    with pytest.raises(ValueError, match="clock"):
        checkpoint(tmp_path, camera)
    weights.write_bytes(b"replaced weights")
    with pytest.raises(ValueError, match="checkpoint"):
        checkpoint(tmp_path, camera)
