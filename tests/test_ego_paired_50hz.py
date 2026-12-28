"""Synthetic 500 Hz archives exercise the paired scorer without Kit or an old capture."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from shoumen.ego_score import (
    DECISION_MS, FORECAST_MS, STEPS, crossing, eta, fixed_gap_action, goal_dimensions, goal_region,
    score, validate_timeline,
)


def test_nonuniform_forecast_intervals():
    assert FORECAST_MS.tolist() == [440, 460, 500]
    x = np.array([0.8, 0.6, 0.2])
    for plane, arrival in ((0.7, 450), (0.6, 460), (0.4, 480), (0.2, 500)):
        assert eta(x, 100, plane) == (arrival + 100, "interpolated")
    assert eta(x, 100, 0.) == (620, "extrapolated")
    assert eta(np.array([0.8, 0.6, 0.595]), 0, 0.5)[0] is None
    assert crossing(np.array([[2., 0, 0], [1., 0, 0], [0., 0, 0]]), 0.25)[0] == 3.5
    with pytest.raises(ValueError, match="controls per decision"):
        validate_timeline("A", {"tick": [33, 66, 100]}, {"ms": [0]}, {}, 1)


def _archive(path, arm, states):
    """A dive intercepts a shot at 700 ms. Its empty-net replay scores at 956 ms."""
    empty = arm == "empty"
    reactive = DECISION_MS == 20
    n = (956 + DECISION_MS - 1) // DECISION_MS if empty else STEPS
    ticks = np.arange(1, n * DECISION_MS // 2 + 1)
    ms = ticks * 2
    controls = ticks[9::10]
    decisions = np.arange(n) * DECISION_MS
    xyz = np.zeros((len(ticks), 1, 3))
    xyz[:, 0, 0] = 1.8 - .002 * ms
    xyz[:, 0, 2] = .1
    if not empty:
        xyz[399:, 0, 0] = .2
    toes = np.zeros((len(ticks), 1, 2, 7))
    toes[:, 0, :, 0] = .4 + (ms[:, None] - 678) * .001
    toes[:, 0, :, 1] = (.11, -.11)
    toes[..., 2] = .1
    toes[..., 6] = 1
    contacts = np.zeros((len(ticks), 1), dtype=int)
    if not empty:
        contacts[349] = 1 | 8
    np.savez(path / f"{arm}_physics", ball=xyz, toes=toes, contacts=contacts)
    zero = np.zeros((len(controls), 1), dtype=int)
    goal = np.where(controls[:, None] >= 478, 478, 0) if empty else zero
    touch = zero if empty else np.where(controls[:, None] >= 350, 350, 0)
    pose = np.zeros((len(controls), 1, 7))
    pose[..., 6] = 1
    np.savez(path / f"{arm}_controls", tick=controls, ball=xyz[controls - 1], feet=toes[controls - 1, :, :, :3],
             pose=pose, velocity=np.zeros_like(pose[..., :3]), frame=np.arange(len(controls))[:, None],
             start=zero + 20, touch=touch, goal=goal, front=np.stack((touch, zero), -1),
             ground=zero, post=zero, invalid=zero.astype(bool), fell=zero.astype(bool), held=zero.astype(bool),
             capture=controls[:, None] // 50 / 10, seen=~zero.astype(bool))
    last = decisions[:, None] == decisions[-1]
    action = np.zeros((n, 1, 14))
    commit = 15 if reactive else 2
    if not empty:
        action[commit, 0, 0] = 2
    obs = np.zeros((n, 1, 205))
    obs[:commit + 1, 0, 186] = 1
    obs[commit, 0, 158] = 1
    if reactive:
        # First eligible at 180 ms, with one 20 ms interval without a valid track.
        obs[9:commit, 0, 158] = 1
        obs[12, 0, 158] = 0
    slots = np.zeros((n, 1, 4, 52))
    slots[commit, 0, -2:, 6:8] = [[.2, 1], [.1, 1]]
    features = np.zeros((n, 1, 6, 3))
    features[commit, 0, 3:, 0] = [.52, .48, .40]
    step = DECISION_MS // 20
    rng = np.array([sha256(state.tobytes()).hexdigest() for state in states[:n]])
    np.savez(path / f"{arm}_decisions", ms=decisions, term=last & empty, trunc=last & (not empty),
             live=np.ones_like(last), invalid=np.zeros_like(last), end_goal=goal[step-1::step], end_touch=touch[step-1::step],
             obs=obs, features=features, action=action, proposed=action, rng=rng,
             eligible=obs[..., 158].astype(bool), accepted=action[..., 0] != 0, valid=obs[..., 158:159].astype(bool),
             first_active=np.full((n, 1), 20), gap=np.full((n, 1), .22), yaw=np.zeros((n, 1)),
             mid=np.zeros((n, 1, 3)), slots=slots,
             points=np.broadcast_to([.4, 0, .1], (n, 1, 5, 3)))


def _fixture(tmp_path, **extra):
    state = np.arange(STEPS, dtype=np.int32).astype(np.uint8).reshape(STEPS, 1, 1)
    np.savez(tmp_path / "rng", states=state)
    zeros = np.zeros((1, 3))
    pos = np.array([[1.8, 0, .1]])
    np.savez(tmp_path / "draw", position=pos, velocity=zeros, angular_velocity=zeros, target_yz=zeros[:, 1:],
             rolling=np.array([True]))
    for arm in ("A", "empty"):
        np.savez(tmp_path / f"{arm}_initial", world_origin=zeros, origin=zeros, axes=np.eye(3)[None],
                 root=np.array([[0., 0, 0, 0, 0, 0, 1]]), pos=pos, vel=zeros, spin=zeros, translation=zeros,
                 q=np.array([[0., 0, 0, 1]]), first_detection=np.array([True]), cam_delay=np.array([.08]),
                 weights=np.broadcast_to([0., 0, 0, 0, 1], (26, 2, 5)), toe_offsets=np.zeros((2, 3)), **extra)
        _archive(tmp_path, arm, state)


def test_first_shot_pair_recovers_physics_ms_and_stable_stop(tmp_path):
    _fixture(tmp_path)
    out = tmp_path / "analysis"
    summary = score(tmp_path, None, out)
    row = json.loads((out / "shots.json").read_text())["A"][0]
    assert summary["definitions"]["goal_width_m"] == 1.50
    assert summary["definitions"]["goal_height_m"] == .90
    assert summary["definitions"]["curve_profile"] == "legacy"
    assert row["empty_goal_region"] == "legacy_opening"
    assert summary["A"]["empty_on_target"]["conservative_save"] == 1
    assert row["touch_ms"] == row["front_touch_ms"][0] == row["key_ms"] == 700
    assert row["submission_estimate_ms"] == row["cross_ms"] == row["empty_plane_ms"] == 700
    assert row["nearest_mid_ms"] == 678 and row["nearest_minus_ball_ms"] == -22
    assert row["first_within_10cm_ms"] == 578 and row["arrival_minus_ball_ms"] == -122
    assert row["key_error_m"] == pytest.approx(.022)
    assert row["end_ms"] == 6000 and row["empty_goal_ms"] == 956
    assert row["first_active_ms"] == 400 and row["outcome"] == "save"
    assert row["actual_gap_at_empty_m"] == pytest.approx(.22)
    assert row["mid_to_empty_at_cross_m"] == pytest.approx(.022)
    assert row["target_minus_empty_yz_m"] == [0., 0.]
    assert row["unresolved_reason"] is None


def _read(path):
    with np.load(path, allow_pickle=False) as loaded:
        return dict(loaded)


def test_scoring_preserves_captured_opening_and_refuses_mixed_goals(tmp_path):
    goal = dict(goal_width_m=1.80, goal_height_m=1.20)
    _fixture(tmp_path, **goal, curve_profile="goal180")
    out = tmp_path / "ok"
    summary = score(tmp_path, None, out)
    assert goal_dimensions(summary["definitions"]) == goal
    assert summary["definitions"]["curve_profile"] == "goal180"
    assert goal_dimensions(json.loads((out / "pair_checks.json").read_text())) == goal
    records = json.loads((out / "shots.json").read_text())
    assert all(goal_dimensions(records[arm][0]) == goal for arm in ("A", "empty"))
    initial = _read(tmp_path / "empty_initial.npz")
    for key in goal:
        initial.pop(key)
    np.savez(tmp_path / "empty_initial", **initial)
    with pytest.raises(ValueError, match="goal_width_m"):
        score(tmp_path, None, tmp_path / "mixed")
    with pytest.raises(ValueError, match="Incomplete goal"):
        goal_dimensions(dict(goal_width_m=1.80))


def test_goal_regions_include_sides_and_both_top_corners():
    # Ball radius is ~9.7 cm. A centre at y=0.70 no longer fits the legacy opening.
    assert goal_region([0., .65, .80]) == "legacy_opening"
    assert goal_region([0., .1, 1.1]) == "top_extension"
    for sign, side in ((1, "left"), (-1, "right")):
        assert goal_region([0., sign * .70, .7]) == side + "_extension"
        assert goal_region([0., sign * .80, 1.1]) == side + "_top_corner"
    assert goal_region(None) == "unknown"


def test_fixed_gap_audits_only_the_committed_gap(tmp_path):
    _fixture(tmp_path)
    data = _read(tmp_path / "A_decisions.npz")
    data["action"][2, 0, 13] = fixed_gap_action(.22)
    np.savez(tmp_path / "A_decisions", **data)
    with pytest.raises(ValueError, match="proposal"):
        score(tmp_path, None, tmp_path / "missing_manifest")
    np.savez(tmp_path / "original_packet", fire=np.array([2]), fixed_gap_m=.22,
             packet=data["action"][2], points=data["points"][2], gap=data["gap"][2])
    assert score(tmp_path, None, tmp_path / "ok")["definitions"]["fixed_gap_m"] == .22
    data["action"][2, 0, 12] = -.6
    np.savez(tmp_path / "A_decisions", **data)
    with pytest.raises(ValueError, match="proposal"):
        score(tmp_path, None, tmp_path / "invalid")


def test_reactive_pair_reuses_images_until_next_camera_tick(tmp_path):
    subprocess.run([sys.executable, "-B", __file__, str(tmp_path)], check=True,
                   env={**os.environ, "SHOUMEN_EGO_TIMING": "reactive"})


def _reactive_pair(tmp_path):
    _fixture(tmp_path, ego_timing=np.array("reactive"))
    summary = score(tmp_path, None, tmp_path / "ok")
    row = json.loads((tmp_path / "ok/shots.json").read_text())["A"][0]
    assert row["key_ms"] == row["empty_plane_ms"] == row["submission_estimate_ms"] == 700
    assert row["first_ready_ms"] == 180 and row["submit_ms"] == 300
    assert row["submit_wait_ms"] == 120 and row["eligible_wait_ms"] == 100
    assert row["earliest_key_minus_empty_ms"] == -120
    assert [x["ms"] for x in row["camera"]["exposures"]] == [0, 100, 200, 300]
    assert summary["definitions"]["camera_hz"] == 10 and summary["definitions"]["planner_hz"] == 50
    data = _read(tmp_path / "A_controls.npz")
    data["capture"][0] = .02
    np.savez(tmp_path / "A_controls", **data)
    with pytest.raises(ValueError, match="camera exposure cadence mismatch"):
        score(tmp_path, None, tmp_path / "invalid")


def test_people_pair_rejects_sensor_changes_and_ignores_unavailable_images(tmp_path):
    base, candidate = tmp_path / "clear", tmp_path / "people"
    for path in (base, candidate):
        path.mkdir()
        frame = np.zeros((1, 49))
        if path == candidate:
            frame[0, -1] = 2.
        layout = np.zeros((1, 2, 6))
        layout[0, 0, 0] = 3.
        _fixture(path, first_image_features=frame, people_layout=layout, walking_people=np.array(True))
        pixels = np.zeros((61, 1), dtype=np.int32)
        if path == candidate:
            pixels[:3, 0] = [10, 15, 8]
        received = np.ones((61, 1), dtype=bool)
        received[0] = False
        np.savez(path / "people_ab", arm=path.name, checkpoint_sha256="frozen", predictor_sha256="predictor",
                 sensor_rng=np.zeros((61, 3, 16)), ms=np.arange(61)*100, received=received, pixels=pixels)
    for name in ("empty_initial", "empty_decisions", "empty_controls", "empty_physics"):
        (candidate / f"{name}.npz").unlink()
    score(base, None, base / "ok")
    score(candidate, base, candidate / "ok")
    row = json.loads((candidate / "ok/shots.json").read_text())["A"][0]
    assert row["people_count"] == 1
    assert row["people_frames"] == [dict(capture_ms=100, available_ms=200, pixels=15)]
    log = _read(candidate / "people_ab.npz")
    log["sensor_rng"][5, 0, 0] += 1
    np.savez(candidate / "people_ab", **log)
    with pytest.raises(ValueError, match="sensor_rng"):
        score(candidate, base, candidate / "invalid")


def test_paired_replay_detects_different_sensor_draws():
    from shoumen.ego_score import check_rng

    states = np.arange(42, dtype=np.uint8).reshape(2, 7, 3)
    decisions = {"rng": np.array([sha256(row.tobytes()).hexdigest() for row in states])}
    assert check_rng(decisions, {"states": states}, "reference") == 2
    states[-1, -1, -1] ^= 1
    with pytest.raises(ValueError, match="RNG archive"):
        check_rng(decisions, {"states": states}, "candidate")


if __name__ == "__main__":
    _reactive_pair(Path(sys.argv[1]))
