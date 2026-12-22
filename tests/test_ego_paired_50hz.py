"""Synthetic 500 Hz archives exercise the paired scorer without Kit or an old capture."""

from hashlib import sha256
import json

import numpy as np
import pytest

from shoumen.ego_score import FORECAST_MS, crossing, eta, score, validate_timeline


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
    """A dive at 200 ms intercepts a shot. Its empty-net replay scores at 956 ms."""
    empty = arm == "empty"
    n = 10 if empty else 60
    ticks = np.arange(1, n * 50 + 1)
    ms = ticks * 2
    controls = ticks[9::10]
    decisions = np.arange(n) * 100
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
             capture=controls[:, None] / 500, seen=~zero.astype(bool))
    last = decisions[:, None] == decisions[-1]
    action = np.zeros((n, 1, 14))
    if not empty:
        action[2, 0, 0] = 2
    obs = np.zeros((n, 1, 205))
    obs[:3, 0, 186] = 1
    obs[2, 0, 158] = 1
    features = np.zeros((n, 1, 6, 3))
    features[2, 0, 3:, 0] = [.52, .48, .40]
    rng = np.array([sha256(state.tobytes()).hexdigest() for state in states[:n]])
    np.savez(path / f"{arm}_decisions", ms=decisions, term=last & empty, trunc=last & (not empty),
             live=np.ones_like(last), invalid=np.zeros_like(last), end_goal=goal[4::5], end_touch=touch[4::5],
             obs=obs, features=features, action=action, proposed=action, rng=rng,
             eligible=decisions[:, None] == 200, accepted=action[..., 0] != 0, valid=obs[..., 158:159].astype(bool),
             first_active=np.full((n, 1), 20), gap=np.full((n, 1), .22), yaw=np.zeros((n, 1)),
             mid=np.zeros((n, 1, 3)), slots=np.zeros((n, 1, 4, 52)),
             points=np.broadcast_to([.4, 0, .1], (n, 1, 5, 3)))


def test_first_shot_pair_recovers_physics_ms_and_stable_stop(tmp_path):
    state = np.arange(60, dtype=np.uint8).reshape(60, 1, 1)
    np.savez(tmp_path / "rng", states=state)
    zeros = np.zeros((1, 3))
    pos = np.array([[1.8, 0, .1]])
    np.savez(tmp_path / "draw", position=pos, velocity=zeros, angular_velocity=zeros, target_yz=zeros[:, 1:],
             rolling=np.array([True]))
    for arm in ("A", "empty"):
        np.savez(tmp_path / f"{arm}_initial", world_origin=zeros, origin=zeros, axes=np.eye(3)[None],
                 root=np.array([[0., 0, 0, 0, 0, 0, 1]]), pos=pos, vel=zeros, spin=zeros, translation=zeros,
                 q=np.array([[0., 0, 0, 1]]), first_detection=np.array([True]), cam_delay=np.array([.08]),
                 weights=np.broadcast_to([0., 0, 0, 0, 1], (26, 2, 5)), toe_offsets=np.zeros((2, 3)))
        _archive(tmp_path, arm, state)
    out = tmp_path / "analysis"
    summary = score(tmp_path, None, out)
    row = json.loads((out / "shots.json").read_text())["A"][0]
    assert summary["A"]["empty_on_target"]["conservative_save"] == 1
    assert row["touch_ms"] == row["front_touch_ms"][0] == row["key_ms"] == 700
    assert row["submission_estimate_ms"] == row["cross_ms"] == row["empty_plane_ms"] == 700
    assert row["nearest_mid_ms"] == 678 and row["nearest_minus_ball_ms"] == -22
    assert row["first_within_10cm_ms"] == 578 and row["arrival_minus_ball_ms"] == -122
    assert row["key_error_m"] == pytest.approx(.022)
    assert row["end_ms"] == 6000 and row["empty_goal_ms"] == 956
    assert row["first_active_ms"] == 400 and row["outcome"] == "save"


def test_paired_replay_detects_different_sensor_draws():
    from shoumen.ego_score import check_rng

    states = np.arange(42, dtype=np.uint8).reshape(2, 7, 3)
    decisions = {"rng": np.array([sha256(row.tobytes()).hexdigest() for row in states])}
    assert check_rng(decisions, {"states": states}, "reference") == 2
    states[-1, -1, -1] ^= 1
    with pytest.raises(ValueError, match="RNG archive"):
        check_rng(decisions, {"states": states}, "candidate")
