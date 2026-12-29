"""CPU-only checks for paired Keeper evaluation under the final camera curriculum."""

import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import eval_ego_pair
from shoumen.ego_paired import _PairedExposures, _play_action, _reset_camera_profile
from shoumen.ego_score import bilateral_evidence, counts, pair_shots
from shoumen.perception.ego_tof import RAMP_CONTROLS
from shoumen.soccer.goal_regions import BALL_RADIUS_M
from shoumen.soccer.shooting import BALL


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


def test_pair_refuses_legacy_shots_with_identical_launch_id_and_new_opening():
    assert BALL_RADIUS_M == BALL.radius
    old = dict(lane=1, empty_on_target=True, target_yz_m=[.1, .2], empty_goal_ms=880)
    with pytest.raises(ValueError, match="Different goal dimensions"):
        eval_ego_pair.compare([old], [dict(old, goal_width_m=1.8, goal_height_m=1.2)])
    with pytest.raises(ValueError, match="Different command curve profiles"):
        eval_ego_pair.compare([old], [dict(old, curve_profile="goal180")])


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
    assert summary["timing"]["abs_estimate_minus_empty_ms"]["p90"] == 1
    assert rows[0]["target_minus_empty_yz_m"].tolist() == [-.3, 0.]


def test_unresolved_diagnostics_preserve_outcomes_and_censor_early_resets():
    row = dict(target_m=[.5, 0., 0.], submit_ms=0, submission_estimate_ms=2., key_ms=4.,
               first_within_10cm_ms=1, commit_mid_m=[0., 0., 0.], commit_yaw_rad=0.,
               command_direction="left", touch_before_goal=True, non_goal_evidence=None,
               goal=False, fall=False, invalid=False)
    rows = [dict(row, observation_stop_ms=stop, tail_min_x_m=x) for stop, x in [(2, .05), (4, .3), (4, 2.)]]
    empty = [dict(observation_stop_ms=4, goal=True, goal_ms=4, goal_line_cross_xyz_m=None) for _ in rows]
    pos = np.array([[2., 0., 0.]] * 3)
    ball = np.stack((pos - [1, 0, 0], pos - [2, 0, 0]))
    toes = np.zeros((2, 3, 2, 7))
    toes[0, :, 0, 1], toes[1, :, 0, 1] = .2, .3
    toes[..., 6] = 1.
    pair_shots(rows, empty, dict(pos=pos, world_origin=pos*0, toe_offsets=np.zeros((2, 3))),
               dict(ball=ball), dict(toes=toes))
    assert rows[0]["actual_gap_at_empty_m"] is None and rows[1]["actual_gap_at_empty_m"] == pytest.approx(.25)
    assert counts(rows)["conservative_save"] == 0 and counts(rows)["unresolved"] == 3
    assert counts(rows)["unresolved_reasons"] == dict(near_or_behind_goal_line=1, inside_one_metre=1,
                                                       not_continuously_outbound=1)


def test_fixed_gap_only_changes_the_executed_command():
    proposed = torch.full((4, 14), .8)
    proposed[:, 0] = torch.tensor([1., 2., 0., 3.])
    original = proposed.clone()
    live = torch.tensor([True, True, True, False])
    eligible = torch.tensor([True, False, True, True])
    actual = _play_action(proposed, live, eligible, .22)
    assert torch.equal(original, proposed)
    assert actual[0, 13].item() == pytest.approx(-.6)
    assert torch.equal(actual[1:3], proposed[1:3]) and not actual[3].any()


def test_people_recorder_preserves_draws_and_counts_only_surviving_pixels():
    def run(arm):
        people = SimpleNamespace(render=lambda x: x.fill_(True), record_occlusion=False)
        cam = SimpleNamespace(profile_rng=torch.Generator(), record_depth=None, training_chunk=2, people=people)

        def capture(ids):
            people.occluded = torch.zeros(2, 2, 2, dtype=torch.bool)
            people.render(people.occluded)
            if cam.record_depth is not None:
                cam.record_depth(torch.eye(2).repeat(2, 1, 1), torch.tensor([True, False]))

        env = SimpleNamespace(_capture=capture, _camera=cam, _ticks=0, num_envs=2, device="cpu",
                              _vision_rng=torch.Generator(), _rates_rng=torch.Generator())
        log = _PairedExposures(env, arm)
        env._capture(torch.arange(2))
        env._ticks = 50
        env._capture(None)
        env._capture(torch.tensor([1]))
        log.close()
        assert env._capture is capture and cam.record_depth is None
        assert [f["ms"] for f in log.frames] == [0, 100]
        return log.frames[0]

    clear, people = run("clear"), run("people")
    assert torch.equal(clear["sensor_rng"], people["sensor_rng"])
    assert not clear["pixels"].any() and people["pixels"].tolist() == [2, 2]


@pytest.mark.parametrize("extra,expected", [([], "light"), (["--tof-profile", "full"], "full"),
                                            (["--candidate-gap-m", ".22", "--all-seeds"], "light")])
def test_pair_cli_forwards_camera_profile_to_each_arm(tmp_path, monkeypatch, extra, expected):
    asset = tmp_path / "asset"
    asset.touch()
    out = tmp_path / "eval"
    monkeypatch.setattr(sys, "argv", ["eval_ego_pair.py", "--baseline", str(asset), "--candidate", str(asset),
                                     "--predictor", str(asset), "--calibration", str(asset),
                                     "--low-level-dir", str(tmp_path), "--out-dir", str(out), *extra])
    captures = []

    def capture(seed_dir, seed, arm, checkpoint, assets, reference=None):
        assert ("--fixed-gap-m" in assets) == (arm == "candidate" and "--candidate-gap-m" in extra)
        captures.append((seed, arm, assets[assets.index("--tof-profile") + 1]))
        row = dict.fromkeys(eval_ego_pair.SCORE_FIELDS, False)
        row.update(empty_on_target=True, empty_goal_ms=900, target_yz_m=[.78, 1.05], shot_side="left",
                   high=True, outcome="unresolved", unresolved=True, **eval_ego_pair.GOAL, curve_profile=eval_ego_pair.CURVE_PROFILE,
                   empty_goal_region="left_top_corner")
        if arm == "candidate":
            row.update(bilateral_before_goal=True, bilateral_100ms=True, longest_bilateral_ms=104)
        return [dict(row, lane=i + 1) for i in range(eval_ego_pair.N_ENVS)]

    monkeypatch.setattr(eval_ego_pair, "_capture", capture)
    eval_ego_pair.main()
    seeds = eval_ego_pair.ALL_SEEDS if "--all-seeds" in extra else eval_ego_pair.SEEDS
    assert captures == [(s, a, expected) for s in seeds for a in ("baseline", "candidate")]
    result = json.loads((out / "comparison.json").read_text())
    assert result["tof_profile"] == expected
    assert result["curve_profile"] == eval_ego_pair.CURVE_PROFILE
    assert (result["goal_width_m"], result["goal_height_m"]) == (1.8, 1.2)
    zones = result["on_target_by_goal_region"]
    assert zones["left_top_corner"]["baseline"]["n"] == 256 * len(seeds)
    assert sum(zone["candidate"]["n"] for zone in zones.values()) == 256 * len(seeds)
    assert result["empty_on_target"]["on_target_delta"]["bilateral_100ms"]["delta"] == 256 * len(seeds)
    assert result["empty_on_target"]["candidate"]["longest_bilateral_ms_when_present"]["median"] == 104
    assert result["empty_on_target"]["baseline"]["longest_bilateral_ms_when_present"]["n"] == 0


def test_people_ab_cli_replays_one_model_and_counts_paired_regressions(tmp_path, monkeypatch):
    asset = tmp_path / "asset"
    asset.touch()
    out = tmp_path / "eval"
    monkeypatch.setattr(sys, "argv", ["eval_ego_pair.py", "--baseline", str(asset), "--people-ab",
                                     "--seeds", "202612227", "--predictor", str(asset), "--calibration", str(asset),
                                     "--low-level-dir", str(tmp_path), "--out-dir", str(out), "--tof-profile", "full"])

    def capture(seed_dir, seed, arm, checkpoint, assets, reference=None):
        assert seed == 202612227 and checkpoint == asset
        assert "--people" in assets and "--walking-people" in assets
        baseline = arm == "baseline"
        assert assets[-2:] == ["--people-ab-arm", "clear" if baseline else "people"]
        row = dict.fromkeys(eval_ego_pair.SCORE_FIELDS, False)
        row.update(empty_on_target=True, empty_goal_ms=900, target_yz_m=[.2, .3], shot_side="left",
                   empty_goal_region="legacy_opening", **eval_ego_pair.GOAL, curve_profile=eval_ego_pair.CURVE_PROFILE,
                   high=False, outcome="save", conservative_save=True, then_goal=False, gate="accepted",
                   submit_ms=200, command_direction="left", skill_name="dive", first_ready_ms=180, end_decision_ms=900,
                   key_minus_empty_ms=5., direction_correct=True, target_to_empty_yz_m=.03,
                   people_count=0 if baseline else 1, people_frames=[])
        rows = [dict(row, lane=i + 1) for i in range(256)]
        if not baseline:
            rows[0].update(outcome="goal", conservative_save=False, goal=True, command_direction="right",
                           direction_correct=False, submit_ms=300, people_frames=[dict(available_ms=200)])
            rows[1].update(submit_ms=None, command_direction=None, people_frames=[dict(available_ms=300)])
        return rows

    monkeypatch.setattr(eval_ego_pair, "_capture", capture)
    eval_ego_pair.main()
    result = json.loads((out / "comparison.json").read_text())["people_ab"]
    exposed = result["exposed"]
    assert exposed["n"] == exposed["goal_added"] == exposed["save_lost"] == exposed["direction_changed"] == 1
    assert exposed["submit_delta_ms"]["median"] == 100
    assert result["unexposed"]["n"] == 255 and result["unexposed"]["commit_lost"] == 1
    pairs = json.loads((out / "people_pairs.json").read_text())
    assert pairs[0]["goal_width_m"] == 1.80 and pairs[0]["empty_goal_region"] == "legacy_opening"
    assert pairs[0]["exposed"] and not pairs[1]["exposed"] and pairs[1]["direction_changed"] is None


def _people_row(lane, **updates):
    row = dict(lane=lane, empty_on_target=True, empty_goal_region="right_top_corner", **eval_ego_pair.GOAL,
               curve_profile="goal180", people_count=1, people_frames=[dict(available_ms=200)],
               outcome="save", conservative_save=True, goal=False, touch_before_goal=True,
               then_goal=False, unresolved=False, submit_ms=200, command_direction="right", skill_name="jump",
               first_ready_ms=180, end_decision_ms=900, key_minus_empty_ms=-10., direction_correct=True,
               target_to_empty_yz_m=.03, gate="accepted", arrival_minus_empty_ms=-2.)
    row.update(updates)
    return row


def test_people_pair_splits_timing_from_lost_commits_and_preserves_censoring():
    cases = [
        (_people_row(1),
         _people_row(1, outcome="goal", conservative_save=False, goal=True, touch_before_goal=False,
                     first_ready_ms=220, submit_ms=260, key_minus_empty_ms=60., target_to_empty_yz_m=.12,
                     arrival_minus_empty_ms=None)),
        (_people_row(2),
         _people_row(2, outcome="unresolved", conservative_save=False, unresolved=True,
                     gate="no_valid_forecast", first_ready_ms=None, submit_ms=None, key_minus_empty_ms=None,
                     command_direction=None, skill_name=None, direction_correct=None, target_to_empty_yz_m=None,
                     arrival_minus_empty_ms=None)),
        (_people_row(3, key_minus_empty_ms=800., arrival_minus_empty_ms=100., empty_goal_region="top_extension",
                     conservative_save=False, outcome="goal", goal=True, touch_before_goal=False),
         _people_row(3, key_minus_empty_ms=None, arrival_minus_empty_ms=25., empty_goal_region="top_extension")),
        (_people_row(4, empty_on_target=None), _people_row(4, empty_on_target=None)),
        (_people_row(5, empty_on_target=False), _people_row(5, empty_on_target=False)),
    ]
    rows = [eval_ego_pair.people_pair(202612220, a, b) for a, b in cases]
    result = eval_ego_pair.people_summary(rows)
    all_shots = result["all_on_target"]
    assert all_shots["n"] == 3 and all_shots["both_committed"] == 2
    assert all_shots["touch_lost"] == all_shots["touch_gained"] == 1
    assert all_shots["commit_lost_by_gate"] == {"no_valid_forecast": 1}
    key = all_shots["paired"]["key_minus_empty_ms"]
    assert key["delta"]["n"] == 1 and key["delta"]["median"] == 70.
    assert key["clear"]["median"] == -10. and key["people"]["median"] == 60.
    arrival = all_shots["paired"]["arrival_minus_empty_ms"]
    assert arrival["delta"]["n"] == 1 and arrival["delta"]["median"] == -75.
    lost = result["exposed_lost_saves"]
    assert lost["n"] == 2 and lost["save_lost"] == 2 and lost["goal_added"] == 1
    assert lost["people"]["outcomes"] == {"goal": 1, "unresolved": 1}
    assert lost["paired"]["target_to_empty_yz_m"]["delta"]["median"] == .09
    assert lost["paired"]["first_ready_ms"]["delta"]["median"] == 40
    assert lost["paired"]["submit_wait_ms"]["delta"]["median"] == 20
    assert lost["paired"]["arrival_minus_empty_ms"]["delta"]["median"] is None
    assert result["by_goal_region"]["right_top_corner"] == lost
    assert result["by_goal_region"]["top_extension"]["touch_gained"] == 1
    assert sum(r["n"] for r in result["by_goal_region"].values()) == 3


def test_offline_people_review_reads_legacy_without_relabelling_or_overwriting(tmp_path, monkeypatch):
    archive = tmp_path / "people_pairs.json"
    output = tmp_path / "review.json"
    pair = eval_ego_pair.people_pair(42, _people_row(1), _people_row(1, key_minus_empty_ms=100.))
    for k in ("goal_width_m", "goal_height_m", "curve_profile", "empty_goal_region"):
        del pair[k]
    for arm in ("people", "clear"):
        for k in ("arrival_minus_empty_ms", "mid_to_empty_at_cross_m", "submit_wait_ms", "abs_estimate_minus_empty_ms"):
            del pair[arm][k]
    original = json.dumps([pair])
    archive.write_text(original)
    monkeypatch.setattr(sys, "argv", ["eval_ego_pair.py", "--summarize-people", str(archive), "--output", str(output)])
    eval_ego_pair.main()
    report = json.loads(output.read_text())
    assert archive.read_text() == original and report["source_sha256"] == eval_ego_pair._digest(archive)
    assert (report["goal_width_m"], report["goal_height_m"], report["curve_profile"]) == (1.5, .9, "legacy")
    stats = report["people_ab"]["by_goal_region"]["unknown"]["paired"]
    assert stats["key_minus_empty_ms"]["delta"]["median"] == 110.
    assert stats["arrival_minus_empty_ms"]["delta"]["n"] == 0
    assert stats["submit_wait_ms"]["clear"]["median"] == 20
    with pytest.raises(FileExistsError):
        eval_ego_pair.main()
    archive.write_text(json.dumps([pair, pair]))
    with pytest.raises(ValueError, match="Duplicate"):
        eval_ego_pair.main()
    archive.write_text(json.dumps([pair, dict(pair, lane=2, **eval_ego_pair.GOAL)]))
    with pytest.raises(ValueError, match="Mixed goal dimensions"):
        eval_ego_pair.main()
