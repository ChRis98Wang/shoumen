"""Batched low-level evaluation without Kit. Physics is verified separately."""

import json
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from shoumen.eval_metrics import recovery_stats, score_batch, summarize_all, wilson
from shoumen.eval_native import collect, lane_map, trial_plan, trim_after_done, validate_trace
from shoumen.eval_report import EvaluationOutput, NATIVE_PROTOCOL, markdown, matches_protocol
from shoumen.learning.reward_profiles import clock_identity
from shoumen.evaluate_skills import front_key_pose_hit
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP


SLICES = {1: slice(0, 2), 2: slice(2, 4), 3: slice(4, 6)}


def fixture():
    n, t, start = 6, 500, 10
    skill, side, _ = lane_map(SLICES, 1, n)
    cfg = dict(lane=np.arange(n), skill=skill, side=side, start=np.full(n, start), points=np.zeros((n, 5, 3)),
               gap=np.full(n, .22), delay=np.zeros(n), height=np.full(n, .36), gain=np.ones((n, 2, 12)))
    trace = {k: np.zeros((n, t), dtype=bool) for k in
             ("terminated", "truncated", "single_step_airborne", "simulation_invalid")}
    trace.update({k: np.zeros((n, t)) for k in
                  ("tracking_error_m", "pair_gap_error_m", "pair_gap_misalignment_m", "reward", "base_y_m")})
    trace.update(stage=np.zeros((n, t), dtype=int), failure=np.zeros((n, t), dtype=int),
                 toe_xyz_m=np.zeros((n, t, 2, 3)), base_z_m=np.full((n, t), .36),
                 rpy_rad=np.zeros((n, t, 3)), recovered=np.ones((n, t), dtype=bool),
                 joint_error_rad=np.zeros((n, t, 12)), foot_load=np.ones((n, t, 4), dtype=bool),
                 pair_gap_actual_m=np.full((n, t), .22), pair_gap_target_m=np.full((n, t), .22),
                 pair_gap_signed_lateral_m=np.full((n, t), .22))
    trace["stage"][:, start:start+25] = 1
    trace["stage"][:, start+25:] = 2
    trace["toe_xyz_m"][:, :, :, 1] = [.11, -.11]
    trace["truncated"][:, -1] = True
    return cfg, trace


def test_plan_handles_padding_and_seed_isolation():
    plan = trial_plan(4096, 1400, 12753)
    assert [p["count"] for p in plan] == [682, 682, 36]
    assert plan == trial_plan(4096, 1400, 12753)
    assert len({p["seed"] for p in plan}) == 3
    slices = {1: slice(0, 1366), 2: slice(1366, 2731), 3: slice(2731, 4096)}
    skills, sides, keep = lane_map(slices, 682, 4096)
    for skill in SLICES:
        for sign in (1, -1):
            assert np.count_nonzero(keep & (skills == skill) & (sides == sign)) == 682
    case = TestCase()
    for args in ((5, 1, 0), (6, 0, 1), (6, 1, -1)):
        with case.assertRaises(ValueError):
            trial_plan(*args)


def test_confirmed_standing_needs_consecutive_windows_and_clean_finish():
    assert recovery_stats([], True)["first_verified_s"] is None
    assert not recovery_stats([True, True, False, True, True], True)["verified_once"]
    assert not recovery_stats([True] * 4, True)["verified_once"]
    once = recovery_stats([False] + [True] * 5 + [False], True)
    assert once["first_verified_s"] == 6 / 50
    assert once["verified_then_lost"] and once["longest_streak"] == 5
    assert not recovery_stats([True]*49, True)["stable_last_second"]
    assert recovery_stats([True]*50, True)["stable_last_second"]
    assert not recovery_stats([True]*50, False)["verified_at_end"]


def test_early_termination_stays_in_denominator_and_autoreset_does_not_leak():
    cfg, trace = fixture()
    trace["terminated"][0, 12] = True
    trace["failure"][0, 12] = 1
    trace["recovered"][0, 12] = False
    trace["base_z_m"][0, 12] = .12
    trace["joint_error_rad"][1, -1, 2] = .27
    trace["recovered"][1, -1] = False
    trace["tracking_error_m"][0, 13:] = 100.
    trim_after_done(trace)
    validate_trace(cfg, trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 6000)[0])
    summary = summarize_all(rows)
    assert rows[0]["measured_skill_steps"] == 3 and rows[0]["failure"] == "fall"
    assert not rows[0]["key_hit"] and not rows[0]["pair_hit"] and not rows[0]["all_steps_hit"]
    assert rows[0]["recovery_steps"] == 0 and not rows[0]["episode_pass"]
    assert summary["overall"]["metrics"]["step_hits"]["denominator"] == 6*25
    assert summary["overall"]["metrics"]["step_hits"]["hits"] == 128
    assert summary["overall"]["worst_joint_at_timeout"] == {"FL_KNEE": 1}
    assert summary["overall"]["only_joints_at_timeout"] == 1
    assert summary["overall"]["pair_misses"]["unmeasured"] == 1
    assert summary["overall"]["unrecovered_timeouts"] == 1
    assert summary["overall"]["metrics"]["episode_pass"]["hits"] == 0  # no physical motion
    assert len(summary["table"]) == 6
    json.dumps(summary, allow_nan=False)


def test_dive_jump_and_sidestep_need_real_amplitude():
    cfg, trace = fixture()
    for i, s in enumerate(cfg["side"]):
        trace["toe_xyz_m"][i, 10:35, :, 1] += s*.14
        trace["tracking_error_m"][i, 10:35] = .14
        trace["base_y_m"][i, 10:35] = s*.075
    trace["single_step_airborne"][4, 12] = True
    trace["base_z_m"][4:, 12] += .07
    trace["recovered"][4:, 12] = False
    trim_after_done(trace)
    validate_trace(cfg, trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 6000)[0])
    assert [r["skill_motion_pass"] for r in rows] == [True]*5 + [False]
    assert sum(r["episode_pass"] for r in rows) == 5
    assert all(not r["strict_pass"] for r in rows)
    assert all(r["pair_hit"] and not r["key_hit"] for r in rows)
    assert [r["key_step"] for r in rows] == [13, 13, 15, 15, 12, 12]


def test_goal_regions_use_assigned_key_coordinates_even_before_early_failure():
    cfg, trace = fixture()
    cfg["initial_yaw_rad"] = np.zeros(6)
    trace["grip_front_slip_mps"] = np.full((6, 500), .04)
    targets = np.array([[.1, .20], [-.1, .96], [.75, .30], [-.75, .30], [.75, 1.02], [-.75, 1.02]])
    # Solve just P2 so neither the raw P2 nor P4 could supply the right zone.
    def weight(t):
        return 6 * t**2 * (1 - t)**2
    cfg["points"][:, 2, 1:] = targets / weight(np.array([13, 13, 15, 15, 12, 12])[:, None] / 25)
    phases = np.arange(1, 26) / 25
    trace["toe_xyz_m"][:, 10:35, :, 1:] += weight(phases)[None, :, None, None] * cfg["points"][:, None, None, 2, 1:]
    trace["terminated"][4, 8] = True
    trace["failure"][4, 8] = 1
    # Right jump misses the corner, yet must be counted under corner commands.
    trace["toe_xyz_m"][5, 21, :, 1] += .3
    trace["tracking_error_m"][5, 21] = .3
    trace["recovered"][3, -1] = False
    trace["foot_load"][3, -1, 0] = False
    trim_after_done(trace)
    validate_trace(cfg, trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 41)[0])
    assert [row["key_target_region"] for row in rows] == [
        "legacy_opening", "top_extension", "left_extension", "right_extension", "left_top_corner", "right_top_corner"]
    np.testing.assert_allclose([[r["key_target_y_m"], r["key_target_z_m"]] for r in rows], targets)
    assert rows[4]["key_midpoint_z_m"] is None
    np.testing.assert_allclose(rows[5]["key_midpoint_y_m"], -.45)
    report = summarize_all(rows)
    zones = report["overall"]["by_key_target_region"]
    assert sum(z["episodes"] for z in zones.values()) == len(rows)
    assert zones["outside_opening"]["key_hit"] is None
    assert zones["left_top_corner"]["measured_key"] == 0
    assert zones["left_top_corner"]["failure"]["rate"] == 1
    assert zones["left_top_corner"]["key_hit"]["denominator"] == 1
    assert zones["left_top_corner"]["landing_contact_slip_m"]["median"] is None
    assert zones["right_top_corner"]["measured_key"] == 1
    assert zones["right_top_corner"]["key_hit"]["rate"] == 0
    assert zones["right_extension"]["key_hit"]["rate"] == 1
    assert zones["right_extension"]["key_hit_and_stable"]["rate"] == 0
    assert report["skills"]["dive"]["by_key_target_region"]["left_extension"]["key_hit_and_stable"]["rate"] == 1
    assert report["table"][5]["by_key_target_region"]["right_top_corner"]["episodes"] == 1
    np.testing.assert_allclose(zones["left_extension"]["landing_contact_slip_m"]["median"], .02)
    rendered = markdown(dict(config=dict(update=1, randomize=True, suppress_pulse=False, seed=41,
                                         trials_per_side=1), **report))
    assert "按贝塞尔关键步指令分区（无球）" in rendered and "左上角新增 | 1 | 0" in rendered
    assert "球心范围外 | 0 | 0 | —" in rendered
    json.dumps(report, allow_nan=False)


def test_pose_tolerances_and_wrong_order():
    pose = dict(error_m=.035, misalignment_m=.055, signed_lateral_m=.23)
    assert front_key_pose_hit(DIVE, pose) and front_key_pose_hit(JUMP, pose)
    assert front_key_pose_hit(SIDESTEP, dict(pose, misalignment_m=.09))
    assert not front_key_pose_hit(DIVE, dict(pose, misalignment_m=.09))
    assert not front_key_pose_hit(SIDESTEP, dict(pose, signed_lateral_m=-.23))
    assert not front_key_pose_hit(JUMP, None)
    assert wilson(0, 6)[0] < 1.e-12 and wilson(6, 6)[1] > .999999


def test_invalid_sample_and_missing_timeout():
    cfg, trace = fixture()
    trace["failure"][3, 1] = 4
    trace["simulation_invalid"][3, 1] = trace["terminated"][3, 1] = True
    trace["base_z_m"][3, 1] = np.nan
    trace["reward"][3, 1] = np.nan
    trim_after_done(trace)
    validate_trace(cfg, trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 6000)[0])
    assert rows[3]["failure"] == "simulation_invalid" and rows[3]["measured_skill_steps"] == 0
    json.dumps(rows, allow_nan=False)
    with TestCase().assertRaises(ValueError):
        trim_after_done(dict(terminated=np.zeros((2, 3), bool), truncated=np.zeros((2, 3), bool)))


def test_resume_checks_saved_trials_and_config(tmp_path):
    cfg, trace = fixture()
    trim_after_done(trace)
    plan = trial_plan(6, 1, 701)
    rows = score_batch(cfg, trace, plan[0])
    protocol = dict(seed=701, trials_per_side=1, update=1, randomize=True, suppress_pulse=False)
    output = EvaluationOutput(tmp_path, False)
    output.configure(protocol, "test", "now")
    output.save_batch(dict(spec=plan[0]), rows, cfg, None)
    output.lock.close()
    output = EvaluationOutput(tmp_path, True)
    with TestCase().assertRaises(ValueError):
        output.configure(dict(protocol, seed=702), "test", "later")
    output.configure(protocol, "test", "later")
    assert output.completed(plan)[0] == rows
    with (tmp_path/"batch_0000.json.gz").open("ab") as handle:
        handle.write(b"corrupt")
    with TestCase().assertRaises(ValueError):
        output.completed(plan)
    output.lock.close()
    summary = markdown(dict(config=protocol, **summarize_all(rows)))
    for field in ("同时达标", "500 Hz", "50 Hz", "25 步全中", "13、15、12", "连续 5 帧", "到时前 50 帧"):
        assert field in summary
    assert "error_25_m" in rows[0] and "error_26_m" not in rows[0]


def test_inspection_masks_invalid_and_autoreset_frames():
    from scripts.inspect_eval import analyze, motion

    cfg, trace = fixture()
    trace["rpy_rad"][0, 9, 2] = np.deg2rad(179.)
    trace["rpy_rad"][0, 10:, 2] = np.deg2rad(-179.)
    trace["rpy_rad"][0, 34, 1] = np.deg2rad(20.)
    trace["base_y_m"][0, -1] = -.15
    trace["failure"][1, 35] = 1
    trace["terminated"][1, 35] = True
    trace["failure"][3, 10] = 4
    trace["simulation_invalid"][3, 10] = trace["terminated"][3, 10] = True
    trace["base_z_m"][3, 10] = np.nan
    trace["joint_error_rad"][3, 10, 0] = np.nan
    trace["joint_error_rad"][0, 10, 4] = .25
    trace["joint_error_rad"][0, -1, 11] = -.32
    trace["recovered"][0, -1] = False
    trim_after_done(trace)
    series = motion(cfg, trace)
    np.testing.assert_allclose(series["final_yaw_deg"][0], 2.)
    np.testing.assert_allclose(series["pitch_rate"][0, 25], 200.)
    assert series["final_lateral_cm"][0] == -15.
    assert series["valid"][1, 26] and not series["valid"][1, 27]
    assert np.isnan(series["final_yaw_deg"][3]) and np.isnan(series["z_cm"][3, 1])
    rows = score_batch(cfg, trace, trial_plan(6, 1, 41)[0])
    stats = analyze(rows, series, 30)
    assert stats["all"]["time"][27]["n"] == 4
    assert stats["dive_right"]["time"][27]["pitch"] is None
    assert stats["sidestep_right"]["time"][26]["support4"] == 1
    assert stats["sidestep_right"]["time"][27]["support4"] == 0
    assert stats["all"]["time"][1]["n"] == 5
    assert stats["all"]["time"][1]["joints_ok"] == 4
    assert stats["all"]["time"][1]["worst_joint"] == "FR_HIP_PITCH"
    assert stats["dive_right"]["time"][1]["joint_max_rad"] is None
    assert stats["dive_right"]["time"][1]["worst_joint"] is None
    assert stats["all"]["terminal_joint_failures"] == {"RR_KNEE": 1}
    assert stats["all"]["strict_facing_pass"] is None
    json.dumps(stats, allow_nan=False)


def test_view_separates_last_second_heading_from_terminal_yaw():
    from scripts.inspect_eval import analyze, motion

    cfg, trace = fixture()
    cfg["initial_yaw_rad"] = np.zeros(6)
    trace["rpy_rad"][0, -50, 2] = np.deg2rad(37.)
    trim_after_done(trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 41)[0])
    rows[0]["strict_pass"] = True
    result = analyze(rows, motion(cfg, trace), 45)["sidestep_left"]
    assert result["strict_facing"] == 1
    assert result["strict_facing_pass"] == 0


def test_offline_view_roundtrip_and_corruption(tmp_path, monkeypatch):
    import sys
    from scripts import inspect_eval

    cfg, trace = fixture()
    trim_after_done(trace)
    spec = trial_plan(6, 1, 701)[0]
    rows = score_batch(cfg, trace, spec)
    out = EvaluationOutput(tmp_path, False)
    protocol = dict(seed=701, trials_per_side=1, update=1, randomize=True, suppress_pulse=False,
                    save_traces=True, version=NATIVE_PROTOCOL, episode_steps=500, **clock_identity())
    out.configure(protocol, "test", "now")
    meta = dict(spec=spec)
    out.save_batch(meta, rows, cfg, trace)
    out.lock.close()
    report = dict(config=out.config, batches=[meta], **summarize_all(rows))
    (tmp_path/"report.json").write_text(json.dumps(report))
    monkeypatch.setattr(sys, "argv", ["inspect_eval.py", str(tmp_path), "--yaw-deg", "45"])
    inspect_eval.main()
    assert "/*EVAL_DATA*/null" not in (tmp_path/"index.html").read_text()
    result = json.loads((tmp_path/"recovery.json").read_text())
    assert result["threshold"] == 45 and result["groups"]["all"]["n"] == 6
    assert (result["physics_hz"], result["hz"], result["steps"]) == (500, 50, 25)
    assert len(result["groups"]["all"]["time"]) == 126
    assert len(result["groups"]["all"]["median_cm"]) == 25
    assert len((tmp_path/"recovery.csv").read_text().splitlines()) == 7
    (tmp_path/"batch_0000.trace.npz").write_bytes(b"bad data")
    with TestCase().assertRaisesRegex(ValueError, "Changed evaluation"):
        inspect_eval.main()


def test_paired_ablation_requires_identical_command_and_direction():
    from scripts.compare_eval import check_commands, paired_score

    a, _ = fixture()
    a["friction"] = np.arange(6)
    b = {k: v.copy() for k, v in a.items() if k != "friction"}
    check_commands(a, b, True)
    with TestCase().assertRaises(ValueError):
        check_commands(a, b, False)
    b["points"][3, :, 0] += .0001
    assert check_commands(a, b, True) == (.1, 0., 0.)
    assert check_commands(a, dict(b, friction=a["friction"]), False) == (.1, 0., 0.)
    with TestCase().assertRaisesRegex(ValueError, "friction"):
        check_commands(a, dict(b, friction=a["friction"] + .1), False)
    with TestCase().assertRaisesRegex(ValueError, "anchor"):
        check_commands(a, dict(b, height=b["height"]+.001), True)
    b["points"][3, 2, 0] += .0001
    with TestCase().assertRaisesRegex(ValueError, "points"):
        check_commands(a, b, True)
    yes, no = dict(key_hit=True), dict(key_hit=False)
    c = paired_score([(yes, yes), (no, yes), (no, no), (no, yes), (yes, no)], "key_hit")
    assert c == dict(n=5, baseline=2, ablation=3, gained=2, lost=1, delta_pp=20.)


def test_gap_response_distinguishes_fixed_width_from_tracking():
    from scripts.inspect_eval import gap_response

    rows = [dict(gap_command_m=g, gap_actual_m=g) for g in (.20, .21, .24, .26, .30)]
    result = gap_response(rows)
    assert result["mae_cm"] == 0. and result["slope"] == 1.
    assert sum(v["n"] for v in result["bins"]) == 5
    assert gap_response([dict(r, gap_actual_m=.25) for r in rows])["slope"] == 0.
    assert gap_response([])["slope"] is None


def test_high_reward_group_uses_ceiling_and_complete_returns():
    from scripts.inspect_eval import reward_summary

    rows = [dict(active_return=float(i), recovery_return=0., episode_pass=False, strict_pass=False)
            for i in range(11)]
    rows[0].update(recovery_return=11., episode_pass=True)
    result = reward_summary(rows)
    assert result["top_n"] == 2 and result["top_pass"] == 1 and result["top_strict"] == 0
    assert result["active"] == 5 and result["fraction"] == round(11/66, 6)


def test_protocol_rejects_legacy_sampling_even_when_filenames_match():
    config = dict(version=NATIVE_PROTOCOL, episode_steps=500, **clock_identity())
    assert matches_protocol(config)
    for change in (dict(version="native-grip-v1"), dict(physics_hz=1000), dict(control_hz=30),
                   dict(decimation=20), dict(key_steps=[8, 9, 7]), dict(episode_steps=300), dict(action_steps=15)):
        assert not matches_protocol(config | change)


def test_csv_uses_action_end_and_100ms_later(tmp_path):
    import csv
    from scripts.inspect_eval import diagnostic_csv, motion

    cfg, trace = fixture()
    trace["rpy_rad"][0, 29, 1] = np.deg2rad(2.)
    trace["rpy_rad"][0, 34, 1] = np.deg2rad(12.)
    trace["rpy_rad"][0, 39, 1] = np.deg2rad(7.)
    trim_after_done(trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 41)[0])
    diagnostic_csv(tmp_path, rows, motion(cfg, trace), 30.)
    with (tmp_path / "recovery.csv").open() as f:
        sample = next(csv.DictReader(f))
    assert float(sample["pitch_at_p4_deg"]) == 12.
    assert float(sample["pitch_100ms_later_deg"]) == 7.
    assert float(sample["pitch_rate_at_p4_deg_s"]) == 100.


def test_collection_rejects_inconsistent_clocks_before_reset():
    for dt, decimation, profile in ((.001, 10, "50hz"), (.002, 20, "50hz"), (.002, 10, "grip_v2")):
        env = SimpleNamespace(physics_dt=dt, cfg=SimpleNamespace(decimation=decimation, reward_profile=profile))
        with TestCase().assertRaisesRegex(ValueError, "50 Hz"):
            collect(env, None, None)
    cfg, trace = fixture()
    trace["stage"] = trace["stage"][:, :300]
    with TestCase().assertRaisesRegex(ValueError, "50 Hz"):
        validate_trace(cfg, trace)

def test_pair_diagnosis_uses_each_skill_tolerance_and_keeps_joint_failures_separate():
    cfg, trace = fixture()
    for i, step in enumerate((13, 13, 15, 15, 12, 12)):
        k = 10 + step - 1
        trace["pair_gap_misalignment_m"][i, k] = .065
        trace["pair_gap_error_m"][i, k] = .04
        trace["pair_gap_actual_m"][i, k] = .26 if i % 2 else .18
    trace["pair_gap_signed_lateral_m"][5, 21] = -.18
    trace["joint_error_rad"][:2, -1, 5] = .26
    trace["foot_load"][0, -1, 2] = False
    trace["recovered"][:2, -1] = False
    trim_after_done(trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 41)[0])
    report = summarize_all(rows)
    assert report["overall"]["only_joints_at_timeout"] == 1
    assert report["overall"]["pair_misses"] == dict(
        unmeasured=0, too_narrow=3, too_wide=3, misaligned=4, reversed=1)
    assert report["skills"]["sidestep"]["pair_misses"]["misaligned"] == 0
    rendered = markdown(dict(config=dict(update=1, randomize=True, suppress_pulse=False, seed=41,
                                         trials_per_side=1), **report))
    assert "其中仅关节超差 1 个" in rendered and "中点与双足同时命中" in rendered


def _drive_fixture():
    cfg, trace = fixture()
    cfg.update(initial_yaw_rad=np.zeros(6), action_delay=np.array([0, 1, 0, 1, 0, 1]),
               delay=np.array([0, 0, 1, 1, 0, 0]), friction=np.array([.5, 1., 2., 2.5, 3., 4.5]))
    for name in ("grip_drive_saturation", "grip_drive_overspeed", "grip_base_speed_xy", "grip_base_speed_z"):
        trace[name] = np.zeros((6, 500))
    trace["grip_support_duty"] = np.ones((6, 500))
    # Complete each required movement away from its key step.
    trace["toe_xyz_m"][:4, 11, :, 1] += cfg["side"][:4, None] * .14
    trace["tracking_error_m"][:4, 11] = .14
    trace["base_y_m"][:4, 11] = cfg["side"][:4] * .075
    trace["single_step_airborne"][4:, 12] = True
    trace["base_z_m"][4:, 12] += .07
    trace["recovered"][4:, 12] = False
    return cfg, trace


def test_deployment_keeps_strict_metrics_and_checks_each_ready_window():
    cfg, trace = _drive_fixture()
    trace["grip_drive_saturation"][0, -50] = 1 / 120
    trace["grip_drive_overspeed"][1, -1] = 1 / 120
    trace["grip_support_duty"][2, -4] = .70
    trace["grip_base_speed_xy"][3, -33] = .21
    trace["grip_base_speed_z"][4, -17] = -.16
    trace["grip_drive_saturation"][5, -51] = .7
    trace["grip_support_duty"][5, -50:] = .80
    trace["grip_base_speed_xy"][5, -50:] = .20
    trace["grip_base_speed_z"][5, -50:] = .15
    trim_after_done(trace)
    validate_trace(cfg, trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 41)[0])
    assert all(r["strict_facing_pass"] for r in rows)
    assert [r["ready_pass"] for r in rows] == [False] * 5 + [True]
    summary = summarize_all(rows)
    metrics = summary["overall"]
    assert metrics["deployment"]["ready_pass"]["hits"] == 1
    assert metrics["deployment"]["ready_without_limits"]["hits"] == 0
    assert rows[5]["ready_pass"] and not rows[5]["ready_without_limits"]
    assert metrics["metrics"]["strict_facing_pass"]["hits"] == 6
    delays = {g["value"]: g for g in metrics["dr_bins"] if g["domain"] == "delay"}
    assert delays[0, 1]["episodes"] == 2
    assert delays[0, 1]["ready_pass"]["wilson95"] == wilson(1, 2)
    assert delays[0, 1]["strict_facing_pass"]["wilson95"] == wilson(2, 2)
    friction = {g["value"]: g["episodes"] for g in metrics["dr_bins"] if g["domain"] == "friction"}
    assert friction == {"lt1": 1, "1_to_2.5": 2, "ge2.5": 3}
    rendered = markdown(dict(config=dict(update=1, randomize=True, suppress_pulse=False, seed=41,
                                         trials_per_side=1), **summary))
    assert "末秒就绪" in rendered and "反馈 0 帧，动作 1 帧" in rendered
    json.dumps(summary, allow_nan=False)


def test_stress_uses_measured_preparation_until_landing_and_counts_early_failure():
    cfg, trace = _drive_fixture()
    trace["grip_drive_saturation"][0, [0, 34, 59, 60]] = .5
    trace["grip_base_speed_z"][0, [34, 35, 59, 60]] = [-5., .9, -.65, -5.]
    trace["grip_drive_overspeed"][1, :13] = 1
    trace["terminated"][1, 12] = True
    trace["failure"][1, 12] = 1
    trace["grip_drive_saturation"][1, 13:] = 1
    trace["rpy_rad"][2, -2, 2] = np.deg2rad(35.)
    trim_after_done(trace)
    validate_trace(cfg, trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 41)[0])
    assert rows[0]["landing_peak_descent_m_s"] == .65
    assert rows[0]["stress_saturation_fraction"] == 1.5 / 60
    assert rows[1]["stress_controls"] == 13
    assert rows[1]["stress_saturation_fraction"] == 0.
    assert rows[1]["last_second_support_duty"] is None
    assert rows[1]["landing_peak_descent_m_s"] is None
    assert not rows[2]["ready_pass"] and rows[2]["strict_pass"]
    summary = summarize_all(rows)["overall"]["deployment"]
    assert summary["stress_overspeed_fraction"] == {"controls": 313, "mean": 13 / 313}
    assert summary["last_second_support_duty"]["episodes"] == 5
    assert summary["ready_pass"]["denominator"] == 6 and summary["ready_pass"]["hits"] == 4
    assert recovery_stats([True] * 49 + [False] + [True] * 50, True)["first_stable_s"] == 2.


def test_missing_drive_data_is_not_a_success():
    cfg, trace = _drive_fixture()
    del trace["grip_support_duty"]
    trim_after_done(trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 41)[0])
    assert all(row["strict_facing_pass"] and row["ready_pass"] is None for row in rows)
    summary = summarize_all(rows)["overall"]
    assert summary["deployment"]["ready_pass"] is None
    assert all(group["ready_pass"] is None for group in summary["dr_bins"])
    trace["grip_drive_overspeed"][0, 10] = 1.1
    with TestCase().assertRaisesRegex(ValueError, "grip_drive_overspeed"):
        validate_trace(cfg, trace)


def test_wide_delay_bins_use_substeps_independently_of_sensor_frames():
    import torch
    from shoumen.eval_native import _initial

    cfg, trace = _drive_fixture()
    cfg["friction"] = np.array([.1, .49, .5, .99, 1., 4.5])
    fields = {k: torch.as_tensor(v) for k, v in cfg.items()}
    core = SimpleNamespace(skill_slices=SLICES, skill_ids=fields["skill"], randomize=True,
                           _start=fields["start"], _points=fields["points"], _gap_command=fields["gap"],
                           _initial_height=fields["height"], _initial=SimpleNamespace(rpy=torch.zeros(6, 3)),
                           _side=fields["side"], _delay=fields["delay"], _action_delay=torch.zeros(6, dtype=torch.bool))
    body = SimpleNamespace(dr={"preset": "deploy-wide"}, _gain=fields["gain"], _mu=fields["friction"],
                           _restitution=torch.zeros(6), _pulse_start=torch.zeros(6), _pulse=torch.zeros(6, 6),
                           _motor_strength=torch.ones(6, 12), _pd_bias=torch.full((6, 12), -.01),
                           _payload_kg=torch.linspace(-.5, 1, 6), _rolling=torch.full((6,), .005),
                           _action_delay_ticks=torch.tensor([4, 5, 6, 7, 8, 10]))
    env = SimpleNamespace(core=core, body=body, num_envs=6, device="cpu",
                          reset=lambda **kwargs: ({"policy": None}, {}))
    spec = trial_plan(6, 1, 41)[0]
    _, config = _initial(env, spec)
    assert "action_delay" not in config
    body._action_delay_ticks.zero_()  # The automatic reset must not change first-episode settings.
    trim_after_done(trace)
    rows = score_batch(config, trace, spec)
    assert [r["action_delay_frames"] for r in rows] == [.4, .5, .6, .7, .8, 1.]
    assert [r["action_delay_ticks"] for r in rows] == [4, 5, 6, 7, 8, 10]
    assert [r["action_delay_ms"] for r in rows] == [8, 10, 12, 14, 16, 20]
    assert rows[0]["payload_kg"] == -.5 and rows[0]["motor_strength_mean"] == 1.
    np.testing.assert_allclose([rows[0]["pd_bias_max_abs_rad"], rows[0]["rolling_friction"]], [.01, .005])
    summary = summarize_all(rows)
    bins = summary["overall"]["dr_bins"]
    assert [b["value"] for b in bins if b["domain"] == "delay_ms"] == [
        (0, 8), (0, 10), (0, 16), (0, 20), (20, 12), (20, 14)]
    assert {b["value"]: b["episodes"] for b in bins if b["domain"] == "friction"} == {
        "lt0.5": 2, "0.5_to_1": 2, "1_to_2.5": 1, "ge2.5": 1}
    rendered = markdown(dict(config=dict(update=1, randomize=True, suppress_pulse=False, seed=41,
                                         trials_per_side=1, tracker_dr={"preset": "deploy-wide", "disable": []}),
                             **summary))
    assert "反馈 20 ms，动作 14 ms" in rendered and "μ < 0.5" in rendered
    json.dumps(summary, allow_nan=False)


def test_landing_paths_exclude_gaps_and_drift_uses_full_second_before_timeout():
    cfg, trace = _drive_fixture()
    xy = trace["base_xy_m"] = np.zeros((6, 500, 2))
    xy[:, -51] = [.03, .04]
    load, feet = trace["foot_load"], trace["toe_xyz_m"]
    load[0, 21, 0] = False  # left sidestep lands exactly at key frame 22
    load[0, 25, 0] = False
    feet[0, 23, 0, 0] = .015
    feet[0, 26:, 0, 0] = .5  # motion through the flight gap is excluded
    feet[0, 47, 0, 0] += .02
    feet[0, 48, 0, 0] += .9  # outside 25 measured intervals
    feet[0, 23, 1, 0] = .01
    load[1, 22:59, 0] = False  # last admissible touchdown
    feet[1, 60, 0, 0] = .04
    load[2, 24:60, 0] = False  # one frame too late
    load[3, 24:31, 0] = False
    trace["terminated"][3, 55] = True  # incomplete window
    trace["failure"][3, 55] = 1
    load[4, 21:29, 0] = False
    load[4, 30:80, 0] = False  # isolated contact, no measured path
    trim_after_done(trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 41)[0])
    np.testing.assert_allclose([r["landing_front_slip_m"] for r in rows[:2]], [.05, .08])
    assert all(r["landing_front_slip_m"] is None for r in rows[2:])
    assert rows[5]["landing_front_touchdowns"] == 0
    assert rows[3]["last_second_base_drift_m"] is None
    report = summarize_all(rows)
    deployment = report["overall"]["deployment"]
    assert deployment["last_second_base_drift_m"] == dict(episodes=5, median=.05)
    assert deployment["landing_front_slip_m"]["episodes"] == 2
    rendered = markdown(dict(config=dict(update=1, randomize=True, suppress_pulse=False, seed=41,
                                         trials_per_side=1), **report))
    assert "6.50 (2/6)" in rendered and "5.00 (5/6)" in rendered


def test_contact_slip_integral_drive_streaks_and_wraparound_heading(tmp_path):
    import csv
    from shoumen.eval_native import DRIVE_FIELDS

    cfg, trace = _drive_fixture()
    for name in ("grip_front_slip_mps", "grip_torque_streak_ms", "grip_speed_streak_ms"):
        assert name in DRIVE_FIELDS
        trace[name] = np.zeros((6, 500), dtype=np.float32)
    # Only indices 35..59 correspond to the first 0.5 s after this skill.
    trace["grip_front_slip_mps"][0, [34, 35, 59, 60]] = [9., .5, 1., 9.]
    trace["grip_torque_streak_ms"][0, 3:6] = [18, 38, 40]
    trace["grip_speed_streak_ms"][0, 239] = 6
    cfg["initial_yaw_rad"][0] = np.deg2rad(179.)
    trace["rpy_rad"][0, -50:, 2] = np.deg2rad(-179.)
    trace["rpy_rad"][0, -50, 2] = np.deg2rad(-140.)
    # One partial landing, one complete landing but early fall.
    trace["terminated"][1, 58] = trace["terminated"][2, 300] = True
    trace["failure"][1, 58] = trace["failure"][2, 300] = 1
    trace["grip_torque_streak_ms"][1, 58:60] = [12., 32.]
    # No valid physical sample in this launch.
    trace["simulation_invalid"][3, 0] = trace["terminated"][3, 0] = True
    trace["failure"][3, 0] = 4
    trace["grip_speed_streak_ms"][3, 0] = np.nan
    trim_after_done(trace)
    validate_trace(cfg, trace)
    spec = trial_plan(6, 1, 41)[0]
    rows = score_batch(cfg, trace, spec)
    assert rows[0]["landing_contact_slip_m"] == .03
    assert rows[0]["max_torque_streak_ms"] == 40 and rows[0]["max_speed_streak_ms"] == 6
    np.testing.assert_allclose(rows[0]["last_second_max_yaw_error_deg"], 41.)
    assert rows[0]["strict_pass"] and not rows[0]["strict_facing_pass"]
    assert rows[1]["landing_contact_slip_m"] is None and rows[1]["max_torque_streak_ms"] == 12
    assert rows[2]["landing_contact_slip_m"] == 0 and rows[2]["last_second_max_yaw_error_deg"] is None
    assert rows[3]["max_speed_streak_ms"] is None and rows[3]["last_second_max_yaw_error_deg"] is None
    summary = summarize_all(rows)
    deployment = summary["overall"]["deployment"]
    assert deployment["landing_contact_slip_m"]["episodes"] == 4
    assert deployment["max_speed_streak_ms"]["episodes"] == 5
    assert deployment["last_second_max_yaw_error_deg"]["episodes"] == 3
    np.testing.assert_allclose(deployment["max_torque_streak_ms"]["p95"], np.quantile([40, 12, 0, 0, 0], .95))
    out = EvaluationOutput(tmp_path, False)
    out.configure(dict(seed=41, trials_per_side=1, update=1, randomize=True, suppress_pulse=False), "test", "now")
    (tmp_path / "runtime.json").write_text("{}")
    out.finish(rows, [], summary)
    out.lock.close()
    with (tmp_path / "episodes.csv").open() as stream:
        episodes = list(csv.DictReader(stream))
    assert episodes[1]["landing_contact_slip_m"] == "" and float(episodes[2]["landing_contact_slip_m"]) == 0.
    assert "3.00 / 3.00 (1/1)" in (tmp_path / "summary.md").read_text()


def test_contact_telemetry_missing_is_distinct_from_measured_zero():
    cfg, trace = _drive_fixture()
    trim_after_done(trace)
    rows = score_batch(cfg, trace, trial_plan(6, 1, 41)[0])
    deployment = summarize_all(rows)["overall"]["deployment"]
    for field in ("landing_contact_slip_m", "max_torque_streak_ms", "max_speed_streak_ms"):
        assert deployment[field] == dict(episodes=0, median=None, p95=None)
    for name, value in (("grip_front_slip_mps", -.1), ("grip_torque_streak_ms", 22), ("grip_speed_streak_ms", -2)):
        trace[name] = np.zeros((6, 500))
        trace[name][1, 0] = value
        with TestCase().assertRaisesRegex(ValueError, name):
            validate_trace(cfg, trace)
        del trace[name]
