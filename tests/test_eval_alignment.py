from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts.eval_alignment import JOINT_NAMES, compare_example, summarize_alignment


@dataclass
class Example:
    baseline: dict
    candidate: dict
    change: str = "improved"


def _newton(path, *, event=True, malformed=False):
    samples = np.arange(1, 70) / 1000
    commands = np.array([0, .033, .066])
    # Native files are lane-major with one shared time grid and lane-specific lengths.
    shape = (2, len(samples), len(JOINT_NAMES))
    q = np.full(shape, 99.0)
    q[1, :66] = 0
    q[1, 33:66] = 1
    q[1, :66, 2] += .25
    q[1, :66, 4] += .1
    q[1, :66, 6] += .05
    target = np.stack([np.tile([0, 1, 100], (12, 1)).T] * 2)
    limited = np.zeros(shape, dtype=bool)
    saturated = np.zeros(shape, dtype=bool)
    limited[1, [32, 68], 2] = True
    saturated[1, 34, 2] = True
    contacts = np.ones((2, len(samples), 5), dtype=bool)
    contacts[:, :, 4] = False
    contacts[1, 25:] = False
    if event:
        contacts[1, 32:, 0] = True
        contacts[1, 33:, 1] = True
    rpy = np.broadcast_to([.2, .3, -3.1], (2, len(samples), 3))
    np.savez_compressed(
        path, version=1, lane=[2, 17], length=[69, 66], cmd_length=[3, 2],
        cmd_t=commands, sample_t=samples if not malformed else samples[::-1],
        q_cmd=target, q=q, qd=q * 2, limited=limited, saturated=saturated, contacts=contacts,
        active_t=[.020, .020], target_yaw_rad=[0, 3.1], joint_names=JOINT_NAMES,
        joint_lower_rad=[-2] * 12, joint_upper_rad=[2] * 12, rpy=rpy, gyro=rpy * 2, accel=rpy * 3,
        imu_kind="sim_truth", gyro_frame="body", accel_frame="body", gravity_removed=True,
        torque=np.full(shape, 66.0), torque_kind="solver", command_source="private/live/api-key",
    )


def _toy(path, *, contact=True, torque_kind="solver", imu_kind="sim_truth"):
    t = np.array([0.0, .010, .025, .040, .045, .049, .055, .065, .080])
    cmd_t = np.array([0.0, .025, .055])
    imu_t = np.array([0.0, .010, .029, .039, .050, .058, .070, .080])
    joint_names = JOINT_NAMES[::-1]
    command = np.zeros((3, len(joint_names)))
    command[1:] = 3
    command[2:] = 5
    q = command[np.searchsorted(cmd_t, t, side="right") - 1].copy()
    q[:, -3] += .4
    limited = np.zeros_like(q, dtype=bool)
    command_limited = np.zeros_like(q, dtype=bool)
    limited[2, -3] = True
    command_limited[6, -3] = True
    np.savez_compressed(
        path, schema_version=1, joint_names=joint_names,
        cmd_t=cmd_t, q_cmd=command, joint_t=t, q=q, qd=np.ones_like(q), imu_t=imu_t,
        limited=limited, command_limited=command_limited, saturated=np.zeros_like(q, dtype=bool),
        torque=np.full_like(q, 82.5), gyro=np.broadcast_to([41., 42., 43.], (len(imu_t), 3)),
        rpy=np.broadcast_to([.4, .2, -.3], (len(imu_t), 3)),
        accel=np.broadcast_to([51., 52., 53.], (len(imu_t), 3)),
        torque_kind=torque_kind, imu_kind=imu_kind, gyro_frame="body", accel_frame="body", gravity_removed=True,
        event_t=.049 if contact else np.nan, contact_leg="FL" if contact else "",
        imu_source="private-host | /secret/weights", torque_source="private torque command",
    )


def _cells(markdown, label, offset):
    prefix = f"| {label} | {offset:.3f} |"
    line = next(line for line in markdown.splitlines() if line.startswith(prefix))
    return [cell.strip() for cell in line.strip("| ").split("|")]


def _degrees(*radians):
    return " / ".join(f"{value:.3f}" for value in np.rad2deg(radians))


def test_shoumen_native_batch_lane_ties_and_redaction(tmp_path):
    path = tmp_path / "batch_0004.diagnostics.npz"
    _newton(path)
    (tmp_path / "batch_0004.json").write_text('{"spec": {"index": 4, "seed": 448}}')
    row = {"lane": 17, "batch": 4, "batch_seed": 448, "control_steps": 2, "skill": "jump"}
    result = compare_example("shoumen", Example(row, row), tmp_path, path)

    assert result.status == ("loaded", "loaded")
    assert result.baseline == result.candidate
    assert result.baseline[2].rms_rad == pytest.approx(.25)
    assert result.baseline[2].compared_frames == 66
    assert result.baseline[2].limited_frames == 1
    assert result.baseline[2].saturated_frames == 1
    assert result.baseline[0].rms_rad == 0
    summary = summarize_alignment("shoumen", [(row, row)], tmp_path, path)
    assert "A FL knee 14.324°，FR hip pitch 5.730°，RL hip roll 2.865°" in summary.markdown
    at_event = _cells(result.markdown, "A", 0)
    assert at_event[2:6] == ["FL", "FL knee", _degrees(0, .25, .5), "是 / 否"]
    assert at_event[6] == _degrees(.2, .3, -3.1, 2 * np.pi - 6.2)
    assert _cells(result.markdown, "A", 20)[4] == _degrees(1, 1.25, 2.5)
    assert at_event[7:] == [_degrees(.4, .6, -6.2), "0.600 / 0.900 / -9.300", "0.000 / 0.000"]
    assert "| 力矩 N·m |" not in result.markdown and "关节力矩 未采集" in result.markdown
    for hidden in ("private", str(tmp_path), "batch_0004", "66.000", "448"):
        assert hidden not in result.markdown


def test_shoumen_missing_lane_and_no_landing_remain_distinct(tmp_path):
    path = tmp_path / "batch_0003.diagnostics.npz"
    _newton(path, event=False)
    row = {"lane": 17, "batch": 3, "batch_seed": 448, "control_steps": 2, "skill": "dive"}
    result = compare_example("shoumen", Example(row, dict(row, lane=7)), tmp_path, tmp_path)

    assert result.status == ("loaded", "missing")
    assert result.baseline[2].limited_frames == 1
    assert result.candidate[2].limited_frames is None
    assert "A 时序 已读取。无可核实事件。" in result.markdown
    assert "B 时序 未采集。无可核实事件。" in result.markdown
    assert "| 相对时间 ms |" not in result.markdown


def test_shoumen_rejects_bad_batch_metadata_and_sampling_order(tmp_path):
    path = tmp_path / "batch_0000.diagnostics.npz"
    _newton(path, malformed=True)
    (tmp_path / "batch_0000.json").write_text('{"spec": {"index": 0, "seed": 4}}')
    row = {"lane": 17, "batch": 0, "batch_seed": 4, "control_steps": 2, "skill": "jump"}
    result = compare_example("shoumen", Example(row, dict(row, batch_seed=5)), tmp_path, tmp_path)

    assert result.status == ("invalid", "invalid")
    assert str(tmp_path) not in result.markdown


def test_toy_native_independent_timestamps_and_solver_torque(tmp_path):
    a_name, b_name = "toy-001-seed-987-lane-001.npz", "toy-001-seed-987-lane-003.npz"
    _toy(tmp_path / a_name)
    _toy(tmp_path / b_name, contact=False, torque_kind="pd_command", imu_kind="private-host|/calibration")
    row = {"trace_file": a_name, "seed": 987, "phase": .5, "reason": "toy_termination",
           "first_time_s": .049, "first_force_n": .6, "first_body": "FL-foot", "contact_leg": "FL"}
    b = dict(row, trace_file=b_name, reason="goal", first_time_s=None, first_force_n=0., first_body=None,
             contact_leg=None)
    result = compare_example("Toy", Example(row, b), tmp_path, tmp_path / b_name)

    assert result.status == ("loaded", "loaded")
    assert result.baseline[2].rms_rad == pytest.approx(.4)
    assert result.baseline[2].limited_frames == 2
    assert result.baseline[2].saturated_frames == 0
    at_event = _cells(result.markdown, "A", 0)
    assert at_event[2:7] == ["FL", "FL knee", _degrees(3, 3.4, 1), "否 / 否", "82.500"]
    assert at_event[7:] == [_degrees(.4, .2, -.3), _degrees(41, 42, 43), "51.000 / 52.000 / 53.000", "0.000 / -10.000"]
    assert _cells(result.markdown, "A", 20)[-1] == "16.000 / 9.000"
    assert "A 下发参考" in result.markdown
    assert "仿真求解器关节 DOF 执行器力矩" in result.markdown
    assert "B 时序 已读取。无可核实事件。" in result.markdown
    assert "相对目标 yaw 误差" not in result.markdown
    for hidden in ("private", str(tmp_path), a_name, b_name, "pd_command", "987"):
        assert hidden not in result.markdown


def test_toy_rejects_mismatched_time_and_path_traversal_and_does_not_output_pd(tmp_path):
    name = "toy-001-seed-5-lane-002.npz"
    path = tmp_path / name
    row = {"trace_file": name, "seed": 5, "phase": 0., "reason": "toy_termination", "first_time_s": .049,
           "first_force_n": 1.}
    _toy(path, torque_kind="pd_command")
    result = compare_example("toy", Example(row, dict(row, first_time_s=.040)), tmp_path, tmp_path)

    assert result.status == ("loaded", "invalid")
    assert "| 力矩 N·m |" not in result.markdown and "关节力矩 未采集" in result.markdown
    assert "82.500" not in result.markdown
    assert compare_example("toy", Example(dict(row, trace_file=f"../{name}"), row), tmp_path, None).status == (
        "invalid", "missing"
    )
    assert compare_example("toy", Example(dict(row, phase=.5), row), tmp_path, None).status == ("invalid", "missing")


def test_all_recorded_pairs_pool_frames_and_single_side_data_does_not_enter_total(tmp_path):
    path = tmp_path / "batch_0004.diagnostics.npz"
    _newton(path)
    row = {"lane": 17, "batch": 4, "batch_seed": 448, "control_steps": 2, "skill": "jump"}
    second = dict(row, lane=2, control_steps=3)
    unavailable = dict(second, lane=99)
    result = summarize_alignment(
        "shoumen", iter([(row, row), (second, second), (unavailable, dict(second, lane=42))]), tmp_path, path
    )

    assert result.coverage == (2, 2, 2, 3)
    assert "A 2/3，B 2/3，双方均有遥测 2/3" in result.markdown
    joint = result.baseline[2]
    assert joint.compared_frames == 135
    assert joint.rms_rad == pytest.approx(np.sqrt((99 ** 2 * 33 + 98 ** 2 * 33 + 3 + .25 ** 2 * 66) / 135))
    assert (joint.limited_frames, joint.limited_observed_frames) == (1, 135)
    assert (joint.saturated_frames, joint.saturated_observed_frames) == (1, 135)
    assert "| 1/135 | 1/135 | 1/135 | 1/135 |" in result.markdown

    unpaired = summarize_alignment("shoumen", [(row, row), (second, unavailable)], tmp_path, path)
    assert unpaired.coverage == (2, 1, 1, 2)
    assert unpaired.baseline[2].compared_frames == 66
    assert unpaired.candidate[2].compared_frames == 66
    one_side = summarize_alignment("shoumen", [(row, row)], tmp_path, None)
    assert one_side.coverage == (1, 0, 0, 1)
    assert one_side.baseline[2].rms_rad is None
    assert "双方配对关节遥测未采集" in one_side.markdown


def test_toy_duplicate_locator_is_not_counted_as_a_second_episode(tmp_path):
    name = "toy-001-seed-5-lane-002.npz"
    _toy(tmp_path / name)
    row = {"trace_file": name, "seed": 5, "phase": .5, "reason": "toy_termination", "first_time_s": .049}
    second = dict(row, phase=0.)
    result = summarize_alignment("toy", [(row, row), (second, second)], tmp_path, tmp_path)

    assert result.status == ("invalid", "invalid")
    assert result.coverage == (0, 0, 0, 2)
    assert "格式或回合标识不符。A 2/2，B 2/2。" in result.markdown


def test_case_priority_prefers_two_events_then_any_paired_telemetry(tmp_path):
    pairs = []
    contact_states = ((True, True), (True, False), (False, False), (True, None))
    for seed, contact_pair in enumerate(contact_states):
        rows = []
        for lane, contact in zip((0, 2), contact_pair):
            name = f"toy-001-seed-{seed}-lane-{lane:03d}.npz"
            if contact is not None:
                _toy(tmp_path / name, contact=contact)
            rows.append(dict(trace_file=name, seed=seed, phase=0., first_time_s=.049 if contact else None))
        pairs.append(tuple(rows))

    result = summarize_alignment("toy", pairs, tmp_path, tmp_path)

    assert result.case_priority == {(0, 0.): 3, (1, 0.): 2, (2, 0.): 1}
    assert result.coverage == (4, 3, 3, 4)
    assert "toy-" not in result.markdown


def test_eval_card_cli_renders_totals_and_both_event_examples(tmp_path):
    rows = []
    for lane in range(4):
        contact = lane in (0, 3)
        name = f"toy-001-seed-87-lane-{lane:03d}.npz"
        _toy(tmp_path / name, contact=contact)
        rows.append(dict(
            seed=87, phase=.5 * (lane % 2), toys=16, limit_n=.5, controller=f"/private/{lane // 2}.pt",
            controller_mode="policy", explicit_targets=False, checkpoint_index=lane // 2,
            steps=120, max_steps=900, reason="toy_termination" if contact else "goal", x_m=1.4 if contact else 3,
            first_force_n=.6 if contact else 0, peak_force_n=.6 if contact else 0,
            first_time_s=.049 if contact else None, first_body="FL-foot" if contact else None, trace_file=name,
        ))
    source = tmp_path / "eval.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "EVAL_CARD.md"
    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_card.py"
    subprocess.run(
        [sys.executable, str(script), "toy", str(source), "--holdout-seed", "87",
         "--output", str(output)],
        check=True, capture_output=True, text=True,
    )
    card = output.read_text()

    assert "A 2/2，B 2/2，双方均有遥测 2/2" in card
    assert "明显改善" in card and "明显退步" in card
    assert _cells(card, "A", 0)[6] == _cells(card, "B", 0)[6] == "82.500"
    assert ".npz" not in card and "/private" not in card and str(tmp_path) not in card


def test_flight_first_contact_resolves_leg_link_and_base_without_inventing_a_foot():
    from scripts.eval_alignment import _landing

    timestamps = np.arange(4) * 0.001
    contacts = np.zeros((4, 5), dtype=bool)
    contacts[0, 0] = contacts[2, 4] = contacts[3, 1] = True
    parts = np.array([[0], [0], [4 | 16], [0]], dtype=np.uint8)
    event = _landing(timestamps, contacts, 0, "jump", parts)
    assert event.t == 0.002 and event.legs == ("RL_link", "base")
    assert _landing(timestamps, contacts, 0, "jump").legs == ("nonfoot",)


def test_joint_table_pools_by_valid_frames_across_seeds():
    from scripts.eval_alignment import Alignment, JointSummary, pooled_joint_table

    def group(error, count, limited, saturated):
        row = JointSummary(np.deg2rad(error), count, limited, saturated, count, count)
        return Alignment("", (row,) * 12, (row,) * 12, ("loaded", "loaded"), (1, 1, 1, 1))

    lines = pooled_joint_table([group(0, 3, 1, 0), None, group(4, 1, 0, 1)])
    assert "FL hip roll 2.000°" in lines[0]
    assert "| FL hip roll | 2.000（4） | 2.000（4） | 1/4 | 1/4 | 1/4 | 1/4 |" in lines
