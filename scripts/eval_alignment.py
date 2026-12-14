"""Compare local Shoumen and Toy diagnostics using episode timestamps."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import json
from math import degrees, hypot, sqrt
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np


LEGS = ("FL", "FR", "RL", "RR")
_AXES = ("HIP_ROLL", "HIP_PITCH", "KNEE")
JOINT_NAMES = tuple(f"{leg}_{axis}_Joint" for leg in LEGS for axis in _AXES)
_LABELS = tuple(f"{leg} {axis}" for leg in LEGS for axis in ("hip roll", "hip pitch", "knee"))
_TOY_FILENAME = re.compile(r"toy-[0-9]+-seed-([0-9]+)-lane-([0-9]+)\.npz")
_TOY_LEGS = {f"{leg}-{part}": leg for leg in LEGS for part in ("shank", "thigh")}
_TOY_LEGS.update({"FL-foot": "FL", "FR-foot": "FR", "RL-wheel": "RL", "RR-wheel": "RR", "base": "base"})
_MISSING = "未采集"
_IMU = {"sim_truth": "仿真真值", "sim_imu": "模拟 IMU", "real_imu": "真机 IMU"}
_FRAMES = {"body": "机身", "world": "世界", "sensor": "传感器"}
_TORQUE = {"solver": "仿真求解器", "measured": "实测", "estimate": "估计"}
_STATUS = {"loaded": "已读取", "missing": _MISSING, "invalid": "格式或回合标识不符"}
_EVENT = {"flight": "腾空后首次接地", "support": "首次新增足部支撑", "toy": "首次超过 0.5 N 的玩具接触"}
_CONTACT = {"base": "机身", "nonfoot": "非足部（腿未采集）"}
_CONTACT.update({leg + "_link": leg + "（非足部）" for leg in LEGS})
_OFFSET_S = 0.020


@dataclass(frozen=True)
class JointSummary:
    rms_rad: float | None
    compared_frames: int
    limited_frames: int | None
    saturated_frames: int | None
    limited_observed_frames: int = 0
    saturated_observed_frames: int = 0


@dataclass(frozen=True)
class Alignment:
    """Only bounded, structured summaries leave the alignment reader."""

    markdown: str
    baseline: tuple[JointSummary, ...]
    candidate: tuple[JointSummary, ...]
    status: tuple[str, str]
    coverage: tuple[int, int, int, int] | None = None
    case_priority: dict[tuple, int] | None = None


@dataclass(frozen=True)
class _Event:
    t: float
    legs: tuple[str, ...]
    kind: str


@dataclass(frozen=True)
class _Episode:
    cmd_t: np.ndarray
    joint_t: np.ndarray
    imu_t: np.ndarray
    channels: dict[str, np.ndarray]
    event: _Event | None
    metadata: dict
    newton: bool

    def commands_at(self, time):
        # Newton samples are stamped after the solve. At an equal timestamp
        # the following window's command has yet to be applied.
        side = "left" if self.newton else "right"
        return np.searchsorted(self.cmd_t, time, side=side) - 1

    def tracking(self):
        command = self.channels.get("q_cmd")
        measured = self.channels.get("q")
        if command is None or measured is None or not self.cmd_t.size:
            return np.full((len(self.joint_t), len(JOINT_NAMES)), np.nan)
        indices = self.commands_at(self.joint_t)
        with np.errstate(over="ignore", invalid="ignore"):
            error = measured - command[np.maximum(indices, 0)]
        error[indices < 0] = np.nan
        return error


def _scalar(data, name):
    if name not in data:
        return None
    return np.asarray(data[name]).item()


def _int(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("Expected a nonnegative integer")
    number = int(value)
    if number < 0 or (not isinstance(value, str) and number != value):
        raise ValueError("Expected a nonnegative integer")
    return number


def _time(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Invalid timestamps")
    if values.size and (values[0] < 0 or not np.all(values[1:] > values[:-1])):
        raise ValueError("Timestamps must strictly increase in episode seconds")
    return values


def _channel(channels, name, value, size, width, order=None):
    value = np.asarray(value)
    if value.shape != (size, width) or value.dtype.kind not in "bifu":
        raise ValueError("Invalid telemetry channel")
    channels[name] = value.astype(np.float64, copy=False) if order is None else value[:, order].astype(np.float64)


def _joint_order(data):
    names = np.asarray(data["joint_names"])
    if names.shape != (len(JOINT_NAMES),) or names.dtype.kind != "U":
        raise ValueError("Invalid joint names")
    names = names.tolist()
    if set(names) != set(JOINT_NAMES):
        raise ValueError("Unknown or repeated joint")
    return [names.index(name) for name in JOINT_NAMES]


def _landing(t, contacts, active_t, skill, parts=None):
    if len(t) < 2 or contacts.shape != (len(t), len(LEGS) + 1):
        return None
    if contacts.dtype.kind != "b":
        raise ValueError("Expected Boolean contact states")
    if parts is not None:
        if parts.shape != (len(t), 1) or parts.dtype.kind != "u" or np.any(parts > 31):
            raise ValueError("Invalid ground contact part mask")
        if np.any((parts[:, 0] != 0) & ~contacts[:, 4]):
            raise ValueError("Ground contact parts lack a matching contact")

    def flight_landing(index):
        hits = [leg for leg, loaded in zip(LEGS, contacts[index, :4]) if loaded]
        if contacts[index, 4]:
            mask = int(parts[index, 0]) if parts is not None else 0
            if not mask:
                hits.append("nonfoot")
            for bit, leg in enumerate(LEGS):
                if mask & (1 << bit):
                    hits.append(leg + "_link")
            if mask & 16:
                hits.append("base")
        return _Event(float(t[index]), tuple(hits), "flight")

    support = contacts.any(axis=1)
    after = t > active_t
    if skill in ("jump", "dive"):
        air = np.flatnonzero(after & ~support)
        if air.size:
            land = np.flatnonzero(support[air[0] + 1 :])
            if not land.size:
                return None
            index = air[0] + 1 + land[0]
            return flight_landing(index)
    rising = ~contacts[:-1, :4] & contacts[1:, :4]
    after_flight = ~support[:-1] & support[1:]
    regained = np.flatnonzero(after[1:] & (rising.any(axis=1) | after_flight))
    if not regained.size:
        return None
    index = regained[0]
    if after_flight[index]:
        return flight_landing(index + 1)
    return _Event(float(t[index + 1]), tuple(leg for leg, loaded in zip(LEGS, rising[index]) if loaded), "support")


def _newton_path(location, row):
    name = f"batch_{_int(row['batch']):04d}"
    if not location.is_dir() and location.name != f"{name}.diagnostics.npz":
        return None
    path = location / f"{name}.diagnostics.npz" if location.is_dir() else location
    if not path.is_file():
        return None
    manifest = path.with_name(f"{name}.json")
    if manifest.is_file():
        spec = json.loads(manifest.read_text(encoding="utf-8"))["spec"]
        if _int(spec["index"]) != _int(row["batch"]) or _int(spec["seed"]) != _int(row["batch_seed"]):
            raise ValueError("Wrong batch manifest")
    return path


def _newton_episode(data, row):
    if _scalar(data, "version") != 1:
        raise ValueError("Unsupported Shoumen diagnostic version")
    lanes = np.asarray(data["lane"])
    if lanes.ndim != 1 or lanes.dtype.kind not in "iu" or np.unique(lanes).size != lanes.size:
        raise ValueError("Invalid diagnostic lanes")
    matches = np.flatnonzero(lanes == _int(row["lane"]))
    if not matches.size:
        return None
    index = matches.item()
    length = _int(data["length"][index])
    cmd_length = _int(data["cmd_length"][index])
    sample = _time(data["sample_t"][:length])
    command = _time(data["cmd_t"][:cmd_length])
    if len(sample) != length or len(command) != cmd_length:
        raise ValueError("Invalid recorded lengths")
    control_steps = row.get("control_steps")
    if control_steps is not None:
        trimmed = _int(control_steps) - cmd_length
        expected = (int(row["failure"] == "simulation_invalid"),) if "failure" in row else (0, 1)
        if trimmed not in expected:
            raise ValueError("Wrong episode duration")
    if sample.size and (not command.size or sample[0] <= command[0] or sample[-1] <= command[-1]):
        raise ValueError("Invalid Newton command chronology")
    if not sample.size:
        return None
    order = _joint_order(data)
    channels = {}
    for name in ("q_cmd", "q", "qd", "limited", "saturated"):
        if name in data:
            size = cmd_length if name == "q_cmd" else length
            _channel(channels, name, data[name][index, :size], size, len(order), order)
    for name in ("rpy", "gyro", "accel"):
        if name in data:
            _channel(channels, name, data[name][index, :length], length, 3)
    if "rpy" in channels and "target_yaw_rad" in data:
        heading = channels["rpy"][:, 2] - data["target_yaw_rad"][index]
        channels["yaw_error"] = np.arctan2(np.sin(heading), np.cos(heading))
    event = None
    if "active_t" in data:
        active_t = float(data["active_t"][index])
        if not np.isfinite(active_t) or active_t < 0:
            raise ValueError("Invalid skill start timestamp")
        wait_steps = row.get("wait_steps")
        if wait_steps is not None:
            wait_steps = _int(wait_steps)
            if wait_steps < cmd_length and active_t != command[wait_steps]:
                raise ValueError("Wrong skill start timestamp")
            if wait_steps >= cmd_length and active_t < sample[-1]:
                raise ValueError("Skill starts after recorded command range")
        if "contacts" in data:
            parts = data["nonfoot_parts"][index, :length] if "nonfoot_parts" in data else None
            event = _landing(sample, data["contacts"][index, :length], active_t, row.get("skill"), parts)
    return _Episode(command, sample, sample, channels, event, _metadata(data), newton=True)


def _toy_path(location, row):
    name = row.get("trace_file")
    if not isinstance(name, str):
        return None
    match = _TOY_FILENAME.fullmatch(name)
    if match is None or int(match[1]) != _int(row["seed"]):
        raise ValueError("Invalid Toy episode locator")
    if row.get("phase") is not None and float(row["phase"]) != .5 * (int(match[2]) % 2):
        raise ValueError("Wrong Toy start phase")
    path = location / name if location.is_dir() else location
    return path if path.name == name and path.is_file() else None


def _event_time(value):
    if value is None:
        return None
    value = float(value)
    if np.isnan(value):
        return None
    if not np.isfinite(value) or value < 0:
        raise ValueError("Invalid event time")
    return value


def _toy_event(data, row, timelines):
    archived = _event_time(_scalar(data, "event_t"))
    recorded = _event_time(row.get("first_time_s"))
    if "event_t" in data and recorded is not None and (
        archived is None or abs(archived - recorded) > 1e-9
    ):
        raise ValueError("Toy event times disagree")
    event_t = archived if archived is not None else recorded
    if event_t is None:
        return None
    if row.get("reason") not in (None, "toy_termination"):
        raise ValueError("Unexpected Toy event for outcome")
    force = row.get("first_force_n")
    if force is not None and (not np.isfinite(float(force)) or float(force) <= 0.5):
        raise ValueError("Toy event did not cross threshold")
    starts = [stream[0] for stream in timelines if len(stream)]
    ends = [stream[-1] for stream in timelines if len(stream)]
    if starts and not min(starts) - 1e-9 <= event_t <= max(ends) + 1e-9:
        raise ValueError("Toy event outside captured interval")
    archived_leg = _scalar(data, "contact_leg") or None
    recorded_leg = row.get("contact_leg") or _TOY_LEGS.get(row.get("first_body"))
    allowed = (*LEGS, "base")
    if archived_leg in allowed and recorded_leg in allowed and archived_leg != recorded_leg:
        raise ValueError("Toy contact legs disagree")
    leg = archived_leg or recorded_leg
    return _Event(event_t, (leg,) if leg in allowed else (), "toy")


def _metadata(data):
    return {key: _scalar(data, key) for key in ("imu_kind", "gyro_frame", "accel_frame", "gravity_removed")}


def _toy_episode(data, row):
    if _scalar(data, "schema_version") != 1:
        raise ValueError("Unsupported Toy strict diagnostic version")
    order = _joint_order(data)
    command, joint, imu = (_time(data[name]) if name in data else _time([]) for name in ("cmd_t", "joint_t", "imu_t"))
    if not (command.size or joint.size or imu.size):
        return None
    channels = {}
    if "q_cmd" in data:
        _channel(channels, "q_cmd", data["q_cmd"], len(command), len(order), order)
    for name in ("q", "qd", "limited", "command_limited", "saturated"):
        if name in data:
            _channel(channels, name, data[name], len(joint), len(order), order)
    if "command_limited" in channels:
        command_limited = channels.pop("command_limited")
        if "limited" in channels:
            state_limited = channels["limited"]
            channels["limited"] = np.where(
                (state_limited == 1) | (command_limited == 1), 1,
                np.where((state_limited == 0) & (command_limited == 0), 0, np.nan),
            )
        else:
            channels["limited"] = command_limited
    meta = _metadata(data)
    kind = _scalar(data, "torque_kind")
    if kind in _TORQUE and "torque" in data:
        _channel(channels, "torque", data["torque"], len(joint), len(order), order)
        meta["torque_kind"] = kind
    for name in ("rpy", "gyro", "accel"):
        if name in data:
            _channel(channels, name, data[name], len(imu), 3)
    event = _toy_event(data, row, (command, joint, imu))
    return _Episode(command, joint, imu, channels, event, meta, newton=False)


def _load(project, location, row, newton_archive=None):
    if location is None:
        return None, "missing"
    try:
        find, read = (_newton_path, _newton_episode) if project == "shoumen" else (_toy_path, _toy_episode)
        path = find(Path(location), row)
        if path is None:
            return None, "missing"
        if project == "shoumen" and newton_archive is not None:
            episode = read(newton_archive(path), row)
        else:
            with np.load(path, allow_pickle=False) as data:
                episode = read(data, row)
    except (OSError, EOFError, BadZipFile, KeyError, IndexError, ValueError, TypeError, OverflowError, AttributeError):
        return None, "invalid"
    return episode, "loaded" if episode is not None else "missing"


def _finite(value):
    return value is not None and np.isfinite(value)


def _rms(values):
    values = values[np.isfinite(values)]
    if not values.size:
        return None
    scale = float(np.max(np.abs(values)))
    return float(scale * np.sqrt(np.mean(np.square(values / scale)))) if scale else 0.0


def _count(channel, column):
    if channel is None:
        return None, 0
    flags = channel[:, column]
    known = int(np.count_nonzero((flags == 0) | (flags == 1)))
    return (int(np.count_nonzero(flags == 1)) if known else None), known


def _summaries(episode, tracking):
    columns = range(len(JOINT_NAMES))
    if episode is None:
        return tuple(JointSummary(None, 0, None, None) for _ in columns)
    result = []
    for i in columns:
        limited, known_limited = _count(episode.channels.get("limited"), i)
        saturated, known_saturated = _count(episode.channels.get("saturated"), i)
        result.append(JointSummary(
            _rms(tracking[:, i]), int(np.count_nonzero(np.isfinite(tracking[:, i]))),
            limited, saturated, known_limited, known_saturated,
        ))
    return tuple(result)


def _merge(a, b):
    frames = a.compared_frames + b.compared_frames
    rms = None
    if frames:
        rms = hypot(
            (a.rms_rad or 0) * sqrt(a.compared_frames / frames),
            (b.rms_rad or 0) * sqrt(b.compared_frames / frames),
        )
    known_limited = a.limited_observed_frames + b.limited_observed_frames
    known_saturated = a.saturated_observed_frames + b.saturated_observed_frames
    limited = (a.limited_frames or 0) + (b.limited_frames or 0) if known_limited else None
    saturated = (a.saturated_frames or 0) + (b.saturated_frames or 0) if known_saturated else None
    return JointSummary(rms, frames, limited, saturated, known_limited, known_saturated)


def _number(value):
    if not _finite(value):
        return _MISSING
    if abs(value) >= 1e5:
        return f"{value:.3g}"
    return f"{value if abs(value) >= 0.0005 else 0:.3f}"


def _angle(value):
    return _number(degrees(float(value))) if _finite(value) else _MISSING


def _count_cell(value, observed):
    return f"{value}/{observed}" if observed else _MISSING


def _vector(value, render=_number):
    if value is None:
        return _MISSING
    cells = tuple(render(component) for component in value)
    return " / ".join(cells) if any(cell != _MISSING for cell in cells) else _MISSING


def _table_row(*values):
    return "| " + " | ".join(values) + " |"


def _table(*columns):
    return [_table_row(*columns), _table_row(*("---" for _ in columns))]


def _top(summary):
    ranked = sorted(
        ((i, stat.rms_rad) for i, stat in enumerate(summary) if stat.rms_rad is not None),
        key=lambda item: (-item[1], item[0]),
    )[:3]
    return "，".join(f"{_LABELS[i]} {_angle(rms)}°" for i, rms in ranked) or _MISSING


def _joint_table(a, b):
    lines = [
        f"已采集配对回合跟踪 RMS 前三。A {_top(a)}。B {_top(b)}。",
        "",
        "按有效关节采样帧汇总跟踪误差。RMS 后括号为帧数。限位和饱和按触发帧／该通道已观测帧列示。",
        "",
        *_table("关节", "A RMS °（帧）", "B RMS °（帧）", "A 限位帧", "B 限位帧", "A 饱和帧", "B 饱和帧"),
    ]
    for label, lhs, rhs in zip(_LABELS, a, b):
        a_rms, b_rms = (
            f"{_angle(stat.rms_rad)}（{stat.compared_frames}）" if stat.compared_frames else _MISSING
            for stat in (lhs, rhs)
        )
        lines.append(_table_row(
            label, a_rms, b_rms,
            _count_cell(lhs.limited_frames, lhs.limited_observed_frames),
            _count_cell(rhs.limited_frames, rhs.limited_observed_frames),
            _count_cell(lhs.saturated_frames, lhs.saturated_observed_frames),
            _count_cell(rhs.saturated_frames, rhs.saturated_observed_frames),
        ))
    return lines


def _source(label, episode):
    if episode is None:
        return f"{label} 通道来源 {_MISSING}。"
    meta = episode.metadata
    channels = episode.channels
    imu = _IMU.get(meta.get("imu_kind"), _MISSING) if {"gyro", "accel", "rpy"} & channels.keys() else _MISSING
    gyro = _FRAMES.get(meta.get("gyro_frame"), _MISSING) if "gyro" in channels else _MISSING
    accel = _FRAMES.get(meta.get("accel_frame"), _MISSING) if "accel" in channels else _MISSING
    gravity = {True: "已移除重力", False: "保留重力"}.get(meta.get("gravity_removed"), _MISSING)
    if "accel" not in channels or not isinstance(meta.get("gravity_removed"), bool):
        gravity = _MISSING
    torque = _TORQUE.get(meta.get("torque_kind"), _MISSING) if "torque" in channels and np.isfinite(channels["torque"]).any() else _MISSING
    if episode.newton:
        reference = "Newton 夹紧后的实际 PD 角度参考"
        inertial = "姿态相对世界，陀螺取机身角速度，加速度取基座质心速度差分。"
    else:
        reference = "控制下发的实际关节角度参考"
        inertial = "姿态相对世界。"
        if meta.get("imu_kind") == "sim_truth":
            inertial += "陀螺取机身自由关节角速度，加速度取基座原点线加速度。"
        if torque == _TORQUE["solver"]:
            torque += "关节 DOF 执行器力矩"
    if "q_cmd" not in channels:
        reference = _MISSING
    return (
        f"{label} 下发参考 {reference}。姿态和 IMU {imu}。陀螺 XYZ 坐标系 {gyro}。"
        f"加速度 XYZ 坐标系 {accel}，{gravity}。关节力矩 {torque}。{inertial}"
    )


def _previous_sample(time, target):
    if not time.size or not time[0] <= target <= time[-1]:
        return None
    index = int(np.searchsorted(time, target, side="right")) - 1
    if time.size == 1:
        return index
    period = float(np.median(np.diff(time)))
    return index if target - time[index] <= min(0.050, 1.5 * period) else None


def _sample(episode, name, index, column=None):
    if index is None or name not in episode.channels:
        return None
    values = episode.channels[name][index]
    return values if column is None else values[column]


def _event_joint(episodes, errors):
    contacts = {leg.removesuffix("_link") for ep in episodes if ep is not None and ep.event is not None for leg in ep.event.legs}
    scores = [[] for _ in JOINT_NAMES]
    for episode, error in zip(episodes, errors):
        if episode is None or episode.event is None:
            continue
        event_window = np.abs(episode.joint_t - episode.event.t) <= 0.060
        for i, column in enumerate(error[event_window].T):
            rms = _rms(column)
            if rms is not None:
                scores[i].append(rms)
    if any(scores):
        indices = (i for i, score in enumerate(scores) if score)
        return max(indices, key=lambda i: (LEGS[i // len(_AXES)] in contacts, len(scores[i]), max(scores[i])))
    return next((i * 3 for i, leg in enumerate(LEGS) if leg in contacts), None)


def _flag(value):
    if value == 0:
        return "否"
    if value == 1:
        return "是"
    return _MISSING


def _event_rows(label, episode, chosen, shoumen, show_torque):
    if episode is None or episode.event is None:
        return []
    t0 = episode.event.t
    contacts = " / ".join(_CONTACT.get(leg, leg) for leg in episode.event.legs) or _MISSING
    rows = []
    for offset in (-_OFFSET_S, 0.0, _OFFSET_S):
        target = t0 + offset
        joint = _previous_sample(episode.joint_t, target)
        imu = _previous_sample(episode.imu_t, target)
        command = None
        if joint is not None and chosen is not None:
            command_index = int(episode.commands_at(episode.joint_t[joint]))
            command = command_index if command_index >= 0 else None
        if offset and joint is None and imu is None:
            continue
        jt = (episode.joint_t[joint] - t0) * 1000 if joint is not None else None
        it = (episode.imu_t[imu] - t0) * 1000 if imu is not None else None
        cells = [
            label, _number(offset * 1000), contacts,
            _LABELS[chosen] if chosen is not None else _MISSING,
        ]
        joint_values = None
        flags = None
        if chosen is not None:
            joint_values = tuple(
                _sample(episode, name, index, chosen) for name, index in (("q_cmd", command), ("q", joint), ("qd", joint))
            )
            flags = tuple(_sample(episode, name, joint, chosen) for name in ("limited", "saturated"))
        cells.extend((_vector(joint_values, _angle), _vector(flags, _flag)))
        if show_torque:
            cells.append(_number(_sample(episode, "torque", joint, chosen)) if chosen is not None else _MISSING)
        recorded_rpy = _sample(episode, "rpy", imu)
        rpy = tuple(recorded_rpy) if recorded_rpy is not None else (None, None, None)
        if shoumen:
            rpy += (_sample(episode, "yaw_error", imu),)
        cells.extend((
            _vector(rpy, _angle),
            _vector(_sample(episode, "gyro", imu), _angle),
            _vector(_sample(episode, "accel", imu)),
            _vector((jt, it)),
        ))
        rows.append(_table_row(*cells))
    return rows


def _event_table(project, episodes, statuses, errors):
    shoumen = project == "shoumen"
    event = "首次落地" if shoumen else "首次超过 0.5 N 的玩具接触"
    chosen = _event_joint(episodes, errors)
    show_torque = chosen is not None and any(
        episode is not None and episode.event is not None and "torque" in episode.channels
        and np.isfinite(episode.channels["torque"][:, chosen]).any()
        for episode in episodes
    )
    lines = [
        f"每侧以各自的{event}为 0 ms。关节与 IMU 分别取目标时间之前或当时的有效采样，表中保留实际采样时差。",
        "下发角度保持至下一次更新。Newton 控制边界的解算观测对应刚结束的控制窗。",
        "",
    ]
    for label, episode, status in zip(("A", "B"), episodes, statuses):
        recorded = _EVENT[episode.event.kind] if episode is not None and episode.event is not None else "无可核实事件"
        lines += [f"{label} 时序 {_STATUS[status]}。{recorded}。", _source(label, episode)]
    rows = [
        row
        for label, episode in zip(("A", "B"), episodes)
        for row in _event_rows(label, episode, chosen, shoumen, show_torque)
    ]
    if rows:
        columns = ["组", "相对时间 ms", "接触腿", "关节", "下发 ° / 实测 ° / 角速度 °/s", "限位 / 饱和"]
        if show_torque:
            columns.append("力矩 N·m")
        attitude = "roll ° / pitch ° / yaw °"
        if shoumen:
            attitude += " / 相对目标 yaw 误差 °"
        columns.extend((attitude, "陀螺 XYZ °/s", "加速度 XYZ m/s²", "关节 / IMU 实采相对时间 ms"))
        lines += ["", *_table(*columns), *rows]
    return lines


def compare_example(project, example, telemetry_a, telemetry_b):
    """Return fixed-field Markdown and per-joint statistics for an A/B example."""
    project = project.lower()
    if project not in ("shoumen", "toy"):
        raise ValueError("Expected Shoumen or Toy")
    a, a_status = _load(project, telemetry_a, example.baseline)
    b, b_status = _load(project, telemetry_b, example.candidate)
    statuses = (a_status, b_status)
    episodes = (a, b)
    errors = tuple(episode.tracking() if episode is not None else None for episode in episodes)
    a_summary, b_summary = (_summaries(episode, error) for episode, error in zip(episodes, errors))
    lines = _event_table(project, episodes, statuses, errors)
    return Alignment("\n".join(lines), a_summary, b_summary, statuses)


def pooled_joint_table(alignments):
    """Pool matched frames across disjoint holdout seeds before ranking joints."""
    totals = [_summaries(None, None), _summaries(None, None)]
    for alignment in alignments:
        if alignment is None or not alignment.coverage[2]:
            continue
        for i, group in enumerate((alignment.baseline, alignment.candidate)):
            totals[i] = tuple(_merge(a, b) for a, b in zip(totals[i], group, strict=True))
    return _joint_table(*totals)


def summarize_alignment(project, pairs, telemetry_a, telemetry_b, *, include_table=True):
    """Track all matched episodes whose sidecars are available on both sides."""
    project = project.lower()
    if project not in ("shoumen", "toy"):
        raise ValueError("Expected Shoumen or Toy")
    pairs = list(pairs)

    def locator(row):
        if project == "shoumen":
            return row.get("batch"), row.get("lane")
        return row.get("trace_file")

    @lru_cache(maxsize=2)
    def newton_archive(path):
        fields = (
            "version", "lane", "length", "cmd_length", "sample_t", "cmd_t", "joint_names",
            "q_cmd", "q", "limited", "saturated", "active_t", "contacts", "nonfoot_parts",
        )
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in fields if key in data}

    if project == "shoumen":
        # Iterate in batch order so each compressed tensor is decompressed once.
        pairs.sort(key=lambda pair: (str(pair[0].get("batch")), str(pair[1].get("batch"))))
    keys = [Counter(locator(pair[i]) for pair in pairs) for i in range(2)]
    totals = [_summaries(None, None), _summaries(None, None)]
    coverage = [0, 0]
    invalid = [0, 0]
    paired = 0
    case_priority = {}
    match_fields = ("skill", "side", "batch_seed", "trial") if project == "shoumen" else ("seed", "phase")
    for pair in pairs:
        episodes = []
        for i, (row, telemetry) in enumerate(zip(pair, (telemetry_a, telemetry_b))):
            key = locator(row)
            if telemetry is not None and key is not None and keys[i][key] > 1:
                episode, status = None, "invalid"
            else:
                episode, status = _load(project, telemetry, row, newton_archive)
            coverage[i] += status == "loaded"
            invalid[i] += status == "invalid"
            episodes.append(episode)
        if all(episode is not None for episode in episodes):
            paired += 1
            match_key = tuple(pair[0].get(field) for field in match_fields)
            if None not in match_key:
                case_priority[match_key] = 1 + sum(episode.event is not None for episode in episodes)
            for i, episode in enumerate(episodes):
                stats = _summaries(episode, episode.tracking())
                totals[i] = tuple(_merge(a, b) for a, b in zip(totals[i], stats))

    denominator = len(pairs)
    lines = [
        f"遥测覆盖（已配对回合）。A {coverage[0]}/{denominator}，B {coverage[1]}/{denominator}，"
        f"双方均有遥测 {paired}/{denominator}。",
    ]
    if any(invalid):
        lines.append(f"格式或回合标识不符。A {invalid[0]}/{denominator}，B {invalid[1]}/{denominator}。")
    if paired and include_table:
        lines += ["", *_joint_table(*totals)]
    elif not paired:
        lines.append("双方配对关节遥测未采集。")
    statuses = tuple("loaded" if count else "invalid" if bad else "missing" for count, bad in zip(coverage, invalid))
    return Alignment("\n".join(lines), *totals, statuses, (*coverage, paired, denominator), case_priority)
