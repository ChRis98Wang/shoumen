"""Build a redacted EVAL_CARD.md from completed local evaluation artifacts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from collections.abc import Mapping
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from statistics import mean


DIRECTIONS = {
    ("sidestep", "left"): "左侧移", ("sidestep", "right"): "右侧移",
    ("dive", "left"): "左侧扑", ("dive", "right"): "右侧扑",
    ("jump", "left"): "左跳跃", ("jump", "right"): "右跳跃",
}
SHOUMEN_METRICS = {
    "stable_facing_last_second": "末秒站稳且朝向达标",
    "skill_motion_pass": "动作通过", "stable_last_second": "末秒站稳",
    "episode_pass": "综合通过",
}
SHOUMEN_PRIMARY = "stable_facing_last_second"
SHOUMEN_CONTROLS = (
    "batch", "lane", "wait_steps", "delay_frames", "gap_command_m", "friction",
    "restitution", "pulse_tick", "kp_mean_scale", "kd_mean_scale",
)
SHOUMEN_SETTINGS = (
    "version", "asset", "seed", "trials_per_side", "num_envs", "batch_plan",
    "randomize", "suppress_pulse", "physics", "physics_hz", "control_hz", "episode_steps",
    "action", "criteria", "key_steps", "gap_tol_m", "alignment_tol_m",
)
SHOUMEN_SKILLS = tuple(dict.fromkeys(skill for skill, _ in DIRECTIONS))
TOY_REASONS = {
    "goal": "无碰撞到达", "toy_termination": "碰撞", "fall": "摔倒",
    "timeout": "超时", "outside": "越界", "target_blocked": "落足目标受阻",
}
TOY_MODES = {
    "reference": ("参考", False), "policy": ("策略", False),
    "clearance": ("抬脚辅助", False), "placement": ("显式落足目标", True),
    "both": ("抬脚辅助与显式落足目标", True),
}
TOY_LEGS = ("FL", "FR", "RL", "RR")
TOY_BODIES = {
    "FL-foot": "左前足", "FR-foot": "右前足", "RL-wheel": "左后轮", "RR-wheel": "右后轮",
    **{f"{leg}-{part}": f"{direction}{name}"
       for leg, direction in zip(TOY_LEGS, ("左前", "右前", "左后", "右后"), strict=True)
       for part, name in (("shank", "小腿"), ("thigh", "大腿"))},
    "base": "机身",
}
TOY_PHASES = {0.0, 0.5}
TOY_DOMAIN_SETTINGS = ("profile", "version", "task", "asset_sha256", "backend", "stage",
                       "control_hz", "physics_hz", "domains")
TOY_DECLARATIONS = {"toys": "玩具数", "limit_n": "接触阈值", "phase": "起步相位",
                    "controller_mode": "控制模式", "explicit_targets": "显式落足目标",
                    "max_steps": "预设时限"}


@dataclass(frozen=True)
class Example:
    change: str
    key: tuple
    baseline: Mapping
    candidate: Mapping


@dataclass(frozen=True)
class EvalCard:
    markdown: str
    examples: tuple[Example, ...] = ()
    telemetry: tuple = ()
    paired: bool = False
    decision_ready: bool = False
    telemetry_alignment: object | None = None
    input_error: bool = False


@dataclass(frozen=True)
class ShoumenConfig:
    settings: dict
    checkpoint: object
    update: object
    sample_steps: tuple[int, ...] | None


@dataclass(frozen=True)
class ShoumenPair:
    a: dict
    b: dict | None
    config_a: ShoumenConfig | None
    config_b: ShoumenConfig | None
    issues: tuple[str, ...]
    artifact_a: Path
    artifact_b: Path | None

    @property
    def seed(self):
        return self.config_a.settings["seed"]


class CardInputError(ValueError):
    """Input problem with a fixed message safe for the Markdown."""


def require(condition, message):
    if not condition:
        raise CardInputError(message)


def integer(value, minimum=0):
    if isinstance(value, str) and re.fullmatch(r"-?[0-9]+", value):
        value = int(value)
    require(type(value) is int and value >= minimum, "整数定位或预算字段无效。")
    return value


def finite(value, minimum=None):
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            value = None
    try:
        valid = (type(value) in (float, int) and math.isfinite(value)
                 and (minimum is None or value >= minimum))
    except OverflowError:
        valid = False
    require(valid, "数值指标无效。")
    return value


def csv_bool(value):
    require(value in ("True", "False"), "Shoumen 布尔指标缺失或无效。")
    return value == "True"


def optional(value, parser):
    return None if value is None or value == "" else parser(value)


def json_object(value):
    require(isinstance(value, dict), "JSON 输入应为对象。")
    return value


def consistent(values, message):
    present = [value for value in values if value is not None]
    require(not present or all(value == present[0] for value in present), message)
    return present[0] if present else None


def index_rows(rows, key):
    indexed = {key(row): row for row in rows}
    require(len(indexed) == len(rows), "发现重复配对键。")
    return indexed


def read_shoumen(path):
    path = path / "episodes.csv" if path.is_dir() else path
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {*SHOUMEN_METRICS, *SHOUMEN_CONTROLS, "batch_seed", "skill", "side", "trial",
                    "control_steps"} - {SHOUMEN_PRIMARY}
        require(reader.fieldnames and required <= set(reader.fieldnames)
                and len(set(reader.fieldnames)) == len(reader.fieldnames),
                "Shoumen CSV 缺少必需列或含重复列。")
        for raw in reader:
            require(None not in raw and all(raw.get(name) is not None for name in required),
                    "Shoumen CSV 行列数不符。")
            group = raw["skill"], raw["side"]
            require(group in DIRECTIONS, "Shoumen 技能或方向无效。")
            row = {name: optional(raw.get(name), csv_bool) for name in SHOUMEN_METRICS}
            require(all(row[name] is not None for name in SHOUMEN_METRICS if name != SHOUMEN_PRIMARY),
                    "Shoumen 辅助布尔指标缺失。")
            row.update(skill=group[0], side=group[1], trial=integer(raw["trial"], 1),
                       batch_seed=integer(raw["batch_seed"]), control_steps=integer(raw["control_steps"], 1))
            row.update({name: integer(raw[name]) for name in ("batch", "lane", "wait_steps", "delay_frames")})
            row.update({name: finite(raw[name], 0) for name in
                        ("gap_command_m", "kp_mean_scale", "kd_mean_scale")})
            row.update({name: optional(raw[name], lambda value: finite(value, 0))
                        for name in ("friction", "restitution")})
            row["pulse_tick"] = optional(raw["pulse_tick"], lambda value: integer(value, -1))
            row["final_streak"] = optional(raw.get("final_streak"), integer)
            row["terminal_yaw_error_deg"] = optional(raw.get("terminal_yaw_error_deg"), lambda value: finite(value, 0))
            if "failure" in raw:
                failure = raw["failure"] or None
                require(failure in (None, "fall", "self_contact", "tracking_error", "simulation_invalid"),
                        "Shoumen 物理失败类型无效。")
                row["failure"] = failure
            require(not row[SHOUMEN_PRIMARY] or row["stable_last_second"],
                    "Shoumen 主指标与站稳结果矛盾。")
            require(row["terminal_yaw_error_deg"] is None
                    or row["terminal_yaw_error_deg"] <= (30.00001 if row[SHOUMEN_PRIMARY] else 180.00001),
                    "Shoumen 主指标与末帧朝向误差矛盾。")
            require(row["final_streak"] is None or row["final_streak"] <= row["control_steps"],
                    "Shoumen 连续站稳步数超过回合长度。")
            require(not row["episode_pass"] or row["skill_motion_pass"],
                    "Shoumen 综合通过与动作结果矛盾。")
            rows.append(row)
    by_key = index_rows(rows, lambda r: (r["skill"], r["side"], r["batch_seed"], r["trial"]))
    counts = Counter((r["skill"], r["side"]) for r in rows)
    require(counts.keys() == DIRECTIONS.keys() and len(set(counts.values())) == 1,
            "Shoumen 六方向不完整或方向分母不同。")
    require(len({(r["batch"], r["lane"]) for r in rows}) == len(rows)
            and len({(r["skill"], r["side"], r["trial"]) for r in rows}) == len(rows),
            "Shoumen 批次 lane 或方向回合重复。")
    batches = defaultdict(set)
    for row in rows:
        batches[row["batch"]].add(row["batch_seed"])
    require(all(len(seeds) == 1 for seeds in batches.values())
            and len(set.union(*batches.values())) == len(batches), "Shoumen 批次种子对应关系无效。")
    return path, by_key


def training_samples(metadata):
    if not isinstance(metadata, Mapping):
        return None
    entries = [metadata.get(skill) for skill in SHOUMEN_SKILLS]
    if not all(isinstance(entry, Mapping) for entry in entries):
        return None
    steps = tuple(entry.get("sample_steps") for entry in entries)
    return steps if all(type(count) is int and count >= 0 for count in steps) else None


def shoumen_config(path, artifact, rows):
    if path is None:
        path = artifact.with_name("config.json")
        if not path.is_file():
            return None
    config = json_object(dict(path) if isinstance(path, Mapping) else json.loads(Path(path).read_text(encoding="utf-8")))
    require(set(SHOUMEN_SETTINGS) <= config.keys(), "Shoumen 配置缺少评估口径。")
    seed, worlds, trials = (integer(config[key], lower) for key, lower in
                            (("seed", 0), ("num_envs", 6), ("trials_per_side", 1)))
    require(seed < 2**31 and type(config["randomize"]) is bool and type(config["suppress_pulse"]) is bool,
            "Shoumen 评估种子或随机化配置无效。")
    steps = integer(config["episode_steps"], 1)
    plan = config["batch_plan"]
    require(isinstance(plan, list) and plan and len(rows) == 6 * trials,
            "Shoumen 实际分母与配置不符。")
    expected = {}
    offset = 0
    for index, spec in enumerate(plan):
        spec = json_object(spec)
        count = min(trials - offset, worlds // 6)
        require(spec.get("index") == index and spec.get("offset") == offset and spec.get("count") == count > 0,
                "Shoumen 批次预算不符。")
        batch_seed = integer(spec.get("seed"))
        require(batch_seed not in expected, "Shoumen 批次种子重复。")
        expected[batch_seed] = (index, range(offset + 1, offset + count + 1))
        offset += count
    require(offset == trials, "Shoumen 批次计划未覆盖全部回合。")
    for row in rows.values():
        batch = expected.get(row["batch_seed"])
        require(batch is not None and row["batch"] == batch[0] and row["trial"] in batch[1]
                and row["lane"] < worlds and row["control_steps"] <= steps,
                "Shoumen CSV 回合、控制步或批次与配置不符。")
    scoring = json_object(json_object(config.get("reward", {})).get("bezier", {}))
    require("tolerance_m" in scoring, "Shoumen 配置缺少动作误差口径。")
    settings = {key: config[key] for key in SHOUMEN_SETTINGS}
    settings.update(seed=seed, num_envs=worlds, trials_per_side=trials, tracker_dr=config.get("tracker_dr"),
                    tracking_tolerance=finite(scoring["tolerance_m"], 0))
    checkpoint = config.get("weights") or config.get("checkpoint_dir")
    return ShoumenConfig(settings, checkpoint, config.get("update"),
                         training_samples(config.get("checkpoint_metadata")))


def shoumen_pair(baseline, candidate, config_a, config_b, seeds):
    path_a, a = read_shoumen(baseline)
    path_b, b = read_shoumen(candidate) if candidate is not None else (None, None)
    side_a = shoumen_config(config_a, path_a, a)
    if b is None:
        return ShoumenPair(a, None, side_a, None, ("只提供一侧评估。",), path_a, None)
    require(a.keys() == b.keys(), "Shoumen 两侧配对键集不同。")
    require(all(a[key][field] == b[key][field] for key in a for field in SHOUMEN_CONTROLS),
            "Shoumen 同回合的控制条件不同。")
    side_b = shoumen_config(config_b, path_b, b)
    if side_a is not None and side_b is not None:
        require(side_a.settings == side_b.settings, "Shoumen 两侧评估配置不一致。")
        require(not seeds or seeds == {side_a.settings["seed"]}, "Shoumen 评估种子与固定留出种子不符。")
    issues = []
    if side_a is None or side_b is None:
        issues.append("Shoumen 缺少一侧或两侧评估配置，未核实完整评估口径。")
    if any(row[SHOUMEN_PRIMARY] is None for group in (a, b) for row in group.values()):
        issues.append("Shoumen 缺少末秒朝向主指标。")
    return ShoumenPair(a, b, side_a, side_b, tuple(issues), path_a, path_b)


def shoumen_pairs(first, additional_pairs, seeds):
    require(first.b is not None, "Shoumen 多留出评估需要第一组的 A/B 输入。")
    pairs = [first, *(shoumen_pair(Path(a), Path(b), None, None, set()) for a, b in additional_pairs)]
    require(all(pair.config_a is not None and pair.config_b is not None for pair in pairs),
            "Shoumen 多留出评估需要每组的两份完整配置。")
    actual_seeds = {pair.seed for pair in pairs}
    require(len(actual_seeds) == len(pairs), "Shoumen 多留出评估包含重复的评估种子。")
    require(not seeds or seeds == actual_seeds, "Shoumen 评估种子与固定留出种子不符。")
    batch_seeds = [set(key[2] for key in pair.a) for pair in pairs]
    require(len(set.union(*batch_seeds)) == sum(map(len, batch_seeds)),
            "Shoumen 不同留出组使用了相同批次种子。")
    protocol = {field: value for field, value in first.config_a.settings.items()
                if field not in ("seed", "batch_plan", "trials_per_side", "num_envs")}
    require(all(pair.config_a.settings[field] == value for pair in pairs for field, value in protocol.items()),
            "Shoumen 不同留出组的评估协议不一致。")
    for field in ("config_a", "config_b"):
        configs = [getattr(pair, field) for pair in pairs]
        require(all(config.checkpoint is not None for config in configs),
                "Shoumen 多留出评估缺少跨种子权重标识。")
        require(all((config.checkpoint, config.update) == (configs[0].checkpoint, configs[0].update)
                    for config in configs), "Shoumen 同一侧在不同留出组的权重标识不一致。")
        consistent((config.sample_steps for config in configs), "Shoumen 同一侧在不同留出组的训练样本记录不同。")
    return pairs


def shoumen_training_note(pairs):
    budgets = [(pair.config_a.sample_steps if pair.config_a is not None else None,
                pair.config_b.sample_steps if pair.config_b is not None else None) for pair in pairs]
    if any(a is not None and b is not None and a != b for a, b in budgets):
        status = "两侧训练样本预算记录不同。"
    elif any(a is None or b is None for a, b in budgets):
        status = "训练样本预算记录不完整。"
    else:
        status = "训练记录中两侧各技能的训练样本预算一致。"
    return f"配对评估核对评估输入和回合预算。{status}训练奖励归因需要独立的训练对照。"


def read_toy(path):
    rows = []
    path = path / "eval.jsonl" if path.is_dir() else path
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json_object(json.loads(line))
                controller = row.get("controller")
                require(isinstance(controller, str) and controller, "Toy 控制器字段缺失或无效。")
                checkpoint = optional(row.get("checkpoint_index"), integer)
                row["_controller_key"] = (checkpoint is not None, str(checkpoint) if checkpoint is not None else controller)
                rows.append(row)
    require(rows, "Toy 未读到评估回合。")
    return rows


def toy_controllers(rows, requested, *, limit):
    available = defaultdict(set)
    for row in rows:
        available[row["_controller_key"]].add(row["controller"])
    require(all(len(names) == 1 for names in available.values()), "Toy 权重序号对应多个控制器。")
    automatic = sorted((key for key in available if key[0] or key[1] not in TOY_MODES),
                       key=lambda key: (not key[0], int(key[1]) if key[0] else key[1]))
    chosen = []
    for name in requested:
        if name is None:
            chosen.append(None)
            continue
        indexed = (True, name)
        matches = [indexed] if indexed in available else [key for key, labels in available.items() if name in labels]
        require(len(matches) == 1, "Toy 指定的控制器未找到或标签重复，请核对权重序号。")
        chosen.append(matches[0])
    if limit == 1:
        if chosen[0] is not None:
            return tuple(chosen)
        require(len(automatic) == 1 or len(available) == 1, "Toy 需要明确指定控制器。")
        return tuple(automatic or available)
    require(len(automatic) <= limit or None not in chosen, "Toy 有多个权重，需要明确指定 A/B 控制器。")
    for side, name in enumerate(chosen):
        if name is None:
            choices = [option for option in automatic if option not in chosen]
            if choices:
                chosen[side] = choices[0]
    if chosen == [None, None] and len(available) == 1:
        chosen[0] = next(iter(available))
    require(chosen[0] is not None and chosen[0] != chosen[1],
            "Toy 需要明确指定同份输入中的 A/B 控制器。")
    return tuple(chosen)


def toy_mode(raw, protocol, side):
    label_mode = raw["controller"] if raw["controller"] in TOY_MODES else None
    values = (label_mode, raw.get("controller_mode"), protocol.get(f"controller_mode_{side}"))
    mode = consistent(values, "Toy 控制模式与记录矛盾。")
    require(mode is None or isinstance(mode, str) and mode in TOY_MODES, "Toy 控制模式无效。")
    recorded_targets, declared_targets = raw.get("explicit_targets"), protocol.get(f"explicit_targets_{side}")
    require(all(value is None or type(value) is bool for value in (recorded_targets, declared_targets)),
            "Toy 显式落足目标字段无效。")
    explicit = consistent((TOY_MODES[mode][1] if mode else None, recorded_targets, declared_targets),
                          "Toy 显式落足目标与控制模式矛盾。")
    declared = set()
    if mode is not None and label_mode is None and raw.get("controller_mode") is None:
        declared.add("controller_mode")
    if declared_targets is not None and recorded_targets is None and mode is None:
        declared.add("explicit_targets")
    return mode, explicit, declared


def toy_episode(raw, protocol, side, declared_phase):
    domain = raw.get("domain")
    if domain is not None:
        domain = json_object(domain)
    domain_values = domain if domain is not None else {}
    seed = integer(raw.get("seed"))
    require(domain_values.get("seed", seed) == seed, "Toy 域记录与布局种子矛盾。")
    geometry = consistent((raw.get("geometry_sha256"), domain_values.get("geometry_sha256")),
                          "Toy 场景几何标识与域记录矛盾。")
    require(geometry is None or isinstance(geometry, str) and geometry, "Toy 场景几何标识无效。")
    row = {"seed": seed, "domain": domain, "_geometry": geometry}
    declared = set()
    for field, manifest_field, target, parse in (
        ("toys", "toys", 16, integer), ("limit_n", "toy_limit_n", 0.5, finite),
    ):
        values = (raw.get(field), domain_values.get(manifest_field), protocol.get(field))
        value = consistent((optional(item, parse) for item in values), "Toy 操作者协议与环境记录矛盾。")
        require(value is None or value == target, "Toy 要求 16 个玩具和 0.5 N 判定阈值。")
        row[field] = value
        if value is not None and all(item is None for item in values[:2]):
            declared.add(field)
    phase = consistent((optional(raw.get("phase"), finite), optional(declared_phase, finite)),
                       "Toy 相位声明与回合记录矛盾。")
    require(phase in TOY_PHASES, "Toy 缺少明确相位或相位无效。")
    if raw.get("phase") is None:
        declared.add("phase")
    reason = raw.get("reason")
    require(isinstance(reason, str) and reason in TOY_REASONS, "Toy 终止原因缺失或无效。")
    mode, explicit, declared_mode = toy_mode(raw, protocol, side)
    declared.update(declared_mode)
    require(reason != "target_blocked" or explicit is True,
            "Toy 落足目标受阻需要明确的显式落足目标模式。")
    outcome = {"toy_termination": "collision", "goal": "clean_goal"}.get(reason, reason)
    require(raw.get("outcome", outcome) == outcome, "Toy 终止原因与结果矛盾。")
    row.update(phase=phase, reason=reason, mode=mode, explicit_targets=explicit,
               steps=integer(raw.get("steps"), 1), x_m=finite(raw.get("x_m")))
    limit = consistent((optional(raw.get("max_steps"), lambda value: integer(value, 1)),
                        optional(protocol.get("max_steps"), lambda value: integer(value, 1)),
                        row["steps"] if reason == "timeout" else None),
                       "Toy 预设时限与终止步数矛盾。")
    row["max_steps"] = limit
    if limit is not None and raw.get("max_steps") is None and reason != "timeout":
        declared.add("max_steps")
    row["_declared"] = frozenset(declared)
    for field in ("first_force_n", "peak_force_n", "first_time_s"):
        row[field] = optional(raw.get(field), lambda value: finite(value, 0))
    row["first_distance_m"] = optional(raw.get("first_distance_m"), finite)
    row["first_substep"] = optional(raw.get("first_substep"), lambda value: integer(value, 1))
    first, peak = row["first_force_n"], row["peak_force_n"]
    collide = reason == "toy_termination"
    require(all(force is None or (force > 0.5) == collide for force in (first, peak))
            and (first is None or peak is None or first <= peak),
            "Toy 接触力与阈值或终止原因矛盾。")
    body = raw.get("first_body")
    require(body is None or isinstance(body, str) and body in TOY_BODIES, "Toy 首碰部位无效。")
    require(collide or all(value is None for value in
                           (body, row["first_substep"], row["first_time_s"], row["first_distance_m"])),
            "Toy 首碰记录与终止原因矛盾。")
    leg = body if body == "base" else body[:2] if body else None
    row["contact_leg"] = consistent((leg, raw.get("contact_leg")), "Toy 首碰部位与腿别矛盾。")
    require(row["contact_leg"] in (None, "base", *TOY_LEGS)
            and (collide or row["contact_leg"] is None), "Toy 首碰腿别无效。")
    row["first_body"] = body
    toy = raw.get("first_toy")
    if collide and isinstance(toy, str) and re.fullmatch(r"toy_[0-9]+", toy):
        row["first_toy"] = toy
    trace = raw.get("trace_file")
    if isinstance(trace, str) and re.fullmatch(r"toy-[0-9]+-seed-[0-9]+-lane-[0-9]+\.npz", trace):
        row["trace_file"] = trace
    return row


def select_toy(rows, controller, protocol, side):
    selected = [row for row in rows if row["_controller_key"] == controller]
    phases = protocol.get(f"phases_{side}")
    if phases is None:
        phases = [None] * len(selected)
    require(isinstance(phases, (list, tuple)) and len(phases) == len(selected),
            "Toy 明确提供的相位数应等于所选回合数。")
    parsed = [toy_episode(raw, protocol, side, phase) for raw, phase in zip(selected, phases, strict=True)]
    index = index_rows(parsed, lambda row: (row["seed"], row["phase"]))
    require(index and len(index) == 2 * len({seed for seed, _ in index}),
            "Toy 每个布局种子需要两种起步相位。")
    consistent((row["mode"] for row in parsed), "Toy 同侧控制模式不统一。")
    consistent((row["explicit_targets"] for row in parsed), "Toy 同侧落足目标设置不统一。")
    return index


def toy_pair(baseline, candidate, controller_a, controller_b, protocol, seeds):
    raw_a = read_toy(baseline)
    if candidate is None:
        label_a, label_b = toy_controllers(raw_a, (controller_a, controller_b), limit=2)
        raw_b = raw_a
    else:
        raw_b = read_toy(candidate)
        label_a, = toy_controllers(raw_a, (controller_a,), limit=1)
        label_b, = toy_controllers(raw_b, (controller_b,), limit=1)
    a = select_toy(raw_a, label_a, protocol, "a")
    if label_b is None:
        return a, None, ["只提供一侧评估。"], toy_declarations(a.values())
    b = select_toy(raw_b, label_b, protocol, "b")
    require(a.keys() == b.keys(), "Toy 两侧布局种子与起步相位键集不同。")
    require(not seeds or seeds == {seed for seed, _ in a}, "Toy 布局种子与固定留出种子不符。")
    all_rows = [*a.values(), *b.values()]
    domains = [row["domain"] for row in all_rows]
    require(all(a[key]["domain"] == b[key]["domain"] for key in a)
            and (all(domain is None for domain in domains) or all(domain is not None for domain in domains)),
            "Toy 两侧域随机化或场景记录不同。")
    require(all(a[seed, 0.0]["_geometry"] == a[seed, 0.5]["_geometry"] == b[seed, phase]["_geometry"]
                for seed, phase in a), "Toy 两侧场景几何标识不同。")
    if domains[0] is not None:
        for field in TOY_DOMAIN_SETTINGS:
            require(all(domain.get(field) == domains[0].get(field) for domain in domains),
                    "Toy 各布局的域随机化设置不同。")
        require(all(a[seed, 0.0]["domain"] == a[seed, 0.5]["domain"] for seed, _ in a),
                "Toy 同布局的两种相位域记录不同。")
    max_a = consistent((row["max_steps"] for row in a.values()), "Toy A 侧预设时限不同。")
    max_b = consistent((row["max_steps"] for row in b.values()), "Toy B 侧预设时限不同。")
    max_steps = consistent((max_a, max_b), "Toy 两侧预设时限不同。")
    require(max_steps is None or all(row["steps"] <= max_steps for row in all_rows),
            "Toy 回合越过预设时限。")
    issues = []
    if any(row["toys"] is None or row["limit_n"] is None for row in all_rows):
        issues.append("Toy 缺少玩具数或接触阈值。")
    if any(row["explicit_targets"] is None for row in all_rows):
        issues.append("Toy 有回合缺少已核实的落足目标模式。")
    if max_steps is None or candidate is not None and (max_a is None or max_b is None):
        issues.append("Toy 缺少统一的预设时限。")
    if domains[0] is not None and any(
        not isinstance(domain.get("profile"), str) or not isinstance(domain.get("geometry_sha256"), str)
        for domain in domains
    ):
        issues.append("Toy 域记录缺少方案或场景标识。")
    return a, b, issues, toy_declarations(all_rows)


def toy_declarations(rows):
    filled = set().union(*(row["_declared"] for row in rows))
    if not filled:
        return None
    fields = "、".join(label for name, label in TOY_DECLARATIONS.items() if name in filled)
    return f"Toy 由操作者核实的补录字段 · {fields}。"


def metric(a, b, denominator):
    result = f"{a}/{denominator}（{a / denominator:.1%}）"
    if b is None:
        return result
    return f"{result} → {b}/{denominator}（{b / denominator:.1%}，{percentage_points(100 * (b - a) / denominator)}）"


def percentage_points(delta):
    value = f"{delta:+.3g}" if 0 < abs(delta) < .05 else f"{delta:+.1f}"
    return f"{value} pp"


def shoumen_metric(a, b, keys, field):
    count = []
    for group in (a,) if b is None else (a, b):
        values = [group[key][field] for key in keys]
        count.append(None if None in values else sum(values))
    if None in count:
        return " → ".join("未采集" if hits is None else metric(hits, None, len(keys)) for hits in count)
    return metric(count[0], count[1] if b is not None else None, len(keys))


def shoumen_lines(a, b):
    fields = list(SHOUMEN_METRICS)
    lines = [
        "## 六方向评估", "",
        "每个方向独立计算，提前结束仍计入分母。主指标要求末秒连续站稳且每帧朝向误差在 30° 内。",
        "",
        "| 方向 | 回合 | " + " | ".join(SHOUMEN_METRICS.values()) + " |",
        "|---|---:|" + "---:|" * len(fields),
    ]
    groups = {group: [key for key in a if key[:2] == group] for group in DIRECTIONS}
    for group, keys in groups.items():
        values = [shoumen_metric(a, b, keys, field) for field in fields]
        lines.append(f"| {DIRECTIONS[group]} | {len(keys)} | " + " | ".join(values) + " |")
    values = [shoumen_metric(a, b, list(a), field) for field in fields]
    lines.append(f"| 合计 | {len(a)} | " + " | ".join(values) + " |")
    return lines


def shoumen_seed_lines(pairs):
    lines = ["", "## 分留出组主指标", "",
             "留出组按种子升序编号。六方向总表对各组的通过数和回合数分别求和。", "",
             "| 留出组 | 方向 | 回合 | 末秒站稳且朝向达标 |",
             "|---:|---|---:|---:|"]
    for index, pair in enumerate(pairs, 1):
        for group, label in DIRECTIONS.items():
            keys = [key for key in pair.a if key[:2] == group]
            values = shoumen_metric(pair.a, pair.b, keys, SHOUMEN_PRIMARY)
            lines.append(f"| {index} | {label} | {len(keys)} | {values} |")
    return lines


def toy_group_mode(rows):
    modes = {row["mode"] for row in rows.values()}
    explicit = {row["explicit_targets"] for row in rows.values()}
    if len(modes) == 1 and None not in modes:
        return TOY_MODES[next(iter(modes))][0]
    if explicit == {True}:
        return "显式落足目标"
    if explicit == {False}:
        return "无显式落足目标"
    return "模式未核实"


def toy_lines(a, b):
    groups = [a] if b is None else [a, b]
    labels = ("A", "B")[:len(groups)]
    lines = ["## Toy 结果", ""]
    for label, rows in zip(labels, groups, strict=True):
        lines.append(f"- {label} 组 · {toy_group_mode(rows)} · {len(rows)} 回合")
    lines += [
        "",
        "协议要求 16 个玩具、同布局种子与同起步相位。碰撞判定为接触力超过 0.5 N。",
        "",
        "| 终止原因 | " + " | ".join(labels) + " |",
        "|---|" + "---:|" * len(groups),
    ]
    for reason, name in TOY_REASONS.items():
        cells = []
        for group in groups:
            if reason == "target_blocked" and not all(r["explicit_targets"] is True for r in group.values()):
                cells.append("—")
            else:
                cells.append(metric(sum(r["reason"] == reason for r in group.values()), None, len(group)))
        if reason != "target_blocked" or any(cell != "—" for cell in cells):
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    if b is not None:
        delta = 100 * (sum(r["reason"] == "goal" for r in b.values())
                       - sum(r["reason"] == "goal" for r in a.values())) / len(a)
        lines += ["", f"无碰撞到达率 B − A {percentage_points(delta)}。"]
    lines += ["", "### 首碰部位与前向距离", "",
              "首碰距离来自物理子步。旧记录单列碰撞终止控制步的前向位置（米）。", "",
              "| 组别 | 首碰部位 | 回合 | 首碰距离均值（米） | 缺首碰距离时的终止位置均值（米） |",
              "|---|---|---:|---:|---:|"]
    for label, rows in zip(labels, groups, strict=True):
        hits = defaultdict(list)
        for row in rows.values():
            if row["reason"] == "toy_termination":
                hits[row["first_body"]].append(row)
        if not hits:
            lines.append(f"| {label} | 无 | 0 | — | — |")
        for body in (*TOY_BODIES, None):
            if body in hits:
                distances = [row["first_distance_m"] for row in hits[body] if row["first_distance_m"] is not None]
                fallback = [row["x_m"] for row in hits[body] if row["first_distance_m"] is None]
                values = [f"{mean(meters):.3f}（{len(meters)}）" if meters else "—"
                          for meters in (distances, fallback)]
                lines.append(f"| {label} | {TOY_BODIES.get(body, '未采集')} | {len(hits[body])} | "
                             + " | ".join(values) + " |")
    return lines


def passed(project, row):
    if project == "shoumen":
        return row[SHOUMEN_PRIMARY]
    return row["reason"] == "goal"


def example_rank(project, worse, better):
    if project == "toy":
        return (better["x_m"] - worse["x_m"],)
    fewer_failures = tuple(int(better[field]) - int(worse[field])
                           for field in ("stable_last_second", "skill_motion_pass", "episode_pass"))
    before_streak, after_streak = worse["final_streak"], better["final_streak"]
    before_yaw, after_yaw = worse["terminal_yaw_error_deg"], better["terminal_yaw_error_deg"]
    streak = after_streak - before_streak if before_streak is not None and after_streak is not None else -math.inf
    yaw = before_yaw - after_yaw if before_yaw is not None and after_yaw is not None else -math.inf
    return (*fewer_failures, streak, yaw)


def select_examples(project, a, b, case_priority=None):
    case_priority = case_priority or {}
    changes = {"improved": [], "regressed": []}
    for key in sorted(a):
        old, new = passed(project, a[key]), passed(project, b[key])
        if old != new:
            change = "improved" if new else "regressed"
            worse, better = (a[key], b[key]) if new else (b[key], a[key])
            telemetry = case_priority.get(key, 0)
            rank = (telemetry == 3, telemetry > 0, *example_rank(project, worse, better))
            changes[change].append((rank, key))
    examples = []
    for change, entries in changes.items():
        if entries:
            _, key = max(entries, key=lambda entry: entry[0])
            row_a, row_b = ({field: value for field, value in row.items() if field != "domain" and not field.startswith("_")}
                            for row in (a[key], b[key]))
            examples.append(Example(change, key, row_a, row_b))
    return tuple(examples), {change: len(entries) for change, entries in changes.items()}


def example_line(project, example):
    a, b = example.baseline, example.candidate
    if project == "shoumen":
        label = DIRECTIONS[example.key[:2]]
        flags = ["通过" if row["stable_facing_last_second"] else "未通过" for row in (a, b)]
        streak = [str(row["final_streak"]) if row["final_streak"] is not None else "未采集" for row in (a, b)]
        yaw = [f'{row["terminal_yaw_error_deg"]:.1f}°' if row["terminal_yaw_error_deg"] is not None
               else "未采集" for row in (a, b)]
        return f"{label} · 主指标 {flags[0]} → {flags[1]} · 回合末连续站稳步数 {streak[0]} → {streak[1]} · 末帧朝向误差 {yaw[0]} → {yaw[1]}。"
    reason_a, reason_b = TOY_REASONS[a["reason"]], TOY_REASONS[b["reason"]]
    return f'终止原因 {reason_a} → {reason_b} · 终止位置 {a["x_m"]:.3f} → {b["x_m"]:.3f} 米。'


def example_lines(project, examples, counts, telemetry_a, telemetry_b, comparator, builtin, routes=None):
    lines = ["", "## 主指标翻转案例", ""]
    local = []
    by_change = {example.change: example for example in examples}
    for change, label in (("improved", "明显改善"), ("regressed", "明显退步")):
        example = by_change.get(change)
        if example is None:
            lines.append(f"- {label} · 无主指标翻转案例。")
            continue
        lines.append(f"- {label}（共 {counts[change]} 对）· " + example_line(project, example))
        path_a, path_b = routes[example.key] if routes is not None else (telemetry_a, telemetry_b)
        if comparator is None or path_a is None and path_b is None:
            lines.append("  - 关节与 IMU 时序 · 未采集。")
            continue
        try:
            result = comparator(project, example, path_a, path_b)
        except (OSError, ValueError):
            lines.append("  - 关节与 IMU 时序 · 无法核实。")
            local.append(None)
            continue
        local.append(result)
        if builtin:
            lines += ["", result.markdown.strip(), ""]
        else:
            lines.append("  - 关节与 IMU 时序 · 本地诊断。")
    return lines, tuple(local)


def paired_alignment(project, a, b, telemetry_a, telemetry_b, comparator, *, heading="## 关节与 IMU 时序覆盖",
                     include_table=True):
    if telemetry_a is None and telemetry_b is None:
        return None, comparator, ["", heading, "",
                                  f"A 组 0/{len(a)}，B 组 0/{len(a)}，双侧 0/{len(a)}。未采集。"]
    if comparator is not None:
        return None, comparator, []
    if __package__:
        from .eval_alignment import compare_example, summarize_alignment
    else:
        from eval_alignment import compare_example, summarize_alignment
    result = summarize_alignment(project, ((a[key], b[key]) for key in sorted(a)), telemetry_a, telemetry_b,
                                 include_table=include_table)
    return result, compare_example, ["", heading, "", result.markdown.strip()]


def shoumen_sidecars(artifact):
    parent = artifact.parent
    return parent if any(path.is_file() for path in parent.glob("batch_*.diagnostics.npz")) else None


def toy_sidecars(artifact):
    parent = artifact if artifact.is_dir() else artifact.parent
    matches = [folder for folder in (parent, parent / "traces")
               if any(path.is_file() for path in folder.glob("toy-*-seed-*-lane-*.npz"))]
    # Ambiguous locations must be selected explicitly, never guessed.
    return matches[0] if len(matches) == 1 else None


def shoumen_multi_alignment(pairs, first, telemetry_a, telemetry_b, comparator):
    alignments, sections, routes, priorities = [], [], {}, {}
    builtin = None
    for index, pair in enumerate(pairs, 1):
        path_a = telemetry_a if pair is first and telemetry_a is not None else shoumen_sidecars(pair.artifact_a)
        path_b = telemetry_b if pair is first and telemetry_b is not None else shoumen_sidecars(pair.artifact_b)
        routes.update(dict.fromkeys(pair.a, (path_a, path_b)))
        alignment, compare, lines = paired_alignment("shoumen", pair.a, pair.b, path_a, path_b, comparator,
                                                     heading=f"### 留出组 {index}", include_table=False)
        alignments.append(alignment)
        sections.extend(lines)
        if alignment is not None:
            builtin = compare
            priorities.update(alignment.case_priority)
    if comparator is None:
        coverage = [summary.coverage if summary is not None else (0, 0, 0, len(pair.a))
                    for pair, summary in zip(pairs, alignments, strict=True)]
        a, b, both, total = map(sum, zip(*coverage, strict=True))
        sections[:0] = ["", "## 关节与 IMU 时序覆盖", "",
                       f"全部留出组 · A 组 {a}/{total}，B 组 {b}/{total}，双侧 {both}/{total}。"]
        if both:
            if __package__:
                from .eval_alignment import pooled_joint_table
            else:
                from eval_alignment import pooled_joint_table
            sections.extend(["", "### 全部留出组的关节汇总", "", *pooled_joint_table(alignments)])
    elif sections:
        sections[:0] = ["", "## 关节与 IMU 时序覆盖"]
    return tuple(alignments), builtin or comparator, sections, routes, priorities


def build_eval_card(project, baseline, candidate=None, *, config_a=None, config_b=None, controller_a=None,
                    controller_b=None, holdout_seeds=(), toy_protocol=None, telemetry_a=None, telemetry_b=None,
                    telemetry_comparator=None, smoke=False, additional_pairs=()):
    """Return a redacted card and local-only paired examples and telemetry."""
    if project not in ("shoumen", "toy"):
        raise ValueError("project must be shoumen or toy")
    lines = [f"# EVAL_CARD · {'Shoumen' if project == 'shoumen' else 'Toy'}", ""]
    notes = []
    multi = tuple(additional_pairs)
    try:
        baseline = Path(baseline)
        candidate = Path(candidate) if candidate is not None else None
        requested_seeds = tuple(integer(seed) for seed in holdout_seeds)
        seeds = set(requested_seeds)
        require(not multi or project == "shoumen", "追加评估对仅适用于 Shoumen。")
        require(not multi or len(requested_seeds) == len(seeds), "Shoumen 固定留出种子声明重复。")
        if project == "shoumen":
            first = shoumen_pair(baseline, candidate, config_a, config_b, set() if multi else seeds)
            pairs = sorted(shoumen_pairs(first, multi, seeds), key=lambda pair: pair.seed) if multi else [first]
            a, b = first.a, first.b
            if multi:
                a = {key: row for pair in pairs for key, row in pair.a.items()}
                b = {key: row for pair in pairs for key, row in pair.b.items()}
            issues = list(dict.fromkeys(issue for pair in pairs for issue in pair.issues))
            if b is not None:
                notes.append(shoumen_training_note(pairs))
        else:
            if isinstance(toy_protocol, Path):
                toy_protocol = json_object(json.loads(toy_protocol.read_text(encoding="utf-8")))
            a, b, issues, note = toy_pair(baseline, candidate, controller_a, controller_b,
                                         json_object({} if toy_protocol is None else toy_protocol), seeds)
            if note:
                notes.append(note)
    except CardInputError as exc:
        lines += ["**仅诊断**", "", f"- {exc}"]
        return EvalCard("\n".join(lines) + "\n", input_error=True)
    except (OSError, ValueError, csv.Error):
        lines += ["**仅诊断**", "", "- 无法读取评估文件或文件格式无效。"]
        return EvalCard("\n".join(lines) + "\n", input_error=True)

    paired = b is not None
    can_select = paired and not issues
    if not seeds:
        issues.append("未声明固定留出种子。")
    if smoke:
        issues.append("本批声明为入口检查。")
    decision_ready = paired and not issues
    if decision_ready:
        lines += ["**固定留出配对评估**", "",
                  f"- 两侧有 {len(a):,} 对回合，覆盖 {len(seeds)} 个明确声明的留出种子。"]
    else:
        lines += ["**仅诊断**", "", *(f"- {issue}" for issue in issues)]
        if paired:
            lines.append(f"- 两侧有 {len(a):,} 对回合通过键集检查。")
    lines += [*(f"- {note}" for note in notes), ""]
    lines += shoumen_lines(a, b) if project == "shoumen" else toy_lines(a, b)
    if multi:
        lines += shoumen_seed_lines(pairs)
    if not can_select:
        lines += ["", "关节与 IMU 时序 · 未采集配对案例。"]
        return EvalCard("\n".join(lines) + "\n", paired=paired, decision_ready=decision_ready)

    if multi:
        alignment, comparator, coverage, routes, priorities = shoumen_multi_alignment(
            pairs, first, telemetry_a, telemetry_b, telemetry_comparator)
        builtin = telemetry_comparator is None and comparator is not None
    else:
        if telemetry_comparator is None:
            if project == "shoumen":
                telemetry_a = telemetry_a or shoumen_sidecars(first.artifact_a)
                telemetry_b = telemetry_b or shoumen_sidecars(first.artifact_b)
            else:
                telemetry_a = telemetry_a or toy_sidecars(baseline)
                telemetry_b = telemetry_b or toy_sidecars(candidate or baseline)
        alignment, comparator, coverage = paired_alignment(project, a, b, telemetry_a, telemetry_b,
                                                           telemetry_comparator)
        priorities = alignment.case_priority if alignment is not None else None
        builtin, routes = alignment is not None, None
    lines += coverage
    examples, counts = select_examples(project, a, b, priorities)
    extra, telemetry = example_lines(project, examples, counts, telemetry_a, telemetry_b, comparator,
                                     builtin=builtin, routes=routes)
    lines += extra
    return EvalCard("\n".join(lines).rstrip() + "\n", examples, telemetry, paired, decision_ready, alignment)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("project", choices=("shoumen", "toy"))
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--pair", action="append", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE"),
                        default=[], help="Add one Shoumen pair for another holdout seed")
    parser.add_argument("--output", type=Path, default=Path("EVAL_CARD.md"))
    for side in ("a", "b"):
        parser.add_argument(f"--config-{side}", type=Path)
        parser.add_argument(f"--controller-{side}")
        parser.add_argument(f"--telemetry-{side}", type=Path)
    parser.add_argument("--holdout-seed", action="append", type=int, default=[])
    parser.add_argument("--toy-protocol", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    card = build_eval_card(args.project, args.baseline, args.candidate, config_a=args.config_a,
                           config_b=args.config_b, controller_a=args.controller_a, controller_b=args.controller_b,
                           holdout_seeds=args.holdout_seed, toy_protocol=args.toy_protocol,
                           telemetry_a=args.telemetry_a, telemetry_b=args.telemetry_b, smoke=args.smoke,
                           additional_pairs=args.pair)
    try:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(card.markdown)
    except FileExistsError:
        parser.error("输出文件已存在，请选择新文件。")
    except OSError:
        parser.error("无法写入评估卡。")
    return int(card.input_error)


if __name__ == "__main__":
    raise SystemExit(main())
