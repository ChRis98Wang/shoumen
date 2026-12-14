import csv
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts.eval_card import DIRECTIONS, build_eval_card, select_examples


PRIVATE = "/private/HOST_WEIGHTS/latest.pt"


def shoumen_rows():
    return [
        dict(skill=skill, side=side, batch_seed=100, trial=1, lane=lane, batch=0,
             control_steps=300, wait_steps=10, delay_frames=0, gap_command_m=0.2, friction=0.8,
             restitution=0.1, pulse_tick=160, kp_mean_scale=1, kd_mean_scale=1,
             skill_motion_pass=True, episode_pass=True, stable_last_second=True,
             stable_facing_last_second=lane == 1, final_streak=91, terminal_yaw_error_deg=16,
             active_return=PRIVATE)
        for lane, (skill, side) in enumerate(DIRECTIONS)
    ]


def shoumen_config():
    return dict(version="native-grip-v1", asset={"urdf_sha256": "same"}, seed=47, trials_per_side=1,
                num_envs=6, batch_plan=[dict(index=0, seed=100, offset=0, count=1)],
                randomize=True, suppress_pulse=False, physics="Newton XPBD", physics_hz=1000,
                control_hz=30, episode_steps=300, action="tanh(mean)", criteria={"same": True},
                key_steps=[8, 9, 7], gap_tol_m=.035, alignment_tol_m=[.09, .055, .055],
                reward={"bezier": {"tolerance_m": .1}}, checkpoint_dir=PRIVATE, command=PRIVATE)


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


def make_shoumen_pair(tmp_path):
    a, b = shoumen_rows(), shoumen_rows()
    b[0]["stable_facing_last_second"] = True
    b[1]["stable_facing_last_second"] = False
    b[1]["stable_last_second"] = False
    b[1]["final_streak"] = 0
    return write_csv(tmp_path / "a.csv", a), write_csv(tmp_path / "b.csv", list(reversed(b)))


def test_shoumen_pair_reports_groups_and_separate_metrics(tmp_path):
    a, b = make_shoumen_pair(tmp_path)
    config = shoumen_config()
    card = build_eval_card("shoumen", a, b, config_a=config, config_b=config | {"command": "changed"},
                           holdout_seeds=[47])
    assert card.paired and card.decision_ready
    assert "0/1（0.0%） → 1/1（100.0%，+100.0 pp）" in card.markdown
    assert all(f"| {direction} |" in card.markdown for direction in DIRECTIONS.values())
    assert "双侧 0/6" in card.markdown
    assert [(e.change, e.key) for e in card.examples] == [
        ("improved", ("sidestep", "left", 100, 1)), ("regressed", ("sidestep", "right", 100, 1)),
    ]
    assert "未采集" in card.markdown and PRIVATE not in card.markdown


@pytest.mark.parametrize(("edit", "expected"), [
    (lambda rows: rows.append(rows[0]), "重复配对键"),
    (lambda rows: rows[0].update(wait_steps=11), "控制条件不同"),
    (lambda rows: rows.pop(), "六方向不完整"),
    (lambda rows: [row.update(batch_seed=101) for row in rows], "配对键集不同"),
    (lambda rows: rows[1].update(stable_last_second=False), "站稳结果矛盾"),
])
def test_rejects_incompatible_shoumen_rows(tmp_path, edit, expected):
    rows_a, rows_b = shoumen_rows(), shoumen_rows()
    edit(rows_b)
    a = write_csv(tmp_path / "a.csv", rows_a)
    b = write_csv(tmp_path / "b.csv", rows_b)
    card = build_eval_card("shoumen", a, b)
    assert expected in card.markdown and not card.paired
    assert not card.examples and "## 六方向评估" not in card.markdown


def test_historical_primary_and_holdout_gates(tmp_path):
    a, b = make_shoumen_pair(tmp_path)
    config = shoumen_config()
    params = {"config_a": config, "config_b": config}
    assert not build_eval_card("shoumen", a, b, **params).decision_ready
    assert not build_eval_card("shoumen", a, b, **params, holdout_seeds=[47], smoke=True).decision_ready
    assert not build_eval_card("shoumen", a, b, **params, holdout_seeds=[48]).paired
    assert not build_eval_card("shoumen", a, b, config_a=config, config_b=config | {"control_hz": 15}).paired
    old_rows = shoumen_rows()
    for row in old_rows:
        del row["stable_facing_last_second"]
    c = write_csv(tmp_path / "old.csv", old_rows)
    old_card = build_eval_card("shoumen", a, c, **params, holdout_seeds=[47])
    assert old_card.paired and not old_card.decision_ready and not old_card.examples
    assert "缺少末秒朝向主指标" in old_card.markdown
    assert "未采集" in old_card.markdown and "| 左侧移 |" in old_card.markdown


def make_holdout_pair(tmp_path, seed, batch_seed, n, success_a, success_b):
    pair = []
    for side, success in (("a", success_a), ("b", success_b)):
        path = tmp_path / f"{side}-{seed}"
        path.mkdir()
        rows = []
        for trial in range(1, n + 1):
            for row in shoumen_rows():
                row.update(batch_seed=batch_seed, trial=trial, lane=(trial - 1) * 6 + row["lane"],
                           stable_facing_last_second=success and row["skill"] == "sidestep" and row["side"] == "left")
                rows.append(row)
        write_csv(path / "episodes.csv", rows)
        config = shoumen_config() | {"seed": seed, "num_envs": n * 6, "trials_per_side": n,
                                     "batch_plan": [dict(index=0, seed=batch_seed, offset=0, count=n)],
                                     "weights": {"snapshot": PRIVATE + side},
                                     "checkpoint_metadata": {
                                         skill: {"sample_steps": 100} for skill, _ in DIRECTIONS},
                                     }
        (path / "config.json").write_text(json.dumps(config))
        pair.append(path)
    return tuple(pair)


def test_multiseed_card_pools_counts_and_preserves_group_rates(tmp_path):
    first = make_holdout_pair(tmp_path, 481901, 143020100, 1, True, False)
    second = make_holdout_pair(tmp_path, 481902, 143020101, 2, False, True)
    card = build_eval_card("shoumen", *second, additional_pairs=(first,), holdout_seeds=(481902, 481901))
    assert card.paired and card.decision_ready
    assert "18 对回合，覆盖 2 个" in card.markdown
    assert "| 左侧移 | 3 | 1/3（33.3%） → 2/3（66.7%，+33.3 pp） |" in card.markdown
    assert "| 1 | 左侧移 | 1 | 1/1（100.0%） → 0/1（0.0%，-100.0 pp） |" in card.markdown
    assert "| 2 | 左侧移 | 2 | 0/2（0.0%） → 2/2（100.0%，+100.0 pp） |" in card.markdown
    assert "两侧各技能的训练样本预算一致" in card.markdown
    assert "训练奖励归因需要独立的训练对照" in card.markdown
    assert "双侧 0/18" in card.markdown
    assert [example.change for example in card.examples] == ["improved", "regressed"]
    assert all(value not in card.markdown for value in (PRIVATE, str(tmp_path), "481901", "481902", "143020100"))


@pytest.mark.parametrize(("problem", "expected"), [
    ("seed", "重复的评估种子"),
    ("declaration", "声明重复"),
    ("holdout_set", "与固定留出种子不符"),
    ("batch_seed", "相同批次种子"),
    ("pair_protocol", "两侧评估配置不一致"),
    ("cross_protocol", "不同留出组的评估协议不一致"),
    ("checkpoint", "权重标识不一致"),
    ("missing_config", "需要每组的两份完整配置"),
])
def test_multiseed_card_rejects_incompatible_groups(tmp_path, problem, expected):
    first = make_holdout_pair(tmp_path, 47, 100, 1, True, False)
    second = make_holdout_pair(tmp_path, 48, 100 if problem == "batch_seed" else 101, 1, False, True)
    declarations = [47, 48]
    if problem == "seed":
        second = first
    elif problem == "declaration":
        declarations.append(48)
    elif problem == "holdout_set":
        declarations.append(49)
    elif problem == "missing_config":
        (second[0] / "config.json").unlink()
    elif problem in ("pair_protocol", "cross_protocol", "checkpoint"):
        for path in second if problem == "cross_protocol" else second[:1]:
            config_path = path / "config.json"
            config = json.loads(config_path.read_text())
            if problem == "checkpoint":
                config["weights"] = {"snapshot": "different"}
            else:
                config["control_hz"] = 25
            config_path.write_text(json.dumps(config))
    card = build_eval_card("shoumen", *first, additional_pairs=(second,), holdout_seeds=declarations)
    assert not card.paired and not card.examples
    assert expected in card.markdown and "## 六方向评估" not in card.markdown


@pytest.mark.parametrize(("samples", "expected"), [
    (None, "训练样本预算记录不完整"),
    (120, "两侧训练样本预算记录不同"),
])
def test_single_pair_running_when_training_budget_unconfirmed(tmp_path, samples, expected):
    a, b = make_shoumen_pair(tmp_path)
    config_a = shoumen_config() | {
        "checkpoint_metadata": {skill: {"sample_steps": 100} for skill, _ in DIRECTIONS}}
    config_b = shoumen_config()
    if samples is not None:
        config_b["checkpoint_metadata"] = {skill: {"sample_steps": samples} for skill, _ in DIRECTIONS}
    card = build_eval_card("shoumen", a, b, config_a=config_a, config_b=config_b, holdout_seeds=[47])
    assert card.paired and card.decision_ready
    assert len(card.examples) == 2 and expected in card.markdown


def test_multiseed_telemetry_uses_the_selected_cases_own_group(tmp_path, monkeypatch):
    from scripts import eval_alignment

    first = make_holdout_pair(tmp_path, 47, 100, 1, True, False)
    second = make_holdout_pair(tmp_path, 48, 101, 1, False, True)
    explicit = tmp_path / "first-side-override"
    for folder in first:
        (folder / "batch_0000.diagnostics.npz").touch()
    summarized = []
    compared = []

    def summarize(project, pairs, path_a, path_b, *, include_table):
        assert not include_table
        assert project == "shoumen"
        rows = list(pairs)
        batch = rows[0][0]["batch_seed"]
        assert all(a["batch"] == b["batch"] == 0 for a, b in rows)
        assert all(a["batch_seed"] == b["batch_seed"] == batch for a, b in rows)
        summarized.append((batch, path_a, path_b))
        joints = (eval_alignment.JointSummary(0.1, 6, 0, 0, 6, 6),) * 12
        return SimpleNamespace(markdown=f"双侧 {6 if batch == 100 else 0}/6", case_priority={},
                               baseline=joints, candidate=joints,
                               coverage=(6, 6, 6, 6) if batch == 100 else (6, 0, 0, 6))

    def compare(project, example, path_a, path_b):
        compared.append((example.change, example.key[2], path_a, path_b))
        return SimpleNamespace(markdown="对齐时序")

    monkeypatch.setattr(eval_alignment, "summarize_alignment", summarize)
    monkeypatch.setattr(eval_alignment, "compare_example", compare)
    card = build_eval_card("shoumen", *second, additional_pairs=(first,), holdout_seeds=(47, 48),
                           telemetry_a=explicit)
    assert summarized == [(100, *first), (101, explicit, None)]
    assert compared == [("improved", 101, explicit, None), ("regressed", 100, *first)]
    assert card.markdown.count("跟踪 RMS 前三") == 1
    assert "双侧 6/12" in card.markdown and "双侧 0/6" in card.markdown
    assert str(explicit) not in card.markdown


def test_callback_returns_local_only(tmp_path):
    a, b = make_shoumen_pair(tmp_path)
    config = shoumen_config()
    calls = []

    def compare(project, example, a_trace, b_trace):
        calls.append((project, example.change, example.baseline["lane"], a_trace, b_trace))
        return PRIVATE

    card = build_eval_card("shoumen", a, b, config_a=config, config_b=config, telemetry_a=Path("trace-a"),
                           telemetry_comparator=compare)
    assert calls == [("shoumen", "improved", 0, Path("trace-a"), None),
                     ("shoumen", "regressed", 1, Path("trace-a"), None)]
    assert card.telemetry == (PRIVATE, PRIVATE)
    assert PRIVATE not in card.markdown


def test_builtin_alignment_covers_all_matches_before_examples(tmp_path):
    a, b = make_shoumen_pair(tmp_path)
    config = shoumen_config()
    missing = tmp_path / "internal-telemetry"
    card = build_eval_card("shoumen", a, b, config_a=config, config_b=config, telemetry_a=missing)
    assert card.telemetry_alignment.coverage == (0, 0, 0, 6)
    assert tuple(result.status for result in card.telemetry) == (("missing", "missing"),) * 2
    assert card.markdown.index("双方均有遥测 0/6") < card.markdown.index("主指标翻转案例")
    assert str(missing) not in card.markdown


def test_case_ranking_prefers_two_event_traces_in_each_flip_direction():
    a, b = {}, {}
    keys = [(skill, side, 100, 1) for skill, side in DIRECTIONS]
    for index, (key, row) in enumerate(zip(keys, shoumen_rows(), strict=True)):
        stronger = dict(row, stable_facing_last_second=True, final_streak=120 - index * 10)
        weaker = dict(row, stable_facing_last_second=False, final_streak=30)
        a[key], b[key] = (weaker, stronger) if index < 3 else (stronger, weaker)

    def selection(priorities):
        examples, counts = select_examples("shoumen", a, b, priorities)
        assert counts == {"improved": 3, "regressed": 3}
        return [example.key for example in examples]

    assert selection(None) == [keys[0], keys[3]]
    assert selection({keys[1]: 1, keys[2]: 2, keys[5]: 1}) == [keys[1], keys[5]]
    assert selection({keys[1]: 2, keys[2]: 3, keys[4]: 3, keys[5]: 3}) == [keys[2], keys[4]]


def toy_rows():
    return [
        dict(seed=51, phase=phase, toys=16, limit_n=0.5, controller=PRIVATE,
             controller_mode="policy", explicit_targets=False, checkpoint_index=index,
             steps=120, reason=reason, max_steps=900, x_m=3.0 if reason == "goal" else 1.4,
             first_body="FR-shank" if reason == "toy_termination" else None,
             first_force_n=0.6 if reason == "toy_termination" else 0.0,
             peak_force_n=0.8 if reason == "toy_termination" else 0.5,
             first_substep=4 if reason == "toy_termination" else None, command=PRIVATE,
             trace_file=f"toy-000-seed-51-lane-{2 * index + int(phase * 2):03d}.npz")
        for index, phase, reason in ((1, 0.0, "goal"), (0, 0.5, "goal"),
                                     (1, 0.5, "fall"), (0, 0.0, "toy_termination"))
    ]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_toy_controller_index_clean_goal_and_collision_distance(tmp_path):
    rows = toy_rows()
    rows[3].update(first_distance_m=1.35, first_time_s=2.396)
    path = write_jsonl(tmp_path / "eval.jsonl", rows)
    card = build_eval_card("toy", path, holdout_seeds=[51])
    assert card.paired and card.decision_ready
    assert "| 无碰撞到达 | 1/2（50.0%） | 1/2（50.0%） |" in card.markdown
    assert "| A | 右前小腿 | 1 | 1.350（1） | — |" in card.markdown
    assert "落足目标受阻" not in card.markdown
    assert [(ex.change, ex.key) for ex in card.examples] == [("improved", (51, 0.0)), ("regressed", (51, 0.5))]
    assert card.examples[0].baseline["trace_file"].endswith("000.npz")
    assert PRIVATE not in card.markdown and ".npz" not in card.markdown
    assert not build_eval_card("toy", path, controller_a=PRIVATE, controller_b="0").paired


def test_toy_explicit_targets_and_legacy_collision_position(tmp_path):
    rows = toy_rows()
    for row in rows:
        if row["checkpoint_index"] == 1:
            row.update(controller="placement", controller_mode="placement", explicit_targets=True,
                       checkpoint_index=None)
            if row["reason"] == "fall":
                row["reason"] = "target_blocked"
    path = write_jsonl(tmp_path / "eval.jsonl", rows)
    card = build_eval_card("toy", path, controller_a="0", controller_b="placement", holdout_seeds=[51])
    assert card.decision_ready
    assert "| 落足目标受阻 | — | 1/2（50.0%） |" in card.markdown
    assert "| A | 右前小腿 | 1 | — | 1.400（1） |" in card.markdown
    assert "终止控制步的前向位置" in card.markdown


@pytest.mark.parametrize(("field", "value", "expected"), [
    ("toys", 17, "要求 16 个玩具"),
    ("limit_n", 0.3, "要求 16 个玩具"),
    ("phase", 0.1, "相位无效"),
    ("peak_force_n", 0.5001, "接触力与阈值"),
    ("reason", "target_blocked", "需要明确"),
    ("max_steps", 850, "预设时限不同"),
    ("domain", {"seed": 51, "profile": "holdout", "geometry_sha256": PRIVATE}, "场景记录不同"),
])
def test_rejects_toy_protocol_mismatch(tmp_path, field, value, expected):
    rows = toy_rows()
    rows[0][field] = value
    card = build_eval_card("toy", write_jsonl(tmp_path / "eval.jsonl", rows), holdout_seeds=[51])
    assert not card.paired
    assert expected in card.markdown
    assert PRIVATE not in card.markdown and "## Toy 结果" not in card.markdown


def test_toy_verified_legacy_settings_fill_missing_only(tmp_path):
    rows = toy_rows()
    for row in rows:
        for key in ("phase", "toys", "limit_n", "controller_mode", "explicit_targets", "max_steps"):
            del row[key]
    path = write_jsonl(tmp_path / "eval.jsonl", rows)
    protocol = dict(toys=16, limit_n=.5, phases_a=[.5, 0], phases_b=[0, .5], max_steps=900,
                    explicit_targets_a=False, explicit_targets_b=False)
    card = build_eval_card("toy", path, toy_protocol=protocol, holdout_seeds=[51])
    assert card.decision_ready and "玩具数、接触阈值、起步相位、显式落足目标、预设时限" in card.markdown
    rows[0]["phase"] = .5
    card = build_eval_card("toy", write_jsonl(path, rows), toy_protocol=protocol, holdout_seeds=[51])
    assert "相位声明与回合记录矛盾" in card.markdown and not card.paired


def test_toy_separate_legacy_clock_requires_evidence_on_both_sides(tmp_path):
    rows = toy_rows()
    for row in rows:
        del row["max_steps"]
    rows[0].update(reason="timeout", steps=900)
    a = write_jsonl(tmp_path / "a.jsonl", [row for row in rows if row["checkpoint_index"] == 0])
    b = write_jsonl(tmp_path / "b.jsonl", [row for row in rows if row["checkpoint_index"] == 1])
    assert not build_eval_card("toy", a, holdout_seeds=[51]).paired
    card = build_eval_card("toy", a, b, holdout_seeds=[51])
    assert card.paired and not card.decision_ready and "缺少统一的预设时限" in card.markdown
    assert build_eval_card("toy", a, b, holdout_seeds=[51], toy_protocol={"max_steps": 900}).decision_ready


def test_cli_exclusive_create(tmp_path):
    a, b = make_shoumen_pair(tmp_path)
    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_card.py"
    command = [sys.executable, str(script), "shoumen", str(a), str(b)]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    output = tmp_path / "EVAL_CARD.md"
    original = output.read_text()
    assert "仅诊断" in original
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0 and output.read_text() == original


def test_cli_accepts_additional_shoumen_pair(tmp_path):
    first = make_holdout_pair(tmp_path, 47, 100, 1, True, False)
    second = make_holdout_pair(tmp_path, 48, 101, 1, False, True)
    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_card.py"
    command = [sys.executable, str(script), "shoumen", *map(str, first), "--pair", *map(str, second),
               "--holdout-seed", "47", "--holdout-seed", "48"]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "12 对回合，覆盖 2 个" in (tmp_path / "EVAL_CARD.md").read_text()


@pytest.mark.parametrize(("problem", "expected", "exit_status"), [
    ("one_side", "只提供一侧评估", 0),
    ("smoke", "本批声明为入口检查", 0),
    ("pair_conflict", "两侧评估配置不一致", 1),
    ("repeated_seed", "重复的评估种子", 1),
    ("bad_csv", "CSV 缺少必需列", 1),
    ("bad_toy_protocol", "文件格式无效", 1),
])
def test_cli_writes_diagnostic_for_input_errors_and_valid_smoke(tmp_path, problem, expected, exit_status):
    a, b = make_holdout_pair(tmp_path, 47, 100, 1, True, False)
    script = Path(__file__).resolve().parents[1] / "scripts" / "eval_card.py"
    command = [sys.executable, str(script), "shoumen", str(a)]
    if problem != "one_side":
        command.append(str(b))
    if problem == "smoke":
        command += ["--smoke"]
    elif problem == "pair_conflict":
        config_file = b / "config.json"
        config = json.loads(config_file.read_text()) | {"control_hz": 25}
        config_file.write_text(json.dumps(config))
    elif problem == "repeated_seed":
        command += ["--pair", str(a), str(b)]
    elif problem == "bad_csv":
        (a / "episodes.csv").write_text(PRIVATE)
    elif problem == "bad_toy_protocol":
        bad = tmp_path / "malformed.json"
        bad.write_text(PRIVATE)
        command = [sys.executable, str(script), "toy", str(a), "--toy-protocol", str(bad)]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    markdown = (tmp_path / "EVAL_CARD.md").read_text()
    assert result.returncode == exit_status, result.stderr
    assert "仅诊断" in markdown and expected in markdown
    assert PRIVATE not in markdown and str(tmp_path) not in markdown
    if exit_status:
        assert "## 六方向评估" not in markdown


def test_single_sidecar_discovery_and_pooled_counts(tmp_path):
    first, second = make_holdout_pair(tmp_path, 47, 100, 1, True, False)
    for directory in (first, second):
        (directory / 'batch_0000.diagnostics.npz').touch()
    card = build_eval_card("shoumen", first, second, holdout_seeds=[47])
    assert "合计 | 6 |" in card.markdown
    assert "格式或回合标识不符。A 6/6，B 6/6" in card.markdown
    assert str(tmp_path) not in card.markdown


def test_toy_sidecars_require_an_unambiguous_directory(tmp_path):
    from scripts.eval_card import toy_sidecars

    name = "toy-001-seed-87-lane-000.npz"
    (tmp_path / "traces").mkdir()
    (tmp_path / "traces" / name).touch()
    assert toy_sidecars(tmp_path / "eval.jsonl") == tmp_path / "traces"
    (tmp_path / name).touch()
    assert toy_sidecars(tmp_path) is None
