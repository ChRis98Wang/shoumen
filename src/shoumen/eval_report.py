"""Crash-safe T1 evaluation outputs. No writes under checkpoint directories."""

import csv
from dataclasses import asdict
from datetime import datetime
import fcntl
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from shoumen.learning.reward_profiles import clock_identity
from shoumen.timing import ACTION_STEPS, CONTROL_HZ, EPISODE_STEPS, KEY_STEPS, PHYSICS_HZ


NATIVE_PROTOCOL = "native-keeper-50hz-v1"
RECOVERY_DIAGNOSTICS = {
    "landing_contact_slip_m": ("动作后前足接触点滑移 cm", 100),
    "max_torque_streak_ms": ("最长连续力矩达限 ms", 1),
    "max_speed_streak_ms": ("最长连续速度达限 ms", 1),
    "last_second_max_yaw_error_deg": ("末秒最大偏航误差 °", 1),
}
VERIFY_STEPS = CONTROL_HZ // 10  # 100 ms, independent of training reward weights.


def matches_protocol(config):
    """Keep 30 Hz traces and reports out of the 50 Hz scoring pipeline."""
    return (config.get("version") == NATIVE_PROTOCOL and config.get("episode_steps") == EPISODE_STEPS
            and all(config.get(key) == value for key, value in clock_identity().items()))


def _hash(path):
    with path.open("rb") as src:
        return file_digest(src, "sha256").hexdigest()


def _text(path, text):
    temp = path.with_suffix(path.suffix + ".writing")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def _save(path, obj):
    _text(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_snapshot(root, out, resume):
    """Fingerprint code for resume and keep a self-contained source snapshot."""
    paths = [root / "scripts" / name for name in ("eval.py", "evaluate_milestone.py")]
    paths.extend(sorted((root / "src/shoumen").rglob("*.py")))
    hashes = {str(path.relative_to(root)): _hash(path) for path in paths}
    archive = out / "source.zip"
    if not resume:
        def git(*args):
            try:
                return subprocess.run(["git", *args], cwd=root, stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, check=False).stdout
            except FileNotFoundError:
                return b""

        commit = git("rev-parse", "--verify", "HEAD").decode().strip() or "no HEAD"
        with ZipFile(archive, "x", compression=ZIP_DEFLATED) as z:
            for path in paths:
                z.write(path, path.relative_to(root))
            z.writestr("status.txt", git("status", "--short", "--", "src/shoumen", "scripts"))
            z.writestr("worktree.diff", git("diff", "--", "src/shoumen", "scripts"))
            z.writestr("index.diff", git("diff", "--cached", "--", "src/shoumen", "scripts"))
            z.writestr("git.txt", commit)
            z.writestr("files.json", json.dumps(hashes, indent=2))
    with ZipFile(archive) as z:
        if json.loads(z.read("files.json")) != hashes:
            raise ValueError("Source changed. Reproduce with source.zip or start a new directory.")
        commit = z.read("git.txt").decode()
    return dict(git=commit, archive=archive.name, sha256=_hash(archive))


def _deployment_lines(report, labels):
    """Keep simulation proxies distinct from the unchanged acceptance criteria."""
    from shoumen.learning.grip_v2 import GRIP

    overall = report["overall"]
    if "deployment" not in overall:
        return []

    def fmt(value, spec):
        return format(value, spec) if value is not None else "—"

    def rate(metric):
        return (f"{metric['rate']:.1%} ({metric['hits']}/{metric['denominator']})"
                if metric is not None else "—")

    lines = [
        "", "## 低层部署诊断（仿真）", "",
        "| 方向 | 同时达标且朝向合格 | 末秒就绪¹ | 就绪且全程未达限 | 首次站稳一秒 s | 力矩饱和 | 速度达限 | 下落峰速 m/s | 末秒四足支撑 | 末秒水平速 m/s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in [*report["table"], overall]:
        d = row["deployment"]
        first = d["first_stable_s"]
        name = labels[row["side"]] + labels[row["skill"]] if "side" in row else "全部"
        values = [name, rate(row["metrics"].get("strict_facing_pass")), rate(d["ready_pass"]),
                  rate(d["ready_without_limits"]), f"{first['median']:.2f} ({first['episodes']})" if first["episodes"] else "—",
                  fmt(d["stress_saturation_fraction"]["mean"], ".2%"),
                  fmt(d["stress_overspeed_fraction"]["mean"], ".2%"),
                  fmt(d["landing_peak_descent_m_s"]["median"], ".2f"),
                  fmt(d["last_second_support_duty"]["median"], ".1%"),
                  fmt(d["last_second_base_speed_xy_m_s"]["median"], ".3f")]
        lines.append("| " + " | ".join(values) + " |")
    lines += [
        "", "¹ 朝向要求末秒每帧相对初始航向偏差不超过 30°。末秒就绪在此基础上要求每个控制周期内"
        f"四足同时承重占比 ≥ {GRIP.ready_support_duty:.0%}，机身水平、竖直速率分别 ≤ "
        f"{GRIP.ready_speed_xy_mps:g}、{GRIP.ready_speed_z_mps:g} m/s，且腿部力矩和速度均未达限。"
        "全程未达限还要求从首个控制窗起，12 个腿关节每个物理步都未触及 URDF 力矩或速度上限。提前失败仍计入分母。以上诊断不改变原评分，不能推算真机成功率。", "",
        "从准备开始到动作后 0.5 秒，统计各腿关节在实测物理步中力矩、速度达到模型上限的占比。"
        "下落峰速取动作后 0.5 秒内的控制帧。首次站稳时间从动作结束算到首次连续一秒站稳，括号为达成回合数。"
        "速度、时间和末秒支撑取有数据回合的中位数。末秒只统计正常到时回合，缺测用 —。", "",
    ]
    if "landing_front_slip_m" in overall["deployment"]:
        lines.extend(["| 方向 | 落地前足滑移估计 cm | 末秒机身净漂移 cm |", "|---|---:|---:|"])
        for row in [*report["table"], overall]:
            values = [labels[row["side"]] + labels[row["skill"]] if "side" in row else "全部"]
            for key in ("landing_front_slip_m", "last_second_base_drift_m"):
                stat = row["deployment"][key]
                value = f"{100 * stat['median']:.2f}" if stat["episodes"] else "—"
                values.append(f"{value} ({stat['episodes']}/{row['episodes']})")
            lines.append("| " + " | ".join(values) + " |")
        lines += [
            "", "表中为中位数，括号为有效回合数与总数。从关键步到动作结束后 0.5 秒，逐前足找首次由未承重转为承重的帧。"
            "持续承重的另一足从关键步算起。两足都未观察到重新承重时不计落地。"
            "每足取起点后 0.5 秒内相邻两帧均承重的足心水平路程之和，不跨越离地间隔，取两足较大值。"
            "两足均须有完整时间窗和有效承重帧对。50 Hz 足心位移只能估计滑移，也会包含足部转动。"
            "机身净漂移取正常到时前整整一秒的水平首尾位移。两项仅供诊断。", "",
        ]
    if any(overall["deployment"].get(key, {}).get("episodes") for key in RECOVERY_DIAGNOSTICS):
        headers = [title for title, _ in RECOVERY_DIAGNOSTICS.values()]
        lines.extend(["| 方向 | " + " | ".join(headers) + " |", "|---|" + "---:|" * len(headers)])
        for row in [*report["table"], overall]:
            values = [labels[row["side"]] + labels[row["skill"]] if "side" in row else "全部"]
            for key, (_, scale) in RECOVERY_DIAGNOSTICS.items():
                stat = row["deployment"].get(key)
                values.append(f"{scale*stat['median']:.2f} / {scale*stat['p95']:.2f} ({stat['episodes']}/{row['episodes']})"
                              if stat and stat["episodes"] else "—")
            lines.append("| " + " | ".join(values) + " |")
        lines += [
            "", "每格为中位数 / 第 95 百分位数（有效回合数 / 总数）。动作结束后 0.5 秒内，每个物理步取两前足"
            "承重接触点中最大的切向滑速，未接触时记零，再对时间积分。窗口不完整则缺测。"
            "连续达限取回合实际观测期间单个腿关节最长的连续时间，可跨控制周期，提前结束只统计到最后有效步。"
            "末秒偏航只取正常到时回合，使用相对初始朝向的最短角度绝对值。以上诊断不改变评分。", "",
        ]
    groups = overall["dr_bins"]
    if len(groups) > 1:
        lines += ["| 分组 | 回合 | 同时达标且朝向合格 | Wilson 95% 区间 | 末秒就绪 |",
                  "|---|---:|---:|---:|---:|"]
        for group in groups:
            value, score = group["value"], group["strict_facing_pass"]
            if group["domain"] == "delay_ms":
                sensor, action = value
                name = f"反馈 {sensor:g} ms，动作 {action:g} ms"
            elif group["domain"] == "delay":
                sensor, action = value
                name = f"反馈 {sensor} 帧，动作 {action if action is not None else '—'} 帧"
            else:
                name = {"lt0.5": "μ < 0.5", "0.5_to_1": "0.5 ≤ μ < 1", "lt1": "μ < 1",
                        "1_to_2.5": "1 ≤ μ < 2.5", "ge2.5": "μ ≥ 2.5"}[value]
            percent = f"{score['rate']:.1%}" if score else "—"
            interval = "–".join(f"{v:.1%}" for v in score["wilson95"]) if score else "—"
            lines.append(f"| {name} | {group['episodes']} | {percent} | {interval} | {rate(group['ready_pass'])} |")
        friction = "μ 为材料参数"
        if any(g["domain"] == "delay_ms" for g in groups):
            dr = report["config"].get("tracker_dr") or {}
            friction = ("μ 为标称地面材料参数" if "friction" in dr.get("disable", ())
                        else "μ 为机器人与地面接触对的目标摩擦系数")
        lines += ["", f"延迟和摩擦分别分组，同一回合可出现在两类分组中。{friction}，分组差异不代表因果效应。"
                  "分技能和方向的区间见 [汇总](report.json)。", ""]
    return lines


def _target_region_lines(report):
    if "key_target_reference" not in report:
        return []
    ref = report["key_target_reference"]
    old = ref["legacy_goal_m"]
    r = ref["ball_radius_m"]
    names = dict(legacy_opening="原范围", left_extension="左侧新增", right_extension="右侧新增",
                 top_extension="上方新增", left_top_corner="左上角新增", right_top_corner="右上角新增",
                 outside_opening="球心范围外")
    lines = [
        "", "## 按贝塞尔关键步指令分区（无球）", "",
        f"底层准备时间为 {ref['preparation_ms']:g} ms。按复位时的机身朝向，以双前足中点指令的横向位置 Y 和离地高度 Z 分组。"
        f"将 {ref['goal_width_m']:.2f} × {ref['goal_height_m']:.2f} m 球门的球心范围投影到指令平面，"
        f"左右各至 {100*ref['max_abs_y_m']:.1f} cm，高 {100*r:.1f}–{100*ref['max_z_m']:.1f} cm。"
        f"以原球门左右各 {100*(old['goal_width_m']/2-r):.1f} cm、高至 {100*(old['goal_height_m']-r):.1f} cm 为分界。"
        "新增侧区和上区均不包含两个新增角区。实际来球在拦截面和门线处的高度可能不同。", "",
        "| 指令区域 | 回合 | 实测关键步 | 中点命中 | 中点与双足命中 | 提前失败 | 末秒站稳 | 中点命中且末秒站稳 | 落地滑移中位数 cm（有效数） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, group in report["overall"]["by_key_target_region"].items():
        slip = group["landing_contact_slip_m"]
        values = [names[key], str(group["episodes"]), str(group["measured_key"])]
        for field in ("key_hit", "combined_key_hit", "failure", "stable_last_second", "key_hit_and_stable"):
            values.append(f"{group[field]['rate']:.1%}" if group[field] else "—")
        values.append(f"{100*slip['median']:.2f} ({slip['episodes']})" if slip["episodes"] else "—")
        lines.append("| " + " | ".join(values) + " |")
    return lines + [
        "", "命中率和站稳率均以本区全部指令为分母，未到关键步即失败仍计入。落地滑移只取动作结束后完整 0.5 秒的接触点滑移积分。"
        "零样本表示尚未测试。分技能与方向数据见 report.json 的 by_key_target_region。", "",
    ]


def markdown(report):
    group = report["overall"]
    config = report["config"]
    mode = ("标称动力学与测量" if not config["randomize"] else
            "随机化，关闭外部冲击" if config["suppress_pulse"] else "训练域随机化")
    if config.get("tracker_dr"):
        custom = config["tracker_dr"]
        mode = "Tracker 随机化 " + custom["preset"]
        if custom["disable"]:
            mode += "，关闭 " + "、".join(custom["disable"])
        if config["suppress_pulse"]:
            mode += "，关闭外部冲击"
    labels = dict(sidestep="侧移", dive="侧扑", jump="跳跃", left="左", right="右")
    interception = "、".join(map(str, KEY_STEPS[1:]))
    curves = config.get("evaluation_curve_profile") or ("50" if config.get("baseline_curves") else "50-recovery")
    lines = [
        f"# T1 第 {config['update']} 轮 · 三技能独立评估", "",
        f"物理 {PHYSICS_HZ} Hz，策略 {CONTROL_HZ} Hz。"
        f"{mode}，目标曲线 `{curves}`，种子 {config['seed']}，共 {group['episodes']:,} 个回合，每个技能每侧 {config['trials_per_side']:,} 个。"
        "每个环境只计首回合。提前结束仍占一个回合，缺失的动作步均记未命中。", "",
        "## 结果", "",
        f"| 技能 | 方向 | 回合 | 均值误差 cm | 拦截点 | {ACTION_STEPS} 步全中 | 双脚姿态 | 末帧恢复 | 末秒站稳 | 综合通过 | 同时达标 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in [*report["table"], group]:
        name = labels.get(row.get("skill"), "全部")
        side = labels.get(row.get("side"), "两侧")
        err = row["tracking_error_mean_m"]
        values = [name, side, str(row["episodes"]), f"{err*100:.2f}" if err is not None else "—"]
        values.extend(f"{row['metrics'][k]['rate']:.1%}" for k in (
            "key_hit", "all_steps_hit", "pair_hit", "recovered_at_episode_end",
            "stable_last_second", "episode_pass", "strict_pass"))
        lines.append("| " + " | ".join(values) + " |")
    lines += _target_region_lines(report)
    lines += _deployment_lines(report, labels)
    lines += ["", "## 恢复失败排查", "",
              "| 技能 | 方向 | 摔倒 | 自碰 | 超差 | 无效 | 到时未恢复 | 仅关节超差 | 曾确认 | 曾确认后失稳 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["table"]:
        f = row["physical_failures"]
        lines.append(f"| {labels[row['skill']]} | {labels[row['side']]} | {f.get('fall', 0)} | "
                     f"{f.get('self_contact', 0)} | {f.get('tracking_error', 0)} | "
                     f"{f.get('simulation_invalid', 0)} | {row['unrecovered_timeouts']} | "
                     f"{row['only_joints_at_timeout']} | {row['metrics']['verified_once']['hits']} | "
                     f"{row['metrics']['verified_then_lost']['hits']} |")
    bad = group["unmet_at_timeout"]
    lines += [
        "", f"到时未恢复的 {group['unrecovered_timeouts']} 个回合中，四足支撑不足 {bad['support_ok']}，"
        f"高度超差 {bad['height_ok']}，倾斜超差 {bad['level_ok']}，关节超差 {bad['joints_ok']}。"
        f"其中仅关节超差 {group['only_joints_at_timeout']} 个。曾确认后失稳指曾连续站稳 {VERIFY_STEPS} 帧，"
        f"但最后 {VERIFY_STEPS} 帧未全部站稳或提前失败。", "",
        "## 关键步双前足诊断", "",
        "| 技能 | 方向 | 中点与双足同时命中 | 未测到关键步 | 过宽 | 过窄 | 前后或上下错位 | 左右顺序错误 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report["table"]:
        pair = row["pair_misses"]
        lines.append(f"| {labels[row['skill']]} | {labels[row['side']]} | "
                     f"{row['metrics']['combined_key_hit']['hits']}/{row['episodes']} | {pair['unmeasured']} | "
                     f"{pair['too_wide']} | {pair['too_narrow']} | {pair['misaligned']} | {pair['reversed']} |")
    lines += [
        "", "同一回合可以出现多项超差。未测到关键步的回合计为未命中，单独列出。", "",
        "## 评分口径", "",
        f"- 中点距目标不超过 10 cm 为一次命中。侧移、侧扑、跳跃分别看第 {interception} 个动作步。"
        f"均值误差只对实测的动作步求平均，{ACTION_STEPS} 步全中要求动作完整。",
        "- 双脚姿态要求同一关键步足距误差不超过 3.5 cm、左右顺序正确，"
        "前后与上下的合成偏差不超过 5.5 cm，侧移放宽到 9 cm。",
        "- 末帧恢复要求四足同时承重，高度偏差小于 5.5 cm，倾角小于 12°，每个腿关节偏差小于 0.25 rad。"
        f"连续 {VERIFY_STEPS} 帧为一次确认，末秒站稳要求到时前 {CONTROL_HZ} 帧全部满足。",
        "- 原综合通过沿用动作完整、幅度合格、末帧恢复、无物理失败。"
        "同时达标进一步要求同一关键步中点和双脚姿态都到位，且末秒站稳。",
        "- 本次为无球、无相机的低层测量。只有有球闭环才能测出扑救和抱稳。"
        "误差、计数、逐组 Wilson 95% 区间见 [汇总](report.json)，每个回合见 [CSV](episodes.csv)。", "",
    ]
    return "\n".join(lines)


class EvaluationOutput:
    def __init__(self, directory, resume):
        self.path = Path(directory)
        self.path.mkdir(parents=True, exist_ok=True)
        self.lock = (self.path / ".lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.resume = resume
        if (self.path / "report.json").exists():
            raise ValueError("This evaluation is already complete. Start a new output for another run.")

    def configure(self, protocol, command, started):
        path = self.path / "config.json"
        protocol = json.loads(json.dumps(protocol))
        if self.resume:
            saved = _read(path)
            if {k: v for k, v in saved.items() if k not in ("command", "started")} != protocol:
                raise ValueError("Resume requires the same pinned models, seeds, environment and protocol")
            self.config = saved
        else:
            self.config = protocol | dict(command=command, started=started)
            _save(path, self.config)
        self.config_hash = _hash(path)

    def runtime(self, env):
        from shoumen.sim import randomization
        from shoumen.tasks.goalkeeper_direct.config.t1 import NEWTON_BATCH_TASK_ID

        runtime = dict(task=NEWTON_BATCH_TASK_ID, versions=env.body.versions,
                       iterations=env.cfg.sim.physics.solver_cfg.iterations,
                       reward=asdict(env.core._reward_cfg),
                       randomization={k: v for k, v in vars(randomization).items() if k.isupper()})
        path = self.path / "runtime.json"
        if self.resume and path.exists() and _read(path) != json.loads(json.dumps(runtime)):
            raise ValueError("Runtime differs from the original evaluation")
        _save(path, runtime)

    def _batch(self, spec):
        return self.path / f"batch_{spec['index']:04d}"

    def completed(self, plan):
        rows, batches = [], []
        for spec in plan:
            base = self._batch(spec)
            if not base.with_suffix(".json").exists():
                break
            meta = _read(base.with_suffix(".json"))
            if meta["spec"] != spec or meta["config_sha256"] != self.config_hash:
                raise ValueError(f"Mismatched batch at {base}")
            for suffix, expected in meta["files"].items():
                if _hash(base.with_suffix(suffix)) != expected:
                    raise ValueError(f"Changed batch at {base}")
            with gzip.open(base.with_suffix(".json.gz"), "rt") as stream:
                batch = json.load(stream)
            if len(batch) != 6*spec["count"]:
                raise ValueError(f"Wrong batch length at {base}")
            rows.extend(batch)
            batches.append(meta)
        return rows, batches

    def save_batch(self, metadata, rows, cfg, trace, *, diagnostics=None):
        base = self._batch(metadata["spec"])
        with gzip.open(base.with_suffix(".json.gz"), "wt", compresslevel=2) as stream:
            json.dump(rows, stream, allow_nan=False)
        # One file per batch makes it possible to inspect or replay a specific case.
        np.savez_compressed(base.with_suffix(".inputs.npz"), **cfg)
        files = [".json.gz", ".inputs.npz"]
        if trace is not None:
            np.savez_compressed(base.with_suffix(".trace.npz"), **trace)
            files.append(".trace.npz")
        if diagnostics is not None:
            np.savez_compressed(base.with_suffix(".diagnostics.npz"), **diagnostics)
            files.append(".diagnostics.npz")
        metadata.update(config_sha256=self.config_hash, files={k: _hash(base.with_suffix(k)) for k in files})
        _save(base.with_suffix(".json"), metadata)

    def finish(self, rows, batches, stats):
        with (self.path / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report = dict(config=self.config, runtime=_read(self.path / "runtime.json"), batches=batches,
                      finished=datetime.now().astimezone().isoformat(), **stats)
        rendered = markdown(report)
        _text(self.path / "summary.md", rendered)
        _save(self.path / "report.json", report)
        print(rendered, flush=True)
        print(f"Report saved at {self.path / 'report.json'}", flush=True)
