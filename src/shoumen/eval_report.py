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
    labels = dict(sidestep="侧移", dive="侧扑", jump="跳跃", left="左", right="右")
    interception = "、".join(map(str, KEY_STEPS[1:]))
    curves = "50" if config.get("baseline_curves") else "50-recovery"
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
