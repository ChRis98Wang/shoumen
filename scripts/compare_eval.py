"""Verify paired 50 Hz trials for a repeat, ablation, or within-run learning curve."""

import gzip
import json
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

if __package__:
    from .inspect_eval import digest, matches_protocol, read
    from .paired_rewards import paired_budget
else:
    from inspect_eval import digest, matches_protocol, read
    from paired_rewards import paired_budget


LABELS = {"sidestep": "侧移", "dive": "侧扑", "jump": "跳跃", "left": "左", "right": "右"}
SCORES = ("key_hit", "pair_hit", "combined_key_hit", "all_steps_hit", "episode_pass",
          "strict_pass", "verified_once", "stable_last_second")
IDENTITY = ("version", "weights", "seed", "asset", "num_envs", "physics", "physics_hz", "control_hz",
            "episode_steps", "actor", "action", "criteria", "key_steps", "gap_tol_m", "alignment_tol_m",
            "reward", "gpu")


def metadata(folder):
    report = read(folder/"report.json")
    config = report["config"]
    if (read(folder/"config.json") != config or not matches_protocol(config)
            or report["runtime"] != read(folder/"runtime.json")):
        raise ValueError(f"Unexpected configuration or runtime in {folder}")
    archive = folder/"source.zip"
    if digest(archive) != config["source"]["sha256"]:
        raise ValueError(f"Source archive checksum failed in {folder}")
    with ZipFile(archive) as z:
        files = json.loads(z.read("files.json"))
    if not report["batches"] or config["batch_plan"] != [b["spec"] for b in report["batches"]]:
        raise ValueError("Missing or unordered batches")
    return report, files


def read_part(folder, meta):
    idx = meta["spec"]["index"]
    base = folder/f"batch_{idx:04d}"
    if digest(folder/"config.json") != meta["config_sha256"]:
        raise ValueError("Batch does not belong to this run")
    for suffix in (".inputs.npz", ".json.gz"):
        if digest(base.with_suffix(suffix)) != meta["files"][suffix]:
            raise ValueError("Modified batch")
    with gzip.open(base.with_suffix(".json.gz"), "rt") as stream:
        rows = json.load(stream)
    with np.load(base.with_suffix(".inputs.npz")) as npz:
        cfg = dict(npz)
    if not np.array_equal(cfg["lane"], [r["lane"] for r in rows]) or len(rows) != 6 * meta["spec"]["count"]:
        raise ValueError("Lane order or coverage changed")
    return cfg, rows


def check_commands(a, b, nominal):
    fields = ("lane", "skill", "side", "start", "gap") if nominal else a.keys() - {"points", "height", "initial_yaw_rad"}
    if not nominal and a.keys() != b.keys():
        raise ValueError("Sampled parameters differ")
    for field in fields:
        if not np.array_equal(a[field], b[field]):
            raise ValueError(f"Unmatched assignments for {field}")
    if "initial_yaw_rad" in a and "initial_yaw_rad" in b:
        raw = a["initial_yaw_rad"] - b["initial_yaw_rad"]
        if not np.all(np.abs(np.arctan2(np.sin(raw), np.cos(raw))) <= np.deg2rad(.15)):
            raise ValueError("Unmatched initial yaw")
    # P0 and standing height come from measured initialization. Solver
    # variation can change that origin even with exactly the same draws.
    p, q = (x["points"].astype(np.float64) for x in (a, b))
    if p.shape != q.shape or p.shape != (len(a["lane"]), 5, 3):
        raise ValueError("Unexpected shape of curve points")
    shift = p[:, :1] - q[:, :1]
    origin_mm = float(np.max(np.linalg.norm(shift, axis=2)) * 1000)
    shape_um = float(np.max(np.linalg.norm(p-q-shift, axis=2)) * 1e6)
    height_mm = float(np.max(abs(a["height"]-b["height"])) * 1000)
    if not (origin_mm <= .25 and shape_um <= 1 and height_mm <= .25):
        raise ValueError("Unmatched anchor or relative Bézier points")
    return origin_mm, shape_um, height_mm


def paired_score(pairs, metric):
    pairs = list(pairs)
    both = sum(a[metric] and b[metric] for a, b in pairs)
    gained = sum(not a[metric] and b[metric] for a, b in pairs)
    lost = sum(a[metric] and not b[metric] for a, b in pairs)
    return {"n": len(pairs), "baseline": both+lost, "ablation": both+gained, "gained": gained, "lost": lost,
                "delta_pp": 100*(gained-lost)/len(pairs)}


def training_pair(a, b, mode):
    """Explicit exceptions to the default requirement for byte-identical PT files."""
    if mode not in ("handoff", "progress", "reward"):
        raise ValueError("Unknown training comparison")
    samples = {}
    for name in ("sidestep", "dive", "jump"):
        old = a["checkpoint_metadata"][name]
        new = b["checkpoint_metadata"][name]
        for field in ("seed", "skill_id", "obs_dim", "imitation_mode", "imitation_reference_sha256",
                      "imitation_controller_sha256", "imitation_reward_sha256"):
            if old[field] != new[field]:
                raise ValueError(f"{name} changed {field}")
        for config, meta in ((a, old), (b, new)):
            if meta["sha256"] != config["weights"][name+".pt"] or meta["updates"] != config["update"]:
                raise ValueError("Checkpoint metadata is inconsistent")
        samples[name] = [old["sample_steps"], new["sample_steps"]]
        if mode == "reward":
            if (a["update"] != b["update"] or old.get("reward_migration") != new.get("reward_migration")
                    or old.get("reward_profile_sha256") == new.get("reward_profile_sha256")):
                raise ValueError("Expected a reward-only trial from the same parent at the same update")
        elif mode == "handoff":
            parent = new.get("reward_migration") or {}
            if (old["reward_profile"] != "grip_v1" or new["reward_profile"] != "grip_v2"
                    or old["sample_steps"] != new["sample_steps"] or a["update"] != b["update"]
                    or parent.get("updates") != a["update"]
                    or parent.get("reward_profile_sha256") != old["reward_profile_sha256"]
                    or parent.get("manifest_sha256") != a["weights"]["manifest.json"]
                    or parent.get("checkpoint_sha256", {}).get(name+".pt") != old["sha256"]):
                raise ValueError("Compare the parent against the initial migrated trio only")
        elif (any(old.get(k) != new.get(k) for k in ("reward_profile", "reward_profile_sha256", "reward_migration"))
              or new["sample_steps"] <= old["sample_steps"] or b["update"] <= a["update"]
              or Path(old["checkpoint"]).parents[2] != Path(new["checkpoint"]).parents[2]):
            raise ValueError("Progress must use two ordered checkpoints from the same training run")
    return samples


def compare(base, alternate, *, checkpoint_mode=None):
    if checkpoint_mode not in (None, "progress"):
        raise ValueError("50 Hz checkpoints have no migration parent. Use repeat or within-run progress.")
    a, source_a = metadata(base)
    b, source_b = metadata(alternate)
    ca, cb = a["config"], b["config"]
    if (ca.get("baseline_curves") != cb.get("baseline_curves")
            or ca.get("evaluation_curve_profile", "legacy") != cb.get("evaluation_curve_profile", "legacy")):
        raise ValueError("Evaluation command curves differ")
    # A randomized run can always be paired with a nominal ablation. Two
    # randomized runs must have the same effective domains for a repeat.
    default_dr = dict(preset="baseline", disable=[])
    if cb["randomize"] and (ca.get("tracker_dr") or default_dr) != (cb.get("tracker_dr") or default_dr):
        raise ValueError("Different Tracker DR presets cannot be labelled as repeats or checkpoint pairs")
    nominal = not cb["randomize"] and not cb["suppress_pulse"]
    no_pulse = cb["randomize"] and cb["suppress_pulse"]
    repeat = cb["randomize"] and not cb["suppress_pulse"]
    if base == alternate or not ca["randomize"] or ca["suppress_pulse"] or not (nominal or no_pulse or repeat):
        raise ValueError("Expected a randomized baseline and a distinct compatible run")
    required = set(IDENTITY)
    samples = None
    budget = None
    if checkpoint_mode:
        if not repeat or ca["batch_plan"] != cb["batch_plan"]:
            raise ValueError("Checkpoint comparisons require two identical randomized batch plans")
        samples = training_pair(ca, cb, checkpoint_mode)
        required.remove("weights")
        if checkpoint_mode in ("handoff", "reward"):
            required.remove("reward")
        if checkpoint_mode == "reward":
            budget = paired_budget(ca, cb, source_a, source_b)
    if (budget is None and source_a != source_b) or any(ca[key] != cb[key] for key in required):
        raise ValueError("Frozen weights, source, seed, physics or scoring protocol changed")
    if len(a["batches"]) < len(b["batches"]):
        raise ValueError("Baseline is smaller than the ablation")
    runtime = json.loads(json.dumps(a["runtime"]))
    if nominal:
        runtime["versions"]["leg_gain_scale_range"] = [1., 1.]
        # NewtonFeedback only advertises per-world materials in randomized mode.
        runtime["versions"].pop("ground_randomization", None)
    if runtime != b["runtime"]:
        raise ValueError("Solver or simulation runtime changed")
    groups, deviations = defaultdict(list), []
    for meta, alt in zip(a["batches"], b["batches"]):
        if meta["spec"] != alt["spec"]:
            raise ValueError("Compare matching, complete batches with identical seeds")
        cfg, rows = read_part(base, meta)
        other, counterparts = read_part(alternate, alt)
        deviations.append(check_commands(cfg, other, nominal))
        for r, s in zip(rows, counterparts, strict=True):
            if any(r[k] != s[k] for k in ("batch", "lane", "skill", "side", "trial", "batch_seed")):
                raise ValueError("Episode order mismatch")
            groups[r["skill"]+"_"+r["side"]].append((r, s))
            groups["all"].append((r, s))
    if len(groups) != 7 or len(groups["all"]) != b["overall"]["episodes"]:
        raise ValueError("Expected all six skill / side combinations")
    scores = SCORES
    if all("strict_facing_pass" in r for pair in groups["all"] for r in pair):
        scores += ("stable_facing_last_second", "strict_facing_pass")
    if all(r.get("ready_pass") is not None for pair in groups["all"] for r in pair):
        scores += ("ready_pass",)
    if all(r.get("ready_without_limits") is not None for pair in groups["all"] for r in pair):
        scores += ("ready_without_limits",)
    return dict(update=ca["update"], compared_update=cb["update"], samples=samples, seed=ca["seed"],
                **({"training_budget": budget} if budget is not None else {}),
                mode=checkpoint_mode or ("nominal" if nominal else "no_pulse" if no_pulse else "repeat"),
                baseline=str(base), experiment=str(alternate),
                max_origin_mm=max(x[0] for x in deviations), max_relative_um=max(x[1] for x in deviations),
                max_height_mm=max(x[2] for x in deviations),
                groups={k: {m: paired_score(v, m) for m in scores} for k, v in groups.items()})


def markdown(result):
    label = {"nominal": "标称条件", "no_pulse": "仅关闭外力脉冲", "repeat": "原条件复测",
             "handoff": "同轮权重，比较原准备与六步交接",
             "reward": "同一父权重与相同更新次数的恢复奖励对照",
             "progress": "同一训练过程的两个保存点"}[result["mode"]]
    n = result["groups"]["all"]["episode_pass"]["n"]
    lines = [f"# 第 {result['update']} 轮配对对照 · {label}", "",
             (f"共 {n:,} 对任务，种子 {result['seed']}。逐行核验方向、等待时间和足距命令。"
             f"曲线起点最大偏移 {result['max_origin_mm']:.4f} mm，相对起点的控制点最大偏差 "
             f"{result['max_relative_um']:.3f} μm，初始高度最大偏差 {result['max_height_mm']:.4f} mm。"
             "单次 GPU 复测存在接触求解差异。"), "",
             "| 方向 | 配对数 | 随机化通过率 | 对照通过率 | 差值（百分点） | 仅对照通过 | 仅原版通过 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for key, scores in result["groups"].items():
        if key == "all":
            continue
        skill, side = key.split("_")
        lines.append(render_row(LABELS[side]+LABELS[skill], scores["episode_pass"]))
    lines.append(render_row("全部", result["groups"]["all"]["episode_pass"]))
    note = "此表只反映该组冻结权重在不同仿真条件下的表现。"
    if result["mode"] == "handoff":
        note = "未追加学习样本，只检验加载新交接方式时的起始表现。"
    if result["mode"] == "progress":
        lines[0] = f"# 第 {result['update']} 到 {result['compared_update']} 轮 · {label}"
        note = "两次评估训练样本数不同。这一变化不能单独归因于奖励修改。"
    if result["mode"] == "reward":
        budget = result["training_budget"]
        note = f"同一起点第 {budget['parent_update']} 轮，各追加 {budget['updates']} 次更新。"
        note += ("三技能有效样本数分别相同。" if budget["equal_valid_samples"] else
                 "采集量相同，剔除无效转移和分批裁剪后的有效样本量存在差异。结果仅用于诊断。")
    lines.extend(["", "通过率沿用原综合验收标准。差值等于对照减原版。同一批任务的两次运行不能合并计入独立样本。"
                  + note, ""])
    if result.get("samples"):
        lines += ["## 技能和方向", "", "表中列出前后两次达标数，每行使用同一组任务。", "",
                  "| 方向 | 任务数 | 关键点 | 关键点与双足 | 全程 | 末秒站稳 | 严格通过 | 末秒朝向也合格 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for key, scores in result["groups"].items():
            def change(metric, values=scores):
                item = values.get(metric)
                return f"{item['baseline']} → {item['ablation']}" if item is not None else "缺测"

            name = "全部" if key == "all" else "".join(LABELS[p] for p in reversed(key.split("_")))
            outcomes = (change(m) for m in ("key_hit", "combined_key_hit", "all_steps_hit", "stable_last_second",
                                             "strict_pass", "strict_facing_pass"))
            lines.append(f"| {name} | {scores['key_hit']['n']} | " + " | ".join(outcomes) + " |")
        lines += ["", "## 每个技能累计的控制样本", ""]
        for skill, (before, after) in result["samples"].items():
            if result["mode"] == "reward":
                a, b = (result["training_budget"][k][skill] for k in ("baseline", "experiment"))
                lines.append(f"- {LABELS[skill]}各采集 {a['collected']:,}，两组分别剔除 {a['rejected']:,} 和 "
                             f"{b['rejected']:,}，小批次裁剪 {a['trimmed']:,} 和 {b['trimmed']:,}，"
                             f"累计有效样本分别为 {before:,} 和 {after:,}。")
            else:
                lines.append(f"- {LABELS[skill]}从 {before:,} 到 {after:,}。")
        lines.append("")
    return "\n".join(lines)


def render_row(label, s):
    n = s["n"]
    return (f"| {label} | {n} | {s['baseline']/n:.2%} | {s['ablation']/n:.2%} | {s['delta_pp']:+.2f} "
            f"| {s['gained']} | {s['lost']} |")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("ablation", type=Path)
    p.add_argument("--checkpoint-mode", choices=("progress",),
                   help="Compare two checkpoints from the same 50 Hz run")
    p.add_argument("--out", type=Path, help="New directory for the paired Markdown and JSON files")
    args = p.parse_args()
    result = compare(args.baseline.resolve(), args.ablation.resolve(), checkpoint_mode=args.checkpoint_mode)
    text = markdown(result)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out/"paired.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
        (args.out/"paired.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
