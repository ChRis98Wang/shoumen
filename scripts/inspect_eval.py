"""Inspect saved native evaluation traces locally, without launching Isaac Sim."""

from argparse import ArgumentParser
from collections import Counter
import csv
import gzip
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shoumen.eval_report import matches_protocol
from shoumen.timing import CONTROL_HZ as HZ, ACTION_STEPS as LAST_ACTION


HUNDRED_MS = HZ // 10
EARLY_FALL_STEPS = round(HZ * 0.267)  # Preserve the earlier 267 ms diagnostic window.
WINDOWS = np.arange(0, LAST_ACTION + 2*HZ + 1)
SKILLS = ("sidestep", "dive", "jump")
SIDES = ("left", "right")
JOINT_NAMES = tuple(f"{leg}_{axis}" for leg in ("FL", "FR", "RL", "RR")
                    for axis in ("HIP_ROLL", "HIP_PITCH", "KNEE"))
JOINT_LIMIT_RAD = 0.25


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def angle_change(yaw, reference):
    """Signed shortest angular displacement, including the +/- pi cut."""
    return np.rad2deg((yaw - reference + np.pi) % (2*np.pi) - np.pi)


def motion(cfg, trace):
    """Time zero is the last waiting sample. Never pad failures with reset poses."""
    start = cfg["start"].astype(int)
    end = trace["length"].astype(int)
    i = np.arange(len(start))
    foot, angles = trace["foot_load"], trace["rpy_rad"]
    valid_end = end - trace["simulation_invalid"][i, end-1].astype(int)
    ref = np.maximum(start-1, 0)
    yaw0 = angles[i, ref, 2]
    y = trace["base_y_m"]
    pre_m = trace["toe_xyz_m"][i, ref].mean(axis=1)
    start_offset = np.linalg.norm(pre_m - cfg["points"][:, 0], axis=-1) * 100
    lateral0 = y[i, ref]
    t = start[:, None] - 1 + WINDOWS[None, :]
    valid = (t < valid_end[:, None]) & (t >= 0)
    ix = (i[:, None], t.clip(0, angles.shape[1]-1))
    pitch = np.rad2deg(angles[ix][..., 1])
    yaw = angle_change(angles[ix][..., 2], yaw0[:, None])
    height = trace["base_z_m"][ix] * 100
    contacts = foot[ix]
    joint_abs = np.abs(trace["joint_error_rad"][ix])
    if joint_abs.shape[-1] != len(JOINT_NAMES) or not np.isfinite(joint_abs[valid]).all():
        raise ValueError("Expected 12 finite leg errors in every measured window")
    pitch_rate = np.full_like(pitch, np.nan)
    pitch_rate[:, HUNDRED_MS:] = (pitch[:, HUNDRED_MS:] - pitch[:, :-HUNDRED_MS]) * (HZ / HUNDRED_MS)
    final = (i, end-1)
    complete = (valid_end == end) & (end >= start)
    terminal_yaw = angle_change(angles[final][:, 2], yaw0)
    terminal_y = (y[final] - lateral0)*100
    return dict(
        yaw=np.where(valid, yaw, np.nan), pitch=np.where(valid, pitch, np.nan),
        pitch_rate=np.where(valid, pitch_rate, np.nan),
        start_offset_cm=np.where(valid[:, 0], start_offset, np.nan),
        z_cm=np.where(valid, height, np.nan), support=contacts.sum(-1), valid=valid,
        joint_max=np.where(valid, joint_abs.max(-1), np.nan),
        joint_id=np.where(valid, joint_abs.argmax(-1), -1),
        front=contacts[..., :2].any(-1), rear=contacts[..., 2:].any(-1),
        final_yaw_deg=np.where(complete, terminal_yaw, np.nan),
        final_lateral_cm=np.where(complete, terminal_y, np.nan),
        end_step=end-start+1,
    )


def load_batches(folder, report):
    rows, series = [], []
    if not report["batches"]:
        raise ValueError("No complete batches")
    for index, batch in enumerate(report["batches"]):
        if batch["spec"]["index"] != index:
            raise ValueError("Missing or duplicated batch")
        base = folder / f"batch_{batch['spec']['index']:04d}"
        if batch["config_sha256"] != digest(folder/"config.json"):
            raise ValueError("Configuration changed after evaluation")
        for suffix, value in batch["files"].items():
            if digest(base.with_suffix(suffix)) != value:
                raise ValueError(f"Changed evaluation artifact {base.name}{suffix}")
        with gzip.open(base.with_suffix(".json.gz"), "rt") as stream:
            part = json.load(stream)
        with np.load(base.with_suffix(".inputs.npz")) as cfg, np.load(base.with_suffix(".trace.npz")) as trace:
            if (not np.array_equal(cfg["lane"], [r["lane"] for r in part])
                    or any(row["batch"] != index for row in part)):
                raise ValueError("Episode and trace order mismatch")
            if not np.array_equal(cfg["start"], [r["wait_steps"] for r in part]):
                raise ValueError("Action start mismatch")
            if not np.array_equal(trace["length"], [r["control_steps"] for r in part]):
                raise ValueError("Episode and trace duration mismatch")
            series.append(motion(cfg, trace))
        rows.extend(part)
    if len(rows) != report["overall"]["episodes"]:
        raise ValueError("Incomplete batches")
    return rows, {k: np.concatenate([v[k] for v in series]) for k in series[0]}


def median(data):
    return round(float(np.median(data)), 2) if len(data) else None


def gap_response(rows):
    """A correct average width need not imply that the feet follow the command."""
    pairs = [(r["gap_command_m"], r["gap_actual_m"]) for r in rows if r["gap_actual_m"] is not None]
    values = np.asarray(pairs, dtype=float).reshape(-1, 2) * 100.
    command, actual = values.T
    slope = None
    if len(pairs) >= 2 and np.ptp(command) > 1.e-4:
        x = command-command.mean()
        slope = round(float(x @ (actual-actual.mean()) / (x @ x)), 3)
    bins = []
    for lo in range(20, 30, 2):
        mask = (command >= lo) & ((command < lo+2) if lo < 28 else (command <= 30.0001))
        bins.append(dict(lo=lo, hi=lo+2, n=int(mask.sum()), command_cm=median(command[mask]),
                         actual_cm=median(actual[mask])))
    return dict(n=len(pairs), slope=slope, bins=bins,
                mae_cm=round(float(np.mean(abs(command-actual))), 3) if pairs else None)


def reward_summary(rows):
    """Undiscounted returns for the first life only, without PPO timeout bootstrap."""
    active = np.array([r["active_return"] for r in rows])
    recovery = np.array([r["recovery_return"] for r in rows])
    total = active + recovery
    n = (len(rows)+9)//10
    best = np.argsort(-total, kind="stable")[:n]
    return dict(active=round(float(active.mean()), 4), recovery=round(float(recovery.mean()), 4),
                fraction=round(float(recovery.sum()/total.sum()), 6) if total.sum() > 0 else None,
                top_n=n, top_pass=sum(rows[i]["episode_pass"] for i in best),
                top_strict=sum(rows[i]["strict_pass"] for i in best))


def group_summary(rows, series, ids, threshold):
    selected = [rows[j] for j in ids]
    total = len(ids)
    passed = np.array([r["episode_pass"] for r in selected])
    stable = np.array([r["stable_last_second"] for r in selected])
    strict = np.array([r["strict_pass"] for r in selected])
    yaw = abs(series["final_yaw_deg"][ids])
    drift = abs(series["final_lateral_cm"][ids])
    within = yaw <= threshold
    failures = Counter(r["failure"] for r in selected if r["failure"])
    fail_step = series["end_step"][ids]
    flags = {k: np.array([r["failure"] == k for r in selected]) for k in ("fall", "self_contact")}
    actions = [r for r in selected if r["end_stage"] == "recover" and r["failure"] == "fall"]
    valid = series["valid"][ids]
    time = []
    for t in WINDOWS:
        mask = valid[:, t]
        alive = int(mask.sum())
        def column(key):
            return series[key][ids[mask], t]
        deviations = column("joint_max")
        offenders = column("joint_id")[deviations >= JOINT_LIMIT_RAD]
        occurrences = np.bincount(offenders, minlength=len(JOINT_NAMES))
        time.append(dict(
            frame=int(t), n=alive, pitch=median(column("pitch")), z=median(column("z_cm")),
            pitch_rate=median(column("pitch_rate")) if t >= HUNDRED_MS else None, yaw_abs=median(abs(column("yaw"))),
            front=int(column("front").sum()), rear=int(column("rear").sum()),
            support4=int((column("support") == 4).sum()),
            joints_ok=int((deviations < JOINT_LIMIT_RAD).sum()),
            joint_max_rad=round(float(np.median(deviations)), 3) if alive else None,
            worst_joint=JOINT_NAMES[occurrences.argmax()] if offenders.size else None,
            worst_joint_count=int(occurrences.max()),
            falls=int((flags["fall"] & (fail_step <= t)).sum()),
            contacts=int((flags["self_contact"] & (fail_step <= t)).sum()),
        ))
    scores = ("key_hit", "pair_hit", "combined_key_hit", "p4_hit", "all_steps_hit", "episode_pass",
              "recovered_at_episode_end", "skill_motion_pass",
              "verified_once", "verified_then_lost", "stable_last_second", "strict_pass")
    counts = {k: sum(r[k] for r in selected) for k in scores}
    errors = [[100*r[f"error_{j:02d}_m"] for r in selected if r[f"error_{j:02d}_m"] is not None]
              for j in range(1, LAST_ACTION+1)]
    start_error = series["start_offset_cm"][ids]
    start_error = start_error[np.isfinite(start_error)]
    # A terminal yaw diagnostic has a user-adjustable tolerance and a different
    # reference. Use the evaluator's stored full-second result for acceptance.
    facing_pass = (sum(bool(r["strict_facing_pass"]) for r in selected)
                   if all("strict_facing_pass" in r for r in selected) else None)
    worst = Counter(r["worst_joint"] for r in selected if r["truncated"] and not r["joints_ok"])
    return dict(
        n=total, counts=counts, failures=dict(failures), gap=gap_response(selected), returns=reward_summary(selected),
        failed_in_recovery=sum(bool(r["failure"]) and r["end_stage"] == "recover" for r in selected),
        early_falls=sum(r["recovery_steps"] <= EARLY_FALL_STEPS for r in actions),
        fall_after_s=median([r["recovery_steps"]/HZ for r in actions]),
        passed_yaw_deg=median(yaw[passed]), passed_drift_cm=median(drift[passed]),
        passed_away=int((passed & (yaw > 90.)).sum()), passed_facing=int((passed & within).sum()),
        ready=int((passed & within & stable).sum()), strict_facing=int((strict & within).sum()),
        strict_facing_pass=facing_pass, terminal_joint_failures=dict(worst),
        timeouts_unrecovered=sum(r["truncated"] and not r["recovered_at_episode_end"] for r in selected),
        unmet={k: sum(not r[k] for r in selected if r["truncated"] and not r["recovered_at_episode_end"])
               for k in ("support_ok", "height_ok", "level_ok", "joints_ok")},
        time=time, median_cm=[median(v) for v in errors],
        start_offset_cm=median(start_error), start_samples=len(start_error),
        start_off=int((start_error > 10.).sum()),
        within_10cm=[sum(e <= 10. for e in v) for v in errors],
        p90_cm=[round(float(np.percentile(v, 90)), 2) if v else None for v in errors],
    )


def analyze(rows, series, threshold):
    result = {"all": group_summary(rows, series, np.arange(len(rows)), threshold)}
    for skill in SKILLS:
        for side in SIDES:
            ids = np.array([i for i, r in enumerate(rows) if r["skill"] == skill and r["side"] == side])
            if not len(ids):
                raise ValueError("Missing skill direction")
            result[skill+"_"+side] = group_summary(rows, series, ids, threshold)
    return result


def diagnostic_csv(folder, rows, series, threshold):
    with (folder/"recovery.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("batch", "lane", "skill", "side", "trial", "episode_pass", "stable_last_second",
                         "final_yaw_change_deg", "final_lateral_change_cm", "pitch_at_p4_deg", "height_at_p4_cm",
                         "pitch_100ms_later_deg", "pitch_rate_at_p4_deg_s", "facing_within_tolerance",
                         "stable_pass_facing", "midpoint_offset_before_action_cm"))
        def number(value):
            return round(float(value), 5) if np.isfinite(value) else ""
        for i, r in enumerate(rows):
            yaw = series["final_yaw_deg"][i]
            facing = bool(abs(yaw) <= threshold)
            writer.writerow((r["batch"], r["lane"], r["skill"], r["side"], r["trial"], r["episode_pass"],
                             r["stable_last_second"], number(yaw), number(series["final_lateral_cm"][i]),
                             number(series["pitch"][i, LAST_ACTION]), number(series["z_cm"][i, LAST_ACTION]),
                             number(series["pitch"][i, LAST_ACTION + HUNDRED_MS]),
                             number(series["pitch_rate"][i, LAST_ACTION]), facing,
                             facing and r["episode_pass"] and r["stable_last_second"],
                             number(series["start_offset_cm"][i])))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--yaw-deg", type=float, default=30.0, help="Optional diagnostic tolerance, degrees")
    args = parser.parse_args()
    if not 0 < args.yaw_deg <= 180:
        parser.error("Choose a yaw tolerance in (0, 180]")
    folder = args.directory.expanduser().resolve()
    report = read(folder/"report.json")
    cfg = report["config"]
    if not cfg["save_traces"]:
        parser.error("Motion diagnostics require scripts/eval.py --save-traces")
    if not matches_protocol(cfg):
        parser.error("Unsupported evaluation protocol")
    if cfg != read(folder/"config.json"):
        raise ValueError("Report and evaluation settings disagree")
    rows, series = load_batches(folder, report)
    counts = analyze(rows, series, args.yaw_deg)
    for arm in report["table"]:
        cell = counts[arm["skill"]+"_"+arm["side"]]
        if "strict_facing_pass" in arm["metrics"] and (
                cell["strict_facing_pass"] != arm["metrics"]["strict_facing_pass"]["hits"]):
            raise ValueError("Full-second heading counts differ from the evaluation")
        for k, value in cell["counts"].items():
            if value != arm["metrics"][k]["hits"]:
                raise ValueError("Summary and trace results disagree")
    diagnostic_csv(folder, rows, series, args.yaw_deg)
    payload = dict(update=cfg["update"], seed=cfg["seed"], threshold=args.yaw_deg, groups=counts,
                   hz=HZ, physics_hz=cfg["physics_hz"], steps=LAST_ACTION, early_fall_steps=EARLY_FALL_STEPS,
                   mode="nominal" if not cfg["randomize"] else "no_pulse" if cfg["suppress_pulse"] else "randomized")
    if cfg.get("tracker_dr"):
        payload["tracker_dr"] = cfg["tracker_dr"]
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (folder/"recovery.json").write_text(data+"\n", encoding="utf-8")
    template = Path(__file__).with_name("eval_view.html").read_text(encoding="utf-8")
    (folder/"index.html").write_text(template.replace("/*EVAL_DATA*/null", data), encoding="utf-8")
    print(folder/"index.html")


if __name__ == "__main__":
    main()
