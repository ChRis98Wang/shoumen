"""Physical outcome metrics for the batched front-pair evaluation."""

from collections import Counter
import math
import statistics

import numpy as np

from shoumen.eval_report import VERIFY_STEPS
from shoumen.evaluate_skills import (
    CONTROL_HZ, SKILL_IDS, SKILL_STEPS, Sample, SkillCriteria, front_key_pose_hit,
    summarize_episode, summarize_side,
)
from shoumen.learning.bezier_metrics import TOLERANCE_M
from shoumen.learning.front_pair import ALIGNMENT_TOLERANCE_M, GAP_TOLERANCE_M
from shoumen.learning.motion import SKILL_NAMES
from shoumen.timing import KEY_STEPS

FAILURES = (None, "fall", "self_contact", "tracking_error", "simulation_invalid")
STAGES = ("wait", "skill", "recover")
CRITERIA = SkillCriteria()
JOINTS = tuple(f"{leg}_{joint}" for leg in ("FL", "FR", "RL", "RR") for joint in ("HIP_ROLL", "HIP_PITCH", "KNEE"))
ERROR_COLUMNS = tuple(f"error_{step:02d}_m" for step in range(1, SKILL_STEPS + 1))


def recovery_stats(recovered, clean_timeout):
    """Use real consecutive windows. A missing suffix cannot count as standing."""
    hits = np.flatnonzero(recovered)
    runs = np.diff(np.flatnonzero(np.r_[True, ~np.asarray(recovered, dtype=bool), True])) - 1
    edges = np.flatnonzero(np.r_[True, ~np.asarray(recovered, dtype=bool)])
    verified = np.flatnonzero(runs >= VERIFY_STEPS)
    first = int(edges[verified[0]] + VERIFY_STEPS) if verified.size else None
    return dict(
        recovery_steps=len(recovered), ever_recovered=bool(hits.size),
        first_recovered_s=(int(hits[0]) + 1) / CONTROL_HZ if hits.size else None,
        verified_once=bool(verified.size), first_verified_s=first / CONTROL_HZ if first else None,
        longest_streak=int(runs.max()), final_streak=int(runs[-1]),
        verified_at_end=bool(clean_timeout and runs[-1] >= VERIFY_STEPS),
        stable_last_second=bool(clean_timeout and runs[-1] >= CONTROL_HZ),
        verified_then_lost=bool(verified.size and not (clean_timeout and runs[-1] >= VERIFY_STEPS)),
    )


def terminal_diagnostics(row, i, end, cfg, trace):
    """Explain post-action timeouts separately from early physical failures."""
    if row["failure"] == "simulation_invalid":
        return dict(foot_count=None, support_ok=None, height_ok=None, level_ok=None, joints_ok=None,
                    height_error_m=None, tilt_deg=None, joint_max_rad=None, worst_joint=None)
    idx = i, end-1
    height_error = float(abs(trace["base_z_m"][idx] - cfg["height"][i]))
    tilt = float(np.arccos(np.clip(np.cos(trace["rpy_rad"][idx][:2]).prod(), -1., 1.)))
    joints = abs(trace["joint_error_rad"][idx])
    worst = int(joints.argmax())
    contacts = int(trace["foot_load"][idx].sum())
    return dict(foot_count=contacts, support_ok=contacts == 4, height_ok=height_error < 0.055,
                level_ok=tilt < math.radians(12), joints_ok=bool(joints[worst] < 0.25),
                height_error_m=height_error, tilt_deg=math.degrees(tilt),
                joint_max_rad=float(joints[worst]), worst_joint=JOINTS[worst])


def score_batch(cfg, trace, spec):
    """One row per assigned launch, independent of when that robot terminates."""
    rows = []
    trials = Counter()
    for i, skill_value in enumerate(cfg["skill"]):
        skill, sign = int(skill_value), int(cfg["side"][i])
        start, end = int(cfg["start"][i]), int(trace["length"][i])
        idx = i, end - 1
        failure = FAILURES[int(trace["failure"][idx])]
        terminated, truncated = bool(trace["terminated"][idx]), bool(trace["truncated"][idx])
        stop = end - int(failure == "simulation_invalid")
        active = slice(start, min(start + SKILL_STEPS, stop))
        recovery = slice(start + SKILL_STEPS, end)
        errors = trace["tracking_error_m"][i, active].tolist()

        def sample(t):
            return Sample(trace["base_y_m"][i, t], trace["base_z_m"][i, t],
                          trace["rpy_rad"][i, t], trace["toe_xyz_m"][i, t])

        recovered = trace["recovered"][i, recovery].tolist()
        episode = summarize_episode(
            skill, sign, sample(start-1) if errors else None,
            [sample(start+j) for j in range(len(errors))], errors,
            trace["single_step_airborne"][i, active].tolist(), trace["foot_load"][i, active].tolist(),
            recovered, failure, terminated, truncated, end, CRITERIA,
        )
        key = KEY_STEPS[skill]
        pose = None
        if len(errors) >= key:
            pose = {k: float(trace["pair_gap_" + k][i, start + key - 1]) for k in
                    ("error_m", "actual_m", "target_m", "signed_lateral_m", "misalignment_m")}
        pair_hit = front_key_pose_hit(skill, pose)
        mid_hit = len(errors) >= key and errors[key-1] <= TOLERANCE_M
        trials[skill, sign] += 1
        row = dict(batch=spec["index"], batch_seed=spec["seed"], lane=int(cfg["lane"][i]),
                   skill=SKILL_NAMES[skill], side=episode["side"], trial=spec["offset"] + trials[skill, sign],
                   wait_steps=start, control_steps=end, terminated=terminated, truncated=truncated,
                   failure=failure, end_stage=STAGES[int(trace["stage"][idx])],
                   delay_frames=int(cfg["delay"][i]), gap_command_m=float(cfg["gap"][i]),
                   friction=float(cfg["friction"][i]) if "friction" in cfg else None,
                   restitution=float(cfg["restitution"][i]) if "restitution" in cfg else None,
                   pulse_tick=int(cfg["pulse_tick"][i]) if "pulse_tick" in cfg else None,
                   kp_mean_scale=float(cfg["gain"][i, 0].mean()), kd_mean_scale=float(cfg["gain"][i, 1].mean()))
        row.update({k: episode[k] for k in (
            "skill_completed", "skill_motion_pass", "measured_skill_steps", "tracking_error_sum_m",
            "tracking_error_mean_m", "tracking_error_max_m", "airborne_control_windows",
            "recovered_at_episode_end", "episode_pass",
        )})
        row.update(key_step=key, key_error_m=errors[key-1] if len(errors) >= key else None,
                   gap_actual_m=pose["actual_m"] if pose else None, gap_error_m=pose["error_m"] if pose else None,
                   misalignment_m=pose["misalignment_m"] if pose else None,
                   signed_lateral_m=pose["signed_lateral_m"] if pose else None,
                   key_hit=mid_hit, pair_hit=pair_hit, combined_key_hit=mid_hit and pair_hit,
                   p4_hit=len(errors) == SKILL_STEPS and errors[-1] <= TOLERANCE_M,
                   step_hits=sum(e <= TOLERANCE_M for e in errors),
                   all_steps_hit=len(errors) == SKILL_STEPS and max(errors) <= TOLERANCE_M,
                   active_return=float(trace["reward"][i, active].sum(dtype=np.float64)),
                   recovery_return=float(trace["reward"][i, start+SKILL_STEPS:stop].sum(dtype=np.float64)))
        row.update(recovery_stats(recovered, truncated))
        row.update(terminal_diagnostics(row, i, end, cfg, trace))
        row["strict_pass"] = bool(row["episode_pass"] and row["combined_key_hit"] and row["stable_last_second"])
        if "initial_yaw_rad" in cfg:
            row["max_skill_yaw_change_deg"] = episode["max_yaw_change_deg"]
            row.update(heading_stats(trace["rpy_rad"][i, :stop, 2], cfg["initial_yaw_rad"][i],
                                     row["stable_last_second"], row["strict_pass"],
                                     invalid=failure == "simulation_invalid"))
        row.update({k: errors[j] if j < len(errors) else None for j, k in enumerate(ERROR_COLUMNS)})
        rows.append(row)
    if len(trials) != 6 or set(trials.values()) != {spec["count"]}:
        raise ValueError("Trial counts are not balanced")
    return rows


def heading_stats(yaw_rad, initial_rad, stable, strict, *, invalid=False):
    """Wrap about the reset heading, independently of any biased preparation."""
    yaw = np.asarray(yaw_rad, dtype=np.float64) - float(initial_rad)
    absolute = np.abs(np.arctan2(np.sin(yaw), np.cos(yaw)))
    valid = not invalid and len(absolute) > 0 and np.isfinite(absolute).all()
    facing = bool(valid and stable and len(absolute) >= CONTROL_HZ
                  and np.all(absolute[-CONTROL_HZ:] <= math.radians(30) + 1e-7))
    return dict(terminal_yaw_error_deg=math.degrees(float(absolute[-1])) if valid else None,
                stable_facing_last_second=facing, strict_facing_pass=bool(strict and facing))


def wilson(hits, n):
    """Approximate 95 percent interval for a binary proportion."""
    z = 1.959963984540054
    p = hits / n
    c = p + z*z / (2*n)
    h = z * math.sqrt((p * (1-p) + z*z / (4*n)) / n)
    scale = 1 + z*z/n
    return [max(0., (c-h)/scale), min(1., (c+h)/scale)]


RATES = ("skill_completed", "skill_motion_pass", "key_hit", "p4_hit", "all_steps_hit",
         "pair_hit", "combined_key_hit", "ever_recovered", "verified_once", "verified_then_lost",
         "recovered_at_episode_end", "verified_at_end", "stable_last_second", "episode_pass", "strict_pass")


def _pair_misses(rows):
    """Same key and cutoffs as front_key_pose_hit. Failure reasons can overlap."""
    measured = [r for r in rows if r["gap_error_m"] is not None]
    gap = [r for r in measured if r["gap_error_m"] > GAP_TOLERANCE_M]
    wide = sum(r["gap_actual_m"] > r["gap_command_m"] for r in gap)
    return dict(unmeasured=len(rows) - len(measured), too_wide=wide, too_narrow=len(gap) - wide,
                misaligned=sum(r["misalignment_m"] > (0.09 if r["skill"] == "sidestep"
                                                       else ALIGNMENT_TOLERANCE_M) for r in measured),
                reversed=sum(r["signed_lateral_m"] <= 0 for r in measured))


def summarize(rows):
    n = len(rows)
    if n == 0:
        raise ValueError("Cannot summarize an empty group")
    metrics = {}
    facing = ("stable_facing_last_second", "strict_facing_pass") if "strict_facing_pass" in rows[0] else ()
    for label in (*RATES, *facing):
        hits = sum(int(r[label]) for r in rows)
        metrics[label] = dict(hits=hits, denominator=n, rate=hits/n, wilson95=wilson(hits, n))
    hits = sum(r["step_hits"] for r in rows)
    metrics["step_hits"] = dict(hits=hits, denominator=n * SKILL_STEPS, rate=hits/(n*SKILL_STEPS))
    errors = [r[k] for r in rows for k in ERROR_COLUMNS if r[k] is not None]
    timed_out = [r for r in rows if r["truncated"] and not r["recovered_at_episode_end"]]
    bad_joints = [r["worst_joint"] for r in timed_out if not r["joints_ok"]]
    first = [r["first_verified_s"] for r in rows if r["verified_once"]]
    return dict(
        episodes=n, metrics=metrics, measured_steps=len(errors), planned_steps=n*SKILL_STEPS,
        tracking_error_mean_m=statistics.fmean(errors) if errors else None,
        tracking_error_p90_m=float(np.quantile(errors, .9)) if errors else None,
        physical_failures=dict(Counter(r["failure"] for r in rows if r["failure"])),
        failure_stages=dict(Counter(r["end_stage"] for r in rows if r["failure"])),
        unrecovered_timeouts=len(timed_out),
        unmet_at_timeout={k: sum(not r[k] for r in timed_out) for k in
                          ("support_ok", "height_ok", "level_ok", "joints_ok")},
        worst_joint_at_timeout=dict(Counter(bad_joints)),
        only_joints_at_timeout=sum(not r["joints_ok"] and r["support_ok"] and r["level_ok"] and r["height_ok"]
                                   for r in timed_out),
        pair_misses=_pair_misses(rows),
        median_first_verified_s=statistics.median(first) if first else None,
        mean_active_return=statistics.fmean(r["active_return"] for r in rows),
        mean_recovery_return=statistics.fmean(r["recovery_return"] for r in rows),
    )


def summarize_all(rows):
    table, skills = [], {}
    for skill in SKILL_IDS:
        name = SKILL_NAMES[skill]
        group = [r for r in rows if r["skill"] == name]
        skills[name] = summarize(group)
        for sign, side in ((1, "left"), (-1, "right")):
            arm = [r for r in group if r["side"] == side]
            table.append(summarize_side(skill, sign, arm, CRITERIA) | summarize(arm))
    if len({v["episodes"] for v in table}) != 1 or sum(v["episodes"] for v in table) != len(rows):
        raise ValueError("Expected equal sample counts in all six groups")
    return dict(overall=summarize(rows), skills=skills, table=table,
                all_sides_accepted=all(v["accepted"] for v in table))
