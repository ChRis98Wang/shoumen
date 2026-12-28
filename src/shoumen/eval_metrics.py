"""Physical outcome metrics for the batched front-pair evaluation."""

from collections import Counter
import math
import statistics

import numpy as np

from shoumen.eval_report import RECOVERY_DIAGNOSTICS, VERIFY_STEPS
from shoumen.evaluate_skills import (
    CONTROL_HZ, SKILL_IDS, SKILL_STEPS, Sample, SkillCriteria, front_key_pose_hit,
    summarize_episode, summarize_side,
)
from shoumen.learning.bezier import bezier
from shoumen.learning.bezier_metrics import TOLERANCE_M
from shoumen.learning.front_pair import ALIGNMENT_TOLERANCE_M, GAP_TOLERANCE_M
from shoumen.learning.grip_v2 import GRIP
from shoumen.learning.motion import SKILL_NAMES
from shoumen.soccer.goal_regions import GOAL_REGIONS, LEGACY_GOAL, goal_region
from shoumen.soccer.shooting import BALL, GOAL_BALL_Y_MAX, GOAL_BALL_Z_MAX, GOAL_HEIGHT, GOAL_WIDTH
from shoumen.timing import KEY_STEPS, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL, PREPARATION_STEPS

FAILURES = (None, "fall", "self_contact", "tracking_error", "simulation_invalid")
STAGES = ("wait", "skill", "recover")
CRITERIA = SkillCriteria()
JOINTS = tuple(f"{leg}_{joint}" for leg in ("FL", "FR", "RL", "RR") for joint in ("HIP_ROLL", "HIP_PITCH", "KNEE"))
ERROR_COLUMNS = tuple(f"error_{step:02d}_m" for step in range(1, SKILL_STEPS + 1))
COMMAND_REGIONS = tuple(r for r in GOAL_REGIONS if r != "unknown") + ("outside_opening",)


def key_target_region(target):
    """Project a ground-referenced midpoint command onto the goal YZ bounds.

    A low-level trial has no ball. Keep the assigned region even on a failure
    before the skill starts. Allow for FP32 rounding at the outer tangents.
    """
    _, y, z = target
    tol = 1e-6
    if abs(y) > GOAL_BALL_Y_MAX + tol or not BALL.radius - tol <= z <= GOAL_BALL_Z_MAX + tol:
        return "outside_opening"
    return goal_region(target)


def recovery_stats(recovered, clean_timeout):
    """Use real consecutive windows. A missing suffix cannot count as standing."""
    hits = np.flatnonzero(recovered)
    runs = np.diff(np.flatnonzero(np.r_[True, ~np.asarray(recovered, dtype=bool), True])) - 1
    edges = np.flatnonzero(np.r_[True, ~np.asarray(recovered, dtype=bool)])
    verified = np.flatnonzero(runs >= VERIFY_STEPS)
    first = int(edges[verified[0]] + VERIFY_STEPS) if verified.size else None
    sustained = np.flatnonzero(runs >= CONTROL_HZ)
    return dict(
        recovery_steps=len(recovered), ever_recovered=bool(hits.size),
        first_recovered_s=(int(hits[0]) + 1) / CONTROL_HZ if hits.size else None,
        verified_once=bool(verified.size), first_verified_s=first / CONTROL_HZ if first else None,
        first_stable_s=float(edges[sustained[0]] + CONTROL_HZ) / CONTROL_HZ if sustained.size else None,
        longest_streak=int(runs.max()), final_streak=int(runs[-1]),
        verified_at_end=bool(clean_timeout and runs[-1] >= VERIFY_STEPS),
        stable_last_second=bool(clean_timeout and runs[-1] >= CONTROL_HZ),
        verified_then_lost=bool(verified.size and not (clean_timeout and runs[-1] >= VERIFY_STEPS)),
    )


def landing_diagnostics(trace, i, key, search_end, stop):
    """Use complete 0.5 s paths, with no interpolation over gaps in observed load."""
    intervals = CONTROL_HZ // 2
    paths = []
    touchdowns = 0
    for toe in range(2):
        loaded = trace["foot_load"][i, :stop, toe]
        # Include a touchdown exactly on the key frame.
        window = loaded[key-1:search_end]
        edges = np.flatnonzero(~window[:-1] & window[1:])
        if edges.size:
            anchor = key + int(edges[0])
            touchdowns += 1
        elif stop >= search_end and loaded[key:search_end].all():
            anchor = key  # continuous support on the other front foot
        else:
            continue
        end = anchor + intervals + 1
        if end > stop:
            continue
        contact = loaded[anchor:end]
        pairs = contact[:-1] & contact[1:]
        if pairs.any():
            xy = trace["toe_xyz_m"][i, anchor:end, toe, :2]
            paths.append(float(np.linalg.norm(np.diff(xy, axis=0)[pairs], axis=1).sum(dtype=np.float64)))
    return dict(landing_front_touchdowns=touchdowns if stop > key else None,
                landing_front_slip_m=max(paths) if touchdowns and len(paths) == 2 else None)


def drive_diagnostics(row, trace, i, start, stop):
    """Summarize measured control windows only, excluding invalid states and reset padding."""
    landing = start + SKILL_STEPS
    stress = slice(start - PREPARATION_STEPS, min(landing + CONTROL_HZ // 2, stop))
    tail = slice(stop - CONTROL_HZ, stop) if row["truncated"] and stop - landing >= CONTROL_HZ else None

    def signal(name, region):
        if region is None or region.stop <= region.start or name not in trace:
            return None
        return trace[name][i, region]

    def mean(name, region):
        values = signal(name, region)
        return float(values.mean(dtype=np.float64)) if values is not None else None

    def peak(name):
        values = signal(name, slice(0, stop))
        return float(values.max()) if values is not None else None

    # Speed is already averaged over the ten physical ticks of each window.
    # Preserve a measured zero during flight. Never extrapolate a truncated integral.
    landing_end = landing + CONTROL_HZ // 2
    slip = signal("grip_front_slip_mps", slice(landing, landing_end)) if stop >= landing_end else None
    descent = signal("grip_base_speed_z", slice(landing, stress.stop))
    drift = None
    if tail is not None and not row["terminated"] and "base_xy_m" in trace:
        # 51 samples span exactly 50 control intervals.
        xy = trace["base_xy_m"][i]
        drift = float(np.linalg.norm(xy[stop-1] - xy[tail.start-1]))
    ready = no_limits = None
    if "strict_facing_pass" in row and all(name in trace for name in (
        "grip_support_duty", "grip_drive_saturation", "grip_drive_overspeed", "grip_base_speed_xy", "grip_base_speed_z"
    )):
        # Early failures remain in the denominator even without a full final second.
        ready = bool(row["strict_facing_pass"] and tail is not None
                     and (trace["grip_support_duty"][i, tail] >= GRIP.ready_support_duty).all()
                     and (trace["grip_base_speed_xy"][i, tail] <= GRIP.ready_speed_xy_mps).all()
                     and (np.abs(trace["grip_base_speed_z"][i, tail]) <= GRIP.ready_speed_z_mps).all()
                     and (trace["grip_drive_saturation"][i, tail] == 0).all()
                     and (trace["grip_drive_overspeed"][i, tail] == 0).all())
        no_limits = bool(ready and not trace["grip_drive_saturation"][i, :stop].any()
                         and not trace["grip_drive_overspeed"][i, :stop].any())
    return dict(
        **landing_diagnostics(trace, i, start + row["key_step"] - 1, landing + CONTROL_HZ // 2, stop),
        landing_contact_slip_m=float(slip.sum(dtype=np.float64) / CONTROL_HZ) if slip is not None else None,
        max_torque_streak_ms=peak("grip_torque_streak_ms"),
        max_speed_streak_ms=peak("grip_speed_streak_ms"),
        last_second_base_drift_m=drift, ready_without_limits=no_limits,
        stress_controls=max(0, stress.stop - stress.start),
        stress_saturation_fraction=mean("grip_drive_saturation", stress),
        stress_overspeed_fraction=mean("grip_drive_overspeed", stress),
        landing_peak_descent_m_s=max(0., -float(descent.min())) if descent is not None else None,
        last_second_support_duty=mean("grip_support_duty", tail),
        last_second_base_speed_xy_m_s=mean("grip_base_speed_xy", tail),
        ready_pass=ready,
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
        target = bezier(cfg["points"][i], key / SKILL_STEPS)[0]
        midpoint = None
        pose = None
        if len(errors) >= key:
            midpoint = trace["toe_xyz_m"][i, start + key - 1].mean(axis=0)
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
                   action_delay_frames=int(cfg["action_delay"][i]) if "action_delay" in cfg else None,
                   friction=float(cfg["friction"][i]) if "friction" in cfg else None,
                   restitution=float(cfg["restitution"][i]) if "restitution" in cfg else None,
                   pulse_tick=int(cfg["pulse_tick"][i]) if "pulse_tick" in cfg else None,
                   kp_mean_scale=float(cfg["gain"][i, 0].mean()), kd_mean_scale=float(cfg["gain"][i, 1].mean()))
        if "action_delay_ticks" in cfg:
            ticks = int(cfg["action_delay_ticks"][i])
            row.update(action_delay_ticks=ticks, action_delay_frames=ticks / PHYSICS_STEPS_PER_CONTROL,
                       action_delay_ms=1000 * ticks / PHYSICS_HZ,
                       feedback_delay_ms=1000 * row["delay_frames"] / CONTROL_HZ)
        if "motor_strength" in cfg:
            row.update(payload_kg=float(cfg["payload_kg"][i]), rolling_friction=float(cfg["rolling_friction"][i]),
                       motor_strength_mean=float(cfg["motor_strength"][i].mean()),
                       pd_bias_max_abs_rad=float(np.abs(cfg["pd_bias_rad"][i]).max()))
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
        row.update(key_target_region=key_target_region(target),
                   key_hit_and_stable=bool(mid_hit and row["stable_last_second"] and not terminated))
        for j, axis in enumerate("xyz"):
            row[f"key_target_{axis}_m"] = float(target[j])
            row[f"key_midpoint_{axis}_m"] = float(midpoint[j]) if midpoint is not None else None
        row.update(terminal_diagnostics(row, i, end, cfg, trace))
        row["strict_pass"] = bool(row["episode_pass"] and row["combined_key_hit"] and row["stable_last_second"])
        if "initial_yaw_rad" in cfg:
            row["max_skill_yaw_change_deg"] = episode["max_yaw_change_deg"]
            row.update(heading_stats(trace["rpy_rad"][i, :stop, 2], cfg["initial_yaw_rad"][i],
                                     row["stable_last_second"], row["strict_pass"],
                                     invalid=failure == "simulation_invalid",
                                     full_timeout=truncated and not terminated and stop - start - SKILL_STEPS >= CONTROL_HZ))
        row.update(drive_diagnostics(row, trace, i, start, stop))
        row.update({k: errors[j] if j < len(errors) else None for j, k in enumerate(ERROR_COLUMNS)})
        rows.append(row)
    if len(trials) != 6 or set(trials.values()) != {spec["count"]}:
        raise ValueError("Trial counts are not balanced")
    return rows


def heading_stats(yaw_rad, initial_rad, stable, strict, *, invalid=False, full_timeout=True):
    """Wrap about the reset heading, independently of any biased preparation."""
    yaw = np.asarray(yaw_rad, dtype=np.float64) - float(initial_rad)
    absolute = np.abs(np.arctan2(np.sin(yaw), np.cos(yaw)))
    valid = not invalid and len(absolute) > 0 and np.isfinite(absolute).all()
    facing = bool(valid and stable and len(absolute) >= CONTROL_HZ
                  and np.all(absolute[-CONTROL_HZ:] <= math.radians(30) + 1e-7))
    peak = (math.degrees(float(absolute[-CONTROL_HZ:].max()))
            if valid and full_timeout and len(absolute) >= CONTROL_HZ else None)
    return dict(terminal_yaw_error_deg=math.degrees(float(absolute[-1])) if valid else None,
                last_second_max_yaw_error_deg=peak,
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


def _rate(rows, name):
    if not rows or any(r.get(name) is None for r in rows):
        return None
    n = len(rows)
    hits = sum(int(r[name]) for r in rows)
    return dict(hits=hits, denominator=n, rate=hits/n, wilson95=wilson(hits, n))


def _target_regions(rows):
    """Use assigned trials for all rates and complete slip windows for distances."""
    result = {}
    for name in COMMAND_REGIONS:
        group = [r for r in rows if r["key_target_region"] == name]
        slip = [r["landing_contact_slip_m"] for r in group if r["landing_contact_slip_m"] is not None]
        result[name] = dict(
            episodes=len(group), measured_key=sum(r["key_error_m"] is not None for r in group),
            key_hit=_rate(group, "key_hit"), combined_key_hit=_rate(group, "combined_key_hit"),
            failure=_rate(group, "terminated"), failures=dict(Counter(r["failure"] for r in group if r["failure"])),
            landing_contact_slip_m=dict(episodes=len(slip), median=statistics.median(slip) if slip else None,
                                        p95=float(np.quantile(slip, .95)) if slip else None),
            stable_last_second=_rate(group, "stable_last_second"),
            key_hit_and_stable=_rate(group, "key_hit_and_stable"),
            strict_facing_pass=_rate(group, "strict_facing_pass"),
        )
    return result


def _deployment(rows):
    """No zero-fill of unobserved data. Drive duty is weighted by measured windows."""
    result = dict(ready_pass=_rate(rows, "ready_pass"),
                  ready_without_limits=_rate(rows, "ready_without_limits"))
    for key in ("stress_saturation_fraction", "stress_overspeed_fraction"):
        measured = [r for r in rows if r.get(key) is not None]
        count = sum(r["stress_controls"] for r in measured)
        total = sum(r["stress_controls"] * r[key] for r in measured)
        result[key] = dict(controls=count, mean=total/count if count else None)
    for key in ("first_stable_s", "last_second_support_duty", "last_second_base_speed_xy_m_s",
                "landing_peak_descent_m_s", "landing_front_slip_m", "last_second_base_drift_m",
                *RECOVERY_DIAGNOSTICS):
        data = [r[key] for r in rows if r.get(key) is not None]
        result[key] = dict(episodes=len(data), median=statistics.median(data) if data else None)
        if key in RECOVERY_DIAGNOSTICS:
            result[key]["p95"] = float(np.quantile(data, .95)) if data else None
    return result


def _dr_bins(rows):
    """Marginal strata, not controlled interventions. The two delay sources act in series."""
    bins = {}
    for row in rows:
        wide = "action_delay_ticks" in row
        if wide:
            delay = ("delay_ms", (row["feedback_delay_ms"], row["action_delay_ms"]))
        else:
            delay = ("delay", (row["delay_frames"], row.get("action_delay_frames")))
        bins.setdefault(delay, []).append(row)
        mu = row.get("friction")
        if mu is not None:
            band = "lt1" if mu < 1 else "1_to_2.5" if mu < 2.5 else "ge2.5"
            if wide and mu < 1:
                band = "lt0.5" if mu < .5 else "0.5_to_1"
            bins.setdefault(("friction", band), []).append(row)

    def order(item):
        domain, value = item[0]
        if domain in ("delay", "delay_ms"):
            feedback, action = value
            return 0, feedback, -1 if action is None else action
        return 1, ("lt0.5", "0.5_to_1", "lt1", "1_to_2.5", "ge2.5").index(value), 0

    return [dict(domain=domain, value=value, episodes=len(group), ready_pass=_rate(group, "ready_pass"),
                 ready_without_limits=_rate(group, "ready_without_limits"),
                 strict_facing_pass=_rate(group, "strict_facing_pass"))
            for (domain, value), group in sorted(bins.items(), key=order)]


def summarize(rows):
    n = len(rows)
    if n == 0:
        raise ValueError("Cannot summarize an empty group")
    metrics = {}
    facing = ("stable_facing_last_second", "strict_facing_pass") if "strict_facing_pass" in rows[0] else ()
    for label in (*RATES, *facing):
        metrics[label] = _rate(rows, label)
    hits = sum(r["step_hits"] for r in rows)
    metrics["step_hits"] = dict(hits=hits, denominator=n * SKILL_STEPS, rate=hits/(n*SKILL_STEPS))
    errors = [r[k] for r in rows for k in ERROR_COLUMNS if r[k] is not None]
    timed_out = [r for r in rows if r["truncated"] and not r["recovered_at_episode_end"]]
    bad_joints = [r["worst_joint"] for r in timed_out if not r["joints_ok"]]
    first = [r["first_verified_s"] for r in rows if r["verified_once"]]
    return dict(
        episodes=n, metrics=metrics, measured_steps=len(errors), planned_steps=n*SKILL_STEPS,
        deployment=_deployment(rows), dr_bins=_dr_bins(rows), by_key_target_region=_target_regions(rows),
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
                key_target_reference=dict(goal_width_m=GOAL_WIDTH, goal_height_m=GOAL_HEIGHT,
                                          legacy_goal_m=LEGACY_GOAL, ball_radius_m=BALL.radius,
                                          max_abs_y_m=GOAL_BALL_Y_MAX, max_z_m=GOAL_BALL_Z_MAX,
                                          preparation_ms=1000 * PREPARATION_STEPS / CONTROL_HZ,
                                          frame="reset heading, origin at initial base projection on ground",
                                          point="commanded front toe midpoint at skill key step, no ball"),
                all_sides_accepted=all(v["accepted"] for v in table))
