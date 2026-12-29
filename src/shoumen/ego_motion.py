"""Offline control-rate diagnostics. An absent sensor trace is never a failed jump."""

from collections import Counter

import numpy as np

from shoumen.timing import ACTIVE_STEPS, CONTROL_HZ


CONTROL_MS = 1000 // CONTROL_HZ
HIGH_GOAL_M = .75
MOTION_FIELDS = ("support", "front_q", "front_target")


def _reversals(q, times, touch):
    # Mirror the 20 and 40 ms oscillation windows, without the reward deadband.
    peaks = []
    for stride in (1, 2):
        width = 3 * stride + 1
        end = times[width - 1:]
        clean = np.ones(len(end), dtype=bool) if touch is None else (end < touch) | (end - touch > width * CONTROL_MS)
        if clean.any():
            delta = q[stride:] - q[:-stride]
            a, b, c = delta[:-2*stride], delta[stride:-stride], delta[2*stride:]
            amp = np.where((a * b < 0) & (b * c < 0), np.minimum(np.minimum(abs(a), abs(b)), abs(c)), 0.)
            peaks.append(float(amp[clean].max()))
    return max(peaks, default=None)


def motion_trace(controls, lane, row):
    """Sample after submission, before reset and no later than the active end."""
    result = dict(rear_loaded_through_key=None, flight_by_key=None, first_air_ms=None,
                  base_rise_m=None, peak_front_z_m=None, front_z_at_key_m=None,
                  rolling_q_reversal_rad=None, rolling_target_reversal_rad=None)
    submit = row["submit_ms"]
    if submit is None or row["first_active_ms"] is None:
        return result
    start = submit // CONTROL_MS
    stop = min(row["observation_stop_ms"] // CONTROL_MS, row["first_active_ms"] // CONTROL_MS + ACTIVE_STEPS)
    if stop <= start:
        return result
    series = slice(start, stop)
    times = np.arange(start + 1, stop + 1) * CONTROL_MS
    z = controls["feet"][series, lane, :, 2].mean(1)
    result["peak_front_z_m"] = float(z.max())
    if start:
        result["base_rise_m"] = float(controls["pose"][series, lane, 2].max() - controls["pose"][start - 1, lane, 2])
    key = row["key_ms"]
    if times[-1] >= key:
        result["front_z_at_key_m"] = float(z[key // CONTROL_MS - start - 1])
    if "support" not in controls:
        return result
    support = controls["support"][series, lane]
    free = support == 0
    pairs = np.flatnonzero(free[1:] & free[:-1])
    if len(pairs):
        result["first_air_ms"] = int(times[pairs[0]])
    if times[-1] >= key:
        result["rear_loaded_through_key"] = bool(((support[times <= key] & 12) != 0).all())
        result["flight_by_key"] = bool((times[pairs + 1] <= key).any())
    if row["rolling"]:
        for field in ("q", "target"):
            joints = controls[f"front_{field}"][series, lane]
            if not np.isfinite(joints).all():
                raise ValueError("Nonfinite front joints in a valid control window")
            result[f"rolling_{field}_reversal_rad"] = _reversals(joints, times, row["touch_ms"])
    return result


def motion_summary(rows, stats):
    """Use the same empty-goal height cohort regardless of the selected skill."""
    on_target = [r for r in rows if r["empty_on_target"] is True]
    high = [r for r in on_target if r.get("empty_goal_line_xyz_m") is not None
            and r["empty_goal_line_xyz_m"][2] >= HIGH_GOAL_M]
    jumps = [r for r in high if r["skill_name"] == "jump"]
    known = [r for r in jumps if r.get("flight_by_key") is not None]
    roll = [r for r in on_target if r.get("rolling")]
    return dict(
        high_goal_min_z_m=HIGH_GOAL_M, high_n=len(high),
        high_skills=dict(Counter(r["skill_name"] or "wait" for r in high)),
        high_jumps=len(jumps), support_known_to_key=len(known), support_unknown_to_key=len(jumps) - len(known),
        rear_loaded_through_key=sum(r["rear_loaded_through_key"] for r in known),
        flight_by_key=sum(r["flight_by_key"] for r in known),
        jump_target_z_m=stats(r["target_m"][2] for r in jumps if r.get("target_m") is not None),
        jump={key: stats(r.get(key) for r in jumps) for key in (
            "submit_wait_ms", "key_minus_empty_ms", "earliest_key_minus_empty_ms", "estimate_minus_empty_ms",
            "first_air_minus_submit_ms", "first_air_minus_empty_ms", "arrival_minus_empty_ms",
            "base_rise_m", "peak_front_z_m", "front_z_at_key_m", "front_z_minus_target_at_key_m")},
        rolling_n=len(roll), rolling_commits=sum(r["submit_ms"] is not None for r in roll),
        rolling_q_reversal_rad=stats(r.get("rolling_q_reversal_rad") for r in roll),
        rolling_target_reversal_rad=stats(r.get("rolling_target_reversal_rad") for r in roll),
    )


def print_motion(motion):
    key = motion["jump"]["key_minus_empty_ms"]
    roll = motion["rolling_q_reversal_rad"]
    print(f"  High shots {motion['high_n']}, Jump {motion['high_jumps']}, airborne by key "
          f"{motion['flight_by_key']}/{motion['support_known_to_key']} measured, "
          f"rear supported throughout {motion['rear_loaded_through_key']}, unknown {motion['support_unknown_to_key']}")
    print(f"  Jump key minus empty median/P90 {key['median']}/{key['p90']} ms (n={key['n']}), "
          f"rolling front joint reversal P90 {roll['p90']} rad (n={roll['n']})")
