"""Independent, reward-free landing diagnostics for frozen Keeper policies."""

import numpy as np

from shoumen.timing import ACTION_STEPS, CONTROL_HZ, PHYSICS_HZ


END_AGE = ACTION_STEPS + CONTROL_HZ // 2
PEAKS = ("landing_peak_braking_dv_mps", "landing_peak_force_n", "landing_peak_down_speed_mps")


def add_landing_metrics(rows, trace):
    """Retain observed peaks for early failures, but flag shortened windows."""
    for i, row in enumerate(rows):
        # score_batch uses one-based KEY_STEPS for the skill actually assigned.
        key = row["key_step"]
        stop = int(trace["length"][i])
        age = trace["grip_age"][i, :stop]
        use = (age > key) & (age <= END_AGE) & ~trace["simulation_invalid"][i, :stop]
        row["landing_controls"] = int(use.sum())
        row["landing_complete"] = np.array_equal(age[use], np.arange(key + 1, END_AGE + 1))
        for name in PEAKS:
            values = trace[name][i, :stop][use]
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Invalid {name} in a valid landing window")
            row[name] = float(values.max()) if values.size else None


def _summary(rows):
    complete = [row for row in rows if row["landing_complete"]]
    result = dict(episodes=len(rows), complete=len(complete), incomplete=len(rows) - len(complete),
                  complete_without_load=sum(row["landing_peak_force_n"] == 0 for row in complete))
    for name in PEAKS:
        values = [row[name] for row in complete]
        result[name] = (dict(zip(("p50", "p95"), np.percentile(values, [50, 95]).tolist()))
                        if values else dict(p50=None, p95=None))
    return result


def landing_report(rows, protocol):
    """Include each first episode, even on resume without saved motion traces."""
    groups = {}
    for row in rows:
        groups.setdefault((row["skill"], row["side"]), []).append(row)
    fields = ("batch", "lane", "skill", "side", "trial", "key_step", "terminated", "failure",
              "landing_controls", "landing_complete", *PEAKS)
    return dict(
        update=protocol["update"], seed=protocol["seed"], weights=protocol["weights"],
        soft_landing=protocol.get("soft_landing"), physics_hz=PHYSICS_HZ, control_hz=CONTROL_HZ,
        window=f"key_step < grip_age <= {END_AGE}",
        definition="Largest reduction in downward base speed over one physics step (m/s), "
                   "peak single-foot solver normal load (N) and peak downward base speed (m/s). "
                   "Base measurements include airborne ticks. Solver loads alone can miss abrupt stops. "
                   "Percentiles use complete windows only. Peaks on partial windows are observed values.",
        overall=_summary(rows),
        table=[dict(skill=skill, side=side, **_summary(group)) for (skill, side), group in groups.items()],
        episodes=[{key: row[key] for key in fields} for row in rows],
    )
