"""CPU checks for first-episode, post-key landing statistics."""

import json
import unittest

import numpy as np

from shoumen.eval_landing import add_landing_metrics, landing_report


class LandingReportTests(unittest.TestCase):
    def test_boundaries_incomplete_episodes_and_resume(self):
        assignments = [("sidestep", "left", 13), ("dive", "right", 15), ("jump", "left", 12),
                       ("dive", "right", 15), ("dive", "left", 15), ("sidestep", "left", 13)]
        rows = [dict(batch=0, lane=i, skill=skill, side=side, key_step=key, trial=i + 1,
                     terminated=i >= 3, failure="fall" if i >= 3 else None)
                for i, (skill, side, key) in enumerate(assignments)]
        age = np.tile(np.arange(0, 52), (len(rows), 1))
        force = np.zeros_like(age, dtype=float)
        speed = np.zeros_like(force)
        for i, row in enumerate(rows):
            key = row["key_step"]
            force[i, key] = speed[i, 51] = 1000
            force[i, key + 1] = 10 + i
            speed[i, 50] = i + 1
        # Partial, no observed landing, and a valid window followed by a failure.
        force[3, 19:] = 1000
        invalid = np.zeros_like(age, dtype=bool)
        invalid[3, 18] = True
        force[3, 18] = np.nan
        trace = dict(length=np.array([52, 52, 52, 19, 16, 52]), grip_age=age, simulation_invalid=invalid,
                     landing_peak_force_n=force, landing_peak_down_speed_mps=speed,
                     landing_peak_braking_dv_mps=speed * .125)
        add_landing_metrics(rows, trace)
        self.assertEqual([row["landing_controls"] for row in rows], [37, 35, 38, 2, 0, 37])
        self.assertEqual([row["landing_peak_force_n"] for row in rows], [10, 11, 12, 13, None, 15])
        self.assertEqual([row["landing_peak_down_speed_mps"] for row in rows], [1, 2, 3, 0, None, 6])
        self.assertEqual([row["landing_complete"] for row in rows], [True, True, True, False, False, True])

        # A resumed report has only JSON batch rows, without raw trajectories.
        report = landing_report(json.loads(json.dumps(rows, allow_nan=False)),
                                dict(update=30000, seed=123, weights={}, soft_landing={"version": 1}))
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["overall"]["incomplete"], 2)
        self.assertEqual(len(report["episodes"]), 6)
        self.assertEqual(report["soft_landing"], {"version": 1})
        groups = {(g["skill"], g["side"]): g for g in report["table"]}
        self.assertEqual(groups["dive", "right"]["landing_peak_force_n"], dict(p50=11, p95=11))
        self.assertEqual(groups["dive", "right"]["landing_peak_braking_dv_mps"], dict(p50=.25, p95=.25))
        self.assertEqual(groups["dive", "left"]["landing_peak_force_n"], dict(p50=None, p95=None))
        self.assertEqual(groups["sidestep", "left"]["landing_peak_force_n"], dict(p50=12.5, p95=14.75))
