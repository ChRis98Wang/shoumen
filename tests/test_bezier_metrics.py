"""Exercise tolerance, phase selection and interrupted actions without physics."""

import math
import unittest

from shoumen.learning.bezier_metrics import summarize_bezier_attainment


def trial(side, measured, **fields):
    return {
        "side": side, "expected_skill_steps": 15, "measured_skill_steps": measured, **fields,
    }


def evaluation(**skills):
    return {"skills": {skill: {"status": "evaluated", "episodes": episodes} for skill, episodes in skills.items()}}


class BezierAttainmentTest(unittest.TestCase):
    def assert_metric(self, group, metric, hits, denominator, status="exact"):
        self.assertEqual(group[metric], {
            "hits": hits, "denominator": denominator, "rate": hits / denominator if hits is not None else None,
            "status": status,
        })

    def test_video_interception_endpoints_and_missing_frames(self):
        miss = math.nextafter(0.10, math.inf)
        sidestep = [miss] * 15
        sidestep[7] = sidestep[14] = 0.10
        result = summarize_bezier_attainment(evaluation(
            sidestep=[trial("left", 15, tracking_errors_m=sidestep),
                      trial("right", 7, tracking_errors_m=[0.10] * 7)],
            dive=[trial("left", 9, tracking_errors_m=[miss] * 8 + [0.10]),
                  trial("right", 15, tracking_errors_m=[0.10] * 15)],
            jump=[trial("left", 15, tracking_errors_m=[miss] * 6 + [0.10] + [miss] * 8),
                  trial("right", 0, tracking_errors_m=[])],
        ) | {"imitation_mode": "video_v1"})

        self.assertEqual(result["tolerance_m"], 0.10)
        self.assertEqual(result["skill_steps"], 15)
        for skill, (event, phase, step) in {
            "sidestep": ("sweep_lead_toe", 0.51, 8),
            "dive": ("block_low_with_both_front_toes", 0.63, 9),
            "jump": ("intercept_high_with_both_front_toes", 0.49, 7),
        }.items():
            self.assertEqual(result["interception_windows"][skill], {
                "event": event, "event_phase": phase, "step": step, "window_end_phase": step / 15,
            })
        total = result["overall"]
        self.assertEqual(total["measured_skill_steps"], 61)
        self.assertEqual(total["traced_episodes"], 6)
        self.assert_metric(total, "step_hits", 26, 90)
        self.assert_metric(total, "interception_step_hits", 4, 6)
        self.assert_metric(total, "p4_step_hits", 2, 6)
        self.assert_metric(total, "all_steps_hits", 1, 6)
        self.assert_metric(result["by_skill"]["sidestep"], "step_hits", 9, 30)
        sidestep_right = result["by_skill_side"]["sidestep"]["right"]
        self.assert_metric(sidestep_right, "step_hits", 7, 15)
        self.assert_metric(sidestep_right, "interception_step_hits", 0, 1)
        self.assert_metric(sidestep_right, "p4_step_hits", 0, 1)

    def test_historical_maximum_and_genuinely_unobserved_windows(self):
        report = evaluation(sidestep=[
            trial("left", 15, tracking_error_max_m=0.10, tracking_error_mean_m=0.10),
            trial("left", 15, tracking_error_max_m=0.11),
            trial("right", 7, tracking_error_max_m=0.01),
        ])
        result = summarize_bezier_attainment(report)
        self.assertEqual(result["imitation_mode"], "legacy")
        self.assertEqual(result["interception_windows"], {})
        total = result["overall"]
        self.assert_metric(total, "step_hits", None, 45, "needs_replay")
        self.assert_metric(total, "interception_step_hits", None, 0, "not_applicable")
        self.assert_metric(total, "p4_step_hits", None, 3, "needs_replay")
        self.assert_metric(total, "all_steps_hits", 1, 3)

        video = summarize_bezier_attainment(report | {"imitation_mode": "video_v1"})
        left, right = (video["by_skill_side"]["sidestep"][side] for side in ("left", "right"))
        self.assert_metric(left, "interception_step_hits", None, 2, "needs_replay")
        self.assert_metric(right, "interception_step_hits", 0, 1)
        self.assert_metric(right, "p4_step_hits", 0, 1)

    def test_mean_alone_cannot_resolve_full_action(self):
        result = summarize_bezier_attainment(evaluation(
            jump=[trial("left", 15, tracking_error_mean_m=0.01)],
        ))
        self.assert_metric(result["overall"], "all_steps_hits", None, 1, "needs_replay")

    def test_rejects_inconsistent_episode_trace(self):
        with self.assertRaisesRegex(ValueError, "one finite nonnegative error"):
            summarize_bezier_attainment(evaluation(jump=[trial("left", 15, tracking_errors_m=[0.10] * 14)]))


if __name__ == "__main__":
    unittest.main()
