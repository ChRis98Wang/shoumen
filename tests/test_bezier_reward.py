"""Check the T1 Bézier objective using pre-reset Torch transitions."""

import unittest

import torch

from shoumen.learning.bezier_reward import (
    ACTIVE, RECOVER, WAIT, BezierReward, apply_bezier_reward, bezier_distance_score,
)
from shoumen.timing import ACTION_STEPS, CONTROL_HZ, EPISODE_STEPS, KEY_STEPS


def transition(stages, errors=0.05, *, skills=1, imitation=0.8, smoothing=0.7, tracking=0.6,
               recovered=False, done=False, terminated=False, invalid=False, action_steps=None):
    def rows(values, dtype):
        return torch.as_tensor(values, dtype=dtype).expand(len(stages))

    result = dict(
        stage=rows(stages, torch.long), tracking_error_m=rows(errors, torch.float32),
        skill_id=rows(skills, torch.long), imitation=rows(imitation, torch.float32),
        smoothing=rows(smoothing, torch.float32), tracking=rows(tracking, torch.float32),
        recovered=rows(recovered, torch.bool), done=rows(done, torch.bool),
        terminated=rows(terminated, torch.bool), simulation_invalid=rows(invalid, torch.bool),
    )
    if action_steps is not None:
        result["action_step"] = rows(action_steps, torch.long)
    return result


class BezierRewardTest(unittest.TestCase):
    def test_distance_score_has_wide_tail_and_inclusive_precision(self):
        tolerance = torch.tensor(0.10)
        just_outside = torch.nextafter(tolerance, torch.tensor(torch.inf))
        errors = torch.tensor([0.00, 0.05, tolerance, just_outside, 0.15, 0.30, 0.45, 0.75], requires_grad=True)
        scores = bezier_distance_score(errors)
        self.assertTrue(torch.all(scores[:-1] > scores[1:]))
        self.assertEqual(scores[0].item(), 1)
        self.assertGreater(scores[-1].item(), 0.03)
        self.assertAlmostEqual((scores[2] - scores[3]).item(), 0.20, places=5)
        scores.sum().backward()
        self.assertTrue(torch.all(errors.grad[1:] < 0))
        torch.testing.assert_close(bezier_distance_score(torch.tensor([torch.nan, torch.inf, -0.01])),
                                   torch.zeros(3))

    def test_on_time_key_gains_for_all_three_skills(self):
        rewarder = BezierReward(6, "cpu")
        skills = [1, 1, 2, 2, 3, 3]
        key_and_late_steps = [key + late for key in KEY_STEPS[1:] for late in (0, 1)]
        total = torch.zeros(6)
        for step in range(1, ACTION_STEPS + 1):
            errors = [0.05 if step == hit_step else 0.25 for hit_step in key_and_late_steps]
            total += rewarder.step(**transition([ACTIVE] * 6, errors, skills=skills, action_steps=step))
        small, large = bezier_distance_score(torch.tensor([0.05, 0.25]))
        expected = (rewarder.config.key_bonus * (small - large)).expand(3)
        torch.testing.assert_close(total[::2] - total[1::2], expected)

        for _ in range(rewarder.config.stable_recovery_steps):
            recovery = rewarder.step(**transition([RECOVER] * 6, skills=skills, recovered=True))
        torch.testing.assert_close(recovery[::2], recovery[1::2])
        self.assertTrue((recovery > 0).all())

    def test_p4_and_whole_curve_gains_are_explicit(self):
        rewarder = BezierReward(3, "cpu")
        act = torch.zeros(3)
        for step in range(1, ACTION_STEPS + 1):
            errors = [0.05, 0.25 if step == 1 else 0.05, 0.25 if step == ACTION_STEPS else 0.05]
            final = rewarder.step(**transition([ACTIVE] * 3, errors, action_steps=step))
            act += final
        hit, miss = bezier_distance_score(torch.tensor([0.05, 0.25]))
        config = rewarder.config
        expected_all = config.whole_curve_bonus * (config.all_windows_hit_weight
                       + (1 - config.all_windows_hit_weight) * (hit - miss))
        torch.testing.assert_close(final[0] - final[1], expected_all)
        torch.testing.assert_close(act[1] - act[2], config.p4_bonus * (hit - miss))

    def test_recovery_preserves_incentive_for_key_hit_and_survival(self):
        rewarder = BezierReward(4, "cpu")
        totals = torch.zeros(4)
        for step in range(1, ACTION_STEPS + 1):
            errors = [0.05, 0.35 if step == KEY_STEPS[1] else 0.05, 0.05, 0.05]
            totals += rewarder.step(**transition([ACTIVE] * 4, errors))
        torch.testing.assert_close(totals[0].expand(2), totals[2:])

        recovery_total = torch.zeros(4)
        for window in range(1, 34):
            early_fall, last = window == 1, window == 33
            recovery = rewarder.step(**transition(
                [RECOVER] * 4, recovered=True, done=[last, last, early_fall, last],
                terminated=[False, False, early_fall, last],
            ))
            if rewarder.config.stable_recovery_steps + rewarder.config.recovery_reward_steps <= window < 33:
                torch.testing.assert_close(recovery, torch.zeros(4))
            recovery_total += recovery

        cfg = rewarder.config
        posture = 0.65 + 0.25 * 0.8 + 0.10 * 0.7
        cap = cfg.recovery_reward_steps * cfg.recovery_step_gain * posture
        expected_recovery = cap + cfg.first_recovery_bonus + cfg.final_recovery_bonus
        self.assertAlmostEqual(recovery_total[0].item(), expected_recovery, places=5)
        self.assertAlmostEqual((recovery_total[0] - recovery_total[3]).item(), cfg.final_recovery_bonus)
        self.assertEqual(recovery_total[2].item(), 0)
        torch.testing.assert_close(recovery_total[0], recovery_total[1])
        totals += recovery_total
        self.assertGreater(totals[0].item(), totals[1].item())
        self.assertGreater(totals[0].item(), totals[2].item())
        self.assertGreater(totals[0].item(), totals[3].item())

    def test_standing_requires_consecutive_verified_feedback(self):
        rewarder = BezierReward(1, "cpu")
        for _ in range(ACTION_STEPS):
            rewarder.step(**transition([ACTIVE], 0.0))

        standing_trace = [True] * 4 + [False] + [True] * 5 + [False] + [True] * 5
        rewards = torch.cat([
            rewarder.step(**transition([RECOVER], recovered=standing, imitation=1, smoothing=1))
            for standing in standing_trace
        ])
        torch.testing.assert_close(rewards, torch.tensor([0.] * 9 + [0.81] + [0.] * 5 + [0.06]))

    def test_unrecovered_improvement_uses_first_frame_and_lifetime_best(self):
        rewarder = BezierReward(3, "cpu")
        for step in range(1, ACTION_STEPS + 1):
            errors = [0.0, 0.35 if step == KEY_STEPS[1] else 0.0, 0.0]
            rewarder.step(**transition([ACTIVE] * 3, errors))

        recoveries = []
        for score in (0.2, 0.1, 0.4, 0.2, 0.4, 0.9, 0.8, 1.0, 1.0):
            scores = [score, score, 0.9]
            recoveries.append(rewarder.step(**transition([RECOVER] * 3, imitation=scores, tracking=scores)))
        rewards = torch.stack(recoveries)
        gain = rewarder.config.recovery_improvement_gain
        torch.testing.assert_close(rewards[:, 0], gain * torch.tensor([0, 0, 0.2, 0, 0, 0.5, 0, 0.1, 0]))
        self.assertGreater(rewards[:, 1].sum().item(), 0)
        torch.testing.assert_close(rewards[:, 1], rewards[:, 0])
        torch.testing.assert_close(rewards[:, 2], torch.zeros(len(recoveries)))

    def test_failed_or_invalid_recovery_cannot_collect_progress(self):
        rewarder = BezierReward(3, "cpu")
        for _ in range(ACTION_STEPS):
            rewarder.step(**transition([ACTIVE] * 3, 0.0))
        rewarder.step(**transition([RECOVER] * 3, imitation=0, tracking=0))

        rewards = rewarder.step(**transition([RECOVER] * 3, imitation=1, tracking=1,
                                             done=[True, True, False], terminated=[True, False, False],
                                             invalid=[False, True, False]))
        torch.testing.assert_close(rewards, torch.tensor([0, 0, rewarder.config.recovery_improvement_gain]))
        following = rewarder.step(**transition([RECOVER] * 3, imitation=1, tracking=1))
        torch.testing.assert_close(following, torch.zeros(3))

    def test_stationary_policy_loses_active_credit_but_can_still_stand(self):
        rewarder = BezierReward(3, "cpu")
        total = torch.zeros(3)
        first, end = CONTROL_HZ, CONTROL_HZ + ACTION_STEPS
        for frame in range(EPISODE_STEPS):
            stage = WAIT if frame < first else ACTIVE if frame < end else RECOVER
            stationary_error = 0.05 if frame in (first, end - 1) else 0.35
            total += rewarder.step(**transition(
                [stage, stage, WAIT], [0.05, stationary_error, 0.0], recovered=stage != ACTIVE,
                imitation=[0.7, 1, 1], smoothing=[0.6, 1, 1], tracking=[0.5, 1, 1], done=frame == EPISODE_STEPS - 1,
            ))
            if frame == end - 1:
                # The 3x preference concerns tracking. Recovery is now trained
                # equally for a miss and a hit, including a stationary miss.
                self.assertGreater(total[0].item(), 3 * total[1].item())
                active = total.clone()
        self.assertGreater(total[0], total[1])
        torch.testing.assert_close(total[1] - active[1], torch.tensor(3.0))
        self.assertGreater(total[0] - total[1], active[0] - active[1] - 0.2)
        self.assertEqual(total[2].item(), 0)

    def test_async_done_and_masked_reset_match_separate_lanes(self):
        batched = BezierReward(3, "cpu")
        independent = [BezierReward(1, "cpu") for _ in range(3)]
        for frame in range(40):
            if frame == 5:
                batched.reset(torch.tensor([True, False, False]))
                independent[0].reset()
            stage0 = ACTIVE if frame in (0, 1) or 6 <= frame < 6 + ACTION_STEPS else WAIT if frame < 6 else RECOVER
            stage1 = WAIT if frame < 3 else ACTIVE if frame < 3 + ACTION_STEPS else RECOVER
            stage2 = ACTIVE if frame < ACTION_STEPS else RECOVER
            fields = transition([stage0, stage1, stage2], [0.05, 0.08, 0.18], skills=[1, 2, 3],
                                recovered=True, done=[frame in (1, 39), frame == 32, frame == 39],
                                terminated=[frame == 1, False, False])
            actual = apply_bezier_reward(batched, **fields)
            expected = torch.cat([
                rewarder.step(**{key: value[index:index + 1] for key, value in fields.items()})
                for index, rewarder in enumerate(independent)
            ])
            torch.testing.assert_close(actual, expected)
            if frame in (33, 34, 35):
                self.assertEqual(actual[1].item(), 0)

    def test_early_failure_cannot_collect_p4_or_recovery(self):
        rewarder = BezierReward(2, "cpu")
        action_total = torch.zeros(2)
        for step in range(1, ACTION_STEPS + 1):
            action_total += rewarder.step(**transition(
                [ACTIVE if step <= 8 else RECOVER, ACTIVE], 0.0, recovered=True,
                done=[step == 8, False], terminated=[step == 8, False],
            ))
        self.assertGreater(action_total[1].item(), action_total[0].item())
        for _ in range(rewarder.config.stable_recovery_steps):
            recovery = rewarder.step(**transition([RECOVER, RECOVER], recovered=True))
        self.assertEqual(recovery[0].item(), 0)
        self.assertGreater(recovery[1].item(), 0)

    def test_nonfinite_and_invalid_trace_are_isolated(self):
        rewarder = BezierReward(3, "cpu")
        for step in range(1, ACTION_STEPS + 1):
            errors = [torch.nan, 0.05, 0.05] if step == KEY_STEPS[1] else 0.05
            rewards = rewarder.step(**transition([ACTIVE] * 3, errors, tracking=[0.6, torch.inf, 0.6]
                                                 if step == KEY_STEPS[1] else 0.6))
            self.assertTrue(torch.all(rewards.isfinite()))
            if step == KEY_STEPS[1]:
                torch.testing.assert_close(rewards[:2], torch.zeros(2))
                self.assertGreater(rewards[2].item(), 0)

        for _ in range(rewarder.config.stable_recovery_steps):
            recovery = rewarder.step(**transition([RECOVER] * 3, recovered=True))
        torch.testing.assert_close(recovery[:2], torch.zeros(2))
        self.assertGreater(recovery[2].item(), 0)
        invalid = rewarder.step(**transition([RECOVER] * 3, recovered=True, done=True, invalid=True))
        torch.testing.assert_close(invalid, torch.zeros(3))
        fresh = rewarder.step(**transition([ACTIVE] * 3))
        torch.testing.assert_close(fresh, fresh[0].expand(3))
        self.assertGreater(fresh[0].item(), 0)

    def test_explicit_mismatched_window_cannot_get_curve_completion(self):
        rewarder = BezierReward(2, "cpu")
        for step in range(1, ACTION_STEPS + 1):
            value = rewarder.step(**transition([ACTIVE, ACTIVE], action_steps=[step, step if step != 6 else 5]))
            if step == 6:
                self.assertEqual(value[1].item(), 0)
        self.assertGreater(value[0].item(), value[1].item())
        for _ in range(rewarder.config.stable_recovery_steps):
            recovery = rewarder.step(**transition([RECOVER, RECOVER], recovered=True))
        self.assertGreater(recovery[0].item(), 0)
        self.assertEqual(recovery[1].item(), 0)


if __name__ == "__main__":
    unittest.main()
