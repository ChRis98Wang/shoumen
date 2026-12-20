"""State, recovery and the physical command boundary of T1 at 50 Hz."""

from math import cos, radians
import unittest
from unittest.mock import patch

import torch

from shoumen.learning.bezier_reward import ACTIVE, RECOVER, WAIT
from shoumen.learning.grip_v2 import BASE, GRIP, GripRewardV2, posture_terms, score_window
from shoumen.learning.reward_profiles import (
    GRIP_V1,
    GRIP_V2,
    policy_observation_dim,
    reward_identity,
    verify_reward_identity,
)
from shoumen.sim.grip_v2 import PreparedGripEnv
from shoumen.timing import ACTION_STEPS, CONTROL_HZ, EPISODE_STEPS, KEY_STEPS


class GripTests(unittest.TestCase):
    def setUp(self):
        self.r = GripRewardV2(3, "cpu")
        self.skill = torch.tensor([1, 2, 3])
        self.z, self.o = torch.zeros(3), torch.ones(3)
        self.off, self.on = self.z.bool(), self.o.bool()

    def step(self, age, **kwargs):
        stage = WAIT if age <= 0 else ACTIVE if age <= ACTION_STEPS else RECOVER
        info = {
            "stage": torch.full_like(self.skill, stage),
            "grip_age": torch.full_like(self.skill, age),
            "tracking_error_m": self.z,
            "pair_gap_error_m": self.z,
            "pair_gap_actual_m": self.o * .25,
            "pair_gap_target_m": self.o * .25,
            "grip_front_slip_mps": self.z,
            "grip_torque_streak_ms": self.z,
            "grip_speed_streak_ms": self.z,
            "grip_steering": self.o,
            "pair_gap_misalignment_m": self.z,
            "pair_gap_signed_lateral_m": self.o,
            "grip_air": self.o,
            "grip_landing": self.o,
            "grip_stance": self.o,
            "grip_facing": self.on,
            "grip_joint_return": self.o,
            "grip_drive_saturation": self.z,
            "grip_drive_overspeed": self.z,
            "grip_support_duty": self.o,
            "grip_base_speed_xy": self.z,
            "grip_base_speed_z": self.z,
            "imitation": self.o,
            "smoothing": self.o,
            "tracking": self.o,
            "pair_gap_total": self.z,
            "failure": self.skill * 0,
            "recovered": self.on,
        }
        done = kwargs.pop("timeout", self.off)
        invalid = kwargs.pop("invalid", self.off)
        info.update(kwargs)
        return score_window(
            self.r, info, self.skill, info["failure"] != 0, done, invalid
        )

    def test_clock_and_per_skill_terms(self):
        self.assertEqual(CONTROL_HZ, 50)
        self.assertEqual((ACTION_STEPS, GRIP.preparation_steps, GRIP.opening_steps), (25, 10, 5))
        self.assertEqual(KEY_STEPS[1:], (13, 15, 12))
        self.assertEqual((GRIP.landing_steps, GRIP.steady_steps, GRIP.stable_tail_steps), (25, 100, 50))
        self.assertEqual(BASE.stable_recovery_steps, 5)
        self.assertTrue(self.step(0)[0].eq(0).all())
        opening = self.z.clone()
        for age in range(1, ACTION_STEPS + 1):
            _, terms = self.step(age)
            opening += terms["grip_opening_bonus"]
            self.assertEqual(
                terms["grip_opening_bonus"].gt(0).tolist(), [False, age <= 5, age <= 5]
            )
            self.assertEqual(
                terms["grip_air_bonus"].gt(0).tolist(), [False, False, age > KEY_STEPS[3]]
            )
            self.assertEqual(
                terms["grip_joint_key_bonus"].gt(0).tolist(),
                [age == key for key in KEY_STEPS[1:]],
            )
        torch.testing.assert_close(opening, torch.tensor([0., 1.8, 1.2]))
        landing = self.z.clone()
        for t in range(1, GRIP.landing_steps + GRIP.steady_steps + 3):
            _, terms = self.step(ACTION_STEPS + t)
            landing += terms["grip_landing_bonus"]
            ramp = min(t / 25, 1.)
            tail = min(max((t - 25) / 100, 0.), 1.)
            expected = ramp * ((1 - tail) * 1.2 + tail * 0.42) / CONTROL_HZ
            dense = terms["grip_stance_bonus"] + terms["grip_return_bonus"]
            torch.testing.assert_close(dense, self.o * expected)
            torch.testing.assert_close(terms["grip_hold_bonus"], self.o * tail * 0.24 / CONTROL_HZ)
        torch.testing.assert_close(landing, torch.tensor([1.2, 2.4, 3.9]))

    def test_drive_cost_counts_only_executed_actions_and_is_bounded(self):
        stress = dict(grip_drive_saturation=self.o, grip_drive_overspeed=self.o)
        self.assertTrue(self.step(-GRIP.preparation_steps, **stress)[0].eq(0).all())
        for age in range(1 - GRIP.preparation_steps, 1):
            reward, _ = self.step(age, **stress)
            torch.testing.assert_close(reward, -self.o * GRIP.drive_move_cost)
        for age in range(1, ACTION_STEPS + 1):
            reward, terms = self.step(age, **stress)
            for key in ("grip_saturation_penalty", "grip_overspeed_penalty"):
                expected = -0.5 * (GRIP.drive_move_cost + GRIP.drive_cost_fraction * BASE.active_step_gain)
                torch.testing.assert_close(terms[key], expected * self.o)
            self.assertTrue(reward.gt(0).all())

        # One clip within a single 500 Hz window also receives a cost.
        reward, terms = self.step(
            ACTION_STEPS + 1,
            grip_drive_saturation=torch.tensor([0., 1 / 120, 1.]),
            grip_drive_overspeed=torch.tensor([1., 1 / 120, 0.]),
        )
        self.assertTrue(reward.gt(0).all())
        self.assertEqual(terms["grip_saturation_penalty"].lt(0).tolist(), [False, True, True])
        self.assertEqual(terms["grip_overspeed_penalty"].lt(0).tolist(), [True, True, False])

        # Maximum cost paid independently of earned rewards, across all 10 s.
        moving_steps = GRIP.preparation_steps + ACTION_STEPS
        floor = moving_steps * GRIP.drive_move_cost + (EPISODE_STEPS - moving_steps) * GRIP.drive_recovery_cost
        self.assertLess(floor, min(GRIP.fall_cost, GRIP.lost_track_cost, GRIP.self_contact_cost))
        self.assertLess(GRIP.drive_cost_fraction + GRIP.support_cost_fraction
                        + GRIP.speed_xy_cost_fraction + GRIP.speed_z_cost_fraction, 1)

    def test_support_and_motion_costs_ramp_after_the_intercept(self):
        moving = dict(
            grip_support_duty=torch.tensor([1., 0.5, 0.]),
            grip_base_speed_xy=torch.tensor([0., GRIP.ready_speed_xy_mps, 10.]),
            grip_base_speed_z=torch.tensor([0., GRIP.ready_speed_z_mps, -GRIP.ready_speed_z_mps]),
        )
        for age in range(1 - GRIP.preparation_steps, ACTION_STEPS + 1):
            _, terms = self.step(age, **moving)
            for key in ("grip_support_penalty", "grip_speed_xy_penalty", "grip_speed_z_penalty"):
                self.assertTrue(terms[key].eq(0).all())
        for t in range(1, GRIP.landing_steps + 3):
            _, terms = self.step(ACTION_STEPS + t, recovered=self.off, **moving)
            budget = (terms["grip_stance_bonus"] + terms["grip_return_bonus"]
                      + terms["grip_landing_bonus"] * GRIP.landing_settle_fraction * min(t/GRIP.landing_steps, 1.))
            torch.testing.assert_close(
                terms["grip_support_penalty"], -GRIP.support_cost_fraction * budget * torch.tensor([0., .5, 1.])
            )
            torch.testing.assert_close(
                terms["grip_speed_xy_penalty"][:2], -GRIP.speed_xy_cost_fraction * budget[:2] * torch.tensor([0., .5])
            )
            torch.testing.assert_close(
                terms["grip_speed_z_penalty"], -GRIP.speed_z_cost_fraction * budget * torch.tensor([0., .5, .5])
            )

    def test_intercept_then_ready_is_one_time_and_requires_both_hits(self):
        for age in range(1, ACTION_STEPS + 1):
            self.step(age, tracking_error_m=torch.tensor([0., .11, 0.]),
                      pair_gap_error_m=torch.tensor([0., 0., .04]))
        for i in range(1, 2 * CONTROL_HZ + 2):
            _, terms = self.step(ACTION_STEPS + i, recovered=self.off if i == CONTROL_HZ + 1 else self.on)
            expected = torch.tensor([GRIP.intercept_ready_bonus, 0., 0.]) if i == CONTROL_HZ else self.z
            torch.testing.assert_close(terms["grip_intercept_ready_bonus"], expected)
            if i == CONTROL_HZ:
                self.assertTrue((terms["grip_ready_bonus"] > 0).all())

    def test_ready_bonus_requires_continuous_quiet_support_and_resets_per_lane(self):
        for age in range(1, ACTION_STEPS + 1):
            self.step(age)
        for t in range(1, CONTROL_HZ + 2):
            _, terms = self.step(ACTION_STEPS + t)
            expected = max(0, min(1, (t - 4) / 46))
            torch.testing.assert_close(terms["grip_ready_bonus"], self.o * expected * GRIP.ready_gain)
        self.r.reset(torch.tensor([False, True, False]))
        _, terms = self.step(ACTION_STEPS + 52, grip_drive_saturation=torch.tensor([0., 0., 1 / 120]))
        torch.testing.assert_close(terms["grip_ready_bonus"], torch.tensor([GRIP.ready_gain, 0., 0.]))
        for t in range(1, 6):
            _, terms = self.step(ACTION_STEPS + 52 + t)
            self.assertEqual(terms["grip_ready_bonus"].gt(0).tolist(), [True, False, t == 5])

    def test_ready_bonus_is_stricter_than_existing_acceptance(self):
        for age in range(1, ACTION_STEPS + 1):
            self.step(age)
        for t in range(1, CONTROL_HZ + 1):
            # All lanes meet legacy recovery and facing criteria at every
            # sampled step but only one sustains readiness for all 50.
            _, terms = self.step(
                ACTION_STEPS + t, timeout=self.on if t == CONTROL_HZ else self.off,
                grip_support_duty=torch.tensor([.8, .7, 1.]),
                grip_base_speed_xy=torch.tensor([.20, 0., .21 if t < 20 else 0.]),
                grip_base_speed_z=torch.tensor([-.15, 0., -.16 if 20 <= t < 40 else 0.]),
                grip_drive_overspeed=torch.tensor([0., 0., 1 / 120 if t >= 40 else 0.]),
            )
            if t >= 5:
                self.assertEqual(terms["grip_ready_bonus"].gt(0).tolist(), [True, False, False])
        torch.testing.assert_close(terms["grip_tail_bonus"], self.o * GRIP.stable_tail_bonus)
        torch.testing.assert_close(terms["grip_heading_bonus"], self.o * GRIP.heading_tail_bonus)
        self.assertTrue(self.step(ACTION_STEPS + 1)[1]["grip_ready_bonus"].eq(0).all())

    def test_new_terms_ignore_failures_and_invalid_samples(self):
        for age in range(1, ACTION_STEPS + 6):
            self.step(age)
        reward, terms = self.step(
            ACTION_STEPS + 6, grip_drive_saturation=torch.tensor([1., 1., float("nan")]),
            grip_support_duty=self.z, grip_base_speed_xy=self.o, grip_base_speed_z=self.o,
            failure=self.skill, invalid=torch.tensor([False, False, True]),
        )
        torch.testing.assert_close(reward, torch.tensor([-GRIP.fall_cost, -GRIP.self_contact_cost, 0.]))
        for name in ("grip_saturation_penalty", "grip_support_penalty", "grip_speed_xy_penalty",
                     "grip_speed_z_penalty", "grip_ready_bonus"):
            torch.testing.assert_close(terms[name], self.z)

    def test_dense_recovery_distinguishes_other_joints_and_missing_support(self):
        # All three rows fail on the same joint. Row 1 also has eleven
        # displaced joints. Row 2 is supported on only two legs.
        errors = torch.zeros(3, 12)
        errors[:, 0] = 0.5
        errors[1] = 0.5
        loads = torch.ones(3, 4, dtype=torch.bool)
        loads[2, 2:] = False
        pose = posture_terms(
            skill=self.skill, rpy_delta=torch.zeros(3, 3), height_error=self.z,
            reference=torch.zeros(3, 4), omega=torch.zeros(3, 3),
            joint_error=errors, loaded=loads,
        )
        torch.testing.assert_close(pose["grip_joint_worst"], 0.2 * self.o)
        torch.testing.assert_close(pose["grip_joint_mean"], torch.tensor([11.2 / 12, 0.2, 11.2 / 12]))
        torch.testing.assert_close(pose["grip_support"], torch.tensor([1., 1., 0.5]))
        for age in range(1, ACTION_STEPS + 1):
            self.step(age)
        for t in range(1, 201):
            reward, terms = self.step(ACTION_STEPS + t, recovered=self.off, **pose)
            self.assertTrue(terms["grip_hold_bonus"].eq(0).all())
            self.assertTrue(terms["grip_return_bonus"].gt(0).all())
            if t > GRIP.landing_steps:
                self.assertGreater(reward[0], reward[1])
                self.assertGreater(reward[0], reward[2])
            if t == 125:
                before = reward.clone()
            if t > 125:
                torch.testing.assert_close(reward, before)

    def test_joint_and_stance_quality_are_separate_from_stability_gates(self):
        def measure(**changes):
            fields = dict(
                skill=self.skill, rpy_delta=torch.zeros(3, 3), height_error=self.z,
                reference=torch.zeros(3, 4), omega=torch.zeros(3, 3),
                joint_error=torch.zeros(3, 12, requires_grad=True), loaded=torch.ones(3, 4),
                joint_velocity=torch.zeros(3, 12), target_delta=torch.zeros(3, 12),
                up_z=self.o,
            )
            return posture_terms(**(fields | changes))

        baseline = measure()
        torch.testing.assert_close(baseline["grip_stance"], self.o)
        for arg, value, score in (
            ("up_z", self.o * cos(radians(12)), "grip_upright"),
            ("height_error", self.o * -0.055, "grip_height"),
            ("omega", torch.tensor([[0., 1.5, 0.]] * 3), "grip_angular_still"),
            ("joint_velocity", torch.full((3, 12), 2.), "grip_joint_still"),
            ("target_delta", torch.full((3, 12), -2.5 / CONTROL_HZ), "grip_target_still"),
        ):
            with self.subTest(channel=arg):
                pose = measure(**{arg: value})
                torch.testing.assert_close(pose[score], self.o * 0.5)
                self.assertTrue((pose["grip_stance"] < baseline["grip_stance"]).all())
                self.assertTrue(all(not v.requires_grad for v in pose.values()))
                self.assertTrue(all(v.shape == (3,) for v in pose.values()))

    def test_stand_and_heading_have_distinct_one_second_bonuses(self):
        for age in range(1, ACTION_STEPS + 1):
            self.step(age, tracking_error_m=self.o * 0.20)
        for t in range(1, CONTROL_HZ + 1):
            # All missed the key. One lane has just 49 valid stand samples,
            # another is stable for all 50 samples but facing away.
            _, terms = self.step(
                ACTION_STEPS + t,
                recovered=torch.tensor([True, t > 1, True]),
                grip_facing=torch.tensor([True, True, False]),
                timeout=self.on if t == CONTROL_HZ else self.off,
            )
            if t < CONTROL_HZ:
                self.assertTrue(terms["grip_tail_bonus"].eq(0).all())
        torch.testing.assert_close(terms["grip_tail_bonus"], torch.tensor([0.5, 0., 0.5]))
        torch.testing.assert_close(terms["grip_heading_bonus"], torch.tensor([0.75, 0., 0.]))
        self.assertTrue(self.step(ACTION_STEPS + 1)[0].eq(0).all())

    def test_missed_key_retains_late_joint_and_hold_reward_until_timeout(self):
        for age in range(1, ACTION_STEPS + 1):
            self.step(age, tracking_error_m=self.o * 0.20)
        end = EPISODE_STEPS - CONTROL_HZ
        # Two unverified poses, followed by a verified lane facing away.
        pose = posture_terms(
            skill=self.skill, rpy_delta=torch.tensor([[0., 0., 3.1]] * 3),
            height_error=self.z, reference=torch.zeros(3, 4), omega=torch.zeros(3, 3),
            joint_error=torch.tensor([0.8, 0.26, 0.1])[:, None].expand(-1, 12),
            loaded=torch.ones(3, 4),
        )
        for age in range(ACTION_STEPS + 1, end + 1):
            reward, terms = self.step(
                age, recovered=torch.tensor([False, False, True]),
                timeout=self.on if age == end else self.off, **pose,
            )
            if age > ACTION_STEPS + GRIP.landing_steps + GRIP.steady_steps:
                self.assertTrue((reward > 0).all())
                self.assertLess(reward[0], reward[1])
                self.assertLess(reward[1], reward[2])
                torch.testing.assert_close(
                    terms["grip_hold_bonus"], torch.tensor([0., 0., GRIP.late_hold_gain])
                )

    def test_slip_and_steering_wait_for_each_key_and_ignore_unloaded_feet(self):
        for t in range(1, ACTION_STEPS + GRIP.landing_steps + 2):
            _, terms = self.step(t, grip_front_slip_mps=self.o * GRIP.slip_scale_mps, grip_steering=self.z)
            after_key = t > torch.tensor(KEY_STEPS[1:])
            slip_window = after_key & (t <= ACTION_STEPS + GRIP.landing_steps)
            torch.testing.assert_close(terms["grip_slip_penalty"], -GRIP.slip_cost * 0.5 * slip_window)
            torch.testing.assert_close(terms["grip_steering_penalty"] < 0, after_key)
        self.r.reset()
        for t in range(1, ACTION_STEPS + 2):
            _, terms = self.step(t)
            self.assertFalse(terms["grip_slip_penalty"].any())

    def test_signed_gap_cost_preserves_stated_target_and_closure_window(self):
        for sign in (-1., 1.):
            self.r.reset()
            for age in range(1, ACTION_STEPS + 1):
                _, terms = self.step(age, pair_gap_actual_m=self.o * (.25 + sign * .05))
                expected = [False, sign > 0 and abs(age-15) <= 2, sign < 0 and abs(age-12) <= 2]
                self.assertEqual(terms["grip_gap_bias_penalty"].lt(0).tolist(), expected)

    def test_streak_cost_respects_grace_period_cap_and_invalid_rows(self):
        _, terms = self.step(1, grip_torque_streak_ms=torch.tensor([4., 20., 12.]),
                             grip_speed_streak_ms=torch.tensor([2., 0., 60.]))
        torch.testing.assert_close(terms["grip_streak_penalty"],
                                   -GRIP.streak_cost_fraction * BASE.active_step_gain * torch.tensor([0., 1., 1.]))
        reward, terms = self.step(2, invalid=self.on, grip_speed_streak_ms=self.o * float("nan"))
        self.assertFalse(reward.any())
        self.assertFalse(terms["grip_streak_penalty"].any())

    def test_heading_mirrors_and_prefers_braking_towards_reset(self):
        def measure(yaw, rate):
            return posture_terms(
                skill=self.skill, rpy_delta=torch.stack([self.z, self.z, yaw], 1),
                height_error=self.z, reference=torch.zeros(3, 4), omega=torch.stack([self.z, self.z, rate], 1),
                joint_error=torch.zeros(3, 12), loaded=torch.ones(3, 4),
            )
        terms = measure(torch.tensor([.8, -.8, .8]), torch.tensor([-1., 1., 1.]))
        steering = terms["grip_steering"]
        self.assertAlmostEqual(steering[0].item(), steering[1].item())
        self.assertGreater(steering[0], steering[2])
        terms = measure(self.o * radians(360), self.z)
        torch.testing.assert_close(terms["grip_steering"], self.o)
        self.assertTrue(terms["grip_facing"].all())

    def test_invalid_and_partial_reset(self):
        for age in range(1, ACTION_STEPS + 1):
            self.step(
                age,
                tracking_error_m=torch.tensor([0.11 if age == KEY_STEPS[1] else 0.01, 0.01, 0.01]),
                invalid=torch.tensor([False, age == 11, False]),
            )
        for t in range(1, 7):
            reward, _ = self.step(ACTION_STEPS + t)
            self.assertEqual(reward.gt(0).tolist(), [True, False, True])
        r, _ = self.step(
            ACTION_STEPS + 7, failure=self.skill, invalid=torch.tensor([False, False, True])
        )
        torch.testing.assert_close(
            r, torch.tensor([-GRIP.fall_cost, -GRIP.self_contact_cost, 0.0])
        )
        self.assertTrue(self.step(ACTION_STEPS + 1)[0].eq(0).all())
        self.step(0)
        for age in range(1, ACTION_STEPS + 1):
            self.step(age)
        self.r.reset(torch.tensor([True, False, False]))
        self.assertEqual(self.step(ACTION_STEPS + 1)[0].gt(0).tolist(), [False, True, True])

    def test_landing_faces_forward_and_matches_reference(self):
        pitch = torch.tensor([-0.7, -0.7, -0.7])
        rpy = torch.stack([self.z, pitch, torch.tensor([0.0, 3.1, 0.0])], 1)
        terms = posture_terms(
            skill=self.skill,
            rpy_delta=rpy,
            height_error=self.z,
            reference=torch.stack([self.z, self.z, pitch, self.z], 1),
            omega=torch.zeros(3, 3),
            joint_error=torch.zeros(3, 12),
            loaded=torch.ones(3, 4),
        )
        self.assertAlmostEqual(terms["grip_air"][2].item(), 1.0)
        self.assertLess(terms["grip_stance"][1], terms["grip_stance"][0])
        self.assertEqual(terms["grip_facing"].tolist(), [True, False, True])

    def test_handoff_only_runs_last_preparation_steps(self):
        start = torch.tensor([12, 12, 12])
        frame = start - GRIP.preparation_steps + torch.tensor([-1, 0, 1])
        task = PreparedGripEnv.__new__(PreparedGripEnv)
        task._start, task._frame = start, frame
        task.skill_ids = self.skill
        with patch(
            "shoumen.sim.grip_task.T1GripGPUEnv.begin_control", side_effect=lambda a: a
        ):
            a = torch.ones(3, 12)
            result = task.begin_control(a)
        self.assertEqual(result.sum(1).tolist(), [0.0, 12.0, 12.0])
        self.assertTrue(a.eq(1).all())

    def test_scratch_profile_and_fingerprint(self):
        v1 = reward_identity(GRIP_V1)
        parent = dict(
            **v1,
            updates=13000,
            source="frozen",
            manifest_sha256="c" * 64,
            checkpoint_sha256={"jump.pt": "f" * 64},
        )
        v2 = reward_identity(GRIP_V2)
        self.assertEqual(v2["reward_profile"], "50hz")
        self.assertNotIn("reward_migration", v2)
        with self.assertRaises(ValueError):
            reward_identity(GRIP_V2, parent)
        self.assertEqual(policy_observation_dim(v2), 438)
        self.assertNotEqual(v2["reward_profile_sha256"], v1["reward_profile_sha256"])
        with self.assertRaises(ValueError):
            verify_reward_identity(v1, v2, "parent")
        with self.assertRaises(ValueError):
            reward_identity(GRIP_V2, dict(parent, reward_profile="paper_v1"))
