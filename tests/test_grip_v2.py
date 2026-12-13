"""State, credit gates and the physical command boundary of T1 grip_v2."""

import unittest
from unittest.mock import patch

import torch

from shoumen.learning.bezier_reward import ACTIVE, RECOVER, WAIT
from shoumen.learning.grip_v2 import GRIP, GripRewardV2, posture_terms, score_window
from shoumen.learning.reward_profiles import (
    GRIP_V1,
    GRIP_V2,
    policy_observation_dim,
    reward_identity,
    verify_reward_identity,
)
from shoumen.sim.grip_v2 import PreparedGripEnv


class GripTests(unittest.TestCase):
    def setUp(self):
        self.r = GripRewardV2(3, "cpu")
        self.skill = torch.tensor([1, 2, 3])
        self.z, self.o = torch.zeros(3), torch.ones(3)
        self.off, self.on = self.z.bool(), self.o.bool()

    def step(self, age, **kwargs):
        stage = WAIT if age <= 0 else ACTIVE if age <= 15 else RECOVER
        info = {
            "stage": torch.full_like(self.skill, stage),
            "grip_age": torch.full_like(self.skill, age),
            "tracking_error_m": self.z,
            "pair_gap_error_m": self.z,
            "pair_gap_misalignment_m": self.z,
            "pair_gap_signed_lateral_m": self.o,
            "grip_air": self.o,
            "grip_landing": self.o,
            "grip_stance": self.o,
            "grip_facing": self.on,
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

    def test_gate_and_per_skill_terms(self):
        self.assertTrue(self.step(0)[0].eq(0).all())
        for age in range(1, 16):
            _, terms = self.step(age)
            if age == 1:
                self.assertEqual(
                    terms["grip_opening_bonus"].gt(0).tolist(), [False, True, True]
                )
            self.assertEqual(
                terms["grip_air_bonus"].gt(0).tolist(), [False, False, age > 7]
            )
            self.assertEqual(
                terms["grip_joint_key_bonus"].gt(0).tolist(),
                [age == 8, age == 9, age == 7],
            )
        _, terms = self.step(16)
        torch.testing.assert_close(
            terms["grip_landing_bonus"], torch.tensor([0.08, 0.16, 0.26])
        )
        for age in range(17, 46):
            self.step(age, grip_facing=torch.tensor([True, True, False]))
        _, terms = self.step(46, timeout=self.on)
        self.assertEqual(terms["grip_tail_bonus"].gt(0).tolist(), [True, True, False])
        self.assertTrue(self.step(16)[0].eq(0).all())

    def test_missed_key_invalid_and_partial_reset(self):
        for age in range(1, 16):
            self.step(
                age,
                tracking_error_m=torch.tensor([0.11 if age == 8 else 0.01, 0.01, 0.01]),
                invalid=torch.tensor([False, age == 11, False]),
            )
        for age in range(16, 22):
            reward, _ = self.step(age)
            self.assertEqual(reward.gt(0).tolist(), [False, False, True])
        r, _ = self.step(
            22, failure=self.skill, invalid=torch.tensor([False, False, True])
        )
        torch.testing.assert_close(
            r, torch.tensor([-GRIP.fall_cost, -GRIP.self_contact_cost, 0.0])
        )
        self.assertTrue(self.step(16)[0].eq(0).all())
        self.step(0)
        for age in range(1, 16):
            self.step(age)
        self.r.reset(torch.tensor([True, False, False]))
        self.assertEqual(self.step(16)[0].gt(0).tolist(), [False, True, True])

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
        with patch(
            "shoumen.sim.grip_task.T1GripGPUEnv.begin_control", side_effect=lambda a: a
        ):
            a = torch.ones(3, 12)
            result = task.begin_control(a)
        self.assertEqual(result.sum(1).tolist(), [0.0, 12.0, 12.0])
        self.assertTrue(a.eq(1).all())

    def test_parent_and_fingerprint(self):
        v1 = reward_identity(GRIP_V1)
        parent = dict(
            **v1,
            updates=13000,
            source="frozen",
            manifest_sha256="c" * 64,
            checkpoint_sha256={"jump.pt": "f" * 64},
        )
        v2 = reward_identity(GRIP_V2, parent)
        self.assertEqual(policy_observation_dim(v2), 438)
        self.assertNotEqual(v2["reward_profile_sha256"], v1["reward_profile_sha256"])
        with self.assertRaises(ValueError):
            verify_reward_identity(v1, v2, "parent")
        with self.assertRaises(ValueError):
            reward_identity(GRIP_V2, dict(parent, reward_profile="paper_v1"))
