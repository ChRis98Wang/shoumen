"""Catch v2 uses causal observations, latched contacts and a single physical attempt."""

import unittest
from types import SimpleNamespace

import torch

from shoumen.learning.planner import LAST_SKILL, SKILLS, make_policy
from shoumen.learning.shot_reward import (
    CATCH,
    CATCH_V2,
    SHOT_V1,
    ShotReward,
    catch_identity,
)
from shoumen.planner_run import _verify_identity


class ShotTests(unittest.TestCase):
    def test_no_desired_point_or_command_credit(self):
        from shoumen.learning.shot_reward import measured_paper_reward

        paper = SimpleNamespace(in_range=torch.tensor([True, False]), stopped=torch.tensor([False, True]),
                                toe_distance=torch.tensor([.25, 1.]))
        torch.testing.assert_close(measured_paper_reward(paper), torch.tensor([.15, 0.]))

    def setUp(self):
        self.shots = ShotReward(3, "cpu")
        self.yes = torch.ones(3, dtype=torch.bool)
        self.no = ~self.yes

    def score(self, **kw):
        args = {
            "feet": torch.tensor([[[0.0, 0.11, 0.0], [0.0, -0.11, 0.0]]]).repeat(
                3, 1, 1
            ),
            "ball": torch.zeros(3, 3),
            "committed": self.yes,
            "front_tick": torch.full((3, 2), 3),
            "bilateral_ticks": torch.full((3,), 50),
            "first_hold": self.no,
            "scored": self.no,
            "fell": self.no,
            "valid": self.yes,
            "paper": torch.zeros(3),
        }
        args.update(kw)
        return self.shots.step(**args)

    def test_progress_pays_once_and_survives_only_own_shot(self):
        first = self.score()
        self.assertTrue(first.gt(1).all())
        self.assertTrue(self.score().eq(0).all())
        self.shots.reset(torch.tensor([0]))
        r = self.score()
        torch.testing.assert_close(r, torch.tensor([first[0], 0.0, 0.0]))
        gain = self.score(bilateral_ticks=torch.full((3,), 300), first_hold=self.yes)
        torch.testing.assert_close(
            gain, torch.full((3,), CATCH.hold_gain + CATCH.bilateral_gain * 0.5)
        )

    def test_invalid_goal_fall_and_idle(self):
        r = self.score(
            valid=torch.tensor([False, True, True]),
            scored=torch.tensor([False, True, False]),
            fell=torch.tensor([False, False, True]),
        )
        self.assertTrue(r.eq(0).all())
        self.assertTrue(self.score(committed=self.no).eq(0).all())
        self.assertTrue(self.score().le(CATCH.approach_gain).all())
        cost = self.shots.outcome(self.yes, torch.tensor([True, False, False]))
        self.assertGreater(cost[0].item(), cost[1].item())
        self.assertTrue(self.shots.terminal(self.yes, self.no).eq(0).all())

    def test_no_commit_before_two_exposures_or_after_lock(self):
        obs = torch.zeros(4, 205)
        obs[:3, LAST_SKILL] = 1.0
        obs[1:, 3] = 1.0
        obs[2:, 3 + 31 * 3] = 1.0
        obs[3, LAST_SKILL + 2] = 1.0
        policy = make_policy(SKILLS["all"], catch=True)
        allowed = policy._available_skills(obs)
        self.assertEqual(allowed.sum(1).tolist(), [1, 1, 4, 1])
        action, old, _, latent = policy.act_with_latent(obs)
        self.assertTrue(action[[0, 1, 3]].eq(0).all())
        logp, entropy, value = policy.evaluate_actions(obs, action, latent)
        torch.testing.assert_close(old, logp)
        (logp + entropy + value).sum().backward()
        self.assertTrue(
            all(
                p.grad is not None and p.grad.isfinite().all()
                for p in policy.parameters()
            )
        )

    def test_profile_mismatch_is_bidirectional(self):
        high = catch_identity()
        self.assertEqual(high["planner_reward"], CATCH_V2)
        for old in ({}, {"planner_reward": SHOT_V1}):
            for a, b in ((old, high), (high, old)):
                with self.assertRaisesRegex(ValueError, "planner_reward"):
                    _verify_identity(a, b)
