"""Check retained-ball evidence using synthetic CPU batches."""

import unittest

import torch

from shoumen.learning.planner_catch import (
    CATCH_MAX_RELATIVE_SPEED_MPS, CATCH_MIN_BILATERAL_TICKS, CATCH_STABLE_CONTROL_SAMPLES, catch_evidence,
)
from shoumen.soccer.shooting import BALL


class PlannerCatchTests(unittest.TestCase):
    def test_contact_and_pose_require_100_ms_on_both_clocks(self):
        self.assertEqual(CATCH_MIN_BILATERAL_TICKS, 50)
        self.assertEqual(CATCH_STABLE_CONTROL_SAMPLES, 5)

    def test_near_slow_upright_with_sustained_contacts_and_ball_in_play(self):
        count = 12
        ball = torch.tensor([0.4, -0.1, BALL.radius], dtype=torch.float64).repeat(count, 1)
        feet = ball[:, None, :] + torch.tensor([[0.0, 0.10, -0.045], [0.0, -0.10, -0.045]], dtype=ball.dtype)
        relative = torch.zeros_like(ball)
        together = torch.full((count,), CATCH_MIN_BILATERAL_TICKS)
        scored = torch.zeros(count, dtype=torch.bool)
        upright = torch.ones_like(scored)

        feet[1] = feet[1].flip(0)  # Mirrored, with both feet still on opposite sides.
        feet[2, 1, 1] = ball[2, 1] + 0.07  # Same lateral side.
        feet[3, 1, 2] += 0.18  # Opposite sides, but one foot far away vertically.
        relative[4, :] = torch.tensor([0.01, 0.0, CATCH_MAX_RELATIVE_SPEED_MPS], dtype=ball.dtype)
        together[5] -= 1
        together[6] = 0  # Single or sequential contacts; a reset also clears this count.
        scored[7] = True
        upright[8] = False
        shift = ball[9, 0] - BALL.radius + 0.01
        ball[9, 0] -= shift  # The centre stays in front and the sphere overlaps the goal plane.
        feet[9, :, 0] -= shift
        relative[10, 0] = CATCH_MAX_RELATIVE_SPEED_MPS
        feet[11] = ball[11] + torch.tensor([[0.10, 0.006, 0.], [0.10, -0.006, 0.]])

        hits = catch_evidence(feet, ball, relative, together, scored, upright)
        self.assertEqual(hits.tolist(), [True, True, False, False, False, False, False, False, False, False, True, False])

        together[0] = 0
        self.assertFalse(catch_evidence(feet, ball, relative, together, scored, upright)[0])


if __name__ == "__main__":
    unittest.main()
