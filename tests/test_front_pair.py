"""Regression checks for the midpoint and independent front-toe gap protocol."""

import unittest

import torch

from shoumen.learning.bezier_reward import ACTION_STEPS, KEY_STEPS
from shoumen.learning.front_pair import (
    GAP_DEFAULT_M, GAP_MAX_M, GAP_MIN_M, GAP_OBS_DIM, GAP_OPEN_M, GAP_STANDING_M,
    decode_gap, decode_midpoint_curves, front_pair_reward, gap_target_for_phase,
)
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, STAND
from shoumen.learning.imitation import VIDEO_V1
from shoumen.perception.relative_memory import front_toes
from shoumen.sim.gpu_physics import T1GPUFeedback, T1GPUStep
from shoumen.sim.grip_task import T1GripGPUEnv
from test_gpu_task import _TestPhysics


class _GripPhysics(_TestPhysics):
    def step(self, target, substeps):
        window = super().step(target, substeps)
        return T1GPUStep(T1GPUFeedback(**vars(window.feedback)), window.torque, window.loaded,
                         window.collision, window.airborne)


class FrontPairTests(unittest.TestCase):
    def test_schedules_and_metric_command(self):
        torch.testing.assert_close(decode_gap(torch.tensor([-1.0, 1.0])), torch.tensor([GAP_MIN_M, GAP_MAX_M]))
        for skill in (SIDESTEP, DIVE, JUMP):
            key = KEY_STEPS[skill]
            self.assertAlmostEqual(gap_target_for_phase(skill, 0, GAP_DEFAULT_M), GAP_STANDING_M)
            for step in (key - 8, key - 5):
                self.assertAlmostEqual(gap_target_for_phase(skill, step / ACTION_STEPS, GAP_DEFAULT_M), GAP_OPEN_M)
            self.assertLess(gap_target_for_phase(skill, (key - 9) / ACTION_STEPS, GAP_DEFAULT_M), GAP_OPEN_M)
            self.assertLess(gap_target_for_phase(skill, (key - 4) / ACTION_STEPS, GAP_DEFAULT_M), GAP_OPEN_M)
            self.assertAlmostEqual(gap_target_for_phase(skill, key / ACTION_STEPS, GAP_DEFAULT_M), GAP_DEFAULT_M)

    def test_midpoint_anchor_side_and_stand(self):
        ids = torch.tensor([STAND, SIDESTEP, DIVE, JUMP])
        feet = torch.tensor([[[0.329, 0.161, 0.020], [0.330, -0.173, 0.019]]]).expand(len(ids), -1, -1)
        coefficients = torch.zeros(len(ids), 4, 3)
        coefficients[2, 1, 1] = -0.01
        side, points = decode_midpoint_curves(ids, coefficients, feet)
        self.assertEqual(side.tolist(), [0, 1, -1, 1])
        torch.testing.assert_close(points[:, 0], feet.mean(1))
        torch.testing.assert_close(points[0], feet[:1].mean(1).expand(5, 3))
        self.assertTrue(torch.all(points[1:, -1, 1] * side[1:] > 0))

    def test_geometry_rejects_crossing_and_other_axes_and_waiting(self):
        count = 6
        # Each row's midpoint and Euclidean gap are identical.
        axis = torch.tensor([[0, 1, 0], [0, -1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 0]])
        half = axis * GAP_DEFAULT_M / 2
        toes = torch.stack((half, -half), dim=1)
        result = front_pair_reward(
            skill_ids=torch.tensor([DIVE, DIVE, DIVE, DIVE, DIVE, STAND]),
            phase=torch.full((count,), KEY_STEPS[DIVE] / ACTION_STEPS),
            command_gap_m=torch.full((count,), GAP_DEFAULT_M), initial_gap_m=torch.full((count,), GAP_STANDING_M),
            toe_xyz_m=toes, heading_rad=torch.zeros(count), tracking_error_m=torch.zeros(count),
            active=torch.tensor([True, True, True, True, False, True]), valid=torch.ones(count, dtype=torch.bool),
        )
        torch.testing.assert_close(result.actual_m, torch.full((count,), GAP_DEFAULT_M))
        self.assertAlmostEqual(result.close_reward[0].item(), 0.6)
        self.assertLess(result.close_reward[1].item(), 0.)
        self.assertTrue(result.close_reward[2:].eq(0.).all())
        self.assertEqual(result.open_reward.sum(), 0)
        self.assertEqual(result.hold_reward.sum(), 0)

    def test_gpu_core_shape_batch_midpoint_measurement_and_autoreset(self):
        physics = _GripPhysics(4, device="cpu")
        env = T1GripGPUEnv(4, device="cpu", physics=physics, imitation_mode=VIDEO_V1, randomize=False)
        initial = env.reset(seed=31)
        self.assertEqual(initial.shape, (4, GAP_OBS_DIM))
        torch.testing.assert_close(initial, env.reset(seed=31))
        self.assertTrue(torch.all((GAP_MIN_M <= initial[:, -2]) & (initial[:, -2] <= GAP_MAX_M)))
        self.assertGreater(initial[:, -2].std().item(), 0.01)
        env._frame.copy_(env._start)
        points = env._points.clone()
        successor, _, terminated, _, info = env.step(torch.zeros(4, 12))
        feet = physics.feet + physics.toe_shift
        expected_gap = torch.linalg.vector_norm(feet[:, 0] - feet[:, 1], dim=1)
        torch.testing.assert_close(info["toe_xyz_m"], feet)
        torch.testing.assert_close(info["pair_gap_actual_m"], expected_gap)
        toes = front_toes(physics.last_feedback.q)
        estimated_gap = (toes[:, 0] - toes[:, 1]).norm(dim=-1)
        torch.testing.assert_close(info["final_observation"][:, -1], estimated_gap)
        self.assertFalse(torch.allclose(expected_gap, estimated_gap))
        self.assertEqual(terminated.tolist(), [False, True, False, False])
        self.assertNotEqual(initial[1, -2].item(), successor[1, -2].item())
        torch.testing.assert_close(initial[::2, -2], successor[::2, -2])
        desired = (env._weights[1, 0][None, :, None] * points).sum(1)
        expected_error = torch.linalg.vector_norm(feet.mean(1) - desired, dim=1)
        torch.testing.assert_close(info["tracking_error_m"], expected_error)
        self.assertEqual(info["pair_gap_total"][1].item(), 0)


if __name__ == "__main__":
    unittest.main()
