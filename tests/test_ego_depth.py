"""Depth-only geometry and timestamp tests without a simulator."""

import unittest

import torch

from shoumen.perception.ego_depth import EGO, DepthBallDetector, EgoBallTrack
from shoumen.soccer.shooting import BALL, GRAVITY


def render_sphere(centres):
    """Analytic ray/sphere front intersection in the optical frame."""
    fx, fy, cx, cy = EGO.intrinsics
    v, u = torch.meshgrid(torch.arange(EGO.height), torch.arange(EGO.width), indexing="ij")
    rays = torch.stack(((u - cx) / fx, (v - cy) / fy, torch.ones_like(u)), -1)
    a = rays.square().sum(-1)
    b = torch.einsum("hwc,nc->nhw", rays, centres)
    c = centres.square().sum(1)[:, None, None] - BALL.radius**2
    disc = b.square() - a * c
    return torch.where(disc > 0., (b - disc.clamp_min(0.).sqrt()) / a, 0.)


class EgoDepthTest(unittest.TestCase):
    def test_depth_only_and_reject_background(self):
        self.assertEqual(EGO.intrinsics[2:], (143.5, 94.5))
        centres = torch.tensor([[0.21, -0.12, 0.72], [-0.13, 0.24, 1.83], [0.72, 0.3, 4.25]])
        depth = render_sphere(centres)
        blank = torch.zeros_like(depth)
        blank[1] = 2.2
        blank[2, ::2] = torch.nan
        actual, valid = DepthBallDetector("cpu")(torch.cat((depth, blank)))
        self.assertEqual(valid.tolist(), [True] * 3 + [False] * 3)
        torch.testing.assert_close(actual[:3], centres, atol=0.008, rtol=0)
        self.assertTrue((actual[3:] == 0.).all())

    def test_delayed_flight_and_rolling(self):
        track = EgoBallTrack(2, "cpu")
        valid = torch.ones(2, dtype=torch.bool)
        for t in (0., 0.1):
            pos = torch.tensor([[3.4 - 6*t, 0.1 + t, 0.4 + 2*t - 0.5*GRAVITY*t*t],
                                [3.4 - 6*t, 0.1 + t, BALL.radius]])
            track.push(pos, torch.full((2,), t, dtype=torch.float64), valid)
            if not t:
                self.assertFalse(track.features(0.1)[1][:, -1].any())
        # A second read of the same frame must not create a zero velocity.
        track.push(pos * 0, track.t[:, 1].clone(), valid)
        x, mask = track.features(0.2)
        self.assertTrue(mask.all())
        # A measured 0.1 s for one segment, four segments left at the last
        # exposure. Ground friction increases travel time quadratically.
        roll_eta = 0.3 + 0.5 * EGO.roll_time_curvature_s_m2 * 0.37 * (4 + 16)
        expected = torch.tensor([[0.60, 1.4 - GRAVITY / 8, 0.3], [0.60, BALL.radius, roll_eta]])
        torch.testing.assert_close(x[:, -1], expected)
        self.assertAlmostEqual(x[0, 4, 0].item(), 2.2, places=5)
        self.assertGreater(x[1, 4, 0].item(), x[0, 4, 0].item())
        track.push(pos, torch.tensor([0.2, 0.2]), ~valid)
        self.assertTrue(track.features(0.30)[1][:, -1].all())
        track.reset(torch.tensor([0]))
        self.assertEqual(track.features(0.30)[1][:, -1].tolist(), [False, True])
        slots, mask = track.features(0.31)
        self.assertFalse(mask.any())
        self.assertEqual(slots.abs().sum().item(), 0.)

    def test_receding_or_bouncing(self):
        track = EgoBallTrack(2, "cpu")
        for t in (0., 0.1):
            points = torch.tensor([[1. + t, 0., 0.5], [3. - 6*t, 0., 0.8 - t]])
            track.push(points, torch.full((2,), t), torch.ones(2, dtype=torch.bool))
        self.assertFalse(track.features(0.2)[1][:, -1].any())


if __name__ == "__main__":
    unittest.main()
