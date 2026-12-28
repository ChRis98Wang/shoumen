"""Dot's raw depth randomization profile for the 50 Hz Keeper Planner."""

import math

import torch

from shoumen.perception.ego_camera import EgoDepthCamera
from shoumen.perception.ego_depth import EGO
from shoumen.perception.planner_camera import _quat_product
from shoumen.ego_clock import CONTROLS_PER_STEP

PROFILE_SEED = 54672
RAMP_CONTROLS = 30_000


class FmnCamera(EgoDepthCamera):
    """Apply delays, extrinsics and pixel corruption before the frozen detector."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.profile_rng = torch.Generator(device=self.device).manual_seed(PROFILE_SEED)
        self.steps = torch.zeros_like(self.scale)
        self.sigma = torch.zeros_like(self.scale)
        self.rect = self.scale.new_zeros((len(self.scale), 4))
        self.yy = ((torch.arange(EGO.height, device=self.device) + 0.5) / EGO.height)[None, :, None]
        self.xx = ((torch.arange(EGO.width, device=self.device) + 0.5) / EGO.width)[None, None, :]

    @staticmethod
    def dot_profile():
        return dict(width=EGO.width, height=EGO.height, hz=EGO.hz, delay_s=list(EGO.delay_s),
                    max_age_s=EGO.max_age_s, roll_time_curvature_s_m2=EGO.roll_time_curvature_s_m2,
                    profile_seed=PROFILE_SEED, heavy_fraction=0.7, ramp_controls=RAMP_CONTROLS,
                    mount_offset_m=0.003, mount_angle_deg=[2., 3., 2.], max_miss=0.05,
                    scale_error=[0.01, 0.02], sigma_at_6m_max_m=[0.03, 0.05],
                    max_holes=[0.015, 0.03], max_rectangle_fraction=[0.02, 0.04])

    def rand(self, shape):
        return torch.rand(shape, device=self.device, generator=self.profile_rng)

    def reset(self, time_s, ids):
        self._reset_scene(time_s, ids)
        if not self.randomize:
            return
        # Keep Dot's draw order. Each episode holds one light or heavy profile.
        p = self.rand((len(ids), 15))
        heavy = p[:, 0] < 0.7
        s = heavy * (self.steps[ids] / RAMP_CONTROLS).clamp(0.0, 1.0)
        self.translation[ids] = self.nominal[ids] + 0.003 * (2 * p[:, 1:4] - 1)
        angles = (2 * p[:, 4:7] - 1) * p.new_tensor([2.0, 3.0, 2.0]) * math.pi / 180
        x, y, z = (angles * 0.5).unbind(1)
        zero = torch.zeros_like(x)
        qx = torch.stack((x.sin(), zero, zero, x.cos()), 1)
        qy = torch.stack((zero, y.sin(), zero, y.cos()), 1)
        qz = torch.stack((zero, zero, z.sin(), z.cos()), 1)
        # Apply roll, pitch and yaw about BASELINK axes, independently of the optical convention.
        self.q[ids] = _quat_product(_quat_product(qz, _quat_product(qy, qx)), self.nominal_q[ids])
        self.scale[ids] = 1 + (0.01 + 0.01 * s) * (2 * p[:, 7] - 1)
        self.sigma[ids] = (0.03 + 0.02 * s) * p[:, 8]
        self.holes[ids] = (0.015 + 0.015 * s) * p[:, 9]
        self.miss[ids] = 0.05 * p[:, 10]
        self.rect[ids, :2] = p[:, 11:13]
        self.rect[ids, 2:] = ((0.02 + 0.02 * s) * p[:, 13]).sqrt()[:, None]

    def advance_controls(self):
        if self.randomize:
            self.steps.add_(CONTROLS_PER_STEP).clamp_max_(RAMP_CONTROLS)

    def _measure_chunks(self, raw, ids):
        # Synchronous profiles acquire all lanes once per decision. With
        # staggered captures the environment advances time before indexing.
        # Extra reset captures always take zero simulation time.
        if ids is None:
            self.advance_controls()
        return super()._measure_chunks(raw, ids)

    def _measure(self, raw, rows):
        valid = torch.isfinite(raw) & (raw >= 0.25) & (raw <= 6.0)
        depth = torch.where(valid, raw, 0.0)
        if self.randomize:
            x, y, rx, ry = self.rect[rows].unbind(1)
            hole = ((self.xx - x[:, None, None]).abs() < rx[:, None, None] * 0.5) & (
                (self.yy - y[:, None, None]).abs() < ry[:, None, None] * 0.5
            )
            valid &= ~hole & (self.rand(depth.shape) >= self.holes[rows, None, None])
            z = depth * self.scale[rows, None, None] + torch.randn(
                depth.shape, device=self.device, generator=self.profile_rng
            ) * (self.sigma[rows, None, None] * depth / 6)
            depth = torch.where(valid, z.clamp(0.25, 6.0), 0.0)
        centre, seen, *features = self.detector(depth)
        received = (self.rand(seen.shape) >= self.miss[rows]) if self.randomize else torch.ones_like(seen)
        if self.record_depth is not None:
            self.record_depth(depth, received)
        return centre, seen & received, *features
