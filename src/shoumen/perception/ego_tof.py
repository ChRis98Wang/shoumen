"""Isolated Forget-Me-Not-inspired raw ToF profile, original Shoumen network."""

import math
import torch
from shoumen.perception import ego_camera as C
from shoumen.perception.ego_depth import EGO


class FmnCamera(C.EgoDepthCamera):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        n = len(self.scale)
        self.profile_rng = torch.Generator(device=self.device).manual_seed(54672)
        self.steps = torch.zeros(n, device=self.device)
        self.sigma = self.steps.clone()
        self.rect = self.steps.new_zeros((n, 4))
        self.yy = ((torch.arange(EGO.height, device=self.device) + 0.5) / EGO.height)[None, :, None]
        self.xx = ((torch.arange(EGO.width, device=self.device) + 0.5) / EGO.width)[None, None, :]

    def rand(self, shape):
        return torch.rand(shape, device=self.device, generator=self.profile_rng)

    def reset(self, time_s, ids):
        self.buffer.reset(time_s, ids)
        if not self.randomize:
            return
        p = self.rand((len(ids), 15))
        heavy = p[:, 0] < 0.7
        progress = (self.steps[ids] / 30000.0).clamp(0.0, 1.0)
        # Heavy starts at the light bound and ramps to its full bound.
        s = heavy.float() * progress
        self.translation[ids] = self.nominal[ids] + 0.003 * (2 * p[:, 1:4] - 1)
        angles = (2 * p[:, 4:7] - 1) * p.new_tensor([2.0, 3.0, 2.0]) * math.pi / 180
        x, y, z = (angles * 0.5).unbind(1)
        zero = torch.zeros_like(x)
        qx = torch.stack((x.sin(), zero, zero, x.cos()), 1)
        qy = torch.stack((zero, y.sin(), zero, y.cos()), 1)
        qz = torch.stack((zero, zero, z.sin(), z.cos()), 1)
        # Euler perturbation in BASELINK axes, independent of the optical-axis convention.
        self.q[ids] = C._quat_product(C._quat_product(qz, C._quat_product(qy, qx)), self.nominal_q[ids])
        self.scale[ids] = 1 + (0.01 + 0.01 * s) * (2 * p[:, 7] - 1)
        self.sigma[ids] = (0.03 + 0.02 * s) * p[:, 8]
        self.holes[ids] = (0.015 + 0.015 * s) * p[:, 9]
        self.miss[ids] = 0.05 * p[:, 10]  # original Shoumen whole-frame loss stays separate
        self.rect[ids, :2] = p[:, 11:13]
        self.rect[ids, 2:] = (((0.02 + 0.02 * s) * p[:, 13]).sqrt())[:, None]

    def _measure(self, raw, rows):
        valid = torch.isfinite(raw) & (raw >= 0.25) & (raw <= 6.0)
        depth = torch.where(valid, raw, 0.0)
        if self.randomize:
            self.steps[rows] += 3  # 3 native control ticks / 10 Hz exposure
            x, y, rx, ry = self.rect[rows].unbind(1)
            hole = ((self.xx - x[:, None, None]).abs() < rx[:, None, None] * 0.5) & (
                (self.yy - y[:, None, None]).abs() < ry[:, None, None] * 0.5
            )
            valid &= ~hole & (self.rand(depth.shape) >= self.holes[rows, None, None])
            z = depth * self.scale[rows, None, None] + torch.randn(
                depth.shape, device=self.device, generator=self.profile_rng
            ) * (self.sigma[rows, None, None] * depth / 6)
            depth = torch.where(valid, z.clamp(0.25, 6.0), 0.0)
        centre, seen, *feat = self.detector(depth)
        received = (self.rand(seen.shape) >= self.miss[rows]) if self.randomize else torch.ones_like(seen)
        if self.record_depth is not None:
            self.record_depth(depth, received)
        return centre, seen & received, *feat
