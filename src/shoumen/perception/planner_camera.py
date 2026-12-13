"""Batched T1 head RGB-D at the planner's 10 Hz acquisition rate."""

import math

import torch

from shoumen.perception.d435i import D435I_PROFILE
from shoumen.perception.head_camera import (
    BALL_DELAY_S, CameraMount, HeadCameraBuffer, backproject_detection, rotation_from_xyzw,
)
from shoumen.soccer.shooting import BALL


def _quat_product(a, b):
    """Compose local-to-parent rotations in Newton's XYZW order."""
    xyz = a[..., 3:] * b[..., :3] + b[..., 3:] * a[..., :3] + torch.linalg.cross(a[..., :3], b[..., :3])
    return torch.cat((xyz, a[..., 3:] * b[..., 3:] - (a[..., :3] * b[..., :3]).sum(-1, keepdim=True)), -1)


def _detector_axis(size, principal, focal, fov_deg):
    """Original even pixel coordinates inside the colour/depth overlap."""
    pixels = torch.arange(0, size, 2)
    extent = focal * math.tan(math.radians(fov_deg / 2))
    return pixels[(pixels - principal).abs() <= extent]


class PlannerHeadCamera:
    def __init__(self, model, calibration, *, randomize, generator):
        import newton
        import warp as wp

        self.profile = p = D435I_PROFILE
        self.model = model
        self.device = str(model.device)
        self.count = model.world_count
        self.generator = generator
        self.randomize = randomize
        self.sensor = newton.sensors.SensorTiledCamera(
            model, load_textures=False,
            default_render_config=newton.sensors.SensorTiledCamera.RenderConfig(max_distance=10.0),
        )
        self.sensor.utils.create_default_light(enable_shadows=False)
        full_rays = self.sensor.utils.compute_camera_rays_pinhole_opencv(
            p.width, p.height, p.fx, p.fy, p.cx + 0.5, p.cy + 0.5,
        )
        # Slice the shared calibrated rays once, before allocating images per world.
        # Backprojection still uses the original 848 x 480 pixel coordinates.
        self.rows = _detector_axis(p.height, p.cy, p.fy, p.color_vfov_deg).to(self.device)
        self.cols = _detector_axis(p.width, p.cx, p.fx, p.color_hfov_deg).to(self.device)
        rays = wp.to_torch(full_rays)[:, self.rows[:, None], self.cols[None, :]]
        self.rays = wp.from_torch(rays.contiguous(), dtype=wp.vec3f)
        self.color = self.sensor.utils.create_color_image_output(len(self.cols), len(self.rows))
        self.depth = self.sensor.utils.create_forward_depth_image_output(len(self.cols), len(self.rows))
        self.intrinsics = torch.tensor(p.intrinsics, device=self.device)
        mount = CameraMount.from_json(calibration)
        self.nominal_translation = torch.tensor(mount.translation_m, device=self.device)
        self.translation = self.nominal_translation.expand(self.count, -1).clone()
        self.mount_q = torch.tensor(mount.optical_to_base_xyzw, device=self.device).expand(self.count, -1)
        flip = self.mount_q.new_tensor((1., 0., 0., 0.)).expand_as(self.mount_q)
        self.gl_mount_q = _quat_product(self.mount_q, flip)
        self.buffer = HeadCameraBuffer(
            self.count, device=self.device, capture_hz=10, delay_s=BALL_DELAY_S if randomize else (0., 0.),
            noise_std_m=(0.04, 0.06) if randomize else 0., generator=generator,
        )

    def reset(self, time_s, ids):
        self.buffer.reset(time_s, ids)
        if self.randomize:
            jitter = torch.rand((ids.numel(), 3), device=self.device, generator=self.generator)
            self.translation[ids] = self.nominal_translation + 0.01 * (2 * jitter - 1)

    def _detect(self, rows):
        import warp as wp

        packed = wp.to_torch(self.color).view(torch.int32)[rows, 0]
        depth = wp.to_torch(self.depth)[rows, 0]
        red, green, blue = packed & 255, (packed >> 8) & 255, (packed >> 16) & 255
        mask = (red > 70) & (red - green > 30) & (green - blue > 12)
        mask &= torch.isfinite(depth) & (depth > 0)
        column_counts = mask.sum(1)
        n = column_counts.sum(1)
        u = (column_counts * self.cols).sum(1) / n.clamp_min(1)
        v = (mask.sum(2) * self.rows).sum(1) / n.clamp_min(1)
        dx2 = (self.cols - u[:, None]).square()
        dy2 = (self.rows - v[:, None]).square()
        dist2 = dx2[:, None, :] + dy2[:, :, None]
        pixel = dist2.masked_fill_(~mask, torch.inf).flatten(1).argmin(1, keepdim=True)
        axial = depth.flatten(1).gather(1, pixel).squeeze(1)
        col = self.cols[pixel[:, 0] % depth.shape[-1]]
        row = self.rows[pixel[:, 0] // depth.shape[-1]]
        return backproject_detection(torch.stack((col, row), 1).float(), axial, self.intrinsics,
                                     n >= 3, ball_radius=BALL.radius)

    @torch.no_grad()
    def capture(self, time_s, state, base_pose, origin, axes, ids=None):
        """Render actual geometry, then deliver detections using the exposure-time pose."""
        import warp as wp

        q = base_pose[:, 3:].contiguous()
        center = base_pose[:, :3] + (rotation_from_xyzw(q) @ self.translation.unsqueeze(-1)).squeeze(-1)
        gl = torch.cat((center, _quat_product(q, self.gl_mount_q)), 1).unsqueeze(0).contiguous()
        self.model.bvh_refit_shapes(state)
        self.sensor.update(state, wp.from_torch(gl, dtype=wp.transformf), self.rays,
                           color_image=self.color, forward_depth_image=self.depth)
        rows = slice(None) if ids is None else ids
        points, valid = self._detect(rows)
        camera_g = (axes.transpose(1, 2) @ (center - origin).unsqueeze(-1)).squeeze(-1)
        rotation_g = axes.transpose(1, 2) @ rotation_from_xyzw(_quat_product(q, self.mount_q))
        self.buffer.capture(time_s, points, valid, camera_g[rows], rotation_g[rows], ids)
