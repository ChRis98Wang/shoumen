"""Native Newton axial-depth acquisition for the T1 head camera."""

import math

import torch

from shoumen.perception.ego_depth import EGO, DepthBallDetector
from shoumen.perception.head_camera import CameraMount, HeadCameraBuffer, rotation_from_xyzw
from shoumen.perception.planner_camera import _quat_product


class EgoDepthCamera:
    training_chunk = 256

    def __init__(self, model, calibration, *, randomize, generator):
        import newton

        self.model = model
        self.device = str(model.device)
        self.generator = generator
        self.randomize = randomize
        n = model.world_count
        self.sensor = newton.sensors.SensorTiledCamera(
            model, load_textures=False,
            default_render_config=newton.sensors.SensorTiledCamera.RenderConfig(max_distance=10.0),
        )
        fx, fy, cx, cy = EGO.intrinsics
        self.rays = self.sensor.utils.compute_camera_rays_pinhole_opencv(
            EGO.width, EGO.height, fx, fy, cx + 0.5, cy + 0.5,
        )
        self.depth = self.sensor.utils.create_forward_depth_image_output(EGO.width, EGO.height)
        self.detector = DepthBallDetector(self.device)
        self.record_depth = None  # optional offline training-data sink
        mount = CameraMount.from_json(calibration)
        self.nominal = torch.tensor(mount.translation_m, device=self.device).expand(n, -1)
        self.nominal_q = torch.tensor(mount.optical_to_base_xyzw, device=self.device).expand(n, -1)
        self.translation = self.nominal.clone()
        self.q = self.nominal_q.clone()
        self.flip = self.q.new_tensor((1., 0., 0., 0.)).expand_as(self.q)
        self.scale = torch.ones(n, device=self.device)
        self.holes = torch.zeros(n, device=self.device)
        self.miss = torch.zeros(n, device=self.device)
        self.buffer = HeadCameraBuffer(n, device=self.device, capture_hz=EGO.hz,
                                       delay_s=EGO.delay_s if randomize else (0., 0.),
                                       noise_std_m=0., generator=generator)

    def reset(self, time_s, ids):
        self.buffer.reset(time_s, ids)
        if self.randomize:
            u = torch.rand((ids.numel(), 9), device=self.device, generator=self.generator)
            self.translation[ids] = self.nominal[ids] + EGO.mount_offset_m * (2 * u[:, :3] - 1)
            half = (2 * u[:, 3:6] - 1) * math.radians(EGO.mount_angle_deg) / 2
            theta = half.norm(dim=1, keepdim=True)
            error_q = torch.cat((half * torch.sinc(theta / math.pi), torch.cos(theta)), dim=1)
            self.q[ids] = _quat_product(self.nominal_q[ids], error_q)
            self.scale[ids] = 1. + EGO.scale_error * (2 * u[:, 6] - 1)
            self.holes[ids] = u[:, 7] * EGO.max_holes
            self.miss[ids] = u[:, 8] * EGO.max_miss

    def _measure(self, raw, rows):
        depth = torch.where((raw >= 0.25) & (raw <= 6.), raw, 0.)
        if self.randomize:
            # Model the sensor before the estimator, with no extra noise on the centre.
            sigma = EGO.noise_floor_m + EGO.noise_per_m2 * depth.square()
            noise = torch.randn(depth.shape, device=self.device, generator=self.generator) * sigma
            holes = torch.rand(depth.shape, device=self.device, generator=self.generator)
            valid = (depth > 0.) & (holes >= self.holes[rows, None, None])
            depth = torch.where(valid, depth * self.scale[rows, None, None] + noise, 0.)
        centre, valid, *features = self.detector(depth)
        if self.randomize:
            received = torch.rand(valid.shape, device=self.device, generator=self.generator) >= self.miss[rows]
            valid &= received
        else:
            received = torch.ones_like(valid)
        if self.record_depth is not None:
            self.record_depth(depth, received)
        return (centre, valid, *features)

    @torch.no_grad()
    def optical_detection(self, state, base_pose, ids=None):
        """Render and measure in the optical frame, before any pose transform or delay."""
        import warp as wp

        q = base_pose[:, 3:]
        base = rotation_from_xyzw(q)
        position = base_pose[:, :3] + (base @ self.translation[..., None]).squeeze(-1)
        orientation = _quat_product(q, _quat_product(self.q, self.flip))
        gl = torch.cat((position, orientation), 1).unsqueeze(0).contiguous()
        self.model.bvh_refit_shapes(state)
        self.sensor.update(state, wp.from_torch(gl, dtype=wp.transformf), self.rays,
                           forward_depth_image=self.depth)
        return self._measure_chunks(wp.to_torch(self.depth)[:, 0], ids)

    def _measure_chunks(self, raw, ids):
        """Bound the detector and noise workset while preserving camera order."""
        count = raw.shape[0] if ids is None else len(ids)
        detections = []
        for start in range(0, count, self.training_chunk):
            chunk = slice(start, start + self.training_chunk)
            rows = chunk if ids is None else ids[chunk]
            detections.append(self._measure(raw[rows], rows))
        return tuple(torch.cat(group, 0) for group in zip(*detections))

    @torch.no_grad()
    def capture(self, time_s, state, base_pose, origin, axes, ids=None):
        points, valid = self.optical_detection(state, base_pose, ids)
        rows = slice(None) if ids is None else ids
        q = base_pose[:, 3:]
        base = rotation_from_xyzw(q)
        # Only the renderer knows the sampled offset. Reconstruct with nominal
        # calibration and the robot pose at exposure, before queuing latency.
        nominal = base_pose[:, :3] + (base @ self.nominal[..., None]).squeeze(-1)
        camera_g = (axes.transpose(1, 2) @ (nominal - origin)[..., None]).squeeze(-1)
        rotation_g = axes.transpose(1, 2) @ rotation_from_xyzw(_quat_product(q, self.nominal_q))
        self.buffer.capture(time_s, points, valid, camera_g[rows], rotation_g[rows], ids)
