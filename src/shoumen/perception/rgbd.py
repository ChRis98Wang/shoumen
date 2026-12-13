"""Render Newton head RGB-D and locate the orange ball from camera pixels."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import TYPE_CHECKING

from shoumen.perception.d435i import D435I_PROFILE, D435iProfile

if TYPE_CHECKING:
    import numpy as np
    import torch
    from shoumen.perception.head_camera import CameraMount, CameraMountSample


# Defaults for callers explicitly selecting the original pinhole fixture.
WIDTH = 160
HEIGHT = 120
FOCAL_PX = 120.0
DEFAULT_CAMERA_CALIBRATION = Path("runs/calibration/head_camera.json")


@dataclass(frozen=True)
class HeadFrame:
    point_optical: torch.Tensor
    valid: bool
    rgb: np.ndarray
    axial_depth: np.ndarray
    camera_pos_w: torch.Tensor
    camera_rotation_w: torch.Tensor
    pixel_xy: list[float] | None
    surface_axial_depth_m: float | None
    orange_depth_pixels: int
    shape_index: np.ndarray | None
    mount_sample: CameraMountSample | None = None


class HeadRGBD:
    """Render one CPU Newton world and detect its color-marked size-3 ball.

    The state supplies geometry to the renderer. Detection takes just the RGB
    and depth images, with no body labels, segmentation, or ball pose.
    D435i is the default. Its read-only aligned_color_mask marks pixels covered
    by the RGB field of view. Explicit pinhole dimensions select the legacy mode.
    """

    def __init__(
        self, model, *, profile: D435iProfile | None = None, width: int | None = None,
        height: int | None = None, focal_px: float | None = None, ball_radius=None,
        debug_shape_index=False, mount: CameraMount | None = None,
    ):
        import newton
        import numpy as np
        import torch
        import warp as wp

        from shoumen.perception.head_camera import DEFAULT_CAMERA_MOUNT
        from shoumen.soccer.shooting import BALL

        if str(model.device) != "cpu" or model.world_count != 1:
            raise ValueError("HeadRGBD requires a single CPU Newton world")
        use_legacy = any(value is not None for value in (width, height, focal_px))
        if profile is not None and use_legacy:
            raise ValueError("Supply a D435i profile or explicit pinhole dimensions and focal length")
        if use_legacy:
            width = WIDTH if width is None else width
            height = HEIGHT if height is None else height
            fx = fy = FOCAL_PX if focal_px is None else focal_px
            cx, cy = width / 2, height / 2
            intrinsics = ((fx, 0.0, cx), (0.0, fy, cy), (0.0, 0.0, 1.0))
            self._pixel_center_offset = 0.5
        else:
            profile = D435I_PROFILE if profile is None else profile
            width, height = profile.width, profile.height
            fx, fy, cx, cy = profile.fx, profile.fy, profile.cx, profile.cy
            intrinsics = profile.intrinsics
            self._pixel_center_offset = 0.0

        self.model = model
        self.profile = profile
        self.width, self.height = width, height
        self.aligned_color_mask = None
        self._color_bounds = None
        if profile is not None:
            # Approximate depth alignment with coincident optical axes. Pixels outside
            # the narrower color frustum retain depth but carry no color observation.
            half_width = fx * math.tan(math.radians(profile.color_hfov_deg / 2))
            half_height = fy * math.tan(math.radians(profile.color_vfov_deg / 2))
            color_columns = np.abs(np.arange(width) - cx) <= half_width
            color_rows = np.abs(np.arange(height) - cy) <= half_height
            self.aligned_color_mask = color_rows[:, None] & color_columns
            self.aligned_color_mask.setflags(write=False)
            rows = np.flatnonzero(color_rows)
            columns = np.flatnonzero(color_columns)
            if rows.size and columns.size:
                self._color_bounds = (rows[0], columns[0], rows[-1], columns[-1])
        self.ball_radius = BALL.radius if ball_radius is None else ball_radius
        self._nominal_mount = DEFAULT_CAMERA_MOUNT if mount is None else mount
        self._mount_rng = None
        self._position_jitter_m = (0.0, 0.0, 0.0)
        self._episode_ready = True
        self._apply_mount_offset((0.0, 0.0, 0.0))
        # Newton consumes OpenGL (right/up/back), while our mount uses ROS optical.
        self._gl_to_optical = wp.transform(wp.vec3(0, 0, 0), wp.quat(1, 0, 0, 0))
        self.intrinsics = torch.tensor(intrinsics)
        self.sensor = newton.sensors.SensorTiledCamera(
            model, load_textures=False,
            default_render_config=newton.sensors.SensorTiledCamera.RenderConfig(max_distance=10.0),
        )
        self.sensor.utils.create_default_light(enable_shadows=False)
        # Newton rays use half-integer pixel centers. The D435i SDK K uses integers.
        ray_offset = 0.5 - self._pixel_center_offset
        self._rays = self.sensor.utils.compute_camera_rays_pinhole_opencv(
            width, height, fx, fy, cx + ray_offset, cy + ray_offset,
        )
        self._color = self.sensor.utils.create_color_image_output(width, height)
        self._depth = self.sensor.utils.create_forward_depth_image_output(width, height)
        self._shape_index = self.sensor.utils.create_shape_index_image_output(width, height) if debug_shape_index else None

    @classmethod
    def for_training(
        cls, model, *, calibration: str | Path = DEFAULT_CAMERA_CALIBRATION,
        position_jitter_m: tuple[float, float, float] = (0.01, 0.01, 0.01),
        seed: int | None = None, profile: D435iProfile | None = None,
        width: int | None = None, height: int | None = None, focal_px: float | None = None,
        ball_radius=None, debug_shape_index=False,
    ) -> HeadRGBD:
        """Read the nominal mount once and require reset_episode at episode start."""
        from shoumen.perception.head_camera import CameraMount

        bounds = tuple(position_jitter_m)
        if len(bounds) != 3 or not all(math.isfinite(bound) and bound >= 0.0 for bound in bounds):
            raise ValueError("position_jitter_m must be three finite, non-negative BASELINK half-widths")
        rng = random.Random(seed)
        sensor = cls(
            model, profile=profile, width=width, height=height, focal_px=focal_px, ball_radius=ball_radius,
            debug_shape_index=debug_shape_index, mount=CameraMount.from_json(calibration),
        )
        sensor._mount_rng = rng
        sensor._position_jitter_m = bounds
        sensor._episode_ready = False
        return sensor

    @property
    def camera_mount(self) -> CameraMount:
        return self._active_mount[0]

    @property
    def mount(self):
        return self._active_mount[1]

    @property
    def mount_sample(self) -> CameraMountSample:
        return self._active_mount[2]

    def _apply_mount_offset(self, offset_m: tuple[float, float, float]) -> None:
        import warp as wp

        from shoumen.perception.head_camera import CameraMount, CameraMountSample

        nominal = self._nominal_mount
        translation = tuple(
            value + delta if delta else value for value, delta in zip(nominal.translation_m, offset_m, strict=True)
        )
        mount = CameraMount(translation, nominal.optical_to_base_xyzw)
        transform = wp.transform(wp.vec3(*mount.translation_m), wp.quat(*mount.optical_to_base_xyzw))
        self._active_mount = (mount, transform, CameraMountSample(nominal.translation_m, translation, offset_m))

    def reset_episode(self, *, seed: int | None = None) -> CameraMountSample:
        """Sample an episode mount. A supplied seed leaves the ongoing stream intact."""
        if self._mount_rng is not None:
            rng = self._mount_rng if seed is None else random.Random(seed)
            offset_m = tuple(
                rng.uniform(-1.0, 1.0) * bound if bound else 0.0
                for bound in self._position_jitter_m
            )
            self._apply_mount_offset(offset_m)
            self._episode_ready = True
        return self.mount_sample

    def observe(self, state, base_pose_xyzw) -> HeadFrame:
        """Render the acquired state using BASELINK [x, y, z, qx, qy, qz, qw]."""
        import numpy as np
        import torch
        import warp as wp

        from shoumen.perception.head_camera import camera_pose_from_base

        if not self._episode_ready:
            raise RuntimeError("Call reset_episode() before observing the training camera")
        mount, optical_to_base, mount_sample = self._active_mount
        pose = torch.as_tensor(base_pose_xyzw, dtype=torch.float32, device="cpu")
        if pose.shape != (7,):
            raise ValueError("base_pose_xyzw must have shape [7]")
        coordinates = pose.tolist()
        body_pose = wp.transform(wp.vec3(*coordinates[:3]), wp.quat(*coordinates[3:]))
        optical_pose = wp.transform_multiply(body_pose, optical_to_base)
        gl_pose = wp.transform_multiply(optical_pose, self._gl_to_optical)
        camera_transforms = wp.array([[gl_pose]], dtype=wp.transformf, ndim=2, device="cpu")
        camera_pos, optical_rotation = camera_pose_from_base(pose[:3], pose[3:7], mount=mount)

        self.model.bvh_refit_shapes(state)
        self.sensor.update(state, camera_transforms, self._rays, color_image=self._color,
                           forward_depth_image=self._depth, shape_index_image=self._shape_index)
        rgba = self._color.numpy()[0, 0]
        rgb = np.stack((rgba & 255, rgba >> 8 & 255, rgba >> 16 & 255), axis=-1).astype(np.uint8)
        if self.aligned_color_mask is not None:
            rgb[~self.aligned_color_mask] = 0
        depth = self._depth.numpy()[0, 0].copy()
        shapes = self._shape_index.numpy()[0, 0].copy() if self._shape_index is not None else None
        point, count, pixel, axial_z = detect_orange(
            rgb, depth, self.intrinsics, self.ball_radius, pixel_center_offset=self._pixel_center_offset,
            color_bounds=self._color_bounds,
        )
        return HeadFrame(
            point_optical=point if point is not None else torch.zeros(3), valid=point is not None,
            rgb=rgb, axial_depth=depth, camera_pos_w=camera_pos, camera_rotation_w=optical_rotation,
            pixel_xy=pixel, surface_axial_depth_m=axial_z, orange_depth_pixels=count, shape_index=shapes,
            mount_sample=mount_sample,
        )


def _clipped_ball_center(yx, depth, intrinsics, radius, pixel_center_offset):
    """Fit the visible spherical surface when the color frustum truncates its silhouette."""
    import numpy as np
    import torch

    # A uniform sample in raster order bounds the cost for a close ball.
    y, x = yx[np.linspace(0, len(yx) - 1, min(len(yx), 256), dtype=int)].T
    z = depth[y, x].astype(np.float64)
    k = intrinsics.numpy()
    ray_y = (y + pixel_center_offset - k[1, 2]) / k[1, 1]
    ray_x = (x + pixel_center_offset - k[0, 2] - k[0, 1] * ray_y) / k[0, 0]
    surface = np.column_stack((ray_x * z, ray_y * z, z))
    mean = surface.mean(axis=0)
    centered = surface - mean
    squared_lengths = np.sum(centered ** 2, axis=1)
    offset, _, rank, scales = np.linalg.lstsq(2 * centered, squared_lengths - squared_lengths.mean(), rcond=None)
    if rank < 3 or scales[-1] < 0.02 * scales[0]:
        return None
    center = mean + offset
    radial_errors = np.linalg.norm(surface - center, axis=1) - radius
    if center[2] <= 0 or np.sqrt(np.mean(radial_errors ** 2)) > 0.1 * radius:
        return None
    return torch.tensor(center, dtype=torch.float32)


def detect_orange(
    rgb: np.ndarray, depth: np.ndarray, intrinsics: torch.Tensor, radius: float,
    *, pixel_center_offset: float = 0.5, color_bounds=None,
) -> tuple[torch.Tensor | None, int, list[float] | None, float | None]:
    """Detect the orange training ball using only shaded RGB and axial depth."""
    import numpy as np
    import torch

    from shoumen.perception.head_camera import backproject_detection

    red, green, blue = np.moveaxis(rgb.astype(np.int16), -1, 0)
    orange = (red > 70) & (red - green > 30) & (green - blue > 12)
    yx = np.argwhere(orange & np.isfinite(depth) & (depth > 0))
    if len(yx) < 8:
        return None, len(yx), None, None
    centroid = yx.mean(axis=0)
    y, x = yx[np.square(yx - centroid).sum(axis=-1).argmin()]
    pixel = torch.tensor([x + pixel_center_offset, y + pixel_center_offset], dtype=torch.float32)
    axial_z = float(depth[y, x])
    if color_bounds is not None and radius > 0:
        top, left, bottom, right = color_bounds
        ymin, xmin = yx.min(axis=0)
        ymax, xmax = yx.max(axis=0)
        if ymin == top or xmin == left or ymax == bottom or xmax == right:
            point = _clipped_ball_center(yx, depth, intrinsics, radius, pixel_center_offset)
            return point, len(yx), pixel.tolist(), axial_z
    point, valid = backproject_detection(
        pixel, torch.tensor(axial_z), intrinsics, torch.tensor(True), ball_radius=radius
    )
    if not valid:
        return None, len(yx), pixel.tolist(), axial_z
    return point, len(yx), pixel.tolist(), axial_z
