"""Head-camera geometry and delayed ball observations for the goalkeeper.

The policies accept detections, not simulator ball positions. Analytic
projection is provided for camera geometry tests or visibility fixtures.
"""

from dataclasses import dataclass
import json
import math
from numbers import Real
from pathlib import Path

import torch
from torch import Tensor

# Compatibility for callers that previously imported observation layouts here.
from shoumen.learning.observations import planner_observation as planner_observation
from shoumen.learning.observations import skill_observation as skill_observation


# Candidate BASELINK mount, pending physical calibration. BASELINK uses
# forward/left/up. ROS optical coordinates use right/down/forward.
MOUNT_POS_BASE = (0.305, 0.0, 0.115)
OPTICAL_TO_BASE_XYZW = (-0.5, 0.5, -0.5, 0.5)
CAMERA_HZ = 30.0
BALL_DELAY_S = (0.08, 0.10)
BALL_POSITION_NOISE_M = 0.05


@dataclass(frozen=True)
class CameraMount:
    """Rigid BASELINK pose of the ROS optical frame."""

    translation_m: tuple[float, float, float] = MOUNT_POS_BASE
    optical_to_base_xyzw: tuple[float, float, float, float] = OPTICAL_TO_BASE_XYZW

    @classmethod
    def from_json(cls, path: str | Path) -> "CameraMount":
        """Read the mount saved by the Isaac Sim camera panel."""
        values = json.loads(Path(path).read_text(encoding="utf-8"))

        def read_xyz(field):
            vector = values.get(field) if isinstance(values, dict) else None
            message = f"{path} requires a finite numeric XYZ array for {field}"
            if not isinstance(vector, list) or len(vector) != 3 or any(type(v) not in (int, float) for v in vector):
                raise ValueError(message)
            try:
                xyz = tuple(map(float, vector))
            except OverflowError as exc:
                raise ValueError(message) from exc
            if not all(map(math.isfinite, xyz)):
                raise ValueError(message)
            return xyz

        translation = read_xyz("translation_m")
        rotation = read_xyz("rotation_xyz_deg")

        # USD rotateXYZ applies X, then Y, then Z about the BASELINK axes.
        half_angles = tuple(math.radians(angle) / 2 for angle in rotation)
        sx, sy, sz = map(math.sin, half_angles)
        cx, cy, cz = map(math.cos, half_angles)
        x = sx * cy * cz - cx * sy * sz
        y = cx * sy * cz + sx * cy * sz
        z = cx * cy * sz - sx * sy * cz
        w = cx * cy * cz + sx * sy * sz

        # Compose the authored mount rotation with the fixed optical orientation.
        a, b, c, d = OPTICAL_TO_BASE_XYZW
        optical = (
            w * a + x * d + y * c - z * b,
            w * b - x * c + y * d + z * a,
            w * c + x * b - y * a + z * d,
            w * d - x * a - y * b - z * c,
        )
        return cls(translation, optical)


DEFAULT_CAMERA_MOUNT = CameraMount()


@dataclass(frozen=True)
class CameraMountSample:
    """Recorded nominal and sampled BASELINK translations for one episode."""

    nominal_translation_m: tuple[float, float, float]
    translation_m: tuple[float, float, float]
    offset_m: tuple[float, float, float]


def isaaclab_camera_offset(camera_cfg_type, *, mount: CameraMount = DEFAULT_CAMERA_MOUNT):
    """Build an Isaac Lab v3 CameraCfg.OffsetCfg after the app is initialized."""
    return camera_cfg_type.OffsetCfg(
        pos=mount.translation_m, rot=mount.optical_to_base_xyzw, convention="ros"
    )


def rotation_from_xyzw(quaternion: Tensor) -> Tensor:
    """Return a rotation from local coordinates to the pose's reference frame."""
    x, y, z, w = torch.nn.functional.normalize(quaternion, dim=-1).unbind(-1)
    rows = (
        1 - 2 * (y.square() + z.square()), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x.square() + z.square()), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x.square() + y.square()),
    )
    return torch.stack(rows, dim=-1).reshape(*quaternion.shape[:-1], 3, 3)


def _rotate(rotation: Tensor, points: Tensor) -> Tensor:
    return (rotation @ points.unsqueeze(-1)).squeeze(-1)


def camera_pose_from_base(
    base_pos_g: Tensor, base_quat_g: Tensor, *, mount: CameraMount = DEFAULT_CAMERA_MOUNT,
) -> tuple[Tensor, Tensor]:
    """Return the mounted camera's position and optical-to-G rotation."""
    base_rotation = rotation_from_xyzw(base_quat_g)
    offset = base_pos_g.new_tensor(mount.translation_m)
    mount_rotation = rotation_from_xyzw(base_quat_g.new_tensor(mount.optical_to_base_xyzw))
    return base_pos_g + _rotate(base_rotation, offset), base_rotation @ mount_rotation


def camera_pose_in_reference(
    camera_pos_w: Tensor, camera_quat_ros_w: Tensor, origin_g_w: Tensor, frame_g_quat_w: Tensor
) -> tuple[Tensor, Tensor]:
    """Express a captured Isaac Lab ROS camera pose in a stable initial frame G."""
    world_to_g = rotation_from_xyzw(frame_g_quat_w).transpose(-1, -2)
    optical_to_w = rotation_from_xyzw(camera_quat_ros_w)
    return _rotate(world_to_g, camera_pos_w - origin_g_w), world_to_g @ optical_to_w


def project_points(
    points_optical: Tensor,
    intrinsics: Tensor,
    image_size: tuple[int, int],
    unobstructed: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Project analytic points with a pinhole K and supplied visibility labels.

    Image size is (height, width). Pass a raycast or object visibility mask
    as unobstructed when testing occlusion. Projection alone tests frustum
    membership. Invalid pixel coordinates and axial depths are zeroed.
    """
    height, width = image_size
    if height < 1 or width < 1:
        raise ValueError("image dimensions must be positive")
    axial_depth = points_optical[..., 2]
    in_front = axial_depth > 0
    homogeneous = _rotate(intrinsics, points_optical)
    divisor = torch.where(in_front, axial_depth, 1)
    pixels = homogeneous[..., :2] / divisor.unsqueeze(-1)
    u, v = pixels.unbind(-1)
    calibrated = intrinsics.isfinite().all(dim=(-1, -2))
    calibrated &= (intrinsics[..., 0, 0] > 0) & (intrinsics[..., 1, 1] > 0)
    valid = calibrated & in_front & points_optical.isfinite().all(dim=-1) & pixels.isfinite().all(dim=-1)
    valid &= (u >= 0) & (u < width) & (v >= 0) & (v < height)
    if unobstructed is not None:
        valid &= unobstructed.bool()
    return torch.where(valid.unsqueeze(-1), pixels, 0), torch.where(valid, axial_depth, 0), valid


def backproject_detection(
    pixels: Tensor,
    depth: Tensor,
    intrinsics: Tensor,
    valid: Tensor,
    *,
    depth_kind: str = "axial",
    ball_radius: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Backproject a pinhole detection, masking invalid or missing depths.

    Isaac Lab distance_to_image_plane (also named depth) is axial Z.
    distance_to_camera is Euclidean range along the ray. Leave radius zero
    for a center-depth estimate, or supply it for a surface-depth sample
    on the ray through the ball center. The radius correction is exact for
    that ray alone. A noisy 2D detector center makes it approximate.
    """
    if depth_kind not in ("axial", "range"):
        raise ValueError("depth_kind must be axial or range")
    if not math.isfinite(ball_radius) or ball_radius < 0:
        raise ValueError("ball_radius must be finite and non-negative")
    u, v = pixels.unbind(-1)
    fx, fy = intrinsics[..., 0, 0], intrinsics[..., 1, 1]
    cx, cy = intrinsics[..., 0, 2], intrinsics[..., 1, 2]
    skew = intrinsics[..., 0, 1]
    calibrated = intrinsics.isfinite().all(dim=(-1, -2)) & (fx > 0) & (fy > 0)
    y = (v - cy) / torch.where(calibrated, fy, 1)
    x = (u - cx - skew * y) / torch.where(calibrated, fx, 1)
    ray = torch.stack((x, y, torch.ones_like(x)), dim=-1)
    unit_ray = torch.nn.functional.normalize(ray, dim=-1)
    result = depth.unsqueeze(-1) * (ray if depth_kind == "axial" else unit_ray)
    if ball_radius:
        result = result + ball_radius * unit_ray
    valid = valid.bool() & calibrated & (depth > 0) & result.isfinite().all(dim=-1)
    return torch.where(valid.unsqueeze(-1), result, 0), valid


@dataclass(frozen=True)
class BallObservation:
    """A delivered miss advances captured_at and clears valid and points_g."""

    points_g: Tensor
    valid: Tensor
    captured_at: Tensor
    received: Tensor


class HeadCameraBuffer:
    """Per-environment acquisition and latency for raw optical detections.

    Timestamps are simulation seconds. Feed fresh sensor measurements with
    their acquisition-time pose. For Isaac Lab camera output already delayed
    by the renderer, use its metadata and skip adding that same latency here.
    Call capture near camera ticks. Missed ticks do not synthesize frames.
    A noise range samples a standard deviation per environment on reset.
    Each valid optical detection then receives independent XYZ Gaussian noise.
    """

    def __init__(
        self,
        num_envs: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        capture_hz: float = CAMERA_HZ,
        delay_s: tuple[float, float] = BALL_DELAY_S,
        noise_std_m: float | tuple[float, float] | list[float] = BALL_POSITION_NOISE_M,
        generator: torch.Generator | None = None,
    ) -> None:
        if num_envs < 1 or not math.isfinite(capture_hz) or capture_hz <= 0:
            raise ValueError("num_envs and capture_hz must be positive")
        if not 0 <= delay_s[0] <= delay_s[1] < math.inf:
            raise ValueError("delay_s must be a finite and ordered non-negative range")
        noise_range = (noise_std_m, noise_std_m) if isinstance(noise_std_m, Real) else tuple(noise_std_m)
        if len(noise_range) != 2 or not 0 <= noise_range[0] <= noise_range[1] < math.inf:
            raise ValueError("noise_std_m must be a finite non-negative scalar or an ordered range")
        self.period = 1 / capture_hz
        self.delay_s = delay_s
        self.noise_std_m = noise_std_m
        self._noise_range_m = noise_range
        self.generator = generator
        self._capacity = math.ceil(delay_s[1] * capture_hz) + 3
        self._envs = torch.arange(num_envs, device=device)
        shape = (num_envs, self._capacity)
        self._points = torch.zeros((*shape, 3), device=device, dtype=dtype)
        self._valid = torch.zeros(shape, device=device, dtype=torch.bool)
        self._capture_time = torch.full(shape, -torch.inf, device=device, dtype=torch.float64)
        self._due_time = torch.full_like(self._capture_time, torch.inf)
        self._next_capture = torch.full((num_envs,), torch.inf, device=device, dtype=torch.float64)
        self._delay = torch.zeros_like(self._next_capture)
        self._noise_std_m = torch.zeros_like(self._next_capture)
        self._next_slot = torch.zeros_like(self._envs)

    def _env_ids(self, env_ids: Tensor | None) -> Tensor:
        return self._envs if env_ids is None else env_ids.to(device=self._envs.device, dtype=torch.long)

    @torch.no_grad()
    def reset(self, now: float, env_ids: Tensor | None = None) -> None:
        """Clear selected environments and sample their delay and noise once per episode."""
        envs = self._env_ids(env_ids)
        self._points[envs] = 0
        self._valid[envs] = False
        self._capture_time[envs] = -torch.inf
        self._due_time[envs] = torch.inf
        self._next_capture[envs] = now
        self._next_slot[envs] = 0
        low, high = self.delay_s
        uniform = torch.rand(envs.shape, device=envs.device, dtype=torch.float64, generator=self.generator)
        self._delay[envs] = low + (high - low) * uniform
        low, high = self._noise_range_m
        if low == high:
            self._noise_std_m[envs] = low
        else:
            uniform = torch.rand(envs.shape, device=envs.device, dtype=torch.float64, generator=self.generator)
            self._noise_std_m[envs] = low + (high - low) * uniform

    @property
    def sampled_delay_s(self) -> Tensor:
        """Copy the current per-environment delays in seconds."""
        return self._delay.clone()

    @property
    def sampled_noise_std_m(self) -> Tensor:
        """Copy the current per-environment noise standard deviations in meters."""
        return self._noise_std_m.clone()

    def capture_due(self, now: float, env_ids: Tensor | None = None) -> Tensor:
        """Report which environments can acquire a frame at this simulation time."""
        return now - self._next_capture[self._env_ids(env_ids)] + 1e-9 >= 0

    @torch.no_grad()
    def capture(
        self,
        now: float,
        points_optical: Tensor,
        valid: Tensor,
        camera_pos_g: Tensor,
        camera_rotation_g: Tensor,
        env_ids: Tensor | None = None,
    ) -> Tensor:
        """Store due detections in G and return a mask in env_ids order."""
        envs = self._env_ids(env_ids)
        next_capture = self._next_capture[envs]
        elapsed = now - next_capture + 1e-9
        sampled = elapsed >= 0
        envs = envs[sampled]
        points = points_optical[sampled]
        finite_and_front = points.isfinite().all(dim=-1) & (points[..., 2] > 0)
        valid = valid[sampled].bool() & finite_and_front
        if self._noise_range_m[1]:
            measured = points[valid]
            noise = torch.randn(measured.shape, device=points.device, dtype=points.dtype, generator=self.generator)
            std = self._noise_std_m[envs[valid]].to(points.dtype).unsqueeze(-1)
            points[valid] = measured + std * noise
        points_g = camera_pos_g[sampled] + _rotate(camera_rotation_g[sampled], points)
        valid &= points_g.isfinite().all(dim=-1)
        slot = self._next_slot[envs]
        self._points[envs, slot] = torch.where(valid.unsqueeze(-1), points_g, 0)
        self._valid[envs, slot] = valid
        self._capture_time[envs, slot] = now
        self._due_time[envs, slot] = now + self._delay[envs]
        self._next_slot[envs] = (slot + 1) % self._capacity
        ticks = torch.floor(elapsed[sampled] / self.period) + 1
        self._next_capture[envs] = next_capture[sampled] + self.period * ticks
        return sampled

    @torch.no_grad()
    def read(self, now: float) -> BallObservation:
        """Read latest delivered frame; a delivered miss replaces an older hit."""
        ready = self._due_time <= now + 1e-9
        capture_times = torch.where(ready, self._capture_time, -torch.inf)
        captured_at, slots = capture_times.max(dim=-1)
        received = captured_at.isfinite()
        valid = received & self._valid[self._envs, slots]
        points = self._points[self._envs, slots]
        return BallObservation(
            points_g=torch.where(valid.unsqueeze(-1), points, 0),
            valid=valid,
            captured_at=torch.where(received, captured_at, 0),
            received=received,
        )
