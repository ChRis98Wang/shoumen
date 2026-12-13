"""Episode-scoped D435i observations for the 30 Hz planner input history."""

from dataclasses import asdict
import math
from pathlib import Path

import numpy as np
import torch

from shoumen.perception.d435i import D435I_PROFILE
from shoumen.perception.head_camera import BALL_DELAY_S, BallObservation, HeadCameraBuffer
from shoumen.perception.rgbd import HeadRGBD


class PlannerVision:
    """Acquire RGB-D in simulation time and deliver delayed detections in frame G."""

    def __init__(self, camera, buffer, *, seed, calibration):
        self.camera = camera
        self.buffer = buffer
        self.calibration = Path(calibration).resolve()
        self._seeds = np.random.SeedSequence(seed)
        self._last_time = None
        self.last_frame = None

    @classmethod
    def for_training(cls, model, *, calibration=Path("runs/calibration/head_camera.json"),
                     position_jitter_m=(0.01, 0.01, 0.01), delay_s=BALL_DELAY_S,
                     noise_std_m=(0.04, 0.06), profile=D435I_PROFILE, seed=None):
        """Use the saved mount and a depth-aligned D435i stream for one Newton world."""
        camera = HeadRGBD.for_training(model, calibration=calibration, position_jitter_m=position_jitter_m,
                                       profile=profile)
        buffer = HeadCameraBuffer(1, capture_hz=profile.fps, delay_s=delay_s, noise_std_m=noise_std_m,
                                  generator=torch.Generator(device="cpu"))
        return cls(camera, buffer, seed=seed, calibration=calibration)

    def reset_episode(self, now, origin_w, rotation_g_to_w, *, seed=None) -> dict:
        """Fix the episode frame and return the applied camera and noise parameters for logging."""
        origin = torch.as_tensor(origin_w, dtype=torch.float32, device="cpu")
        rotation = torch.as_tensor(rotation_g_to_w, dtype=torch.float32, device="cpu")
        if origin.shape != (3,) or rotation.shape != (3, 3) or not math.isfinite(now):
            raise ValueError("Expected finite simulation time, world origin [3], and G-to-world rotation [3,3]")
        orthonormal = torch.allclose(rotation.T @ rotation, torch.eye(3), atol=1e-5, rtol=0)
        if not origin.isfinite().all() or not orthonormal or torch.linalg.det(rotation) < 0:
            raise ValueError("Expected a finite origin and a proper G-to-world rotation matrix")
        if seed is None:
            seed = int(self._seeds.spawn(1)[0].generate_state(1, dtype=np.uint64)[0])
        mount_seed, buffer_seed = np.random.SeedSequence(seed).generate_state(2, dtype=np.uint64)
        mount = self.camera.reset_episode(seed=int(mount_seed))
        self.buffer.generator.manual_seed(int(buffer_seed))
        self.buffer.reset(float(now))
        self._origin_w = origin.clone()
        self._world_to_g = rotation.T.contiguous().clone()
        self._last_time = float(now)
        self.last_frame = None
        return {
            "seed": int(seed), "camera_model": "RealSense D435i", "calibration": str(self.calibration),
            "mount": asdict(mount), "delay_s": self.buffer.sampled_delay_s.item(),
            "noise_std_m": self.buffer.sampled_noise_std_m.item(), "intrinsics": self.camera.intrinsics.tolist(),
        }

    @torch.no_grad()
    def observe(self, now, state, base_pose_xyzw) -> BallObservation:
        """Take at most one due frame and return only detections delivered by now."""
        if self._last_time is None:
            raise RuntimeError("Call reset_episode before observing the planner camera")
        now = float(now)
        if not math.isfinite(now) or now < self._last_time:
            raise ValueError("Use finite, nondecreasing simulation time within each episode")
        if self.buffer.capture_due(now).item():
            frame = self.camera.observe(state, base_pose_xyzw)
            pos_g = self._world_to_g @ (frame.camera_pos_w - self._origin_w)
            rot_g = self._world_to_g @ frame.camera_rotation_w
            self.buffer.capture(now, frame.point_optical[None], torch.tensor([frame.valid]), pos_g[None], rot_g[None])
            self.last_frame = frame
        self._last_time = now
        return self.buffer.read(now)
