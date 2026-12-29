"""Front-foot relative observations for the registered catch_v2 planner."""

from hashlib import sha256
from pathlib import Path

import torch

from isaaclab.utils.configclass import configclass

from shoumen.ego_clock import DECISIONS_PER_CAPTURE
from shoumen.learning.keeper_execution import ExecutionRewardMixin
from shoumen.learning.keeper_interception import CaptureRewardMixin
from shoumen.learning.keeper_save_env import SaveRewardMixin
from shoumen.learning.shot_reward import CATCH_V2
from shoumen.perception.ego_fusion import exposure
from shoumen.perception.head_camera import CameraMount
from shoumen.perception.relative_memory import relative_measurement
from shoumen.perception.relative_track import RelativeTrack, egocentric_observation
from shoumen.sim.lab31_backend import KeeperPitchRuntime
from shoumen.sim.low_level import ACTIVE_STEPS, PHYSICS_HZ

from .planner_env import PlannerEnv, PlannerEnvCfg


@configclass
class RelativePlannerEnvCfg(PlannerEnvCfg):
    vision_mode: str = "relative-depth"
    predictor_path: str | None = None
    require_depth_cnn: bool = False
    require_depth_32: bool = False
    planner_reward: str = CATCH_V2


class RelativePlannerEnv(ExecutionRewardMixin, SaveRewardMixin, CaptureRewardMixin, KeeperPitchRuntime, PlannerEnv):
    default_cfg_type = RelativePlannerEnvCfg

    def __init__(self, cfg=None, render_mode=None, **kwargs):
        cfg = (cfg or self.default_cfg_type()).copy()
        if (cfg.vision_mode != "relative-depth" or cfg.planner_reward != CATCH_V2
                or cfg.allow_legacy_skills or not cfg.predictor_path):
            raise ValueError("The relative-depth task needs catch_v2, grip skills and a frozen GRU predictor")
        # Reuse the depth-only renderer constructor without changing the fingerprint
        # of the original PlannerEnv used by previously trained catch_v2 checkpoints.
        cfg.vision_mode = "ego-depth"
        super().__init__(cfg, render_mode, **kwargs)

    def _init_sim(self, render_mode=None, **kwargs):
        super()._init_sim(render_mode, **kwargs)
        self.cfg.vision_mode = "relative-depth"
        self._mount = CameraMount.from_json(self.cfg.calibration)
        self._track = RelativeTrack(self.num_envs, self.device, self.cfg.predictor_path)
        if self.cfg.require_depth_32 and not self._track.pooled:
            raise ValueError("This launch requires depth pooled to 32x32 before convolution")
        if self.cfg.require_depth_cnn and not self._track.cnn:
            raise ValueError("A CNN with a 52-channel GRU is required by this launch")
        if self._track.cnn:
            self._camera.detector = self._track.detector
        if self._track.fused:
            calibration = sha256(Path(self.cfg.calibration).read_bytes()).hexdigest()
            if self._track.calibration_sha256 != calibration:
                raise ValueError("Use the camera calibration that matches the synchronized GRU")
            self._rates_rng = torch.Generator(device=self.device).manual_seed(self.cfg.seed ^ 0x7195)

    def reset(self, *, seed=None, options=None):
        if seed is not None and hasattr(self, "_rates_rng"):
            self._rates_rng.manual_seed(seed ^ 0x7195)
        return super().reset(seed=seed, options=options)

    @torch.no_grad()
    def _capture(self, ids=None):
        # Explicit indices mean a time-zero reset exposure. During step(),
        # the episode counter advances *after* this call, independently per lane.
        if ids is None and DECISIONS_PER_CAPTURE > 1:
            if hasattr(self._camera, "advance_controls"):
                self._camera.advance_controls()
            due = (self.episode_length_buf + 1).remainder(DECISIONS_PER_CAPTURE) == 0
            ids = due.nonzero(as_tuple=True)[0]
            if not ids.numel():
                return
        rows = slice(None) if ids is None else ids
        fb = self.body.feedback()
        # The simulator generates local optical, IMU and encoder measurements.
        # Neither the world pose nor the simulated ball state enters the estimator.
        optical, valid, *descriptor = self._camera.optical_detection(self.body.manager.get_state_0(), fb.base_pose, ids)
        q, tilt = fb.q[rows], fb.rpy[rows, :2]
        if self.cfg.randomize:
            delta = torch.randn((len(q), 14), device=self.device, generator=self._vision_rng) * .005
            q, tilt = q + delta[:, :12], tilt + delta[:, 12:]
        if self._track.fused:
            dq, gyro = self.body.proprioceptive_rates(fb, rows)
            measurement = exposure(optical, q, tilt, self._mount, self.body.stance, dq, gyro,
                                   noise_rng=self._rates_rng if self.cfg.randomize else None)
        else:
            measurement = relative_measurement(optical, q, tilt, self._mount)
        if self._track.cnn:
            feature, = descriptor
            measurement = torch.cat((measurement, feature), -1)
        self._track.capture(measurement, valid, self._ticks / PHYSICS_HZ,
                            self._camera.buffer.sampled_delay_s, ids)

    def _delivered(self, ids=None):
        return self._track.read(self._ticks / PHYSICS_HZ, ids)

    def _get_observations(self):
        core = self.core
        phase = (core._frame - core._start).clamp(0, ACTIVE_STEPS).float() / ACTIVE_STEPS
        return {"policy": egocentric_observation(
            self._track, self._ticks / PHYSICS_HZ, encoders_imu=core._sensors[:, -6:, :14],
            targets=core._targets[:, -6:], skill=core.skill_ids, coefficients=self._coefficients,
            phase=phase, command_gap=self._command_gap,
        )}
