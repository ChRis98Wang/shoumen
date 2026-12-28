"""One T1 egocentric Planner. No world-state provider, simulator or motor transport."""

import math
from pathlib import Path

import torch
from torch import nn

from shoumen.assets.t1_joints import STANDING
from shoumen.ego_clock import CONTROLS_PER_STEP, PLANNER_HZ, PLANNER_PREPARATION_STEPS
from shoumen.timing import ACTION_STEPS, CONTROL_HZ, PHYSICS_HZ
from shoumen.keeper_export import restore_actors
from shoumen.low_level_replay import KeeperReplay
from shoumen.learning.goal_curve import CURVE_PROFILE
from shoumen.learning.front_pair import GAP_DEFAULT_M, GAP_MAX_M, GAP_MIN_M, decode_gap
from shoumen.perception.depth_cnn import CHANNELS
from shoumen.perception.ego_depth import EGO
from shoumen.perception.ego_fusion import FORECAST_STEPS, exposure, fusion_layout
from shoumen.perception.head_camera import CameraMount
from shoumen.perception.relative_track import RelativeTrack, egocentric_observation, forecast_ready
from shoumen.perception.tof import RectifiedToF


ACTOR_FORMAT = "shoumen-egocentric-actor-v1"


class _Actor(nn.Module):
    """Inference subset of EgoDepthPolicy, without the training registry or critic."""

    def __init__(self, policy, skills):
        super().__init__()
        if (not skills or 0 not in skills or not any(i != 0 for i in skills)
                or any(type(i) is not int or i not in range(4) for i in skills)):
            raise ValueError("Invalid Planner skill mask")
        self.actor = nn.Sequential(nn.Linear(205, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU())
        self.skill_head = nn.Linear(128, 4)
        self.mean = nn.Linear(128, 13)
        state = {k: v for k, v in policy.items() if k.startswith(("actor.", "skill_head.", "mean."))}
        self.load_state_dict(state, strict=True)
        if not all(p.isfinite().all() for p in self.parameters()):
            raise ValueError("Nonfinite Planner weights")
        self.register_buffer("allowed", torch.tensor([i in skills for i in range(4)]), persistent=False)
        self.eval().requires_grad_(False)

    def forward(self, obs):
        features = self.actor(obs)
        # Last forecast valid and previous skill == stand. No externally supplied gate.
        ready = forecast_ready(obs)
        mask = self.allowed & torch.stack((torch.ones_like(ready), ready, ready, ready), 1)
        skill = self.skill_head(features).masked_fill(~mask, -torch.inf).argmax(1, keepdim=True)
        command = self.mean(features).tanh().masked_fill(skill == 0, 0.)
        return torch.cat((skill.float(), command), 1)


def _load_actor(saved, track, device):
    if saved.get("format") not in ("shoumen-planner-ppo-v1", ACTOR_FORMAT) or not track.pooled:
        raise ValueError("Expected a Planner checkpoint and a frozen 32x32 CNN/GRU")
    identity = saved["identity"]
    if identity.get("curve_profile", "legacy") != CURVE_PROFILE:
        raise ValueError("Planner and Keeper curve_profile differ. Check SHOUMEN_KEEPER_CURVE.")
    expected = dict(
        vision_mode="relative-depth", planner_reward="catch_v2", legacy_baseline=False,
        action_protocol="wait-for-relative-forecast-conditional-command-v1",
        observation_protocol="relative-depth-pool32-proprio-gru-v4",
        obs_dim=205, action_dim=14, continuous_action_dim=13,
        planner_hz=PLANNER_HZ, control_hz=CONTROL_HZ, physics_hz=PHYSICS_HZ,
        predictor_shape=[4, 52], forecast_steps=list(FORECAST_STEPS), activation="ELU",
        predictor_sha256=track.sha256, predictor_protocol=track.protocol,
        calibration_sha256=track.calibration_sha256, fused_sensors=fusion_layout(cnn=True, pooled=True),
        gap_command_m=[GAP_MIN_M, GAP_MAX_M],
    )
    for key, value in expected.items():
        if identity.get(key) != value:
            raise ValueError(f"Incompatible egocentric Planner field: {key}")
    if identity["catch"]["preparation_steps"] != PLANNER_PREPARATION_STEPS:
        raise ValueError("Mismatched skill preparation clock")
    with torch.random.fork_rng(devices=[]):
        return _Actor(saved["policy"], identity["skills"]).to(device)


class EgocentricPlanner:
    """Call reset once per attempt, push_depth on arrival and control at 50 Hz.

    Inputs are single-robot arrays in SI units. All times are monotonic seconds
    on the same clock. Serialize callbacks. The only output is a high-level request.
    """

    def __init__(self, checkpoint, *, mount, intrinsics, radial, predictor=None, device="cpu"):
        if not isinstance(mount, CameraMount) or not isinstance(radial, bool):
            raise ValueError("Provide the measured CameraMount and an explicit radial flag")
        if (len(mount.translation_m) != 3 or len(mount.optical_to_base_xyzw) != 4
                or not all(math.isfinite(v) for v in (*mount.translation_m, *mount.optical_to_base_xyzw))
                or not math.isclose(math.hypot(*mount.optical_to_base_xyzw), 1., abs_tol=1e-5)):
            raise ValueError("Expected a finite camera mount with a unit xyzw quaternion")
        self.mount = mount
        self.tof = RectifiedToF(intrinsics, device=device, radial=radial)
        self.stance = torch.tensor(STANDING, device=device, dtype=torch.float32)
        self.device = self.stance.device
        path = Path(checkpoint)
        self._track = RelativeTrack(1, device, predictor if predictor is not None else path.with_name("predictor.pt"))
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self._actor = _load_actor(saved, self._track, device)
        self._epoch = None
        self.last_observation = None

    def _vector(self, value, width):
        vector = torch.as_tensor(value, device=self.device, dtype=torch.float32)
        if vector.shape != (width,) or not vector.isfinite().all():
            raise ValueError(f"Expected {width} finite sensor or command values")
        return vector

    def _time(self, stamp):
        if self._epoch is None:
            raise RuntimeError("Call reset before delivering measurements")
        if not math.isfinite(stamp):
            raise ValueError("Expected a finite timestamp in seconds")
        return float(stamp) - self._epoch

    @torch.inference_mode()
    def reset(self, stamp_s, *, q, tilt):
        """Start a new attempt in stance. Flush all pending images and action state."""
        if not math.isfinite(stamp_s):
            raise ValueError("Invalid reset time")
        row = torch.cat((self._vector(q, 12), self._vector(tilt, 2)))
        self._track.reset(slice(None))
        self._epoch = float(stamp_s)
        self._last_frame = -math.inf
        self._time_s = 0.
        self._ticks = 0
        self._start = None
        self._sensors = row.repeat(1, 6, 1)
        self._targets = self.stance.repeat(1, 6, 1)
        self._skill = torch.zeros(1, device=self.device, dtype=torch.long)
        self._coefficients = self.stance.new_zeros(1, 12)
        self._gap = self.stance.new_full((1,), GAP_DEFAULT_M)
        self.last_observation = None

    @torch.inference_mode()
    def push_depth(self, exposure_s, received_s, *, depth_m, q, tilt, dq, gyro):
        """Use the body sample synchronized to exposure, never the arrival-time posture."""
        stamp, ready = self._time(exposure_s), self._time(received_s)
        if ready < stamp:
            raise ValueError("Exposure time cannot follow delivery")
        if stamp < 0 or stamp <= self._last_frame + 1e-7 or max(ready, self._time_s) - stamp > EGO.max_age_s + 1e-6:
            return False
        if depth_m is None:
            # A known missed exposure still carries synchronous IMU/encoder readings.
            optical = self.stance.new_zeros(1, 3)
            valid = torch.zeros(1, dtype=torch.bool, device=self.device)
            feature = self.stance.new_zeros(1, CHANNELS)
        else:
            depth = torch.as_tensor(depth_m, device=self.device)
            if not depth.is_floating_point():
                raise ValueError("Convert raw ToF units to floating-point metres before push_depth")
            z = self.tof(depth.float().unsqueeze(0))
            optical, valid, feature = self._track.detector(z)
        sample = exposure(optical, self._vector(q, 12)[None], self._vector(tilt, 2)[None],
                          self.mount, self.stance, self._vector(dq, 12)[None], self._vector(gyro, 3)[None])
        delay = torch.tensor([ready - stamp], device=self.device, dtype=torch.float64)
        self._track.capture(torch.cat((sample, feature), 1), valid, stamp, delay)
        self._last_frame = stamp
        return True

    @torch.inference_mode()
    def control(self, stamp_s, *, q, tilt, target):
        """Record a completed 50 Hz cycle. Return None between decisions or a [14] tensor.

        target is the clipped, pre-filter joint target for the completed cycle.
        Only a nonzero skill requests a new action. A wait does not cancel an earlier skill.
        """
        now = self._time(stamp_s)
        dt = now - self._time_s
        if dt <= 0:
            raise ValueError("Control timestamps must increase")
        # Do not combine fresh camera data with pre-interruption control history.
        if not .5 <= dt * CONTROL_HZ < 1.5:
            self._epoch = None
            self.last_observation = None
            raise ValueError("Expected consecutive 50 Hz control windows. Reset in stance before reuse.")
        row = torch.cat((self._vector(q, 12), self._vector(tilt, 2)))
        target = self._vector(target, 12)
        self._sensors = torch.cat((self._sensors[:, 1:], row[None, None]), 1)
        self._targets = torch.cat((self._targets[:, 1:], target[None, None]), 1)
        self._time_s = now
        self._ticks += 1
        if self._ticks % CONTROLS_PER_STEP:
            return None
        age = 0 if self._start is None else self._ticks - self._start
        phase = self.stance.new_tensor([max(0, min(age, ACTION_STEPS)) / ACTION_STEPS])
        obs = egocentric_observation(
            self._track, now, encoders_imu=self._sensors, targets=self._targets,
            skill=self._skill, coefficients=self._coefficients, phase=phase, command_gap=self._gap,
        )
        if not obs.isfinite().all():
            raise FloatingPointError("Invalid egocentric observation")
        action = self._actor(obs)
        if not action.isfinite().all():
            raise FloatingPointError("Invalid Planner output")
        self.last_observation = obs[0]
        if action[0, 0] != 0:
            self._skill = action[:, 0].long()
            self._coefficients = action[:, 1:13].clone()
            self._gap = decode_gap(action[:, 13])
            self._start = self._ticks + PLANNER_PREPARATION_STEPS
        return action[0]


class _PlannerReplay(KeeperReplay):
    """Enter the frozen Keeper's preview at the same negative phase as simulation."""

    def _submit(self, request):
        waiting = self._age is None
        super()._submit(request)
        if waiting and self._age is not None:
            self._age = -PLANNER_PREPARATION_STEPS


def load_planner_replay(path, *, low_level_sha256=None):
    """Load a low-level CPU replay aligned to the selected Planner timing profile."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return _PlannerReplay(restore_actors(payload, low_level_sha256=low_level_sha256))
