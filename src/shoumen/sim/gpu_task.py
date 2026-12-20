"""Batched low-level T1 skill episodes for the CUDA Newton simulator."""

import math
from typing import NamedTuple

import numpy as np
import torch

from shoumen.assets.t1_body import DEFAULT_URDF
from shoumen.learning.front_pair import front_imitation_weight
from shoumen.learning.imitation import KEEPER_V1, LEGACY, VIDEO_V1, validate_imitation_mode
from shoumen.learning.motion import (
    DIVE, JUMP, MOTION_DURATION, SIDESTEP, STAND, _CURVE_SCALE, curve_offsets,
)
from shoumen.learning.observations import skill_observation
from shoumen.learning.rewards import ControlRewardConfig, control_reward
from shoumen.sim.low_level import (
    FILTER_HZ, MAX_TRACKING_ERROR_M,
    QUALITY_FIRST_STEP, QUALITY_LAST_STEP, QUALITY_STEPS, action_scale, reference_table,
)
from shoumen.sim import randomization as limits
from shoumen.timing import (
    ACTIVE_STEPS, EPISODE_STEPS, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL, WAIT_MIN_STEPS, WAIT_MAX_STEPS,
)


WAIT, ACTIVE, RECOVER = range(3)
NO_FAILURE, FALL, SELF_CONTACT, TRACKING_ERROR, SIMULATION_INVALID = range(5)
INVALID_FIELD_NAMES = ("feet", "foot_velocity", "joints", "base_pose", "rpy", "base_velocity",
                       "angular_acceleration", "torque", "tracking", "imitation", "smoothing")
_MOVING_SKILLS = (SIDESTEP, DIVE, JUMP)


class ControlWindow(NamedTuple):
    target: torch.Tensor
    filtered: torch.Tensor
    substeps: int


def _bezier_weights():
    t = np.arange(ACTIVE_STEPS + 1, dtype=float) / ACTIVE_STEPS
    u = 1 - t
    position = np.stack((u**4, 4 * t * u**3, 6 * t**2 * u**2, 4 * t**3 * u, t**4), axis=1)
    cubic = np.stack((u**3, 3 * t * u**2, 3 * t**2 * u, t**3), axis=1)
    velocity = (4 / MOTION_DURATION) * (np.pad(cubic, ((0, 0), (1, 0)))
                                        - np.pad(cubic, ((0, 0), (0, 1))))
    return np.stack((position, velocity), axis=1)


class T1GPUEnv:
    """Run contiguous batches of independent low-level skill episodes.

    Each skill has its own slice in ``skill_slices`` for policy routing. A step
    automatically resets each completed row. ``info['final_observation']`` is
    the pre-reset observation for every row, including for time-limit bootstrap.
    Stage codes are wait=0, active=1, recover=2. Failure codes are none=0,
    fall=1, self-contact=2, tracking error=3, invalid simulation sample=4.
    For an invalid sample there is no usable terminal observation or reward.
    Both are zero-filled and the learner excludes the transition.
    """

    obs_dim = 436
    action_dim = 12

    def __init__(self, num_envs, skills=_MOVING_SKILLS, seed=0, randomize=True,
                 urdf=DEFAULT_URDF, *, device="cuda:0", physics=None, imitation_mode=LEGACY):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.randomize = randomize
        self.imitation_mode = validate_imitation_mode(imitation_mode)
        self._reward_cfg = ControlRewardConfig(imitation_mode=imitation_mode)
        self._rng = torch.Generator(device=self.device)
        self._transport_rng = torch.Generator(device=self.device)
        self._seed(seed)
        self._set_skills(skills)
        if physics is None:
            from shoumen.sim.gpu_physics import T1GPUPhysics
            physics = T1GPUPhysics(num_envs, seed=seed, randomize=randomize, urdf=urdf, device=device)
        self.physics = physics
        plan = getattr(physics, "dr", {"enabled": ("noise", "delay")})
        enabled = plan["enabled"]
        wide = plan.get("preset", "").startswith("deploy-wide")
        noise = limits.WIDE_SENSOR_STD_RAD if wide else limits.SENSOR_STD_RAD
        self._sensor_std = noise if "noise" in enabled else 0.
        self._delay_enabled = "delay" in enabled
        # Wide transport is applied once, at the 500 Hz PD tick in T1NewtonBody.
        self._action_delay_enabled = randomize and "action_delay" in enabled and not wide
        self._bias_enabled = randomize and "bias" in enabled
        encoder = limits.WIDE_ENCODER_BIAS_RAD if wide else limits.ENCODER_BIAS_RAD
        tilt = limits.WIDE_TILT_BIAS_RAD if wide else limits.TILT_BIAS_RAD
        self._bias_scale = self._float_tensor([encoder] * 12 + [tilt] * 2 + [0.0])
        self._initial = self.physics.initial
        self._stance = self.physics.stance
        self._initial_feet = self._local(self._initial.toe_positions)
        self._initial_height = self._initial.base_pose[:, 2]
        self._pose_table = torch.tensor(reference_table(imitation_mode), device=self.device, dtype=torch.float32)
        self._weights = self._float_tensor(_bezier_weights())
        offsets = curve_offsets(imitation_mode)
        self._curve_offsets = self._float_tensor([[(0, 0, 0)] * 4, *(offsets[s] for s in _MOVING_SKILLS)])
        self._curve_scale = self._float_tensor([(0, 0, 0), *(_CURVE_SCALE[s] for s in _MOVING_SKILLS)])
        self._action_scale = self._float_tensor(action_scale(imitation_mode))
        self._max_error = self._float_tensor([0.0, *(MAX_TRACKING_ERROR_M[s] for s in _MOVING_SKILLS)])
        self._all_envs = torch.ones(num_envs, device=self.device, dtype=torch.bool)
        self._recovery_quality = self._stance.new_zeros(num_envs) if imitation_mode == VIDEO_V1 else None
        self._ready = False
        self.view_publisher = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        close = getattr(self.physics, "close", None)
        if close is not None:
            close()

    @property
    def versions(self):
        return getattr(self.physics, "versions", {})

    def _float_tensor(self, values):
        return torch.as_tensor(values, device=self.device, dtype=torch.float32)

    def _seed(self, seed):
        self._rng.manual_seed(seed ^ 0x6A09E667)
        # Independent stream keeps commands, material samples and old noise paired.
        self._transport_rng.manual_seed(seed ^ 0x3F84D5B5)

    def _set_skills(self, skills):
        skills = (skills,) if isinstance(skills, int) else tuple(skills)
        if (not skills or len(skills) > self.num_envs or len(set(skills)) != len(skills)
                or any(skill not in _MOVING_SKILLS for skill in skills)):
            raise ValueError("Specify distinct moving skills 1, 2, 3 and at least one environment per skill")
        self.skill_slices = {}
        ids = []
        size, leftover = divmod(self.num_envs, len(skills))
        for index, skill in enumerate(skills):
            count = size + (index < leftover)
            self.skill_slices[skill] = slice(len(ids), len(ids) + count)
            ids.extend([skill] * count)
        self.skill_ids = torch.tensor(ids, device=self.device, dtype=torch.long)

    def _local(self, world):
        return torch.bmm(world - self.physics.origin[:, None], self.physics.axes)

    def _decode_curves(self, coefficients):
        right = coefficients[:, 1, 1] < 0
        side = 1 - 2 * right.long()
        toe = torch.where(right[:, None], self._initial_feet[:, 1], self._initial_feet[:, 0])
        anchor = torch.where((self.skill_ids == SIDESTEP)[:, None], toe, self._initial_feet.mean(1))
        offsets = self._curve_offsets[self.skill_ids]
        offsets[:, :, 1] *= side[:, None]
        free = anchor[:, None] + offsets + coefficients * self._curve_scale[self.skill_ids, None]
        free[:, :, 2] = torch.maximum(free[:, :, 2], anchor[:, None, 2] - 0.005)
        return side, torch.cat((anchor[:, None], free), dim=1)

    def _noisy_feedback(self, feedback):
        sample = torch.cat((feedback.q, feedback.rpy), dim=1)
        if self.randomize:
            noise = torch.randn(sample.shape, device=self.device, dtype=sample.dtype, generator=self._rng)
            sample += self._sensor_std * noise
            if self._bias_enabled:
                sample += self._sensor_bias
        return sample

    def _reset_episodes(self, mask, side=None):
        start = torch.randint(WAIT_MIN_STEPS, WAIT_MAX_STEPS + 1, (self.num_envs,),
                              device=self.device, generator=self._rng)
        coefficients = 2 * torch.rand((self.num_envs, 4, 3), device=self.device, dtype=self._stance.dtype,
                                      generator=self._rng) - 1
        if side is not None:
            coefficients[:, 1, 1] = side * coefficients[:, 1, 1].abs().clamp_min(1e-6)
        sides, points = self._decode_curves(coefficients)
        delay = torch.randint(limits.SENSOR_DELAY_MAX_FRAMES + 1, (self.num_envs,), device=self.device,
                              generator=self._rng).bool() if self.randomize else torch.zeros_like(mask)
        if not self._delay_enabled:
            delay.zero_()
        if self._bias_enabled or self._action_delay_enabled:
            # Consume both draws even for single-factor deployment ablations.
            lag = torch.randint(2, mask.shape, device=self.device, generator=self._transport_rng).bool()
            bias = torch.rand(self._sensor_bias.shape, device=self.device, generator=self._transport_rng)
            if self._action_delay_enabled:
                self._action_delay = torch.where(mask, lag, self._action_delay)
            if self._bias_enabled:
                self._sensor_bias = torch.where(mask[:, None], (2 * bias - 1) * self._bias_scale, self._sensor_bias)
        sample = self._noisy_feedback(self._initial)
        self._frame = torch.where(mask, 0, self._frame)
        self._start = torch.where(mask, start, self._start)
        self._side = torch.where(mask, sides, self._side)
        self._points = torch.where(mask[:, None, None], points, self._points)
        self._delay = torch.where(mask, delay, self._delay)
        self._previous_sample = torch.where(mask[:, None], sample, self._previous_sample)
        self._filtered = torch.where(mask[:, None], self._stance, self._filtered)
        self._omega = torch.where(mask[:, None], self._initial.base_velocity[:, 3:], self._omega)
        self._feet = torch.where(mask[:, None, None], self._initial_feet, self._feet)
        self._sensors = torch.where(mask[:, None, None], sample[:, None], self._sensors)
        self._targets = torch.where(mask[:, None, None], self._stance, self._targets)
        if self._recovery_quality is not None:
            self._recovery_quality.masked_fill_(mask, 0.0)

    @torch.no_grad()
    def reset(self, side=None, *, seed=None):
        """Reset every row, optionally reseeding episode and physics randomization."""
        if side not in (None, -1, 1):
            raise ValueError("side must be -1, 1 or None")
        if seed is None:
            self.physics.reset()
        else:
            self.physics.reset(seed=seed)
        return self.reset_buffers(seed=seed, side=side)

    def reset_buffers(self, *, seed=None, side=None):
        """Initialize the policy histories after the physics backend has reset."""
        if seed is not None:
            self._seed(seed)
        self._control_frame = 0
        self._frame = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._start = torch.zeros_like(self._frame)
        self._side = torch.zeros_like(self._frame)
        self._points = self._stance.new_zeros((self.num_envs, 5, 3))
        self._delay = torch.zeros_like(self._all_envs)
        self._action_delay = torch.zeros_like(self._all_envs)
        self._sensor_bias = self._stance.new_zeros((self.num_envs, 15))
        self._previous_sample = self._stance.new_zeros((self.num_envs, 15))
        self._filtered = torch.zeros_like(self._initial.q)
        self._omega = torch.zeros_like(self._initial.base_velocity[:, 3:])
        self._feet = torch.zeros_like(self._initial_feet)
        self._sensors = self._stance.new_zeros((self.num_envs, 16, 15))
        self._targets = self._stance.new_zeros((self.num_envs, 15, 12))
        self._reset_episodes(self._all_envs, side)
        self._ready = True
        return self._observation()

    def set_skill(self, skill, *, seed=None):
        """Switch the whole simulator to one skill and restart all episodes."""
        self._set_skills((skill,))
        return self.reset(seed=seed)

    def _command_observation(self, age):
        active = (0 <= age) & (age < ACTIVE_STEPS)
        points = torch.where(active[:, None, None], self._points, self._points[:, :1])
        phase = age.clamp(0, ACTIVE_STEPS).to(self._stance.dtype) / ACTIVE_STEPS
        return points, phase

    def _observation(self):
        points, phase = self._command_observation(self._frame - self._start)
        return skill_observation(points, phase, self._sensors[:, :, :12], self._sensors[:, :, 12:], self._targets)

    @torch.no_grad()
    def begin_control(self, actions):
        """Prepare the same filtered target and physics clock for either backend."""
        if not self._ready:
            raise RuntimeError("Call reset() before stepping the GPU task")
        if (actions.shape != (self.num_envs, self.action_dim) or actions.device != self._stance.device
                or actions.dtype != self._stance.dtype):
            raise ValueError("Expected float32 actions with shape [num_envs, 12] on the simulator device")
        torch._assert_async(actions.abs().le(1.00001).all(), "Expected finite normalized commands in [-1, 1]")
        # Preserve the effective pre-clamp target after any idle mask for diagnostic traces.
        self._raw_target = self._stance + self._action_scale * actions
        target = self._raw_target.clamp(self.physics.lower_limits, self.physics.upper_limits)
        substeps = PHYSICS_STEPS_PER_CONTROL
        dt = substeps / PHYSICS_HZ
        # Transport holds the last *filtered* command for delayed lanes.
        # Observations always contain issued targets, never the hidden lag bit.
        previous = self._filtered if self._action_delay_enabled else None
        self._filtered = self._filtered.lerp(target, -math.expm1(-math.tau * FILTER_HZ * dt))
        applied = (torch.where(self._action_delay[:, None], previous, self._filtered)
                   if previous is not None else self._filtered)
        return ControlWindow(target, applied, substeps)

    def _deployment_signals(self, window):
        """Pre-reset training evidence. Native and scalar Newton instrument every PD tick."""
        stats = getattr(self.physics, "drive_window", None)
        velocity = window.feedback.base_velocity[:, :3]
        if stats is None:
            # Planner never scores the low-level reward. Lightweight kinematics
            # tests likewise have only terminal contacts and no actuator data.
            saturation = overspeed = torch.zeros_like(velocity[:, 0])
            duty = window.loaded.all(1).float()
        else:
            saturation, overspeed, duty = stats.fractions()
        return dict(**(stats.diagnostics() if stats is not None else {}),
                    grip_drive_saturation=saturation, grip_drive_overspeed=overspeed,
                    grip_support_duty=duty, grip_base_speed_xy=velocity[:, :2].norm(dim=1),
                    grip_base_speed_z=velocity[:, 2].clone())

    @torch.no_grad()
    def finish_control(self, control, window):
        """Evaluate feedback from a completed control window, before any autoreset."""
        target, _, substeps = control
        dt = substeps / PHYSICS_HZ
        age = self._frame - self._start
        active = (0 <= age) & (age < ACTIVE_STEPS)
        stage = torch.where(age < 0, WAIT, torch.where(active, ACTIVE, RECOVER))
        phase_index = (age + 1).clamp(0, ACTIVE_STEPS)
        measured = window.feedback

        feet = self._local(measured.toe_positions)
        right = self._side < 0
        sidestep = (self.skill_ids == SIDESTEP)[:, None]
        toe = torch.where(sidestep, torch.where(right[:, None], feet[:, 1], feet[:, 0]), feet.mean(1))
        foot_velocity = (feet - self._feet) / dt
        toe_velocity = torch.where(sidestep, torch.where(right[:, None], foot_velocity[:, 1], foot_velocity[:, 0]),
                                   foot_velocity.mean(1))
        desired = torch.bmm(self._weights[phase_index], self._points)
        desired_position = torch.where(active[:, None], desired[:, 0], self._points[:, 0])
        desired_velocity = torch.where(active[:, None], desired[:, 1], 0.0)
        ref = self._pose_table[torch.where(active, self.skill_ids, STAND), right.long(), phase_index]
        height = measured.base_pose[:, 2]
        omega = measured.base_velocity[:, 3:]
        angular_acceleration = (omega - self._omega) / dt
        shaping = {}
        if self.imitation_mode == KEEPER_V1:
            shaping["front_imitation_weight"] = front_imitation_weight(self.skill_ids, phase_index)
        if self._recovery_quality is not None:
            shaping["recovery_quality"] = torch.where(stage == RECOVER, self._recovery_quality, 1.0)
        reward = control_reward(
            toe_position=toe, desired_toe_position=desired_position,
            toe_velocity=toe_velocity, desired_toe_velocity=desired_velocity,
            joint_position=measured.q, reference_joint_position=ref[:, :12],
            base_height=height, reference_base_height=self._initial_height + ref[:, 12],
            base_orientation_rpy=measured.rpy, reference_base_orientation_rpy=self._initial.rpy + ref[:, 13:],
            base_angular_velocity=omega, base_angular_acceleration=angular_acceleration,
            joint_torque=window.torque,
            cfg=self._reward_cfg, skill_active=active, **shaping,
        )
        if self._recovery_quality is not None:
            quality_window = active & (phase_index >= QUALITY_FIRST_STEP) & (phase_index <= QUALITY_LAST_STEP)
            self._recovery_quality += torch.where(quality_window, reward.imitation / QUALITY_STEPS, 0.0)
        error = torch.linalg.vector_norm(toe - desired_position, dim=1)
        up_z = measured.rpy[:, 0].cos() * measured.rpy[:, 1].cos()
        fall = (height < 0.16) | (up_z < 0.35)
        lost_track = active & (error > self._max_error[self.skill_ids])
        failure = torch.where(fall, FALL, torch.where(window.collision, SELF_CONTACT,
                                                     torch.where(lost_track, TRACKING_ERROR, NO_FAILURE)))
        # Some reward inputs, including joint torque, are invisible to the actor.
        # Track faults on device so a single corrupt world can be reset independently.
        measurements = (feet, foot_velocity, measured.q, measured.base_pose, measured.rpy,
                        measured.base_velocity, angular_acceleration, window.torque,
                        reward.tracking, reward.imitation, reward.smoothing)
        invalid_fields = torch.zeros_like(self._frame)
        for bit, field in enumerate(measurements):
            invalid_fields |= (~field.reshape(self.num_envs, -1).isfinite().all(1)).long() << bit
        invalid = invalid_fields != 0
        failure = torch.where(invalid, SIMULATION_INVALID, failure)
        recovered = (window.loaded.all(1) & ((height - self._initial_height).abs() < 0.055)
                     & (up_z > math.cos(math.radians(12))) & ((measured.q - self._stance).abs().amax(1) < 0.25))

        sample = self._noisy_feedback(measured)
        delayed = torch.where(self._delay[:, None], self._previous_sample, sample)
        self._sensors = torch.cat((self._sensors[:, 1:], delayed[:, None]), dim=1)
        self._targets = torch.cat((self._targets[:, 1:], target[:, None]), dim=1)
        self._previous_sample, self._feet, self._omega = sample, feet, omega
        self._frame += 1
        self._control_frame += 1
        terminated = failure != NO_FAILURE
        truncated = (self._frame == EPISODE_STEPS) & ~terminated
        # Fixed reset frame for pre-reset drift diagnostics. Never an actor input.
        base_xy = self._local(measured.base_pose[:, None, :3])[:, 0, :2]
        info = dict(
            final_observation=self._observation().masked_fill(invalid[:, None], 0),
            stage=stage, failure=failure, simulation_invalid=invalid, invalid_fields=invalid_fields,
            side=self._side, physics_steps=torch.full_like(self._frame, substeps), tracking_error_m=error,
            base_z_m=height, base_y_m=base_xy[:, 1], base_xy_m=base_xy,
            rpy_rad=measured.rpy, toe_xyz_m=feet,
            foot_load=window.loaded, single_step_airborne=window.airborne, recovered=recovered & ~invalid,
            tracking=reward.tracking, imitation=reward.imitation, smoothing=reward.smoothing,
        )
        if self.view_publisher is not None:
            self.view_publisher.publish_if_requested(self.physics, self.skill_slices, stage, self._side,
                                                     self._control_frame)
        return reward.total.masked_fill(invalid, 0), terminated, truncated, info

    @torch.no_grad()
    def step(self, actions):
        control = self.begin_control(actions)
        window = self.physics.step(control.filtered, control.substeps)
        reward, terminated, truncated, info = self.finish_control(control, window)
        done = terminated | truncated
        self.physics.reset(done)
        self._reset_episodes(done)
        return self._observation(), reward, terminated, truncated, info
