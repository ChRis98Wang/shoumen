"""Episode dynamics and measurement randomization for the Isaac Lab Newton T1."""

import math

import numpy as np

from shoumen.timing import CONTROL_HZ, EPISODE_STEPS, PHYSICS_HZ


GROUND_FRICTION = (0.5, 4.5)  # IROS 2023, §III-C
# The IROS text also prints (0.5, 4.5) for restitution, including values
# above one. Use the physical interval stated in arXiv:2210.04435v1.
GROUND_RESTITUTION = (0.0, 0.5)
FORCE_BOUND_N = (1.0, 1.0, 1.0)  # IROS 2023, §III-C
TORQUE_BOUND_NM = (12.5, 3.0, 3.0)

# T1 engineering ranges. The goalkeeper paper does not list these values.
INERTIAL_SCALE = (0.90, 1.10)
COM_BOUND_M = 0.003
GAIN_SCALE = (0.80, 1.20)  # Independent multipliers for each leg joint's Kp and Kd.
SENSOR_STD_RAD = 0.005
# Uncalibrated stress envelopes for the deploy preset, fixed per episode.
ENCODER_BIAS_RAD = 0.005
TILT_BIAS_RAD = 0.010
SENSOR_DELAY_MAX_FRAMES = 1
PULSE_DURATION_S = 0.050

# Engineering envelopes for deploy-wide. Keep historical deploy/baseline intact.
# Contact coefficients here refer to the XPBD rigid robot–ground pair.
WIDE_GROUND_FRICTION = (0.1, 4.5)
WIDE_FRICTION_SPLIT = 1.5
WIDE_LOW_PROBABILITY = 0.75
WIDE_RESTITUTION = (0.0, 0.5)
WIDE_ROLLING_FRICTION = (0.005, 0.030)
WIDE_MASS_INERTIA = (0.80, 1.20)
WIDE_COM = 0.010
WIDE_PAYLOAD_KG = (-0.5, 1.0)  # Reproduce the original deploy-wide checkpoints.
PAYLOAD_3KG = (0.0, 3.0)  # Added to BASELINK after independent link scaling.
WIDE_MOTOR_STRENGTH = (0.90, 1.20)
WIDE_PD_BIAS = 0.010
WIDE_ACTION_DELAY_TICKS = (0, 4, 5, 6, 7, 8, 10)
WIDE_FORCE = (10.0, 10.0, 10.0)
WIDE_SENSOR_STD_RAD = 0.0075
WIDE_ENCODER_BIAS_RAD = 0.010
WIDE_TILT_BIAS_RAD = 0.020


class DynamicsRandomization:
    """Randomize a T1 and its ground from their immutable nominal values.

    Construct after Isaac Lab builds the native model, one instance per robot
    and ground. Reset before the episode's first step. Construct again after
    a hard simulator rebuild, which creates a different model. Enable XPBD
    restitution on the solver configuration if the sampled material should
    contribute to bounce. Ground coefficients are per-shape coefficients.
    """

    def __init__(self, manager, ground_id, robot, rng: np.random.Generator, enabled=True,
                 *, dt=1 / PHYSICS_HZ, episode_seconds=EPISODE_STEPS / CONTROL_HZ):
        if not math.isfinite(dt) or dt <= 0 or not math.isfinite(episode_seconds) or episode_seconds <= 0:
            raise ValueError("dt and episode_seconds must be finite and positive")
        model = manager.get_model()
        if str(model.device) != "cpu":
            raise ValueError("DynamicsRandomization expects the eager Newton CPU model")
        self.manager = manager
        self.model = model
        self.ground_id = ground_id
        self.base_id = robot.base_id
        self.rng = rng
        self.enabled = enabled
        self.dt = dt
        self.episode_ticks = max(1, round(episode_seconds / dt))
        self.pulse_ticks = min(self.episode_ticks, max(1, round(PULSE_DURATION_S / dt)))
        self.body_ids = np.asarray(sorted(set(robot.body_ids.values())), dtype=np.int64)
        self._nominal_mass = model.body_mass.numpy()[self.body_ids].copy()
        self._nominal_inv_mass = model.body_inv_mass.numpy()[self.body_ids].copy()
        self._nominal_inertia = model.body_inertia.numpy()[self.body_ids].copy()
        self._nominal_inv_inertia = model.body_inv_inertia.numpy()[self.body_ids].copy()
        self._nominal_com = model.body_com.numpy()[self.body_ids].copy()
        self._nominal_friction = float(model.shape_material_mu.numpy()[ground_id])
        self._nominal_restitution = float(model.shape_material_restitution.numpy()[ground_id])
        self.kp_scale = np.ones(12)
        self.kd_scale = np.ones(12)
        self.feedback_delay_steps = 0
        self._previous_feedback = None
        self._last_perturb_tick = None
        self._pulse_start = 0
        self._pulse_end = 0
        self._wrench_body = np.zeros(6)

    @staticmethod
    def _set_rows(buffer, rows, value):
        host = buffer.numpy().copy()
        host[rows] = value
        buffer.assign(host)

    def reset(self) -> dict:
        """Sample and apply an episode configuration, clearing sensor history."""
        from newton import ModelFlags

        if self.manager.get_model() is not self.model:
            raise RuntimeError("Recreate DynamicsRandomization after rebuilding the Newton model")
        count = len(self.body_ids)
        if self.enabled:
            mass_scale = self.rng.uniform(*INERTIAL_SCALE, size=count)
            inertia_scale = self.rng.uniform(*INERTIAL_SCALE, size=count)
            com_offset = self.rng.uniform(-COM_BOUND_M, COM_BOUND_M, size=(count, 3))
            friction = float(self.rng.uniform(*GROUND_FRICTION))
            restitution = float(self.rng.uniform(*GROUND_RESTITUTION))
            self.kp_scale = self.rng.uniform(*GAIN_SCALE, size=12)
            self.kd_scale = self.rng.uniform(*GAIN_SCALE, size=12)
            self.feedback_delay_steps = int(self.rng.integers(SENSOR_DELAY_MAX_FRAMES + 1))
            self._pulse_start = int(self.rng.integers(self.episode_ticks - self.pulse_ticks + 1))
            self._pulse_end = self._pulse_start + self.pulse_ticks
            bounds = np.asarray((*FORCE_BOUND_N, *TORQUE_BOUND_NM))
            self._wrench_body = self.rng.uniform(-bounds, bounds)
        else:
            mass_scale = inertia_scale = np.ones(count)
            com_offset = np.zeros((count, 3))
            friction = self._nominal_friction
            restitution = self._nominal_restitution
            self.kp_scale = np.ones(12)
            self.kd_scale = np.ones(12)
            self.feedback_delay_steps = 0
            self._pulse_start = self._pulse_end = 0
            self._wrench_body = np.zeros(6)

        model = self.model
        ids = self.body_ids
        inertia_scale_3d = inertia_scale[:, None, None]
        self._set_rows(model.body_mass, ids, self._nominal_mass * mass_scale)
        self._set_rows(model.body_inv_mass, ids, self._nominal_inv_mass / mass_scale)
        self._set_rows(model.body_inertia, ids, self._nominal_inertia * inertia_scale_3d)
        self._set_rows(model.body_inv_inertia, ids, self._nominal_inv_inertia / inertia_scale_3d)
        self._set_rows(model.body_com, ids, self._nominal_com + com_offset)
        self._set_rows(model.shape_material_mu, self.ground_id, friction)
        self._set_rows(model.shape_material_restitution, self.ground_id, restitution)
        # The eager manager delivers these to XPBD before the next solver step.
        self.manager.add_model_change(ModelFlags.BODY_INERTIAL_PROPERTIES)
        self.manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        self._last_perturb_tick = None
        self._previous_feedback = None

        return {
            "enabled": bool(self.enabled),
            "ground_friction": friction,
            "ground_restitution": restitution,
            "ground_restitution_source": "arXiv v1; IROS 2023 prints [0.5, 4.5]",
            "links_native_body_ids": ids.tolist(),
            "link_mass_scale": mass_scale.tolist(),
            "link_inertia_scale": inertia_scale.tolist(),
            "link_com_offset_m": com_offset.tolist(),
            "leg_kp_scale": self.kp_scale.tolist(),
            "leg_kd_scale": self.kd_scale.tolist(),
            "feedback_noise_std_rad": SENSOR_STD_RAD if self.enabled else 0.0,
            "feedback_delay_frames": self.feedback_delay_steps,
            "pulse_start_tick": self._pulse_start,
            "pulse_end_tick_exclusive": self._pulse_end,
            "pulse_start_s": self._pulse_start * self.dt,
            "pulse_duration_s": (self._pulse_end - self._pulse_start) * self.dt,
            "base_force_body_n": self._wrench_body[:3].tolist(),
            "base_torque_body_nm": self._wrench_body[3:].tolist(),
        }

    def perturb(self, tick: int) -> bool:
        """Stage the current pulse sample before sim.step, once per physics tick."""
        import warp as wp

        if not self._pulse_start <= tick < self._pulse_end or tick == self._last_perturb_tick:
            return False
        state = self.manager.get_state_0()
        body_orientation = wp.quat(*state.body_q.numpy()[self.base_id, 3:7])
        force = wp.quat_rotate(body_orientation, wp.vec3(*self._wrench_body[:3]))
        torque = wp.quat_rotate(body_orientation, wp.vec3(*self._wrench_body[3:]))
        wrenches = state.body_f.numpy().copy()
        wrenches[self.base_id] += (*force, *torque)
        # The manager stages external body forces per substep and clears
        # them afterward. Adding preserves any other staged external force.
        state.body_f.assign(wrenches)
        self._last_perturb_tick = tick
        return True

    def measure(self, q, rpy) -> tuple[np.ndarray, np.ndarray]:
        """Sample encoder/orientation noise and apply the episode's zero- or one-control-frame delay."""
        q = np.asarray(q, dtype=np.float32)
        rpy = np.asarray(rpy, dtype=np.float32)
        if q.shape != (12,) or rpy.shape != (3,):
            raise ValueError("Expected 12 leg angles and 3 base RPY values")
        sample = np.concatenate((q, rpy))
        if self.enabled:
            sample += self.rng.normal(0.0, SENSOR_STD_RAD, size=sample.size).astype(sample.dtype)
        # The first sample primes the delay line without borrowing a sample
        # from the previous episode or fabricating a joint configuration.
        delayed = self._previous_feedback if self.feedback_delay_steps and self._previous_feedback is not None else sample
        self._previous_feedback = sample
        return delayed[:12].copy(), delayed[12:].copy()
