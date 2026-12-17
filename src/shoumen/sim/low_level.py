"""One T1 skill episode in native Isaac Lab Newton. All controller angles are radians."""

from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.metadata import version
import math

import numpy as np
import torch

from shoumen.learning.observations import skill_observation
from shoumen.low_level_replay import FILTER_HZ
from shoumen.learning.imitation import KEEPER_V1, LEGACY, VIDEO_ACTION_SCALE_RAD, VIDEO_V1, validate_imitation_mode
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, STAND, bezier, decode_curve, reference
from shoumen.sim.randomization import DynamicsRandomization, GAIN_SCALE
from shoumen.learning.rewards import ControlRewardConfig, control_reward
from shoumen.assets.t1_body import DEFAULT_URDF, HIP_KNEE_KD, HIP_KNEE_KP, STANDING, T1Body, WHEEL_DAMPING_KD
from shoumen.timing import (
    ACTIVE_STEPS, CONTROL_HZ, EPISODE_STEPS, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL,
    SETTLING_TICKS, WAIT_MIN_STEPS, WAIT_MAX_STEPS,
)

# These settings are specific to T1. The paper does not give these values.
ACTION_SCALE = np.tile((0.42, 0.80, 1.35), 4)
MAX_TRACKING_ERROR_M = {1: 0.45, 2: 0.65, 3: 0.75}
QUALITY_FIRST_STEP = math.ceil(0.40 * ACTIVE_STEPS)
QUALITY_LAST_STEP = math.floor(0.70 * ACTIVE_STEPS)
QUALITY_STEPS = QUALITY_LAST_STEP - QUALITY_FIRST_STEP + 1


def action_scale(imitation_mode=LEGACY):
    """Get symmetric per-joint action amplitudes for the chosen controller."""
    if validate_imitation_mode(imitation_mode) in (KEEPER_V1, VIDEO_V1):
        return np.asarray(VIDEO_ACTION_SCALE_RAD)
    return ACTION_SCALE


def reference_table(imitation_mode):
    """Load the current Keeper source or sample a built-in motion at control boundaries."""
    if validate_imitation_mode(imitation_mode) == KEEPER_V1:
        from shoumen.learning.keeper_motion import keeper_reference

        # Never bypass the source fingerprint check when another environment is created.
        table = keeper_reference().table
        if table.shape != (4, 2, ACTIVE_STEPS + 1, 16):
            raise ValueError(f"Invalid {CONTROL_HZ} Hz Keeper table shape {table.shape}")
        return table
    return _builtin_reference(imitation_mode)


@lru_cache(maxsize=2)
def _builtin_reference(imitation_mode):
    if imitation_mode == VIDEO_V1:
        from shoumen.learning.video_motion import sample
    table = np.empty((4, 2, ACTIVE_STEPS + 1, 16))
    for skill in (STAND, SIDESTEP, DIVE, JUMP):
        for side_index, side in enumerate((1, -1)):
            for frame in range(ACTIVE_STEPS + 1):
                phase = frame / ACTIVE_STEPS
                if imitation_mode == VIDEO_V1:
                    pose = sample(skill, side, phase, STANDING, 0.0, (0, 0, 0))
                    joints, height, rpy = pose.joint_position, pose.base_height, pose.base_rpy
                else:
                    joints, height, rpy = reference(skill, side, phase, STANDING, 0.0, (0, 0, 0))
                table[skill, side_index, frame] = np.concatenate((joints, [height], rpy))
    table.setflags(write=False)
    return table


def _batch(value):
    return torch.as_tensor(np.asarray(value), dtype=torch.float32).unsqueeze(0)


def simulation_cfg():
    """Build the Newton solver configuration used by training and playback."""
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import NewtonCfg, XPBDSolverCfg

    physics = NewtonCfg(solver_cfg=XPBDSolverCfg(iterations=35, enable_restitution=True),
                        use_cuda_graph=False)
    return SimulationCfg(device="cpu", dt=1 / PHYSICS_HZ, physics=physics,
                         save_logs_to_file=False)


@dataclass
class _ControlWindow:
    target: np.ndarray
    stage: str
    points: np.ndarray
    phase: float
    substeps: int
    loaded: list[bool] = field(default_factory=list)
    torque: np.ndarray | None = None
    collision: bool = False
    airborne: bool = False


class LowLevelEnv:
    """50 Hz actor over 500 Hz torque-limited PD, with one physics world per process."""

    def __init__(self, skill, seed=0, randomize=True, urdf=DEFAULT_URDF, *, scene_setup=None,
                 imitation_mode=LEGACY):
        if skill not in MAX_TRACKING_ERROR_M:
            raise ValueError("Expected a moving skill: 1 sidestep, 2 dive or 3 jump")
        self.skill = int(skill)
        self.rng = np.random.default_rng(seed)
        self.randomize = randomize
        self.urdf = urdf
        self.scene_setup = scene_setup
        self.stance = np.asarray(STANDING)
        self.imitation_mode = validate_imitation_mode(imitation_mode)
        self._reward_cfg = ControlRewardConfig(imitation_mode=imitation_mode)
        self._pose_table = reference_table(imitation_mode) if imitation_mode in (KEEPER_V1, VIDEO_V1) else None
        self.action_scale = action_scale(imitation_mode)
        self._recovery_quality = 0.0
        self.done = True

    def __enter__(self):
        from isaaclab.app import launch_simulation
        from isaaclab.sim import SimulationContext

        cfg = simulation_cfg()
        with ExitStack() as setup:
            setup.enter_context(launch_simulation(cfg, {"headless": True, "visualizer": []}))
            sim = SimulationContext(cfg)
            setup.callback(SimulationContext.clear_instance)
            self.build_scene(sim)
            sim.reset()
            self.initialize_scene()
            self.stack = setup.pop_all()
        return self

    def build_scene(self, sim):
        """Populate the supplied SimulationContext's native Newton builder before its reset."""
        from isaaclab_newton.physics import NewtonBuilderCfg

        self.sim = sim
        builder = self.sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
        self.robot = T1Body(builder, self.urdf)
        self.ground = builder.add_ground_plane()
        if self.scene_setup is not None:
            self.scene_setup(builder)
        builder.request_contact_attributes("force")

    def initialize_scene(self):
        """Bind finalized Newton state and capture the settled episode reset state."""
        self.manager = self.sim.physics_manager
        self.robot.register_wheel_damping(self.manager)
        self.versions = {"isaaclab": version("isaaclab"), "newton": version("newton"),
                         "solver": "XPBD", "iterations": self.sim.cfg.physics.solver_cfg.iterations, "device": "cpu",
                         "physics_hz": PHYSICS_HZ, "control_hz": CONTROL_HZ,
                         "leg_kp_nm_per_rad": HIP_KNEE_KP, "leg_kd_nm_s_per_rad": HIP_KNEE_KD,
                         "leg_gain_scale_range": GAIN_SCALE if self.randomize else (1.0, 1.0),
                         "wheel_damping_nm_s_per_rad": WHEEL_DAMPING_KD}
        self.manager.add_contact_sensor(body_names_expr=".*")
        self.shape_body = self.manager.get_model().shape_body.numpy().copy()
        self.foot_ids = {link: i for i, link in enumerate(self.robot.support_link_ids)}
        self.dynamics = DynamicsRandomization(self.manager, self.ground, self.robot, self.rng,
                                              enabled=self.randomize)
        for _ in range(SETTLING_TICKS):
            self.robot.control(self.manager, self.stance)
            self.sim.step(render=False)
        self.initial = self.robot.feedback(self.manager)
        # Center the fixed floor frame below the settled base and retain initial yaw.
        yaw = self.initial.rpy[2]
        self.axes = np.array([[math.cos(yaw), -math.sin(yaw), 0],
                              [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        self.origin = np.array([*self.initial.base_pose[:2], 0.0])
        state = self.manager.get_state_0()
        self.rest = {name: getattr(state, name).numpy().copy()
                     for name in ("body_q", "body_qd", "joint_q", "joint_qd")}

    def __exit__(self, *args):
        return self.stack.__exit__(*args)

    def _local(self, world):
        return (world - self.origin) @ self.axes

    def reset(self, side=None, *, seed=None):
        """Optionally fix all randomness in this trial independently of earlier terminations."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.dynamics.rng = self.rng
        if side not in (None, -1, 1):
            raise ValueError("side must be -1, 1 or None")
        for state in (self.manager.get_state_0(), self.manager.get_state_1()):
            for name, value in self.rest.items():
                getattr(state, name).assign(value)
            state.body_f.zero_()
        self.manager.get_control().joint_f.zero_()
        dynamics = self.dynamics.reset()
        self.tick = self.frame = 0
        self._recovery_quality = 0.0
        self.done = False
        self.start = int(self.rng.integers(WAIT_MIN_STEPS, WAIT_MAX_STEPS + 1))
        coefficients = self.rng.uniform(-1, 1, 12)
        if side is not None:
            coefficients[4] = side * max(abs(coefficients[4]), 1e-6)
        self.feet = self._local(self.initial.toe_positions)
        self.side, self.points = decode_curve(self.skill, coefficients, self.feet, imitation_mode=self.imitation_mode)
        self.episode_parameters = {
            "wait_control_steps": self.start, "side": self.side,
            "curve_points_m": self.points.tolist(), "dynamics": dynamics,
        }
        self.rest_points = np.tile(self.points[0], (5, 1))
        self.filtered = self.stance.copy()
        self.omega = self.robot.base_vel(self.manager)[3:]
        q, rpy = self.dynamics.measure(self.initial.q, self.initial.rpy)
        self.q_hist = np.tile(q, (16, 1))
        self.rpy_hist = np.tile(rpy, (16, 1))
        self.action_hist = np.tile(self.stance, (15, 1))
        return self._observation()

    def _command(self):
        age = self.frame - self.start
        if age < 0:
            return "wait", self.rest_points, 0.0
        if age < ACTIVE_STEPS:
            return "skill", self.points, age / ACTIVE_STEPS
        return "recover", self.rest_points, 1.0

    def _observation(self):
        _, points, phase = self._command()
        return skill_observation(*map(_batch, (points, phase, self.q_hist,
                                               self.rpy_hist, self.action_hist))).squeeze(0).numpy()

    def _contacts(self):
        """Actual force-bearing contacts this physics tick. Order is FL, FR, RL, RR."""
        contacts = self.manager.get_contacts()
        count = int(contacts.rigid_contact_count.numpy()[0])
        pairs = zip(contacts.rigid_contact_shape0.numpy()[:count],
                    contacts.rigid_contact_shape1.numpy()[:count],
                    contacts.force.numpy()[:count, :3], strict=True)
        loaded = [False] * 4
        self_contact = False
        nonfoot_ground = False
        for a, b, force in pairs:
            if force @ force <= 0.2**2:
                continue
            if a == self.ground or b == self.ground:
                link = self.shape_body[b if a == self.ground else a]
                if link in self.foot_ids:
                    loaded[self.foot_ids[link]] = True
                else:
                    nonfoot_ground = True
            elif self.shape_body[a] >= 0 and self.shape_body[b] >= 0:
                self_contact = True
        return loaded, self_contact, nonfoot_ground

    def step(self, action):
        window = self.begin_control(action)
        for _ in range(window.substeps):
            self.apply_control(window)
            self.sim.step(render=False)
            self.observe_physics_tick(window)
        return self.finish_control(window)

    @property
    def next_substeps(self):
        return PHYSICS_STEPS_PER_CONTROL

    def begin_control(self, action):
        if self.done:
            raise RuntimeError("Call reset() before stepping a new episode")
        action = np.asarray(action, dtype=float)
        if action.shape != (12,) or not np.isfinite(action).all() or np.abs(action).max() > 1.00001:
            raise ValueError("Expected 12 finite normalized actuator commands in [-1,1]")
        target = np.clip(self.stance + self.action_scale * action, self.robot.lower_limits, self.robot.upper_limits)
        stage, points, phase = self._command()
        substeps = self.next_substeps
        dt = substeps / PHYSICS_HZ
        self.filtered += -math.expm1(-math.tau * FILTER_HZ * dt) * (target - self.filtered)
        return _ControlWindow(target, stage, points, phase, substeps)

    def apply_control(self, window):
        window.torque = self.robot.control(self.manager, self.filtered, kp_scale=self.dynamics.kp_scale,
                                           kd_scale=self.dynamics.kd_scale)
        self.dynamics.perturb(self.tick)

    def observe_physics_tick(self, window):
        loaded, self_contact, nonfoot_ground = self._contacts()
        window.loaded = loaded
        window.collision |= self_contact
        window.airborne |= not any(loaded) and not nonfoot_ground
        self.tick += 1

    def finish_control(self, window):
        stage, points, phase = window.stage, window.points, window.phase
        dt = window.substeps / PHYSICS_HZ
        feedback = self.robot.feedback(self.manager)
        omega = self.robot.base_vel(self.manager)[3:]
        angular_acc = (omega - self.omega) / dt
        self.omega = omega
        previous_feet, self.feet = self.feet, self._local(feedback.toe_positions)
        velocity = (self.feet - previous_feet) / dt
        if self.skill == SIDESTEP:
            toe, toe_vel = self.feet[int(self.side < 0)], velocity[int(self.side < 0)]
        else:
            toe, toe_vel = self.feet.mean(axis=0), velocity.mean(axis=0)
        active = stage == "skill"
        phase_index = max(0, min(self.frame - self.start + 1, ACTIVE_STEPS))
        if active:
            phase = (phase_index / ACTIVE_STEPS if self._pose_table is not None
                     else min(1.0, phase + 1 / ACTIVE_STEPS))
        desired, desired_vel = bezier(points, phase)
        reference_skill = self.skill if active else STAND
        if self._pose_table is None:
            ref_q, ref_h, ref_rpy = reference(reference_skill, self.side, phase,
                                               self.stance, self.initial.base_pose[2], self.initial.rpy)
        else:
            ref = self._pose_table[reference_skill, int(self.side < 0), phase_index]
            ref_q = ref[:12].copy()
            ref_h = self.initial.base_pose[2] + ref[12]
            ref_rpy = self.initial.rpy + ref[13:]
        z = float(feedback.base_pose[2])
        recovery = {}
        if self.imitation_mode == VIDEO_V1:
            recovery["recovery_quality"] = _batch(self._recovery_quality if stage == "recover" else 1.0)
        reward = control_reward(
            toe_position=_batch(toe), desired_toe_position=_batch(desired),
            toe_velocity=_batch(toe_vel), desired_toe_velocity=_batch(desired_vel),
            joint_position=_batch(feedback.q), reference_joint_position=_batch(ref_q),
            base_height=_batch(z), reference_base_height=_batch(ref_h),
            base_orientation_rpy=_batch(feedback.rpy), reference_base_orientation_rpy=_batch(ref_rpy),
            base_angular_velocity=_batch(omega), base_angular_acceleration=_batch(angular_acc),
            joint_torque=_batch(window.torque),
            cfg=self._reward_cfg, skill_active=torch.tensor([active]), **recovery,
        )
        if self.imitation_mode == VIDEO_V1 and active and QUALITY_FIRST_STEP <= phase_index <= QUALITY_LAST_STEP:
            self._recovery_quality += float(reward.imitation.item()) / QUALITY_STEPS
        tracking_error = float(np.linalg.norm(toe - desired))
        up_z = math.cos(feedback.rpy[0]) * math.cos(feedback.rpy[1])
        failure = None
        if z < 0.16 or up_z < 0.35:
            failure = "fall"
        elif window.collision:
            failure = "self_contact"
        elif stage == "skill" and tracking_error > MAX_TRACKING_ERROR_M[self.skill]:
            failure = "tracking_error"
        recovered = bool(all(window.loaded) and abs(z - self.initial.base_pose[2]) < 0.055
                         and up_z > math.cos(math.radians(12))
                         and np.max(np.abs(feedback.q - self.stance)) < 0.25)
        q, rpy = self.dynamics.measure(feedback.q, feedback.rpy)
        for history, sample in ((self.q_hist, q), (self.rpy_hist, rpy), (self.action_hist, window.target)):
            history[:-1] = history[1:]
            history[-1] = sample
        self.frame += 1
        terminated = failure is not None
        truncated = self.frame == EPISODE_STEPS and not terminated
        self.done = terminated or truncated
        info = dict(physics_steps=window.substeps, stage=stage, side=self.side, tracking_error_m=tracking_error,
                    base_z_m=z,
                    base_y_m=float(self._local(feedback.base_pose[:3])[1]), rpy_rad=feedback.rpy.copy(),
                    toe_xyz_m=self.feet.copy(), foot_load=window.loaded, single_step_airborne=window.airborne,
                    failure=failure, recovered=recovered, tracking=float(reward.tracking.item()),
                    imitation=float(reward.imitation.item()), smoothing=float(reward.smoothing.item()))
        return self._observation(), float(reward.total.item()), terminated, truncated, info
