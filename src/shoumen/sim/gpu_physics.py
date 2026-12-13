"""Batched T1 simulation using Isaac Lab's Newton builder and native CUDA XPBD."""

from importlib.metadata import version
from inspect import signature
from operator import index
from typing import NamedTuple

import newton
import numpy as np
import torch
import warp as wp

from shoumen.assets.t1_body import DEFAULT_URDF, HIP_KNEE_KD, HIP_KNEE_KP, STANDING, T1Body, WHEEL_DAMPING_KD
from shoumen.sim import gpu_physics_kernels as kernels
from shoumen.sim.low_level import CONTROL_HZ, EPISODE_STEPS, PHYSICS_HZ, simulation_cfg
from shoumen.sim.randomization import (
    COM_BOUND_M, FORCE_BOUND_N, GAIN_SCALE, GROUND_FRICTION, GROUND_RESTITUTION,
    INERTIAL_SCALE, PULSE_DURATION_S, TORQUE_BOUND_NM,
)


PHYSICS_DT = 1.0 / PHYSICS_HZ
PULSE_TICKS = round(PULSE_DURATION_S * PHYSICS_HZ)
PULSE_LATEST = EPISODE_STEPS * PHYSICS_HZ // CONTROL_HZ - PULSE_TICKS
# The pool is shared across worlds. Newton reports its unclipped contact count,
# which is checked on-device against this capacity after every control window.
CONTACT_SLOTS_PER_WORLD = 48


class T1GPUFeedback(NamedTuple):
    q: torch.Tensor
    rpy: torch.Tensor
    toe_positions: torch.Tensor
    base_pose: torch.Tensor
    base_velocity: torch.Tensor


class T1GPUStep(NamedTuple):
    feedback: T1GPUFeedback
    torque: torch.Tensor
    loaded: torch.Tensor
    collision: torch.Tensor
    airborne: torch.Tensor


def _layout(builder, robot, ground, device):
    result = kernels.T1Layout()
    result.bodies = builder.body_count
    result.shapes = builder.shape_count
    result.coords = builder.joint_coord_count
    result.dofs = builder.joint_dof_count
    result.base = robot.base_id
    result.ground = ground
    result.q_index = wp.array(robot.leg_q, dtype=int, device=device)
    result.qd_index = wp.array(robot.leg_qd, dtype=int, device=device)
    result.effort = wp.array(robot.leg_effort_limits, dtype=float, device=device)
    parents, wheels, axes = zip(*robot._wheel_axes, strict=True)
    result.wheel_parent = wp.array(parents, dtype=int, device=device)
    result.wheel_child = wp.array(wheels, dtype=int, device=device)
    result.wheel_axis = wp.array(axes, dtype=wp.vec3, device=device)
    result.toe_body = wp.array(robot.support_link_ids[:2], dtype=int, device=device)
    result.toe_center = wp.array(robot._toe_centers, dtype=wp.vec3, device=device)
    support = {body: 1 << leg for leg, body in enumerate(robot.support_link_ids)}
    result.foot_for_shape = wp.array([support.get(body, 16) for body in builder.shape_body], dtype=int, device=device)
    return result


def _body_state(state, *, copy=False):
    result = kernels.BodyState()
    result.q = wp.clone(state.body_q) if copy else state.body_q
    result.qd = wp.clone(state.body_qd) if copy else state.body_qd
    return result


def _inertial_properties(model, count=None):
    result = kernels.InertialProperties()
    for name in ("mass", "inv_mass", "inertia", "inv_inertia", "com"):
        value = getattr(model, f"body_{name}")
        setattr(result, name, value if count is None else wp.clone(value[:count]))
    return result


class _NativeT1:
    def __init__(self, prototype, layout, physics, num_envs, device, stance):
        self.num_envs = num_envs
        self.device = device
        self.layout = layout
        builder = physics.class_type.create_builder(up_axis="Z", physics_cfg=physics)
        # Worlds can share the same coordinates because Newton filters inter-world contacts.
        # Each copy owns a separate ground plane so randomized materials stay independent.
        builder.replicate(prototype, num_envs)
        assert builder.shape_count == layout.shapes * num_envs
        assert builder.body_count == layout.bodies * num_envs
        assert builder.joint_coord_count == layout.coords * num_envs
        assert builder.joint_dof_count == layout.dofs * num_envs
        builder.request_contact_attributes("force")
        self.model = builder.finalize(device=wp.device_from_torch(device))
        self.states = self.model.state(), self.model.state()
        self.active = 0
        self.control = self.model.control()
        self.solver = physics.class_type._create_solver(self.model, physics.solver_cfg)
        capacity = CONTACT_SLOTS_PER_WORLD * num_envs
        self.pipeline = newton.CollisionPipeline(self.model, broad_phase="explicit", rigid_contact_max=capacity)
        self.contacts = self.pipeline.contacts()
        self.target = stance.repeat(num_envs, 1)
        self.torque = torch.zeros_like(self.target)
        self.target_wp = wp.from_torch(self.target)
        self.torque_wp = wp.from_torch(self.torque)
        self.dynamics = kernels.EpisodeDynamics()
        self.dynamics.kp_scale = wp.full((num_envs, 12), 1.0, dtype=float, device=self.model.device)
        self.dynamics.kd_scale = wp.full((num_envs, 12), 1.0, dtype=float, device=self.model.device)
        self.dynamics.ticks = wp.zeros(num_envs, dtype=int, device=self.model.device)
        self.dynamics.resets = wp.zeros(num_envs, dtype=int, device=self.model.device)
        self.dynamics.pulse_start = wp.full(num_envs, -PULSE_TICKS, dtype=int, device=self.model.device)
        self.dynamics.pulse_wrench = wp.zeros(num_envs, dtype=wp.spatial_vector, device=self.model.device)
        self.report = kernels.ContactReport()
        self.report.support = wp.zeros(num_envs, dtype=int, device=self.model.device)
        self.report.collision = wp.zeros(num_envs, dtype=int, device=self.model.device)
        self.report.airborne = wp.zeros(num_envs, dtype=int, device=self.model.device)
        self.report.peak_count = wp.zeros(1, dtype=int, device=self.model.device)
        self.reset_mask = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.bodies = tuple(_body_state(state) for state in self.states)
        self.inertial = _inertial_properties(self.model)
        self.nominal_inertial = _inertial_properties(self.model, layout.bodies)
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.states[0])
        self.control.joint_f.zero_()

        # Compile/load kernels before capture. A graph per direction gives XPBD
        # its two native state buffers without copying all bodies each millisecond.
        self._tick(0)
        self._tick(1)
        self.graphs = []
        capture_stream = wp.Stream(device=self.model.device)
        with wp.ScopedStream(capture_stream):
            for source in range(2):
                with wp.ScopedCapture(stream=capture_stream, force_module_load=False) as capture:
                    self._tick(source)
                self.graphs.append(capture.graph)

    def _tick(self, source):
        incoming, outgoing = self.states[source], self.states[1 - source]
        newton.eval_ik(self.model, incoming, incoming.joint_q, incoming.joint_qd)
        wp.launch(kernels.leg_pd, (self.num_envs, 12), inputs=[
            self.layout, self.dynamics, incoming.joint_q, incoming.joint_qd,
            self.target_wp, HIP_KNEE_KP, HIP_KNEE_KD,
        ], outputs=[self.control.joint_f, self.torque_wp], device=self.model.device)
        incoming.clear_forces()
        wp.launch(kernels.apply_wrenches, self.num_envs, inputs=[
            self.layout, self.dynamics, self.report, incoming.body_q, incoming.body_qd,
            WHEEL_DAMPING_KD, PULSE_TICKS,
        ], outputs=[incoming.body_f], device=self.model.device)
        self.pipeline.collide(incoming, self.contacts)
        self.solver.step(incoming, outgoing, self.control, self.contacts, PHYSICS_DT)
        self.solver.update_contacts(self.contacts, outgoing)
        wp.launch(kernels.read_contacts, self.contacts.rigid_contact_max, inputs=[
            self.layout, self.report, self.contacts.rigid_contact_count, self.contacts.rigid_contact_shape0,
            self.contacts.rigid_contact_shape1, self.model.shape_body, self.contacts.force,
        ], device=self.model.device)
        wp.launch(kernels.finish_tick, self.num_envs, inputs=[self.dynamics, self.report], device=self.model.device)

    @property
    def state(self):
        return self.states[self.active]

    def advance(self, substeps):
        for _ in range(substeps):
            wp.capture_launch(self.graphs[self.active])
            self.active = 1 - self.active

    def reset(self, mask, seed, reseed, settled, randomized):
        mask = wp.from_torch(mask, dtype=wp.bool)
        wp.launch(kernels.reset_bodies, (self.num_envs, self.layout.bodies), inputs=[
            mask, self.dynamics, self.layout, settled, self.nominal_inertial, randomized,
            seed, reseed, self.num_envs, wp.vec2(*INERTIAL_SCALE), wp.vec2(*INERTIAL_SCALE), COM_BOUND_M,
        ], outputs=[*self.bodies, self.inertial], device=self.model.device)
        wp.launch(kernels.reset_episode, self.num_envs, inputs=[
            mask, self.dynamics, self.layout, randomized, seed, reseed, self.num_envs,
            wp.vec2(*GROUND_FRICTION), wp.vec2(*GROUND_RESTITUTION), wp.vec2(*GAIN_SCALE), PULSE_LATEST,
            wp.vec3(*FORCE_BOUND_N), wp.vec3(*TORQUE_BOUND_NM),
        ], outputs=[self.model.shape_material_mu, self.model.shape_material_restitution], device=self.model.device)
        if randomized:
            self.solver.notify_model_changed(newton.ModelFlags.BODY_INERTIAL_PROPERTIES | newton.ModelFlags.SHAPE_PROPERTIES)

    def feedback(self):
        state = self.state
        newton.eval_ik(self.model, state, state.joint_q, state.joint_qd)
        q = torch.empty((self.num_envs, 12), device=self.device, dtype=torch.float32)
        rpy = torch.empty((self.num_envs, 3), device=self.device, dtype=torch.float32)
        toes = torch.empty((self.num_envs, 2, 3), device=self.device, dtype=torch.float32)
        base = torch.empty((self.num_envs, 7), device=self.device, dtype=torch.float32)
        velocity = torch.empty((self.num_envs, 6), device=self.device, dtype=torch.float32)
        wp.launch(kernels.gather_feedback, self.num_envs, inputs=[
            self.layout, state.body_q, state.body_qd, state.joint_q,
        ], outputs=[wp.from_torch(q), wp.from_torch(base), wp.from_torch(velocity),
                    wp.from_torch(rpy, dtype=wp.vec3), wp.from_torch(toes, dtype=wp.vec3)], device=self.model.device)
        return T1GPUFeedback(q, rpy, toes, base, velocity)


class T1GPUPhysics:
    """Propagate independently resettable T1 worlds on the current Torch CUDA stream.

    Targets are absolute leg positions in FL, FR, RL, RR order. A control
    window holds them fixed while the native model evaluates PD once per ms.
    """

    def __init__(self, num_envs, seed=0, randomize=True, urdf=DEFAULT_URDF, *, device="cuda:0"):
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("T1GPUPhysics requires a CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        physics = simulation_cfg().physics
        if "physics_cfg" not in signature(physics.class_type.create_builder).parameters:
            raise RuntimeError("The CUDA T1 task requires the Isaac Lab 3.0.0 runtime with Newton 1.6.1 and Warp 1.17.0")
        self.device = device
        self.num_envs = num_envs
        self.randomize = bool(randomize)
        self._seed = int(seed) & 0x7fffffff
        self._native = None
        self.stance = torch.tensor(STANDING, device=device, dtype=torch.float32)
        wp.init()
        with wp.ScopedStream(wp.stream_from_torch(device)):
            prototype = physics.class_type.create_builder(up_axis="Z", physics_cfg=physics)
            robot = T1Body(prototype, urdf, include_camera_site=False)
            self._body_names = tuple(label.rsplit("/", 1)[-1] for label in prototype.body_label)
            ground = prototype.add_ground_plane()
            layout = _layout(prototype, robot, ground, wp.device_from_torch(device))
            self.lower_limits = torch.tensor(robot.lower_limits, device=device, dtype=torch.float32)
            self.upper_limits = torch.tensor(robot.upper_limits, device=device, dtype=torch.float32)
            self._foot_bits = torch.tensor((1, 2, 4, 8), device=device, dtype=torch.int32)
            nominal = _NativeT1(prototype, layout, physics, 1, device, self.stance)
            nominal.advance(498)  # Two eager kernel warmups already advanced the nominal model.
            self._settled = _body_state(nominal.state, copy=True)
            reference = nominal.feedback()
            self.initial = T1GPUFeedback(*(value.expand(num_envs, *value.shape[1:]).clone() for value in reference))
            self.origin = self.initial.base_pose[:, :3].clone()
            self.origin[:, 2] = 0.0
            yaw = self.initial.rpy[:, 2]
            cos_yaw, sin_yaw = yaw.cos(), yaw.sin()
            zero, one = torch.zeros_like(yaw), torch.ones_like(yaw)
            self.axes = torch.stack((cos_yaw, -sin_yaw, zero, sin_yaw, cos_yaw, zero, zero, zero, one), dim=-1)
            self.axes = self.axes.reshape(num_envs, 3, 3)
            if num_envs == 1:
                self._native = nominal
            else:
                self._native = _NativeT1(prototype, layout, physics, num_envs, device, self.stance)
                # Retain the nominal graph's allocations until its queued work completes.
                wp.synchronize_stream(wp.get_stream(wp.device_from_torch(device)))
                del nominal
            self._native.report.peak_count.zero_()
        self.versions = {
            "isaaclab": version("isaaclab"), "newton": version("newton"), "warp": wp.__version__,
            "solver": "XPBD", "iterations": physics.solver_cfg.iterations, "device": str(device),
            "gpu": torch.cuda.get_device_name(device), "cuda_graph": True,
            "physics_hz": PHYSICS_HZ, "control_hz": CONTROL_HZ,
            "leg_kp_nm_per_rad": HIP_KNEE_KP, "leg_kd_nm_s_per_rad": HIP_KNEE_KD,
            "leg_gain_scale_range": GAIN_SCALE if randomize else (1.0, 1.0),
            "wheel_damping_nm_s_per_rad": WHEEL_DAMPING_KD,
            "rigid_contact_capacity": self._native.contacts.rigid_contact_max,
        }
        self.reset(seed=seed)

    @property
    def peak_contact_count(self):
        """CUDA scalar containing the largest contact count seen in this batch."""
        return wp.to_torch(self._native.report.peak_count)[0]

    def reset(self, env_mask=None, *, seed=None):
        """Reset selected worlds from the same nominal settled geometry."""
        if seed is not None:
            if env_mask is not None:
                raise ValueError("Reseeding requires a full reset")
            self._seed = int(seed) & 0x7fffffff
        if env_mask is None:
            env_mask = self._native.reset_mask
        if env_mask.shape != (self.num_envs,) or env_mask.dtype != torch.bool or env_mask.device != self.device:
            raise ValueError("env_mask must contain one boolean per environment on the simulation device")
        with wp.ScopedStream(wp.stream_from_torch(self.device)):
            self._native.reset(env_mask.contiguous(), self._seed, seed is not None, self._settled, self.randomize)

    def feedback(self):
        """Read current device state in the same frames and units as the CPU environment."""
        with wp.ScopedStream(wp.stream_from_torch(self.device)):
            return self._native.feedback()

    def snapshot_links(self, world_index: int | None = None) -> tuple[tuple[str, ...], np.ndarray]:
        """Copy XYZ + XYZW for every URDF link in one world or the whole batch."""
        if self._native is None:
            raise RuntimeError("The CUDA T1 simulator is closed")
        with wp.ScopedStream(wp.stream_from_torch(self.device)):
            body_q = wp.to_torch(self._native.state.body_q).view(self.num_envs, len(self._body_names), 7)
            if world_index is not None:
                world_index = index(world_index)
                if not 0 <= world_index < self.num_envs:
                    raise IndexError(f"World index {world_index} is outside the CUDA batch")
                body_q = body_q[world_index]
            poses = body_q.cpu().numpy()
        return self._body_names, poses

    @torch.no_grad()
    def step(self, filtered_targets, substeps):
        """Advance one 30 Hz window and return actual force-bearing contact flags."""
        if (filtered_targets.shape != (self.num_envs, 12) or filtered_targets.device != self.device
                or filtered_targets.dtype != self.stance.dtype):
            raise ValueError("filtered_targets must be float32 with shape (num_envs, 12) on the simulation device")
        min_substeps, fractional_substep = divmod(PHYSICS_HZ, CONTROL_HZ)
        if substeps not in (min_substeps, min_substeps + bool(fractional_substep)):
            raise ValueError("substeps must match the 30 Hz control clock at 1 kHz physics")
        native = self._native
        with wp.ScopedStream(wp.stream_from_torch(self.device)):
            native.target.copy_(filtered_targets.clamp(self.lower_limits, self.upper_limits))
            native.report.collision.zero_()
            native.report.airborne.zero_()
            native.advance(substeps)
            feedback = native.feedback()
            support = wp.to_torch(native.report.support)
            torch._assert_async(self.peak_contact_count <= native.contacts.rigid_contact_max,
                                "Newton rigid contact buffer capacity exceeded")
            return T1GPUStep(feedback, native.torque.clone(), (support[:, None] & self._foot_bits) != 0,
                             wp.to_torch(native.report.collision).bool(), wp.to_torch(native.report.airborne).bool())

    def close(self):
        if self._native is not None:
            torch.cuda.synchronize(self.device)
            self._native.graphs.clear()
            self._native = None
