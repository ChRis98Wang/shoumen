"""T1 feedback and actuation on the official Isaac Lab Newton scene."""

from importlib.metadata import version
from operator import index
import re
from typing import NamedTuple
import xml.etree.ElementTree as ET

import newton
import numpy as np
import torch
import warp as wp

from shoumen.assets.t1_body import FOOT_LINKS, HIP_KNEE_KD, HIP_KNEE_KP, LEG_JOINTS, STANDING, WHEELS, WHEEL_DAMPING_KD
from shoumen.sim.gpu_physics import T1GPUFeedback
from shoumen.sim.low_level import CONTROL_HZ, EPISODE_STEPS
from shoumen.sim.randomization import (
    COM_BOUND_M, FORCE_BOUND_N, GAIN_SCALE, GROUND_FRICTION, GROUND_RESTITUTION, INERTIAL_SCALE,
    PULSE_DURATION_S, TORQUE_BOUND_NM, WIDE_ACTION_DELAY_TICKS, WIDE_COM, WIDE_FORCE,
    WIDE_FRICTION_SPLIT, WIDE_GROUND_FRICTION, WIDE_LOW_PROBABILITY, WIDE_MASS_INERTIA,
    WIDE_MOTOR_STRENGTH, WIDE_PD_BIAS, WIDE_RESTITUTION, WIDE_ROLLING_FRICTION,
)

_WIDE_SEED_XOR = 0xA54FF53A
_SLIP_MIN_NORMAL_N = 2.0  # Ignore grazing contacts without changing the support test.


class T1NewtonContacts(NamedTuple):
    loaded: torch.Tensor
    self_contact: torch.Tensor
    nonfoot_ground: torch.Tensor


def prepare_newton_contacts(manager):
    """Request real contact forces before the official manager allocates its buffers."""
    manager.request_extended_contact_attribute("force")


def make_newton_robot_cfg(base):
    """Leave explicit efforts and passive wheel forces to the controller."""
    cfg = base.copy()
    for actuator in cfg.actuators.values():
        actuator.stiffness = 0.0
        actuator.damping = 0.0
    return cfg


@wp.kernel(enable_backward=False)
def _contact_bits(
    count: wp.array[int], first_shape: wp.array[int], second_shape: wp.array[int],
    forces: wp.array[wp.spatial_vector], shape_body: wp.array[int], ground: wp.array[bool],
    body_lane: wp.array[int], body_support_bit: wp.array[int], output: wp.array[int],
    point0: wp.array[wp.vec3], point1: wp.array[wp.vec3],
    offset0: wp.array[wp.vec3], offset1: wp.array[wp.vec3], normal: wp.array[wp.vec3],
    pose: wp.array[wp.transform], velocity: wp.array[wp.spatial_vector],
    com: wp.array[wp.vec3], slip: wp.array[float],
):
    i = wp.tid()
    if i >= count[0]:
        return
    force = wp.spatial_top(forces[i])
    if wp.dot(force, force) <= 0.04:
        return
    a = first_shape[i]
    b = second_shape[i]
    if a < 0 or b < 0:
        return
    ba = shape_body[a]
    bb = shape_body[b]
    lane_a = int(-1)
    lane_b = int(-1)
    if ba >= 0:
        lane_a = body_lane[ba]
    if bb >= 0:
        lane_b = body_lane[bb]
    body = ba
    lane = lane_a
    if not (lane_a >= 0 and ground[b]):
        if lane_b >= 0 and ground[a]:
            body = bb
            lane = lane_b
        else:
            if lane_a >= 0 and lane_a == lane_b:
                wp.atomic_or(output, lane_a, 32)
            return
    bit = body_support_bit[body]
    wp.atomic_or(output, lane, bit)
    if slip and (bit == 1 or bit == 2):
        n = normal[i]
        if wp.abs(wp.dot(force, n)) < _SLIP_MIN_NORMAL_N:
            return
        # Newton XPBD's friction anchor includes finite contact thickness.
        # Use the randomized local COM and rotate the lever arm into world
        # coordinates. This avoids subtracting large cloned world positions.
        anchor = point0[i] + offset0[i]
        if body == bb:
            anchor = point1[i] + offset1[i]
        r = wp.transform_vector(pose[body], anchor - com[body])
        twist = velocity[body]
        v = wp.spatial_top(twist) + wp.cross(wp.spatial_bottom(twist), r)
        # The registered Ground is stationary. Keep the fastest loaded
        # front contact across both feet and all manifold points in the lane.
        wp.atomic_max(slip, lane, wp.length(v - wp.dot(v, n) * n))


@wp.kernel(enable_backward=False)
def _wheel_and_pulse(
    base: wp.array[int], parents: wp.array2d[int], wheels: wp.array2d[int],
    axes: wp.array2d[wp.vec3], pulse: wp.array[wp.spatial_vector],
    pose: wp.array[wp.transform], velocity: wp.array[wp.spatial_vector],
    body_force: wp.array[wp.spatial_vector], damping: float,
):
    lane = wp.tid()
    root = base[lane]
    body_force[root] += wp.spatial_vector(
        wp.transform_vector(pose[root], wp.spatial_top(pulse[lane])),
        wp.transform_vector(pose[root], wp.spatial_bottom(pulse[lane])),
    )
    for wheel in range(2):
        parent = parents[lane, wheel]
        child = wheels[lane, wheel]
        axis = wp.transform_vector(pose[parent], axes[lane, wheel])
        angular_velocity = wp.spatial_bottom(velocity[child] - velocity[parent])
        torque = -damping * wp.dot(angular_velocity, axis) * axis
        wrench = wp.spatial_vector(wp.vec3(0.0), torque)
        body_force[parent] -= wrench
        body_force[child] += wrench


def _model_indices(view, frequency):
    """Map the official articulation view's lane/link axes into native model rows."""
    layout = view.frequency_layouts[frequency]
    local = (np.arange(layout.slice.start, layout.slice.stop, dtype=np.int32)
             if layout.slice is not None else layout.indices.numpy())
    if view.count_per_world != 1:
        raise ValueError("The T1 training scene needs one Newton articulation per world")
    lane_offset = layout.offset + np.arange(view.count, dtype=np.int32) * layout.stride_between_worlds
    return lane_offset[:, None] + local


class T1NewtonBody:
    """Feed T1 controls into the actual USD-backed Newton articulation."""

    def __init__(self, env, *, urdf=None, randomize=None):
        from isaaclab.utils.math import euler_xyz_from_quat, quat_apply

        self.num_envs = env.num_envs
        self.device = torch.device(env.device)
        self.sim = env.sim
        self.manager = self.sim.physics_manager
        self.model = self.manager.get_model()
        self.robot = env.scene.articulations["robot"]
        self._view = self.robot.root_view
        self.env_origins = env.scene.env_origins
        self.randomize = env.cfg.randomize if randomize is None else randomize
        from shoumen.sim.tracker_dr import resolve
        self.dr = resolve(self.randomize, getattr(env.cfg, "tracker_dr", None))
        self._rng = torch.Generator(device=self.device).manual_seed(env.cfg.seed)
        self._all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._euler = euler_xyz_from_quat
        self._quat_apply = quat_apply
        self._body_names = tuple(self.robot.body_names)
        self._toe_ids = [self._body_names.index(name) for name in FOOT_LINKS[:2]]
        self._leg_ids, _ = self.robot.find_joints(LEG_JOINTS, preserve_order=True)
        backend_joints = self._view.joint_dof_names
        self._backend_legs = [backend_joints.index(name) for name in LEG_JOINTS]
        self._joint_order = [backend_joints.index(name) for name in self.robot.joint_names]

        root = ET.parse(urdf if urdf is not None else env.cfg.urdf).getroot()
        joints = {joint.get("name"): joint for joint in root.findall("joint")}
        links = {link.get("name"): link for link in root.findall("link")}
        limits = [joints[name].find("limit") for name in LEG_JOINTS]
        self.lower_limits = self._float([float(limit.get("lower")) for limit in limits])
        self.upper_limits = self._float([float(limit.get("upper")) for limit in limits])
        self._max_effort = self._float([float(limit.get("effort")) for limit in limits])
        self._max_velocity = self._float([float(limit.get("velocity")) for limit in limits])
        self.drive_window = None
        self._toe_centers = self._float([
            [float(value) for value in links[name].find("collision/origin").get("xyz").split()]
            for name in FOOT_LINKS[:2]
        ])
        self.stance = self._float(STANDING)
        self._gain = self.stance.new_ones((self.num_envs, 2, len(LEG_JOINTS)))
        self._tick = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._pulse_start = torch.zeros_like(self._tick)
        self._dt = self.sim.cfg.dt
        self._pulse_duration = max(1, round(PULSE_DURATION_S / self._dt))
        self._episode_ticks = max(self._pulse_duration, round(EPISODE_STEPS / (CONTROL_HZ * self._dt)))
        self._pulse = self.stance.new_zeros((self.num_envs, 6))
        self._staged_pulse = torch.zeros_like(self._pulse)
        self._staged_pulse_wp = wp.from_torch(self._staged_pulse, dtype=wp.spatial_vector)
        if "payload_kg" in self.dr:
            self._configure_payload(env.cfg.seed)
        self._configure_buffers()
        self.manager.register_state_force_callback(self._apply_wrenches)
        self.manager.register_post_step_callback(self._sync_joint_coordinates)
        self._sync_joint_coordinates()
        self.capture_initial()
        if self.randomize:
            self._nominal_mass = self.robot.data.body_mass.torch.clone()
            self._nominal_inertia = self.robot.data.body_inertia.torch.clone()
            self._nominal_com = self.robot.data.body_com_pos_b.torch.clone()
        self.versions = dict(
            isaaclab=version("isaaclab"), newton=version("newton"), solver="XPBD", device=str(self.device),
            physics_hz=round(1 / self._dt), control_hz=CONTROL_HZ,
            iterations=self.sim.cfg.physics.solver_cfg.iterations,
            leg_kp_nm_per_rad=HIP_KNEE_KP, leg_kd_nm_s_per_rad=HIP_KNEE_KD,
            wheel_damping_nm_s_per_rad=WHEEL_DAMPING_KD,
            leg_gain_scale_range=GAIN_SCALE if "pd" in self.dr["enabled"] else (1.0, 1.0),
        )
        if self.randomize:
            self.versions["ground_randomization"] = self._material_scope

    def _float(self, value):
        return torch.as_tensor(value, device=self.device, dtype=torch.float32)

    @property
    def _wide(self):
        return self.dr["preset"].startswith("deploy-wide")

    def _configure_payload(self, seed):
        # Keep the pre-reset settling trajectory nominal. The reset only
        # changes completed lanes, including their filtered command history.
        self._wide_rng = torch.Generator(device=self.device).manual_seed(seed ^ _WIDE_SEED_XOR)
        self._base_link = self._body_names.index("BASELINK")
        self._payload_kg = self.stance.new_zeros(self.num_envs)
        if not self._wide:
            return
        self._motor_strength = torch.ones_like(self._gain[:, 0])
        self._pd_bias = torch.zeros_like(self._motor_strength)
        self._delay_choices = self._tick.new_tensor(WIDE_ACTION_DELAY_TICKS)
        self._action_delay_ticks = torch.zeros_like(self._tick)
        self._delivered_target = self.stance.expand(self.num_envs, -1).clone()
        self._command_history = self._delivered_target.repeat(max(WIDE_ACTION_DELAY_TICKS) + 1, 1, 1)

    def _uniform(self, bounds, shape, *, generator=None):
        lower, upper = bounds
        generator = self._rng if generator is None else generator
        return torch.rand(shape, generator=generator, device=self.device) * (upper - lower) + lower

    def _configure_buffers(self):
        model = self.model
        frequency = type(model).AttributeFrequency
        body_ids = _model_indices(self._view, frequency.BODY)
        if len(body_ids) != self.num_envs:
            raise ValueError("The official Newton articulation view and environment counts differ")
        backend_links = self._view.link_names
        base_ids = body_ids[:, backend_links.index("BASELINK")]
        body_lane = np.full(model.body_count, -1, dtype=np.int32)
        body_lane[body_ids] = np.arange(self.num_envs)[:, None]
        support_bit = np.zeros(model.body_count, dtype=np.int32)
        support_bit[body_ids] = 16
        for bit, name in enumerate(FOOT_LINKS):
            support_bit[body_ids[:, backend_links.index(name)]] = 1 << bit
        self._body_lane = wp.array(body_lane, dtype=wp.int32, device=model.device)
        self._support_bit = wp.array(support_bit, dtype=wp.int32, device=model.device)
        self._base_ids = wp.array(base_ids, dtype=wp.int32, device=model.device)
        self._contact_bits = wp.zeros(self.num_envs, dtype=wp.int32, device=model.device)
        self._front_slip = wp.zeros(self.num_envs, dtype=wp.float32, device=model.device)
        self._foot_bits = torch.tensor((1, 2, 4, 8), device=self.device, dtype=torch.int32)
        # Exactly one small official sensor turns on the manager's force refresh.
        # Actual classification below reads the one shared Newton contact buffer.
        self.manager.add_contact_sensor(body_names_expr=re.escape(model.body_label[int(base_ids[0])]))
        contacts = self.manager.get_contacts()
        if contacts is None or contacts.force is None:
            raise RuntimeError("Call prepare_newton_contacts before the official Newton model is finalized")

        ground = np.asarray(["Ground" in name.split("/") for name in model.shape_label], dtype=np.bool_)
        if not ground.any():
            raise RuntimeError("The Newton training scene needs a collider named Ground")
        self._ground = wp.array(ground, dtype=wp.bool, device=model.device)
        if self.randomize:
            self._configure_materials(ground, body_lane)

        wheel_joints = _model_indices(self._view, frequency.JOINT)[:, [
            self._view.joint_names.index(name) for name in WHEELS
        ]]
        self._wheel_parents = wp.array(model.joint_parent.numpy()[wheel_joints], dtype=wp.int32, device=model.device)
        self._wheel_ids = wp.array(model.joint_child.numpy()[wheel_joints], dtype=wp.int32, device=model.device)
        joint_frames = model.joint_X_p.numpy()[wheel_joints]
        joint_axes = model.joint_axis.numpy()[model.joint_qd_start.numpy()[wheel_joints]]
        q_xyz = joint_frames[..., 3:6]
        cross = 2 * np.cross(q_xyz, joint_axes)
        axes = joint_axes + joint_frames[..., 6:7] * cross + np.cross(q_xyz, cross)
        self._wheel_axes = wp.array(axes, dtype=wp.vec3, device=model.device)

    def _configure_materials(self, ground, body_lane):
        model = self.model
        worlds = model.shape_world.numpy()
        mu = wp.to_torch(model.shape_material_mu)
        restitution = wp.to_torch(model.shape_material_restitution)
        ground_rows = np.flatnonzero(ground)
        exact = (worlds[ground].min() >= 0 and len(np.unique(worlds[ground])) == self.num_envs)
        if exact and not self._wide:
            rows, lanes = ground_rows, worlds[ground]
        else:
            shape_bodies = model.shape_body.numpy()
            lanes = np.full(len(shape_bodies), -1, dtype=np.int32)
            on_bodies = shape_bodies >= 0
            lanes[on_bodies] = body_lane[shape_bodies[on_bodies]]
            if exact:
                # Newton XPBD averages the two rigid shapes. Include both
                # surfaces so low friction is reachable even on grippy feet.
                lanes[ground] = worlds[ground]
            rows = np.flatnonzero(lanes >= 0)
            lanes = lanes[rows]
        self._material_rows = torch.as_tensor(rows, device=self.device)
        self._material_lanes = torch.as_tensor(lanes, dtype=torch.long, device=self.device)
        self._material_mu = mu
        self._material_restitution = restitution
        ground_ids = torch.as_tensor(ground_rows, device=self.device)

        def ground_values(material):
            if not exact:
                return material[ground_ids[0]].expand(self.num_envs).clone()
            values = self.stance.new_zeros(self.num_envs)
            values[torch.as_tensor(worlds[ground], dtype=torch.long, device=self.device)] = material[ground_ids]
            return values

        self._mu = ground_values(mu)
        self._restitution = ground_values(restitution)
        if self._wide:
            self._material_rolling = wp.to_torch(model.shape_material_mu_rolling)
            self._rolling = ground_values(self._material_rolling)
            self._shared_ground_rows = ground_ids[:0] if exact else ground_ids
            self._material_scope = ("per-world robot and ground" if exact else
                                    "per-world robot against shared ground at lower bounds")
            return
        if exact:
            self._mu_offset = self._restitution_offset = 0.0
        else:
            self._mu_offset = mu[self._material_rows].clone() - mu[ground_rows[0]]
            self._restitution_offset = restitution[self._material_rows].clone() - restitution[ground_rows[0]]
        self._material_scope = "per-world ground" if exact else "per-world robot material against shared ground"

    def _apply_wrenches(self, state):
        wp.launch(
            _wheel_and_pulse, self.num_envs,
            inputs=[self._base_ids, self._wheel_parents, self._wheel_ids, self._wheel_axes, self._staged_pulse_wp,
                    state.body_q, state.body_qd, state.body_f, WHEEL_DAMPING_KD],
            device=self.model.device,
        )

    def _sync_joint_coordinates(self):
        state = self.manager.get_state_0()
        newton.eval_ik(self.model, state, state.joint_q, state.joint_qd)

    def _joint_values(self):
        state = self.manager.get_state_0()
        return (
            wp.to_torch(self._view.get_dof_positions(state))[:, 0],
            wp.to_torch(self._view.get_dof_velocities(state))[:, 0],
        )

    def capture_initial(self):
        """Capture selected default or caller-settled Newton poses for resets."""
        self.initial = T1GPUFeedback(*(value.clone() for value in self.feedback()))
        joint_pos, joint_vel = self._joint_values()
        self._joint_pos = joint_pos[:, self._joint_order].clone()
        self._joint_vel = joint_vel[:, self._joint_order].clone()
        self.origin = self.initial.base_pose[:, :3].clone()
        self.origin[:, 2] = self.env_origins[:, 2]
        yaw = self.initial.rpy[:, 2]
        c, s = yaw.cos(), yaw.sin()
        zero, one = torch.zeros_like(yaw), torch.ones_like(yaw)
        self.axes = torch.stack((c, -s, zero, s, c, zero, zero, zero, one), dim=1).reshape(-1, 3, 3)

    def _randomize_wide(self, ids):
        """Draw all additions, even for disabled domains, on a separate stream."""
        n = len(ids)
        enabled = self.dr["enabled"]
        strength = self._uniform(WIDE_MOTOR_STRENGTH, (n, len(LEG_JOINTS)), generator=self._wide_rng)
        bias = self._uniform((-WIDE_PD_BIAS, WIDE_PD_BIAS), strength.shape, generator=self._wide_rng)
        delay = torch.randint(len(WIDE_ACTION_DELAY_TICKS), (n,), generator=self._wide_rng, device=self.device)
        self._motor_strength[ids] = strength if "motor_strength" in enabled else 1.
        self._pd_bias[ids] = bias if "pd_bias" in enabled else 0.
        self._action_delay_ticks[ids] = self._delay_choices[delay] if "action_delay" in enabled else 0
        self._command_history[:, ids] = self.stance
        self._delivered_target[ids] = self.stance

    def _material_mask(self, ids):
        reset_lanes = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        reset_lanes[ids] = True
        return reset_lanes[self._material_lanes]

    def _wide_contacts(self, ids):
        enabled, edge = self.dr["enabled"], self.dr["edge"]
        # One draw as in deploy. Use the inverse CDF to emphasize low-friction
        # terrain without dropping the old high-friction tail.
        u = self._uniform((0., 1.), (len(ids),))
        lo, hi = WIDE_GROUND_FRICTION
        p, split = WIDE_LOW_PROBABILITY, WIDE_FRICTION_SPLIT
        mu = torch.where(u < p, lo + (split - lo) * u / p, split + (hi - split) * (u - p) / (1 - p))
        # Keep all other draws paired between the two friction-only probes.
        if "fixed_friction" in self.dr:
            mu.fill_(self.dr["fixed_friction"])
        bounce = self._uniform(WIDE_RESTITUTION, (len(ids),))
        rolling = self._uniform(WIDE_ROLLING_FRICTION, (len(ids),), generator=self._wide_rng)
        shapes = self._material_mask(ids)
        rows, lanes = self._material_rows[shapes], self._material_lanes[shapes]
        changed = False
        for name, values, sample, bounds, material in (
            ("friction", self._mu, mu, WIDE_GROUND_FRICTION, self._material_mu),
            ("restitution", self._restitution, bounce, WIDE_RESTITUTION, self._material_restitution),
            ("rolling_friction", self._rolling, rolling, WIDE_ROLLING_FRICTION, self._material_rolling),
        ):
            if name not in enabled:
                continue
            values[ids] = sample if edge is None else bounds[edge]
            target = values[lanes]
            if self._shared_ground_rows.numel():
                # Keep one constant floor across all lanes. XPBD then uses
                # (floor + robot) / 2 = target for each robot-ground pair.
                material[self._shared_ground_rows] = bounds[0]
                target = 2 * target - bounds[0]
            material[rows] = target
            changed = True
        if changed:
            self.manager.add_model_change(newton.ModelFlags.SHAPE_PROPERTIES)

    def _randomize(self, ids):
        rows, bodies = len(ids), self.robot.num_bodies
        force = WIDE_FORCE if self._wide else FORCE_BOUND_N
        scale = WIDE_MASS_INERTIA if self._wide else INERTIAL_SCALE
        offset = WIDE_COM if self._wide else COM_BOUND_M
        self._gain[ids] = self._uniform(GAIN_SCALE, (rows, 2, len(LEG_JOINTS)))
        self._pulse_start[ids] = torch.randint(
            self._episode_ticks - self._pulse_duration + 1, (rows,), generator=self._rng, device=self.device
        )
        self._pulse[ids] = self._uniform((-1.0, 1.0), (rows, 6)) * self._float((*force, *TORQUE_BOUND_NM))
        mass = self._nominal_mass[ids] * self._uniform(scale, (rows, bodies))
        inertia = self._nominal_inertia[ids] * self._uniform(scale, (rows, bodies, 1))
        com = self._nominal_com[ids] + self._uniform((-offset, offset), (rows, bodies, 3))
        # Always consume all draws in the historical order for paired ablations.
        enabled, edge = self.dr["enabled"], self.dr["edge"]
        if "pd" not in enabled:
            self._gain[ids] = 1
        if "pulse" not in enabled:
            self._pulse[ids] = 0
        if "payload_kg" in self.dr:
            # The first draw on the independent stream remains the payload.
            # Keep the existing pitch contact and sensor RNG streams intact.
            payload = self._uniform(self.dr["payload_kg"], (rows,), generator=self._wide_rng)
            self._payload_kg[ids] = payload if "payload" in enabled else 0.
            if "mass_inertia" not in enabled:
                mass = self._nominal_mass[ids]
            mass[:, self._base_link] += self._payload_kg[ids]
        if self._wide:
            self._randomize_wide(ids)
        if "mass_inertia" in enabled or "payload" in enabled:
            self.robot.set_masses_index(masses=mass, env_ids=ids)
        if "mass_inertia" in enabled:
            self.robot.set_inertias_index(inertias=inertia, env_ids=ids)
        if "com" in enabled:
            self.robot.set_coms_index(coms=com, env_ids=ids)
        if self._wide:
            self._wide_contacts(ids)
            return
        mu = self._uniform(GROUND_FRICTION, (rows,))
        bounce = self._uniform(GROUND_RESTITUTION, (rows,))
        if "friction" in enabled:
            self._mu[ids] = mu if edge is None else GROUND_FRICTION[edge]
        if "restitution" in enabled:
            self._restitution[ids] = bounce if edge is None else GROUND_RESTITUTION[edge]
        if "friction" not in enabled and "restitution" not in enabled:
            return
        lanes = self._material_lanes
        shapes = self._material_mask(ids)
        rows = self._material_rows[shapes]
        if "friction" in enabled:
            self._material_mu[rows] = (self._mu[lanes] + self._mu_offset)[shapes].clamp_min(0)
        if "restitution" in enabled:
            restitution = self._restitution[lanes] + self._restitution_offset
            self._material_restitution[rows] = restitution[shapes].clamp(0, 1)
        self.manager.add_model_change(newton.ModelFlags.SHAPE_PROPERTIES)

    def reset(self, env_ids=None, *, seed=None):
        """Reset selected official articulation lanes, with independent domain samples."""
        if seed is not None:
            self._rng.manual_seed(seed)
            if "payload_kg" in self.dr:
                self._wide_rng.manual_seed(seed ^ _WIDE_SEED_XOR)
        ids = self._all_ids if env_ids is None else torch.as_tensor(env_ids, device=self.device)
        ids = ids.nonzero(as_tuple=True)[0] if ids.dtype == torch.bool else ids.long()
        if not ids.numel():
            return
        self._tick[ids] = 0
        self._staged_pulse[ids] = 0
        if self.randomize:
            self._randomize(ids)
        self.robot.reset(ids)
        self.robot.write_root_link_pose_to_sim_index(root_pose=self.initial.base_pose[ids], env_ids=ids)
        self.robot.write_root_velocity_to_sim_index(root_velocity=self.initial.base_velocity[ids], env_ids=ids)
        self.robot.write_joint_state_to_sim_index(position=self._joint_pos[ids], velocity=self._joint_vel[ids], env_ids=ids)
        self.robot.actuators.target_command.set_effort_index(
            value=self.stance.new_zeros((len(ids), len(self._leg_ids))), joint_ids=self._leg_ids, env_ids=ids
        )

    def control(self, target, *, diagnostics=None):
        """Stage one batch of leg effort commands for the pending 2 ms step."""
        joint_pos, joint_vel = self._joint_values()
        if self.randomize and self._wide:
            # Store one filtered position per physics tick. Keep q and dq
            # current at the motor even when command transport is delayed.
            history = self._command_history
            history[self._tick % len(history), self._all_ids] = target
            read = (self._tick - self._action_delay_ticks) % len(history)
            self._delivered_target = history[read, self._all_ids]
            target = self._delivered_target + self._pd_bias
        q_cmd = target.clamp(self.lower_limits, self.upper_limits)
        delta = q_cmd - joint_pos[:, self._backend_legs]
        dq = joint_vel[:, self._backend_legs]
        raw_torque = (HIP_KNEE_KP * self._gain[:, 0] * delta
                      - HIP_KNEE_KD * self._gain[:, 1] * dq)
        if self.randomize and self._wide:
            raw_torque *= self._motor_strength
        if getattr(self, "drive_window", None) is not None:
            self.drive_window.command(raw_torque, dq)
        torque = raw_torque.clamp(-self._max_effort, self._max_effort)
        self.robot.actuators.target_command.set_effort_index(value=torque, joint_ids=self._leg_ids)
        if diagnostics is not None:
            diagnostics.command(q_cmd, target != q_cmd, raw_torque != torque)
        if self.randomize:
            active = (self._tick >= self._pulse_start) & (self._tick < self._pulse_start + self._pulse_duration)
            self._staged_pulse.copy_(self._pulse * active[:, None])
        self._tick.add_(1)
        return torque

    def feedback(self):
        """Return current world-frame feedback from the registered articulation."""
        data = self.robot.data
        base = data.root_link_pose_w.torch
        toes = data.body_link_pose_w.torch[:, self._toe_ids]
        centers = self._toe_centers.expand(self.num_envs, -1, -1).reshape(-1, 3)
        toe_offset = self._quat_apply(toes[..., 3:].reshape(-1, 4), centers).reshape(self.num_envs, 2, 3)
        joint_pos, _ = self._joint_values()
        return T1GPUFeedback(
            joint_pos[:, self._backend_legs], torch.stack(self._euler(base[:, 3:]), dim=1),
            toes[..., :3] + toe_offset, base, data.root_com_vel_w.torch,
        )

    def proprioceptive_rates(self, feedback, rows=slice(None)):
        """Simulate leg velocity encoders and a body-fixed gyroscope at this tick."""
        from shoumen.perception.head_camera import rotation_from_xyzw

        _, velocities = self._joint_values()
        dq = velocities[rows][:, self._backend_legs]
        rotation = rotation_from_xyzw(feedback.base_pose[rows, 3:])
        omega = feedback.base_velocity[rows, 3:]
        gyro = torch.bmm(omega[:, None], rotation).squeeze(1)
        return dq, gyro

    def contacts(self):
        """Read per-lane ground support and actual same-robot link contacts."""
        contacts = self.manager.get_contacts()
        self._contact_bits.zero_()
        record_slip = getattr(getattr(self, "drive_window", None), "slip", None)
        if record_slip is not None:
            state = self.manager.get_state_0()
            self._front_slip.zero_()
            slip_inputs = (contacts.rigid_contact_point0, contacts.rigid_contact_point1,
                           contacts.rigid_contact_offset0, contacts.rigid_contact_offset1,
                           contacts.rigid_contact_normal, state.body_q, state.body_qd,
                           self.model.body_com, self._front_slip)
        else:
            slip_inputs = (None,) * 9
        wp.launch(
            _contact_bits, contacts.rigid_contact_max,
            inputs=[contacts.rigid_contact_count, contacts.rigid_contact_shape0, contacts.rigid_contact_shape1,
                    contacts.force, self.model.shape_body, self._ground, self._body_lane, self._support_bit,
                    self._contact_bits, *slip_inputs],
            device=self.model.device,
        )
        torch._assert_async(wp.to_torch(contacts.rigid_contact_count)[0] <= contacts.rigid_contact_max,
                            "Official Newton rigid contact buffer overflow")
        if record_slip is not None:
            record_slip(wp.to_torch(self._front_slip))
        bits = wp.to_torch(self._contact_bits)
        return T1NewtonContacts((bits[:, None] & self._foot_bits) != 0, (bits & 32) != 0, (bits & 16) != 0)

    def snapshot_links(self, world_index=None):
        """Return XYZW link poses without the official clone display offsets."""
        poses = self.robot.data.body_link_pose_w.torch
        if world_index is None:
            poses = poses.clone()
            poses[..., :3] -= self.env_origins[:, None]
        else:
            world = index(world_index)
            if not 0 <= world < self.num_envs:
                raise IndexError(f"World index {world} is outside the Newton batch")
            poses = poses[world].clone()
            poses[:, :3] -= self.env_origins[world]
        return self._body_names, poses.detach().cpu().numpy()
