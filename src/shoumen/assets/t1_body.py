"""Primebot T1 V2 URDF, leg PD and passive wheel damping for Isaac Lab Newton."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
import xml.etree.ElementTree as ET

import newton
import numpy as np
import warp as wp

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.assets.t1_joints import LEGS, LEG_JOINTS, STANDING

if TYPE_CHECKING:
    from shoumen.perception.head_camera import CameraMount

WHEELS = ("RL_FOOT_Joint", "RR_FOOT_Joint")
FOOT_LINKS = tuple(f"{leg}_FOOT_Link" for leg in LEGS)
HIP_KNEE_KP = 50.0
HIP_KNEE_KD = 1.0
# The rear wheels have ~8.4e-4 kg m² axial inertia. At 2 ms, 1.0 would make
# the explicit free-wheel damping factor |1 - dt * Kd / I| exceed one.
WHEEL_DAMPING_KD = 0.5  # N·m·s/rad
# Clears the URDF's rear wheel cylinders at the nominal, horizontal pose.
BASE_HEIGHT_M = 0.395


class T1Feedback(NamedTuple):
    q: np.ndarray
    rpy: np.ndarray
    toe_positions: np.ndarray
    base_pose: np.ndarray


class T1Body:
    """Register the source URDF, joints and optional optical frame on a Newton builder.

    For standalone CPU simulation, pass the Isaac Lab Newton manager to the
    controller. Coordinate convention is world +X toward the shooter and +Z
    up. Reuse the same instance after reset. Create a new instance per builder.
    """

    def __init__(
        self, builder, urdf=DEFAULT_URDF, base_position=(0.2, 0.0, BASE_HEIGHT_M),
        *, mount: CameraMount | None = None, include_camera_site: bool = True,
    ):
        self.urdf = Path(urdf).resolve()
        root = ET.parse(self.urdf).getroot()
        joints = {joint.get("name"): joint for joint in root.findall("joint")}
        links = {link.get("name"): link for link in root.findall("link")}
        assert set(FOOT_LINKS).issubset(links)
        assert {name for name, joint in joints.items() if joint.get("type") != "fixed"} == set(LEG_JOINTS + WHEELS)
        self._toe_centers = [
            tuple(map(float, links[name].find("collision/origin").attrib["xyz"].split()))
            for name in FOOT_LINKS[:2]
        ]
        for mesh in root.findall(".//mesh"):
            mesh_path = self.urdf.parent / mesh.attrib["filename"]
            if not mesh_path.is_file():
                raise FileNotFoundError(mesh_path)

        builder.add_urdf(
            str(self.urdf), xform=wp.transform(wp.vec3(*base_position), wp.quat_identity()),
            floating=True, collapse_fixed_joints=False, enable_self_collisions=True,
        )
        self.body_ids = {name.rsplit("/", 1)[-1]: index for index, name in enumerate(builder.body_label)}
        joint_ids = {name.rsplit("/", 1)[-1]: index for index, name in enumerate(builder.joint_label)}
        self.base_id = self.body_ids["BASELINK"]
        self.support_link_ids = tuple(self.body_ids[name] for name in FOOT_LINKS)
        ordered_ids = [joint_ids[name] for name in LEG_JOINTS + WHEELS]
        self.wheel_joint_ids = tuple(ordered_ids[12:])
        self.leg_q = [builder.joint_q_start[jid] for jid in ordered_ids[:12]]
        self.wheel_q = [builder.joint_q_start[jid] for jid in self.wheel_joint_ids]
        self.leg_qd = [builder.joint_qd_start[jid] for jid in ordered_ids[:12]]
        self.wheel_qd = [builder.joint_qd_start[jid] for jid in self.wheel_joint_ids]
        dof_indices = self.leg_qd + self.wheel_qd
        assert len(set(dof_indices)) == 14
        assert all(builder.joint_target_ke[idx] == 0.0 == builder.joint_target_kd[idx] for idx in self.leg_qd)

        self._wheel_axes = []
        for joint, dof in zip(self.wheel_joint_ids, self.wheel_qd, strict=True):
            # Newton imports URDF damping as target velocity feedback. The
            # passive wrench below supplies the entire wheel damping instead.
            builder.joint_target_mode[dof] = newton.JointTargetMode.NONE
            builder.joint_target_ke[dof] = builder.joint_target_kd[dof] = 0.0
            builder.joint_friction[dof] = 0.0
            parent_axis = wp.transform_vector(builder.joint_X_p[joint], builder.joint_axis[dof])
            self._wheel_axes.append((builder.joint_parent[joint], builder.joint_child[joint], parent_axis))

        limits = [joints[name].find("limit").attrib for name in LEG_JOINTS]
        effort = [float(limit["effort"]) for limit in limits]
        assert [builder.joint_effort_limit[idx] for idx in self.leg_qd] == effort
        self.leg_effort_limits = np.asarray(effort)
        self.leg_velocity_limits = np.asarray([float(limit["velocity"]) for limit in limits])
        self.lower_limits = np.asarray([float(limit["lower"]) for limit in limits])
        self.upper_limits = np.asarray([float(limit["upper"]) for limit in limits])
        assert np.all(self.lower_limits <= STANDING) and np.all(STANDING <= self.upper_limits)
        for qi, angle in zip(self.leg_q + self.wheel_q, STANDING + (0.0, 0.0), strict=True):
            builder.joint_q[qi] = angle

        self.head = self.camera_site = None
        if include_camera_site:
            if mount is None:
                from shoumen.perception.head_camera import DEFAULT_CAMERA_MOUNT

                mount = DEFAULT_CAMERA_MOUNT
            self.head = wp.transform(wp.vec3(*mount.translation_m), wp.quat(*mount.optical_to_base_xyzw))
            self.camera_site = builder.add_site(self.base_id, xform=self.head, label="head_camera_optical_frame")
            assert builder.shape_body[self.camera_site] == self.base_id

    @staticmethod
    def _joint_state(manager):
        state = manager.get_state_0()
        newton.eval_ik(manager.get_model(), state, state.joint_q, state.joint_qd)
        return state

    def register_wheel_damping(self, manager):
        """Install the passive wheel load once on the initialized CPU Newton world."""
        manager.register_state_force_callback(self.apply_wheel_damping)

    def apply_wheel_damping(self, state):
        """Stage one physics tick of viscous wheel torque in the world frame."""
        poses = state.body_q.numpy()
        omega = state.body_qd.numpy()[:, 3:]
        wrench = state.body_f.numpy().copy()
        for parent, wheel, parent_axis in self._wheel_axes:
            axis = np.asarray(tuple(wp.quat_rotate(wp.quat(*poses[parent, 3:]), parent_axis)))
            speed = np.dot(omega[wheel] - omega[parent], axis)
            torque = -WHEEL_DAMPING_KD * speed * axis
            wrench[wheel, 3:] += torque
            wrench[parent, 3:] -= torque
        state.body_f.assign(wrench)

    def control(self, manager, absolute_leg_targets, *, kp_scale=1.0, kd_scale=1.0):
        """Write explicit leg PD for one physics tick.

        Targets are radians in FL, FR, RL, RR order with roll/pitch/knee per leg.
        The two optional gain scales apply to the leg controller.
        The output is a copy of the 12 native input torques after URDF limits.
        """
        target = np.asarray(absolute_leg_targets, dtype=float)
        if target.shape != (12,) or not np.isfinite(target).all():
            raise ValueError("Provide one finite absolute target position for each of the 12 leg joints")
        for scale in (kp_scale, kd_scale):
            value = np.asarray(scale)
            if value.shape not in ((), (12,)) or not np.isfinite(value).all() or (value < 0).any():
                raise ValueError("Leg gain scales must be non-negative finite scalars or 12-vectors")
        state = self._joint_state(manager)
        positions = state.joint_q.numpy()
        velocity = state.joint_qd.numpy()
        target = np.clip(target, self.lower_limits, self.upper_limits)
        requested = (
            (HIP_KNEE_KP * kp_scale) * (target - positions[self.leg_q])
            - (HIP_KNEE_KD * kd_scale) * velocity[self.leg_qd]
        )
        # XPBD consumes joint_f and does not enforce Model.joint_effort_limit.
        control = manager.get_control().joint_f
        effort = control.numpy().copy()
        effort[self.leg_qd] = np.clip(requested, -self.leg_effort_limits, self.leg_effort_limits)
        effort[self.wheel_qd] = 0.0
        control.assign(effort)
        return effort[self.leg_qd]

    def feedback(self, manager):
        """Return joint angles, roll/pitch/yaw, front toe XYZ and base XYZ+XYZW."""
        state = self._joint_state(manager)
        poses = state.body_q.numpy()
        base = poses[self.base_id].copy()
        quaternion = wp.quat(*base[3:7])
        forward = wp.quat_rotate(quaternion, wp.vec3(1, 0, 0))
        left = wp.quat_rotate(quaternion, wp.vec3(0, 1, 0))
        up = wp.quat_rotate(quaternion, wp.vec3(0, 0, 1))
        rpy = np.asarray((
            np.arctan2(left[2], up[2]),
            np.arctan2(-forward[2], np.hypot(forward[0], forward[1])),
            np.arctan2(forward[1], forward[0]),
        ))
        toes = np.asarray([
            tuple(wp.transform_point(wp.transform.from_buffer_copy(poses[link_id]), wp.vec3(*center)))
            for link_id, center in zip(self.support_link_ids[:2], self._toe_centers, strict=True)
        ])
        return T1Feedback(state.joint_q.numpy()[self.leg_q], rpy, toes, base)

    def base_vel(self, manager):
        """Read world-frame base COM linear velocity followed by angular velocity."""
        return manager.get_state_0().body_qd.numpy()[self.base_id].copy()
