"""Run the native Isaac Lab 3 CPU smoke on the Primebot T1 V2 URDF."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path

from shoumen.perception.head_camera import MOUNT_POS_BASE
from shoumen.assets.t1_body import (
    DEFAULT_URDF, FOOT_LINKS, HIP_KNEE_KD, HIP_KNEE_KP, STANDING,
    T1Body, WHEEL_DAMPING_KD,
)
from shoumen.timing import PHYSICS_HZ

DT = 1 / PHYSICS_HZ
ACTIVE_CONTACT_N = 0.20


def check_wheel_damping(sim, robot):
    import newton
    import numpy as np
    import warp as wp

    manager = sim.physics_manager
    model = manager.get_model()
    snapshot = model.state()
    snapshot.assign(manager.get_state_0())
    joint_ids = list(robot.wheel_joint_ids)
    parents = model.joint_parent.numpy()[joint_ids]
    children = model.joint_child.numpy()[joint_ids]
    parent_frames = model.joint_X_p.numpy()[joint_ids]
    local_axes = model.joint_axis.numpy()[robot.wheel_qd]
    np.testing.assert_array_equal(model.joint_target_mode.numpy()[robot.wheel_qd], newton.JointTargetMode.NONE)
    np.testing.assert_array_equal(model.joint_target_ke.numpy()[robot.wheel_qd], 0.0)
    np.testing.assert_array_equal(model.joint_target_kd.numpy()[robot.wheel_qd], 0.0)
    np.testing.assert_array_equal(model.joint_friction.numpy()[robot.wheel_qd], 0.0)
    root_joint, = np.flatnonzero(model.joint_child.numpy() == robot.base_id)
    root_q = int(model.joint_q_start.numpy()[root_joint])
    cases = (
        ("stationary_offset", (1.2, -0.7), (0.0, 0.0)),
        ("spinning", (1.2, -0.7), (4.0, -3.0)),
        ("spinning_other_angle", (-0.4, 0.8), (4.0, -3.0)),
        ("spinning_reversed", (1.2, -0.7), (-4.0, 3.0)),
        ("spinning_fast", (1.2, -0.7), (20.0, -19.0)),
    )
    report = {}
    try:
        for name, angles, rates in cases:
            state = manager.get_state_0()
            state.assign(snapshot)
            positions, velocities = state.joint_q.numpy().copy(), state.joint_qd.numpy().copy()
            positions[root_q + 2] += 0.5  # Isolate the wheels from ground contact.
            positions[root_q + 3:root_q + 7] = tuple(wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.6))
            positions[robot.wheel_q], velocities[robot.wheel_qd] = angles, rates
            state.joint_q.assign(positions)
            state.joint_qd.assign(velocities)
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)

            poses = state.body_q.numpy()
            world_axes = []
            for parent, frame, axis in zip(parents, parent_frames, local_axes, strict=True):
                joint_pose = wp.transform_multiply(
                    wp.transform.from_buffer_copy(poses[parent]), wp.transform.from_buffer_copy(frame),
                )
                world_axes.append(tuple(wp.quat_rotate(joint_pose.q, wp.vec3(*axis))))

            before = state.body_f.numpy().copy()
            leg_effort = robot.control(manager, np.asarray(STANDING) + 0.05, kd_scale=0.0)
            assert np.any(np.abs(leg_effort) > 1.0)
            control = manager.get_control().joint_f
            np.testing.assert_array_equal(control.numpy()[robot.wheel_qd], 0.0)
            np.testing.assert_array_equal(state.body_f.numpy(), before)
            robot.apply_wheel_damping(state)
            delta = state.body_f.numpy() - before
            expected = np.zeros_like(delta)
            expected[children, 3:] = -WHEEL_DAMPING_KD * np.asarray(rates)[:, None] * world_axes
            expected[parents, 3:] = -expected[children, 3:]
            np.testing.assert_allclose(delta, expected, rtol=1e-6, atol=1e-6)

            # The registered callback supplies damping on a step with no active controls.
            control.zero_()
            state.body_f.assign(before)
            sim.step(render=False)
            state = manager.get_state_0()
            newton.eval_ik(model, state, state.joint_q, state.joint_qd)
            after = state.joint_qd.numpy()[robot.wheel_qd]
            if name == "stationary_offset":
                np.testing.assert_allclose(after, 0.0, atol=1e-3)
                np.testing.assert_allclose(state.joint_q.numpy()[robot.wheel_q], angles, atol=1e-6)
            else:
                assert np.all(np.abs(after) < 0.9 * np.abs(rates))
            report[name] = dict(
                angle_rad=angles, initial_rad_s=rates, after_one_step_rad_s=after.tolist(),
                torque_nm=np.sum(delta[children, 3:] * world_axes, axis=1).tolist(),
            )
    finally:
        manager.get_state_0().assign(snapshot)
        manager.get_state_1().assign(snapshot)
        manager.get_control().joint_f.zero_()
    return report


def smoke(urdf, steps):
    import numpy as np
    import warp as wp
    from isaaclab import sim as sim_utils
    from isaaclab.app import launch_simulation
    from isaaclab_newton.physics import NewtonBuilderCfg, NewtonCfg, XPBDSolverCfg

    physics = NewtonCfg(solver_cfg=XPBDSolverCfg(iterations=35), use_cuda_graph=False)
    cfg = sim_utils.SimulationCfg(device="cpu", dt=DT, physics=physics, save_logs_to_file=False)
    with launch_simulation(cfg, {"headless": True, "visualizer": []}):
        sim = sim_utils.SimulationContext(cfg)
        try:
            builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))
            robot = T1Body(builder, urdf)
            ground = builder.add_ground_plane()
            builder.request_contact_attributes("force")
            sim.reset()
            manager = sim.physics_manager
            model = manager.get_model()
            robot.register_wheel_damping(manager)
            manager.add_contact_sensor(body_names_expr=".*")

            mount = wp.transform.from_buffer_copy(model.shape_transform.numpy()[robot.camera_site])
            optical_axes = [tuple(wp.quat_rotate(mount.q, wp.vec3(*axis))) for axis in np.eye(3)]
            np.testing.assert_allclose(optical_axes, [(0, -1, 0), (0, 0, -1), (1, 0, 0)], atol=1e-7)
            np.testing.assert_allclose(tuple(mount.p), MOUNT_POS_BASE, atol=1e-7)
            start = robot.feedback(manager)
            np.testing.assert_allclose(start.q, STANDING, atol=1e-6)
            # Verify clipping in the actual Newton input buffer. The first
            # standing command replaces this probe before any physics step.
            probe = robot.control(manager, robot.upper_limits)
            np.testing.assert_array_equal(probe, manager.get_control().joint_f.numpy()[robot.leg_qd])
            assert np.all(np.abs(probe) <= robot.leg_effort_limits)
            probe_saturated = int((np.abs(probe) == robot.leg_effort_limits).sum())
            assert probe_saturated > 0
            nearby_target = np.asarray(STANDING) + 0.05
            full_gain = robot.control(manager, nearby_target, kd_scale=0.0)
            half_gain = robot.control(manager, nearby_target, kp_scale=0.5, kd_scale=0.0)
            np.testing.assert_allclose(half_gain, 0.5 * full_gain, atol=1e-7)
            wheel_damping = check_wheel_damping(sim, robot)
            contact_frames = dict.fromkeys(FOOT_LINKS, 0)
            contact_candidates = contact_frames.copy()
            shape_body = model.shape_body.numpy()
            foot_ids = dict(zip(robot.support_link_ids, FOOT_LINKS, strict=True))
            body_names = {index: name for name, index in robot.body_ids.items()}
            active_other_contacts = Counter()
            self_contacts = nonfoot_floor_contacts = all_feet_loaded = 0
            max_effort = np.zeros(12)
            max_wheel_command = np.zeros(2)

            for index in range(steps):
                applied = robot.control(manager, STANDING)
                max_effort = np.maximum(max_effort, np.abs(applied))
                wheel_command = manager.get_control().joint_f.numpy()[robot.wheel_qd]
                max_wheel_command = np.maximum(max_wheel_command, np.abs(wheel_command))
                sim.step(render=False)
                if index < steps // 2:
                    continue
                contacts = manager.get_contacts()
                count = int(contacts.rigid_contact_count.numpy()[0])
                shape0 = contacts.rigid_contact_shape0.numpy()[:count]
                shape1 = contacts.rigid_contact_shape1.numpy()[:count]
                force = np.linalg.norm(contacts.force.numpy()[:count, :3], axis=1)
                candidates, loaded = set(), set()
                self_contact, nonfoot_floor = set(), set()
                for first, second, magnitude in zip(shape0, shape1, force, strict=True):
                    active = magnitude > ACTIVE_CONTACT_N
                    if first == ground or second == ground:
                        other = second if first == ground else first
                        foot = foot_ids.get(shape_body[other])
                        if foot is None:
                            if active:
                                nonfoot_floor.add(body_names[shape_body[other]] + "/ground")
                        else:
                            candidates.add(foot)
                            if active:
                                loaded.add(foot)
                    elif active and shape_body[first] >= 0 and shape_body[second] >= 0:
                        pair = sorted((body_names[shape_body[first]], body_names[shape_body[second]]))
                        self_contact.add("/".join(pair))
                for foot in candidates:
                    contact_candidates[foot] += 1
                for foot in loaded:
                    contact_frames[foot] += 1
                all_feet_loaded += len(loaded) == 4
                self_contacts += bool(self_contact)
                nonfoot_floor_contacts += bool(nonfoot_floor)
                active_other_contacts.update(self_contact | nonfoot_floor)

            final = robot.feedback(manager)
            pose = final.base_pose
            rotation = wp.quat(*pose[3:7])
            up_z = wp.quat_rotate(rotation, wp.vec3(0, 0, 1))[2]
            tilt = math.degrees(math.acos(np.clip(up_z, -1.0, 1.0)))
            camera_pose = wp.transform_multiply(wp.transform(wp.vec3(*pose[:3]), rotation), mount)
            camera_forward = tuple(wp.quat_rotate(camera_pose.q, wp.vec3(0, 0, 1)))
            np.testing.assert_allclose(camera_forward, tuple(wp.quat_rotate(rotation, wp.vec3(1, 0, 0))), atol=1e-6)
            drift = float(np.linalg.norm(pose[:2] - start.base_pose[:2]))
            yaw = math.degrees(final.rpy[2])
            measured_frames = steps - steps // 2
            standing_pass = bool(
                0.25 <= pose[2] <= 0.45 and tilt <= 5.0 and abs(yaw) <= 5.0
                and drift <= 0.03 and all_feet_loaded >= 0.95 * measured_frames
                and self_contacts == 0 and nonfoot_floor_contacts == 0
                and np.all(max_effort <= robot.leg_effort_limits)
                and np.all(max_wheel_command == 0.0)
            )
            return dict(
                native_isaaclab=True, version=metadata.version("isaaclab"), newton=metadata.version("newton"),
                backend=manager.__name__, device=str(model.device), steps=steps, dt=DT, urdf=str(urdf),
                urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(),
                leg_joint_count=len(robot.leg_qd), wheel_joint_count=len(robot.wheel_qd),
                nominal_leg_targets_rad=STANDING,
                leg_effort_limits_nm=robot.leg_effort_limits.tolist(),
                leg_pd_gains=(HIP_KNEE_KP, HIP_KNEE_KD), wheel_damping_nm_s_per_rad=WHEEL_DAMPING_KD,
                wheel_damping_checks=wheel_damping,
                max_applied_leg_effort_nm=max_effort.tolist(), max_active_wheel_command_nm=max_wheel_command.tolist(),
                effort_probe_saturated_joints=probe_saturated,
                saturated_leg_joints=int((max_effort == robot.leg_effort_limits).sum()),
                base_start_m=start.base_pose[:3].tolist(), base_final_m=pose[:3].tolist(),
                base_tilt_deg=tilt, base_yaw_deg=yaw, base_xy_drift_m=drift, standing_pass=standing_pass,
                foot_floor_frames=contact_frames, contact_sample_frames=measured_frames,
                all_feet_loaded_frames=all_feet_loaded, four_support_rate=all_feet_loaded / measured_frames,
                candidate_foot_floor_frames=contact_candidates, contact_threshold_n=ACTIVE_CONTACT_N,
                self_contact_frames=self_contacts, nonfoot_floor_frames=nonfoot_floor_contacts,
                active_other_contacts=dict(active_other_contacts),
                head_origin_body_m=MOUNT_POS_BASE, head_optical_axes_body=optical_axes,
                head_optical_forward_world=camera_forward,
            )
        finally:
            sim_utils.SimulationContext.clear_instance()


def main():
    parser = ArgumentParser()
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--steps", type=int, default=PHYSICS_HZ)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("--steps must be at least 2")
    report = smoke(args.urdf.resolve(), args.steps)
    print(json.dumps(report, separators=(",", ":")), flush=True)
    if not report["standing_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
