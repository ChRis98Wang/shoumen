"""Check head RGB-D and ball detection against Isaac Lab's live Newton CPU state."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from shoumen.perception.d435i import D435I_PROFILE
from shoumen.perception.rgbd import DEFAULT_CAMERA_CALIBRATION, HeadRGBD
from shoumen.perception.rgbd import HeadFrame as HeadFrame


OBSERVATION_TOLERANCE_M = 0.03


def _assert_same_frame(a: HeadFrame, b: HeadFrame) -> None:
    import numpy as np
    import torch

    np.testing.assert_array_equal(a.rgb, b.rgb)
    np.testing.assert_array_equal(a.axial_depth, b.axial_depth)
    torch.testing.assert_close(a.camera_pos_w, b.camera_pos_w, atol=0, rtol=0)
    torch.testing.assert_close(a.camera_rotation_w, b.camera_rotation_w, atol=0, rtol=0)


def _describe_ball(frame, truth, model, ball_shape, drawer):
    import torch

    intrinsics = drawer.intrinsics
    fx, fy, cx, cy = (intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2])
    x, y, z = frame.camera_rotation_w.T @ (truth - frame.camera_pos_w)
    ideal_x, ideal_y = float(fx * x / z + cx), float(fy * y / z + cy)
    first_hit, first_hit_depth, color_covered = None, None, False
    height, width = frame.axial_depth.shape
    assert (height, width) == (drawer.height, drawer.width)
    assert frame.rgb.shape == (height, width, 3) and frame.shape_index.shape == (height, width)
    ray_x, ray_y = round(ideal_x), round(ideal_y)
    if z > 0 and 0 <= ray_x < width and 0 <= ray_y < height:
        color_covered = bool(drawer.aligned_color_mask[ray_y, ray_x])
        shape = int(frame.shape_index[ray_y, ray_x])
        if 0 <= shape < len(model.shape_label):
            first_hit = model.shape_label[shape]
            first_hit_depth = float(frame.axial_depth[ray_y, ray_x])
    row = dict(
        valid=frame.valid, orange_depth_pixels=frame.orange_depth_pixels,
        pixel_xy=frame.pixel_xy, surface_axial_depth_m=frame.surface_axial_depth_m,
        ball_center_horizontal_distance_m=float(torch.linalg.vector_norm((truth - frame.camera_pos_w)[:2])),
        ball_center_slant_range_m=float(torch.linalg.vector_norm(truth - frame.camera_pos_w)),
        visible_ball_pixels=int((frame.shape_index == ball_shape).sum()),
        analytic_ball_center_pixel_xy=[ideal_x, ideal_y],
        ball_center_in_rgb_overlap=color_covered,
        first_hit_at_ball_center=first_hit, first_hit_axial_depth_m=first_hit_depth,
    )
    if frame.valid:
        estimate = frame.camera_pos_w + frame.camera_rotation_w @ frame.point_optical
        error = float(torch.linalg.vector_norm(estimate - truth))
        row.update(center_estimated_world_m=estimate.tolist(), center_error_m=error)
        assert error <= OBSERVATION_TOLERANCE_M, row
        x, y = map(int, frame.pixel_xy)
        assert int(frame.shape_index[y, x]) == ball_shape, row
    return row


def _check_delayed_planner(model, state, base_pose, base_rotation, truth, wall, wall_position, calibration):
    import torch

    from shoumen.perception.head_camera import planner_observation
    from shoumen.perception.vision import PlannerVision

    # Keep the stock capture cadence and randomized latency while isolating geometry from observation noise.
    vision = PlannerVision.for_training(model, calibration=calibration, noise_std_m=0, seed=42)
    origin_w = torch.tensor([0.1, -0.2, 0.05])
    metadata = vision.reset_episode(0.0, origin_w, base_rotation)
    truth_g = base_rotation.T @ (truth - origin_w)
    period = vision.buffer.period
    assert period == 1 / 30

    def observe(now):
        return vision.observe(now, state, base_pose)

    positions = state.body_q.numpy().copy()
    positions[wall, :3] = (1.2, 5.0, 0.5)
    state.body_q.assign(positions)
    assert not observe(0.0).received.item()
    first_frame = vision.last_frame
    assert first_frame.valid
    assert not observe(period / 2).received.item()
    assert vision.last_frame is first_frame
    assert not observe(period).received.item()
    positions[wall, :3] = wall_position
    state.body_q.assign(positions)
    assert not observe(2 * period).received.item()
    delay = metadata["delay_s"]
    assert 0.08 <= delay <= 0.10
    assert not observe(delay - 1e-7).received.item()
    delivery_times = [delay + index * period for index in range(3)]
    first, second, miss = (observe(now) for now in delivery_times)
    assert all(obs.received.item() for obs in (first, second, miss))
    assert [obs.captured_at.item() for obs in (first, second, miss)] == [0, period, 2 * period]
    assert first.valid.item() and second.valid.item() and not miss.valid.item()
    error = float(torch.linalg.vector_norm(first.points_g[0] - truth_g))
    assert error <= OBSERVATION_TOLERANCE_M
    torch.testing.assert_close(first.points_g, second.points_g)
    assert not miss.points_g.any()

    detections = torch.zeros(1, 6, 3)
    validity = torch.zeros(1, 6, dtype=torch.bool)
    for index, obs in enumerate((first, second, miss), start=3):
        detections[:, index] = obs.points_g
        validity[:, index] = obs.valid
    proprio = torch.zeros(1, 6, 12)
    planner = planner_observation(detections, validity, proprio, torch.zeros(1, 6, 3), proprio,
                                  torch.tensor([[1.0, 0, 0, 0]]), torch.zeros(1, 4, 3), torch.zeros(1))
    assert planner.shape == (1, 203) and planner.isfinite().all()
    torch.testing.assert_close(planner[0, 3 * 31:3 * 31 + 3], first.points_g[0])
    assert planner[0, 3 * 31 + 3].item() == 1
    assert not planner[0, 5 * 31:5 * 31 + 4].any()

    # Skip several controller updates. The camera acquires once at the actual call time,
    # then resumes on its original 30 Hz schedule.
    late_time = 7.5 * period
    before_late_frame = vision.last_frame
    missed_ticks = observe(late_time)
    assert vision.last_frame is not before_late_frame
    assert not vision.buffer.capture_due(late_time).item()
    assert not vision.buffer.capture_due(8 * period - 1e-7).item()
    assert vision.buffer.capture_due(8 * period).item()
    assert missed_ticks.captured_at.item() == delivery_times[-1]
    assert observe(late_time + delay - 1e-7).captured_at.item() == delivery_times[-1]
    assert observe(late_time + delay).captured_at.item() == late_time

    return dict(capture_hz=1 / period, episode_metadata=metadata, delay_range_s=vision.buffer.delay_s,
                captured_at_s=[obs.captured_at.item() for obs in (first, second, miss)],
                delivery_checked_at_s=delivery_times,
                delivered_valid=[obs.valid.item() for obs in (first, second, miss)],
                first_center_g_m=first.points_g[0].tolist(), truth_g_m=truth_g.tolist(), first_center_error_m=error,
                skipped_ticks_test=dict(captured_at_s=late_time, next_grid_tick_s=8 * period,
                                        delivered_at_s=late_time + delay),
                observation_shape=list(planner.shape))


def _check_mount_jitter(model, state, drawer, base_pose, base_rotation, ball, ball_shape, wall, wall_shape,
                        calibration, image_path):
    import numpy as np
    import torch

    from shoumen.soccer.shooting import BALL

    def training_sensor(seed, amplitude=0.01):
        return HeadRGBD.for_training(model, calibration=calibration, position_jitter_m=(amplitude,) * 3,
                                     seed=seed, debug_shape_index=True)

    positions = state.body_q.numpy().copy()
    nominal = drawer.observe(state, base_pose)
    truth = nominal.camera_pos_w + nominal.camera_rotation_w @ torch.tensor([0.002, 0.003, 1.55])
    positions[ball, :3] = truth.numpy()
    state.body_q.assign(positions)
    nominal = drawer.observe(state, base_pose)
    base = torch.as_tensor(base_pose)
    center = np.array(drawer.camera_mount.translation_m)

    def observe_episode(sensor, sample):
        frame = sensor.observe(state, base_pose)
        offset = np.array(sample.translation_m) - center
        np.testing.assert_allclose(sample.nominal_translation_m, center, atol=1e-12, rtol=0)
        np.testing.assert_allclose(sample.offset_m, offset, atol=1e-12, rtol=0)
        assert np.all(np.abs(offset) <= 0.01 + 1e-12), sample
        assert sensor.camera_mount.optical_to_base_xyzw == drawer.camera_mount.optical_to_base_xyzw
        torch.testing.assert_close(frame.camera_rotation_w, nominal.camera_rotation_w, atol=0, rtol=0)
        expected_world = base[:3] + base_rotation @ base.new_tensor(sample.translation_m)
        torch.testing.assert_close(frame.camera_pos_w, expected_world, atol=1e-6, rtol=0)
        row = _describe_ball(frame, truth, model, ball_shape, drawer)
        assert row["valid"], row
        assert frame.mount_sample == sample
        row.update(sample=asdict(sample), camera_world_m=frame.camera_pos_w.tolist())
        return frame, row

    sensor = training_sensor(37)
    sample_a = sensor.reset_episode()
    frame_a, row_a = observe_episode(sensor, sample_a)
    _assert_same_frame(frame_a, sensor.observe(state, base_pose))
    assert sensor.mount_sample == sample_a
    sample_b = sensor.reset_episode()
    frame_b, row_b = observe_episode(sensor, sample_b)
    assert sample_b != sample_a
    replica = training_sensor(37)
    for expected, expected_frame in ((sample_a, frame_a), (sample_b, frame_b)):
        assert replica.reset_episode() == expected
        _assert_same_frame(expected_frame, replica.observe(state, base_pose))
    other = training_sensor(81)
    other_sample = other.reset_episode()
    frame_other, row_other = observe_episode(other, other_sample)
    assert other_sample != sample_a
    zero = training_sensor(37, amplitude=0)
    zero_sample = zero.reset_episode()
    assert zero_sample.translation_m == drawer.camera_mount.translation_m
    assert tuple(zero_sample.offset_m) == (0, 0, 0)
    frame_zero, row_zero = observe_episode(zero, zero_sample)
    _assert_same_frame(nominal, frame_zero)

    pixel_delta = np.subtract(frame_other.pixel_xy, frame_a.pixel_xy)
    depth_delta = frame_other.surface_axial_depth_m - frame_a.surface_axial_depth_m
    assert np.any(pixel_delta) and abs(depth_delta) > 1e-4, (row_a, row_other)
    assert not np.array_equal(frame_a.rgb, frame_other.rgb)

    # Sample a longer episode sequence to catch drift, shared-axis draws and a narrowed or biased range.
    offsets = np.array([replica.reset_episode().offset_m for _ in range(2048)])
    assert np.all(np.abs(offsets) <= 0.01 + 1e-12)
    assert np.all(offsets.min(axis=0) < -0.0098) and np.all(offsets.max(axis=0) > 0.0098)
    assert np.all(np.abs(offsets.mean(axis=0)) < 0.0005)
    np.testing.assert_allclose(offsets.std(axis=0), 0.01 / np.sqrt(3), rtol=0.06)
    correlation = np.corrcoef(offsets, rowvar=False)
    np.testing.assert_allclose(correlation, np.eye(3), atol=0.08)

    ground_cases = {}
    for forward in (0.85, 1.20, 1.55, 2.30, 3.50):
        grounded = nominal.camera_pos_w + base_rotation[:, 0] * forward
        grounded[2] = BALL.radius
        positions[ball, :3] = grounded.numpy()
        state.body_q.assign(positions)
        grounded_frames = {"calibrated": zero.observe(state, base_pose), "jittered": other.observe(state, base_pose)}
        if forward == 0.85:
            near_frame = grounded_frames["jittered"]
        ground_cases[str(forward)] = dict(ball_center_world_m=grounded.tolist(), views={
            label: _describe_ball(frame, grounded, model, ball_shape, drawer)
            for label, frame in grounded_frames.items()
        })
    for forward in ("0.85", "3.5"):
        assert all(view["valid"] for view in ground_cases[forward]["views"].values()), ground_cases[forward]

    # A ball seen by the wider rectified-depth lens remains in the depth map outside RGB overlap.
    side_angle = 39.0
    side_offset = torch.tensor([1.55 * np.tan(np.deg2rad(side_angle)), 0, 1.55], dtype=torch.float32)
    side_truth = frame_other.camera_pos_w + frame_other.camera_rotation_w @ side_offset
    positions[ball, :3] = side_truth.numpy()
    state.body_q.assign(positions)
    edge_frame = other.observe(state, base_pose)
    edge_row = _describe_ball(edge_frame, side_truth, model, ball_shape, drawer)
    assert not edge_frame.valid and not edge_row["ball_center_in_rgb_overlap"], edge_row
    ball_pixels = edge_frame.shape_index == ball_shape
    assert ball_pixels.any() and not edge_frame.rgb[ball_pixels].any(), edge_row
    assert edge_row["first_hit_at_ball_center"] == model.shape_label[ball_shape], edge_row
    edge_row["side_angle_deg"] = side_angle

    positions[ball, :3] = truth.numpy()
    positions[wall, :3] = (frame_a.camera_pos_w + frame_a.camera_rotation_w @ torch.tensor([0., 0., 0.7])).numpy()
    state.body_q.assign(positions)
    blocked = other.observe(state, base_pose)
    blocked_row = _describe_ball(blocked, truth, model, ball_shape, drawer)
    assert not blocked.valid and blocked_row["visible_ball_pixels"] == 0, blocked_row
    assert blocked_row["first_hit_at_ball_center"] == model.shape_label[wall_shape], blocked_row
    delayed = _check_delayed_planner(
        model, state, base_pose, base_rotation, truth, wall, positions[wall, :3].copy(), calibration)
    if image_path is not None:
        _save_image([(label, frame.rgb, frame.axial_depth) for label, frame in
                     (("calibrated", frame_zero), ("seed 37", frame_a), ("seed 81", frame_other),
                      ("seed 81, occluded", blocked), ("39 degrees, depth only", edge_frame),
                      ("0.85 m, partial color coverage", near_frame))], image_path)
    return dict(
        ball_center_world_m=truth.tolist(), baselink_world_xyzw=base.tolist(),
        seeds=[37, 81], jitter_max_abs_m=[0.01] * 3,
        samples=dict(seed_37_episode_1=row_a, seed_37_episode_2=row_b, seed_81_episode_1=row_other,
                     zero_amplitude=row_zero),
        same_episode_and_seed_identical_pixels=True, rotation_fixed=True,
        different_seed_pixel_delta_xy=pixel_delta.tolist(), different_seed_axial_depth_delta_m=depth_delta,
        distribution=dict(count=len(offsets), min_m=offsets.min(axis=0).tolist(),
                          max_m=offsets.max(axis=0).tolist(), mean_m=offsets.mean(axis=0).tolist(),
                          std_m=offsets.std(axis=0).tolist(), correlation=correlation.tolist()),
        ground_ball_distance_definition="Horizontal distance from the nominal camera along BASELINK forward",
        ground_ball_by_forward_distance_m=ground_cases, panel_occlusion=blocked_row, depth_only_edge=edge_row,
        delayed_planner=delayed,
    )


def _save_image(frames, output):
    import numpy as np
    from PIL import Image, ImageDraw

    tile_h, tile_w = frames[0][1].shape[:2]
    label_h = 19
    columns = min(len(frames), 3)
    rows = (len(frames) + columns - 1) // columns
    row_h = (tile_h + label_h) * 2
    canvas = Image.new("RGB", (tile_w * columns, row_h * rows), (20, 24, 34))
    draw = ImageDraw.Draw(canvas)
    for index, (name, rgb, depth) in enumerate(frames):
        row, column = divmod(index, columns)
        left, top = column * tile_w, row * row_h
        normalized = np.where(depth > 0, np.clip((4.0 - depth) / 4.0, 0.0, 1.0), 0.0)
        heatmap = np.stack((0.28 * normalized**3, normalized, 0.7 * np.sqrt(normalized)), axis=-1)
        depth_rgb = (heatmap * 255).astype(np.uint8)
        draw.text((left + 6, top + 3), f"RGB | {name}", fill="white")
        draw.text((left + 6, top + tile_h + label_h + 3), f"Axial depth 0-4 m | {name}", fill="white")
        canvas.paste(Image.fromarray(rgb), (left, top + label_h))
        canvas.paste(Image.fromarray(depth_rgb), (left, top + tile_h + 2 * label_h))
    canvas.save(output)


def run_smoke(urdf: Path, image_path: Path | None, calibration: Path | None = None,
              *, mount_jitter: bool = False) -> dict:
    if calibration is not None:
        return _run_smoke(urdf, image_path, calibration, "explicit", mount_jitter=mount_jitter)
    if not mount_jitter:
        return _run_smoke(urdf, image_path, None, "factory_default", mount_jitter=False)
    if DEFAULT_CAMERA_CALIBRATION.exists():
        return _run_smoke(urdf, image_path, DEFAULT_CAMERA_CALIBRATION, "saved_local", mount_jitter=True)

    from shoumen.perception.head_camera import DEFAULT_CAMERA_MOUNT

    with TemporaryDirectory(prefix="shoumen-vision-smoke-") as directory:
        fixture = Path(directory) / "head_camera.json"
        fixture.write_text(json.dumps({"translation_m": DEFAULT_CAMERA_MOUNT.translation_m,
                                       "rotation_xyz_deg": [0, 0, 0]}), encoding="utf-8")
        return _run_smoke(urdf, image_path, fixture, "temporary_factory_fixture", mount_jitter=True)


def _run_smoke(urdf: Path, image_path: Path | None, calibration: Path | None, calibration_source: str,
               *, mount_jitter: bool) -> dict:
    import numpy as np
    import torch
    import warp as wp
    from isaaclab import sim as sim_utils
    from isaaclab.app import launch_simulation
    from isaaclab_newton.physics import NewtonBuilderCfg, NewtonCfg, XPBDSolverCfg

    from shoumen.perception.head_camera import CameraMount, DEFAULT_CAMERA_MOUNT, camera_pose_from_base
    from shoumen.soccer.shooting import BALL
    from shoumen.assets.t1_body import T1Body

    torch.set_num_threads(1)
    mount = DEFAULT_CAMERA_MOUNT if calibration is None else CameraMount.from_json(calibration)
    dt = 0.002
    physics = NewtonCfg(solver_cfg=XPBDSolverCfg(iterations=10), use_cuda_graph=False)
    cfg = sim_utils.SimulationCfg(
        device="cpu", dt=dt, gravity=(0.0, 0.0, 0.0), physics=physics,
        create_stage_in_memory=True, save_logs_to_file=False,
    )
    with launch_simulation(cfg, {"headless": True, "visualizer": []}):
        sim = sim_utils.SimulationContext(cfg)
        try:
            builder = sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))

            def transform(position):
                return wp.transform(wp.vec3(*position), wp.quat_identity())

            robot = T1Body(builder, urdf, mount=mount)
            if mount_jitter:
                root = next(index for index, (parent, child) in
                            enumerate(zip(builder.joint_parent, builder.joint_child, strict=True))
                            if parent == -1 and child == robot.base_id)
                root_q = builder.joint_q_start[root]
                root_quat = wp.quat(*builder.joint_q[root_q + 3:root_q + 7])
                yaw = wp.quat_from_axis_angle(wp.vec3(0, 0, 1), 0.22)
                builder.joint_q[root_q + 3:root_q + 7] = list(yaw * root_quat)
            builder.add_ground_plane(color=wp.vec3(0.10, 0.38, 0.16), label="field")
            inertia = wp.mat33(BALL.inertia, 0, 0, 0, BALL.inertia, 0, 0, 0, BALL.inertia)
            ball = builder.add_body(xform=transform((2.0, 0.0, 0.5)), mass=BALL.mass,
                                    inertia=inertia, lock_inertia=True, is_kinematic=True, label="size_3_ball")
            ball_shape = builder.add_shape_sphere(
                ball, radius=BALL.radius, color=wp.vec3(1.0, 0.35, 0.035), label="ball_skin")
            wall = builder.add_body(xform=transform((1.2, 5.0, 0.5)), mass=1.0,
                                    is_kinematic=True, label="occluder")
            wall_shape = builder.add_shape_box(wall, hx=0.04, hy=0.25, hz=0.24,
                                               color=wp.vec3(0.18, 0.42, 0.81), label="occluder_panel")
            sim.reset()
            sim.step(render=False)
            manager = sim.physics_manager
            model = manager.get_model()
            state = manager.get_state_0()
            drawer = HeadRGBD(model, debug_shape_index=True, mount=mount)
            assert (drawer.width, drawer.height) == (848, 480)
            torch.testing.assert_close(drawer.intrinsics, torch.tensor(D435I_PROFILE.intrinsics))
            center_x, center_y = drawer.intrinsics[:2, 2].tolist()
            ray_x, ray_y = round(center_x), round(center_y)
            base_pose = state.body_q.numpy()[robot.base_id].copy()
            body_pose = wp.transform(wp.vec3(*base_pose[:3]), wp.quat(*base_pose[3:7]))
            site = wp.transform.from_buffer_copy(model.shape_transform.numpy()[robot.camera_site])
            optical_pose = wp.transform_multiply(body_pose, site)
            camera_pos, optical_rotation = camera_pose_from_base(
                torch.from_numpy(base_pose[:3]), torch.from_numpy(base_pose[3:7]), mount=mount,
            )
            camera_xyz = np.asarray(tuple(optical_pose.p))
            np.testing.assert_allclose(camera_xyz, camera_pos.numpy(), atol=2e-6)
            expected_axes = [tuple(wp.quat_rotate(optical_pose.q, wp.vec3(*axis))) for axis in np.eye(3)]
            np.testing.assert_allclose(optical_rotation.numpy(), np.transpose(expected_axes), atol=2e-6)

            report = dict(
                status="pass", isaaclab=version("isaaclab"), newton=version("newton"),
                renderer="newton.sensors.SensorTiledCamera", physics=manager.__name__,
                device=str(model.device), dt_s=dt, urdf=str(urdf), width=drawer.width, height=drawer.height,
                camera_fps=D435I_PROFILE.fps,
                intrinsics=drawer.intrinsics.tolist(), calibration_source=calibration_source,
                mount_base_m=mount.translation_m,
                optical_to_base_xyzw=mount.optical_to_base_xyzw, camera_world_m=camera_pos.tolist(),
                ball_radius_m=BALL.radius, ball_mass_kg=BALL.mass,
                image=str(image_path) if image_path else None,
            )
            if calibration is not None:
                report["calibration"] = str(calibration.resolve())
            if mount_jitter:
                base_axes = [tuple(wp.quat_rotate(body_pose.q, wp.vec3(*axis))) for axis in np.eye(3)]
                assert abs(base_pose[5]) > 0.1 and base_pose[2] > 0.38, base_pose
                report["mount_jitter"] = _check_mount_jitter(
                    model, state, drawer, base_pose, torch.tensor(base_axes).T,
                    ball, ball_shape, wall, wall_shape, calibration, image_path)
                return report

            results, frames = {}, []
            for name, relative, blocked in (
                ("front_center", (0.0, 0.0, 1.55), False),
                ("upper_right", (0.52, -0.32, 1.85), False),
                ("field_distance_low", (0.30, 0.40, 3.50), False),
                ("behind", (0.0, 0.0, -1.40), False),
                ("occluded", (0.0, 0.0, 1.55), True),
            ):
                positions = state.body_q.numpy().copy()
                positions[ball, :3] = camera_xyz + optical_rotation.numpy() @ np.array(relative)
                wall_offset = optical_rotation.numpy() @ np.array((0.0, 0.0, 0.70))
                positions[wall, :3] = camera_xyz + wall_offset if blocked else (1.2, 5.0, 0.5)
                state.body_q.assign(positions)
                frame = drawer.observe(state, base_pose)
                torch.testing.assert_close(frame.camera_pos_w, camera_pos)
                torch.testing.assert_close(frame.camera_rotation_w, optical_rotation)
                expected_visible = name not in ("behind", "occluded")
                assert frame.valid == expected_visible, (name, frame.orange_depth_pixels, frame.pixel_xy)
                row = dict(color_depth_detection=frame.valid, orange_depth_pixels=frame.orange_depth_pixels,
                           pixel_xy=frame.pixel_xy, surface_axial_depth_m=frame.surface_axial_depth_m,
                           positive_depth_pixels=int((frame.axial_depth > 0).sum()))
                if frame.valid:
                    estimate = frame.camera_pos_w + frame.camera_rotation_w @ frame.point_optical
                    truth = positions[ball, :3]
                    error = float(np.linalg.norm(estimate.numpy() - truth))
                    assert error <= OBSERVATION_TOLERANCE_M, (name, error, estimate, truth)
                    if name == "upper_right":
                        assert frame.pixel_xy[0] > center_x and frame.pixel_xy[1] < center_y
                    row.update(center_estimated_world_m=estimate.tolist(), center_truth_world_m=truth.tolist(),
                               center_error_m=error)
                if blocked:
                    central_depth = float(frame.axial_depth[ray_y, ray_x])
                    assert int(frame.shape_index[ray_y, ray_x]) == wall_shape
                    assert 0.60 < central_depth < 0.73
                    row["occluder_axial_depth_m"] = central_depth
                results[name] = row
                frames.append((name, frame.rgb, frame.axial_depth))
            if image_path is not None:
                _save_image(frames, image_path)
            report["cases"] = results
            return report
        finally:
            sim_utils.SimulationContext.clear_instance()


def main():
    # Hide accelerators before importing Warp, Newton, or PyTorch.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from shoumen.assets.t1_body import DEFAULT_URDF

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--calibration", type=Path, help="Use a head-camera mount JSON saved by Isaac Sim")
    parser.add_argument("--mount-jitter", action="store_true", help="Exercise episode mount jitter in the live renderer")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        report = run_smoke(args.urdf.resolve(), args.image, args.calibration, mount_jitter=args.mount_jitter)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
