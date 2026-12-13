"""Run the head-camera geometry and policy input smoke tests on CPU."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from shoumen.perception.head_camera import (
    MOUNT_POS_BASE,
    OPTICAL_TO_BASE_XYZW,
    CameraMount,
    HeadCameraBuffer,
    backproject_detection,
    camera_pose_from_base,
    camera_pose_in_reference,
    isaaclab_camera_offset,
    planner_observation,
    project_points,
    skill_observation,
)
from shoumen.learning.policy import Policy


def check_camera_geometry() -> None:
    config_type = SimpleNamespace(OffsetCfg=SimpleNamespace)
    offset = isaaclab_camera_offset(config_type)
    assert (offset.pos, offset.rot, offset.convention) == (MOUNT_POS_BASE, OPTICAL_TO_BASE_XYZW, "ros")

    half_sqrt = math.sqrt(0.5)
    base_quat = torch.tensor([[0, 0, 0, 1.0], [0, 0, half_sqrt, half_sqrt]])
    base_pos = torch.tensor([[0, 0, 0], [1.0, 2.0, 3.0]])
    camera_pos, optical_to_g = camera_pose_from_base(base_pos, base_quat)
    torch.testing.assert_close(camera_pos[0], torch.tensor(MOUNT_POS_BASE))
    torch.testing.assert_close(camera_pos[1], torch.tensor([1.0, 2.305, 3.115]))
    torch.testing.assert_close(optical_to_g[0], torch.tensor([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]]))
    torch.testing.assert_close(optical_to_g[1, :, 2], torch.tensor([0, 1, 0.0]))
    torch.testing.assert_close(optical_to_g[1, :, 0], torch.tensor([1, 0, 0.0]))
    torch.testing.assert_close(optical_to_g[1, :, 1], torch.tensor([0, 0, -1.0]))
    relative_pos, relative_rotation = camera_pose_in_reference(
        camera_pos[:1], torch.tensor([OPTICAL_TO_BASE_XYZW]), base_pos[:1], base_quat[:1]
    )
    torch.testing.assert_close(relative_pos, camera_pos[:1])
    torch.testing.assert_close(relative_rotation, optical_to_g[:1])
    rotated_world_optical = torch.tensor([[-half_sqrt, 0, 0, half_sqrt]])
    relative_pos, relative_rotation = camera_pose_in_reference(
        camera_pos[1:], rotated_world_optical, base_pos[1:], base_quat[1:]
    )
    torch.testing.assert_close(relative_pos[0], torch.tensor(MOUNT_POS_BASE))
    torch.testing.assert_close(relative_rotation[0], optical_to_g[0])

    intrinsics = torch.tensor([[400.0, 10.0, 320.0], [0.0, 450.0, 240.0], [0.0, 0.0, 1.0]])
    points = torch.tensor([
        [0, 0, 2.0], [0.4, -0.2, 2], [0, 0, -2],
        [0, 0, 1], [4, 0, 1], [0, 0, float("inf")],
    ])
    visible = torch.tensor([True, True, True, False, True, True])
    pixels, axial_depth, valid = project_points(points, intrinsics, (480, 640), unobstructed=visible)
    assert valid.tolist() == [True, True, False, False, False, False]
    torch.testing.assert_close(pixels[:2], torch.tensor([[320.0, 240.0], [399.0, 195.0]]))
    torch.testing.assert_close(axial_depth, torch.tensor([2, 2, 0, 0, 0, 0.0]))
    recovered, valid = backproject_detection(pixels, axial_depth, intrinsics, valid)
    torch.testing.assert_close(recovered[:2], points[:2])
    assert not recovered[~valid].any()

    center = points[:2]
    direction = torch.nn.functional.normalize(center, dim=-1)
    radius = 0.1
    surface = center - radius * direction
    recovered_axial, _ = backproject_detection(
        pixels[:2], surface[:, 2], intrinsics, valid[:2], ball_radius=radius
    )
    recovered_range, _ = backproject_detection(
        pixels[:2], surface.norm(dim=-1), intrinsics, valid[:2], depth_kind="range", ball_radius=radius
    )
    torch.testing.assert_close(recovered_axial, center)
    torch.testing.assert_close(recovered_range, center)
    assert float(center[1].norm()) > float(axial_depth[1])
    rejected, invalid = backproject_detection(
        pixels[:2], torch.tensor([float("inf"), -0.1]), intrinsics, valid[:2]
    )
    assert not invalid.any() and not rejected.any()


def check_delay_and_policies() -> None:
    base_quat = torch.tensor([[0, 0, 0, 1.0], [0, 0, math.sqrt(0.5), math.sqrt(0.5)]])
    camera_pos, rotations = camera_pose_from_base(torch.zeros(2, 3), base_quat)
    detection = torch.tensor([[0.0, 0, 2.0], [0.0, 0, 2.0]])
    buffer = HeadCameraBuffer(2, delay_s=(0.09, 0.09), noise_std_m=0)
    buffer.reset(0.0)
    both = torch.tensor([True, True])
    assert buffer.capture(0.0, detection, both, camera_pos, rotations).all()
    assert not buffer.capture(0.015, detection, both, camera_pos, rotations).any()
    assert buffer.capture(1 / 30, detection, ~both, camera_pos, rotations).all()
    assert not buffer.read(0.089).received.any()
    first = buffer.read(0.09)
    assert first.valid.all() and first.received.all()
    torch.testing.assert_close(first.points_g, torch.tensor([[2.305, 0, 0.115], [0, 2.305, 0.115]]))
    # The position of an already captured frame stays fixed across later camera motion.
    assert buffer.capture(2 / 30, detection, both, camera_pos + 1, rotations).all()
    torch.testing.assert_close(buffer.read(0.1).points_g, first.points_g)
    buffer.reset(0.11, torch.tensor([0]))
    partial = buffer.read(0.115)
    assert partial.received.tolist() == [False, True]
    assert partial.valid.tolist() == [False, True]
    assert not partial.points_g[0].any()
    miss = buffer.read(0.09 + 1 / 30)
    assert miss.received.tolist() == [False, True]
    assert not miss.valid.any() and not miss.points_g.any()
    latest = buffer.read(0.09 + 2 / 30)
    assert latest.valid.tolist() == [False, True]
    torch.testing.assert_close(latest.points_g[1], first.points_g[1] + 1)

    ball = torch.stack([frame.points_g for frame in (first, first, partial, miss, miss, latest)], dim=1)
    valid = torch.stack([frame.valid for frame in (first, first, partial, miss, miss, latest)], dim=1)
    # The second environment has an invalid middle frame containing a bogus detector value.
    ball[1, 3] = torch.nan
    proprio = torch.zeros(2, 6, 12)
    last_skill = torch.nn.functional.one_hot(torch.tensor([0, 3]), num_classes=4).float()
    high = planner_observation(ball, valid, proprio, torch.zeros(2, 6, 3), proprio,
                               last_skill, torch.zeros(2, 4, 3), torch.zeros(2))
    low = skill_observation(torch.zeros(2, 5, 3), torch.zeros(2), torch.zeros(2, 16, 12),
                            torch.zeros(2, 16, 3), torch.zeros(2, 15, 12))
    assert high.shape == (2, 203) and low.shape == (2, 436)
    assert high.isfinite().all() and not high[1, 3 * 31:3 * 31 + 4].any()
    for policy, obs, action_size in ((Policy(203, True, (0, 3)), high, 13), (Policy(436), low, 12)):
        actions, logp, value = policy.act(obs, deterministic=True)
        assert actions.shape == (2, action_size) and logp.shape == value.shape == (2,)
        assert actions.isfinite().all() and logp.isfinite().all() and value.isfinite().all()


def check_saved_mount_against_usd() -> None:
    from pxr import Gf, Usd, UsdGeom

    from shoumen.kit_view import MountCalibration
    from shoumen.perception.usd_replay import CAMERA_MOUNT_PATH, HEAD_CAMERA_PATH, T1_PATH, _cameras

    stage = Usd.Stage.CreateInMemory()
    base = UsdGeom.Xform.Define(stage, f"{T1_PATH}/BASELINK")
    position = Gf.Vec3d(1.2, -0.5, 0.48)
    orientation = Gf.Rotation(Gf.Vec3d(0.3, 0.5, 1), 33).GetQuat()
    base.AddTranslateOp().Set(position)
    base.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(orientation)
    _cameras(stage, position)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "head_camera.json"
        editor = MountCalibration(stage.GetPrimAtPath(CAMERA_MOUNT_PATH), path)
        editor.apply({"translation_m": [0.34, -0.03, 0.152], "rotation_xyz_deg": [6.25, -8.5, 11.75]})
        editor.save()
        mount = CameraMount.from_json(path)

    base_pose = torch.tensor([*position, *orientation.GetImaginary(), orientation.GetReal()], dtype=torch.float64)
    optical_position, optical_rotation = camera_pose_from_base(base_pose[:3], base_pose[3:], mount=mount)
    usd_transform = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(HEAD_CAMERA_PATH))
    expected_position = torch.tensor(tuple(usd_transform.ExtractTranslation()), dtype=torch.float64)
    # ROS +X, +Y, +Z are USD +X, -Y, -Z in the same camera.
    expected_rotation = torch.tensor([
        tuple(usd_transform.TransformDir(Gf.Vec3d(*axis)))
        for axis in ((1, 0, 0), (0, -1, 0), (0, 0, -1))
    ], dtype=torch.float64).T
    torch.testing.assert_close(optical_position, expected_position, rtol=0, atol=1e-12)
    torch.testing.assert_close(optical_rotation, expected_rotation, rtol=0, atol=1e-12)
    offset = isaaclab_camera_offset(SimpleNamespace(OffsetCfg=SimpleNamespace), mount=mount)
    assert (offset.pos, offset.rot, offset.convention) == (mount.translation_m, mount.optical_to_base_xyzw, "ros")


def check_d435i_usd_projection() -> None:
    from pxr import Gf, Usd, UsdGeom, UsdRender

    from shoumen.perception.d435i import D435I_PROFILE, d435i_profile
    from shoumen.perception.usd_replay import HEAD_CAMERA_PATH, _cameras

    points = torch.tensor([[0.0, 0.0, 2.0], [0.48, -0.23, 1.7], [-0.31, 0.46, 2.3]], dtype=torch.float64)
    custom = d435i_profile(intrinsics=(510.25, 391.5, 387.75, 258.25))
    for profile, options in ((D435I_PROFILE, {}), (custom, {"profile": custom})):
        stage = Usd.Stage.CreateInMemory()
        _cameras(stage, (0.0, 0.0, 0.0), **options)
        camera = UsdGeom.Camera.Get(stage, HEAD_CAMERA_PATH).GetCamera()
        frustum = camera.frustum
        world_to_ndc = frustum.ComputeViewMatrix() * frustum.ComputeProjectionMatrix()
        settings = UsdRender.Settings.Get(stage, "/World/HeadRenderSettings")
        assert tuple(settings.GetResolutionAttr().Get()) == (profile.width, profile.height)
        assert math.isclose(settings.GetPixelAspectRatioAttr().Get(), profile.fy / profile.fx, rel_tol=1e-6)
        prim = stage.GetPrimAtPath(HEAD_CAMERA_PATH)
        assert prim.GetAttribute("omni:lensdistortion:model").Get() == "opencvPinhole"
        lens = "omni:lensdistortion:opencvPinhole:"
        assert tuple(prim.GetAttribute(lens + "imageSize").Get()) == (profile.width, profile.height)
        for key in ("fx", "fy", "cx", "cy"):
            assert math.isclose(prim.GetAttribute(lens + key).Get(), getattr(profile, key), rel_tol=1e-6)

        usd_pixels = []
        for x, y, z in points.tolist():
            world = camera.transform.Transform(Gf.Vec3d(x, -y, -z))
            ndc = world_to_ndc.Transform(world)
            # Convert NDC into the D435i SDK convention, with integer pixel centers.
            usd_pixels.append(((1 + ndc[0]) * profile.width / 2 - 0.5,
                               (1 - ndc[1]) * profile.height / 2 - 0.5))
        expected, _, valid = project_points(
            points, torch.tensor(profile.intrinsics, dtype=torch.float64), (profile.height, profile.width),
        )
        assert valid.all()
        torch.testing.assert_close(torch.tensor(usd_pixels, dtype=torch.float64), expected, atol=1e-4, rtol=0)


def check_randomized_camera() -> None:
    generator = torch.Generator().manual_seed(82)
    expected = torch.Generator().manual_seed(82)
    fractions = torch.rand(2, dtype=torch.float64, generator=expected)
    delay0, delay1 = (0.08 + 0.02 * fractions).tolist()
    noise = 0.05 * torch.randn(2, 3, generator=expected)
    buffer = HeadCameraBuffer(2, generator=generator)
    buffer.reset(0)
    positions = torch.zeros(2, 3)
    rotations = torch.eye(3).expand(2, -1, -1)
    detections = torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]])
    valid = torch.ones(2, dtype=torch.bool)
    assert buffer.capture(0.0, detections, valid, positions, rotations).all()
    assert not buffer.read(min(delay0, delay1) - 1e-7).received.any()
    first = buffer.read(max(delay0, delay1) + 1e-7)
    torch.testing.assert_close(first.points_g, detections + noise)
    assert buffer.capture(1 / 30, detections, valid, positions, rotations).all()
    for env, delay in enumerate((delay0, delay1)):
        due = delay + 1 / 30
        assert buffer.read(due - 1e-7).captured_at[env].item() == 0
        assert buffer.read(due + 1e-7).captured_at[env].item() == 1 / 30


def check_episode_camera_noise() -> None:
    seed = 451
    expected_rng = torch.Generator().manual_seed(seed)
    buffers = [
        HeadCameraBuffer(2, noise_std_m=[0.04, 0.06], generator=torch.Generator().manual_seed(seed))
        for _ in range(2)
    ]
    primary, replay = buffers
    points = torch.tensor([[0.0, 0.0, 1.0], [0.1, 0.2, 2.0]])
    position = torch.zeros_like(points)
    rotation = torch.eye(3).expand(2, -1, -1)
    hit = torch.tensor([True, False])
    period = 1 / 30
    previous_delay = previous_std = None
    for start in (0.0, 1.0):
        delay, std = (
            low + (high - low) * torch.rand(2, dtype=torch.float64, generator=expected_rng)
            for low, high in ((0.08, 0.10), (0.04, 0.06))
        )
        first_valid = points[:1] + std[:1, None].float() * torch.randn(1, 3, generator=expected_rng)
        second_valid = points + std[:, None].float() * torch.randn(2, 3, generator=expected_rng)
        if previous_delay is not None:
            assert not torch.equal(delay, previous_delay)
            assert not torch.equal(std, previous_std)
        previous_delay, previous_std = delay, std
        for buffer in buffers:
            buffer.reset(start)
            torch.testing.assert_close(buffer.sampled_delay_s, delay, rtol=0, atol=0)
            torch.testing.assert_close(buffer.sampled_noise_std_m, std, rtol=0, atol=0)
            assert buffer.capture_due(start).all()
            assert buffer.capture(start, points, hit, position, rotation).all()
            assert not buffer.capture_due(start + period - 1e-7).any()
            assert buffer.capture_due(start + period).all()
            assert buffer.capture(start + period, points, torch.ones_like(hit), position, rotation).all()
            assert not buffer.read(start + float(delay.min()) - 1e-7).received.any()
            first = buffer.read(start + float(delay.max()) + 1e-7)
            assert first.received.all() and first.valid.tolist() == hit.tolist()
            torch.testing.assert_close(first.points_g[:1], first_valid)
            assert not first.points_g[1].any()
            second = buffer.read(start + period + float(delay.max()) + 1e-7)
            assert second.valid.all()
            torch.testing.assert_close(second.points_g, second_valid)
            torch.testing.assert_close(buffer.sampled_delay_s, delay, rtol=0, atol=0)
            torch.testing.assert_close(buffer.sampled_noise_std_m, std, rtol=0, atol=0)

    primary.reset(1.20, torch.tensor([0]))
    assert primary.sampled_delay_s[1] == replay.sampled_delay_s[1]
    assert primary.sampled_noise_std_m[1] == replay.sampled_noise_std_m[1]
    assert primary.sampled_delay_s[0] != replay.sampled_delay_s[0]
    assert primary.sampled_noise_std_m[0] != replay.sampled_noise_std_m[0]
    partial = primary.read(1.20)
    assert partial.received.tolist() == [False, True]
    assert partial.valid.tolist() == [False, True]
    assert not partial.points_g[0].any()
    torch.testing.assert_close(partial.points_g[1], replay.read(1.20).points_g[1])


if __name__ == "__main__":
    torch.set_num_threads(1)
    check_camera_geometry()
    check_saved_mount_against_usd()
    check_d435i_usd_projection()
    check_delay_and_policies()
    check_randomized_camera()
    check_episode_camera_noise()
    print("PASS default mount, saved USD calibration, D435i USD projection, 90° yaw, pinhole/occlusion, depth/center, "
          "30 Hz delay, episode noise and partial reset, planner[203], skill[436]")
