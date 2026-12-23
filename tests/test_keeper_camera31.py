"""Headless ToF contracts for the Lab 3.0 and 3.1 Newton backends."""

from types import SimpleNamespace

import newton
import torch
import warp as wp

from shoumen.perception.ego_camera import EgoDepthCamera
from shoumen.perception.ego_depth import EGO


def _camera(tmp_path, model):
    calibration = tmp_path / "test_mount.json"
    calibration.write_text('{"translation_m":[0,0,0],"rotation_xyz_deg":[0,0,0]}')
    cam = EgoDepthCamera(model, calibration, randomize=False, generator=torch.Generator().manual_seed(3))
    cam.detector = lambda image: (image, torch.ones(len(image), dtype=torch.bool))
    pose = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]]).repeat(model.world_count, 1)
    return cam, pose


def test_headless_forward_depth_two_worlds(tmp_path):
    """Off-axis pixels of a flat wall must report axial depth, not ray length."""
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        for distance in (1., 2.):
            builder.begin_world()
            wall = wp.transform(wp.vec3(distance + .05, 0., 0.), wp.quat_identity())
            builder.add_shape_box(body=-1, xform=wall, hx=.05, hy=5., hz=5.)
            builder.end_world()
        model = builder.finalize(device="cpu")
        cam, pose = _camera(tmp_path, model)
        state = model.state()
        depth, _ = cam.optical_detection(state, pose)
        assert wp.to_torch(cam.depth).shape == (2, 1, 190, 288)
        expected = torch.tensor([1., 2.])[:, None, None].expand(2, 190, 288)
        torch.testing.assert_close(depth, expected, atol=2e-5, rtol=0.)
        pose[:, 0] += .2
        partial, _ = cam.optical_detection(state, pose, torch.tensor([1]))
        torch.testing.assert_close(partial, expected[1:] - .2, atol=2e-5, rtol=0.)
        if hasattr(newton.sensors, "SensorCamera"):
            torch.testing.assert_close(wp.to_torch(cam.depth)[0, 0], expected[0], atol=2e-5, rtol=0.)


def test_sensor_camera_unbound_views_keep_reset_order(monkeypatch, tmp_path):
    """Exercise the new shape and world-index contract even on a 1.6 installation."""
    refits = []
    model = SimpleNamespace(world_count=4, device=wp.get_device("cpu"), bvh_refit_shapes=refits.append)
    state = object()

    class Sensor:
        WorldRenderFlag = SimpleNamespace(DISABLE_PRESERVE=-101)
        RenderConfig = SimpleNamespace

        def __init__(self, source, *, backend, load_textures, default_render_config):
            assert source is model and backend == "warp" and not load_textures
            assert default_render_config.max_distance == 10.

        def compute_camera_rays_pinhole_opencv(self, *args, device):
            fx, fy, cx, cy = EGO.intrinsics
            assert args == (288, 190, fx, fy, cx + .5, cy + .5)
            assert device == model.device
            return "rays"

        def allocate_image_depth_forward(self, views, width, height):
            assert (views, height, width) == (4, 190, 288)
            return wp.zeros((views, height, width), dtype=wp.float32, device=model.device)

        def update(self, current, transforms, rays, *, forward_depth_image, world_indices=None):
            assert current is state and rays == "rays" and transforms.shape == (4,)
            assert refits[-1] is current
            depth = wp.to_torch(forward_depth_image)
            assert depth.shape == (4, 190, 288)
            if world_indices is None:
                depth.fill_(.5)
                return
            assert world_indices.dtype == wp.int32
            assert wp.to_torch(world_indices).tolist() == [-101, 1, -101, 3]
            depth[1].fill_(2.)
            depth[3].fill_(4.)

    monkeypatch.setattr(newton.sensors, "SensorCamera", Sensor, raising=False)
    camera, pose = _camera(tmp_path, model)
    camera.training_chunk = 1
    camera.optical_detection(state, pose)
    depth, _ = camera.optical_detection(state, pose, torch.tensor([3, 1]))
    assert depth[:, 0, 0].tolist() == [4., 2.]
    assert wp.to_torch(camera.depth)[:, 0, 0, 0].tolist() == [.5, 2., .5, 4.]
    assert len(refits) == 2
