"""Depth-only people in world coordinates, upstream of the frozen detector."""

from types import SimpleNamespace

import newton
import torch
import warp as wp

from scripts.ego_planner import parse_args
from shoumen.ego_training import restore_camera
from shoumen.perception.ego_depth import EGO
from shoumen.perception.ego_tof import FmnCamera
from shoumen.perception.head_camera import OPTICAL_TO_BASE_XYZW
from shoumen.perception.people import PitchPeople


def test_person_head_is_axial_and_nearest_visible_surface():
    # Head exactly on the central ray, in front of a 4 m backdrop. World offsets
    # must cancel. A closer object and even a too-near foreground block it.
    origins = torch.tensor([[0., 0., 0.], [20., 30., .25], [40., 0., 0.], [60., 0., 0.]])
    scene = PitchPeople(origins, 41)
    scene.layout[:, 0] = torch.tensor([3.055, 0., 1., .10, 0., 0.])
    scene.record_occlusion = True
    z = torch.tensor([4., 0., 1., .12])[:, None, None].expand(-1, 190, 288).clone()
    q = torch.tensor(OPTICAL_TO_BASE_XYZW).repeat(4, 1)
    scene.render(z, origins + torch.tensor([0., 0., 1.]), q)
    assert torch.equal(z[0], z[1].masked_fill(~scene.occluded[1], 4.))
    torch.testing.assert_close(z[:, 94, 143], torch.tensor([2.901, 2.901, 1., .12]), atol=.002, rtol=0)
    assert scene.occluded[:, 94, 143].tolist() == [True, True, False, False]
    # Yaw about the camera points away from the person.
    z.zero_()
    scene.render(z, origins + torch.tensor([0., 0., 1.]), torch.tensor([.5, .5, -.5, -.5]).repeat(4, 1))
    assert not z.any()


def test_people_draws_replay_independently_from_tof_and_reset_selected_lanes():
    scene = PitchPeople(torch.zeros(128, 3), 42)
    camera = SimpleNamespace(people=scene, profile_rng=torch.Generator().manual_seed(2), steps=torch.zeros(128))
    state = dict(updates=10, identity=dict(rollout_steps=16, people=True), tof_rng_state=camera.profile_rng.get_state(),
                 people_rng_state=scene.rng.get_state())
    ids = torch.arange(128)
    scene.reset(ids)
    first = scene.layout.clone()
    assert scene.active.any() and (~scene.active).any() and (scene.layout[:, 1, 0] > 0).any()
    assert torch.equal(state["tof_rng_state"], camera.profile_rng.get_state())
    scene.frame.fill_(4)
    scene.reset(torch.tensor([5, 1]))
    assert torch.equal(first[[0, 2, 3, 4]], scene.layout[[0, 2, 3, 4]])
    assert scene.frame[:6].tolist() == [4, 0, 4, 4, 4, 0]
    restore_camera(camera, state)
    scene.reset(ids)
    torch.testing.assert_close(first, scene.layout, atol=0., rtol=0.)


def test_fmn_native_sensor_sees_people_before_detector_in_unsorted_lanes(tmp_path):
    mount = tmp_path / "camera.json"
    mount.write_text('{"translation_m":[0,0,0],"rotation_xyz_deg":[0,0,0]}')
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        for _ in range(3):
            builder.begin_world()
            builder.add_shape_box(body=-1, xform=wp.transform(wp.vec3(5.05, 0., 0.), wp.quat_identity()),
                                  hx=.05, hy=8., hz=8.)
            builder.end_world()
        model = builder.finalize(device="cpu")
        cam = FmnCamera(model, mount, randomize=False, generator=torch.Generator().manual_seed(3))
        cam.detector = lambda depth: (depth, torch.ones(len(depth), dtype=torch.bool))
        cam.training_chunk = 1
        cam.enable_people(torch.zeros(3, 3), 9)
        cam.reset(0., torch.arange(3))
        cam.people.layout.zero_()
        cam.people.layout[0, 0] = torch.tensor([3.055, 0., 1., .10, .60, 0.])
        cam.people.layout[2, 0] = torch.tensor([2.055, 0., 1., .10, 0., 0.])
        state = model.state()
        pose = torch.tensor([[0., 0., 1., 0., 0., 0., 1.]]).repeat(3, 1)
        first = cam.optical_detection(state, pose, torch.tensor([2, 0]))[0].clone()
        assert cam.people.frame.tolist() == [1., 0., 1.]
        torch.testing.assert_close(first[:, 94, 143], torch.tensor([1.90, 2.90]), atol=.003, rtol=0.)
        second = cam.optical_detection(state, pose)[0]
        assert second.shape == (3, EGO.height, EGO.width)
        assert not torch.equal(first[1], second[0])
        torch.testing.assert_close(first[0], second[2])
        torch.testing.assert_close(second[1], torch.full_like(second[1], 5.), atol=2e-5, rtol=0.)


def test_people_opt_in_train_and_play(tmp_path):
    assert not parse_args(["train"]).people and parse_args(["train", "--people"]).people
    path = tmp_path / "checkpoint"
    path.touch()
    args = parse_args(["play", "--people", "--checkpoint", str(path), "--seed", "202612220",
                       "--out-dir", str(tmp_path)])
    assert args.people


def test_empty_pitch_counts_the_first_policy_commit(tmp_path):
    from hashlib import sha256
    from scripts.probe_people import probe
    from shoumen.onboard import _load_actor
    from shoumen.perception.relative_track import RelativeTrack
    from test_onboard import make_bundle

    camera = tmp_path / "camera.json"
    camera.write_text('{"translation_m":[0,0,0],"rotation_xyz_deg":[0,0,0]}')
    checkpoint, _ = make_bundle(tmp_path, calibration_sha256=sha256(camera.read_bytes()).hexdigest())
    track = RelativeTrack(8, "cpu", tmp_path / "predictor.pt")
    actor = _load_actor(torch.load(checkpoint, weights_only=True), track, "cpu")
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        for _ in range(8):
            builder.begin_world()
            builder.add_shape_box(body=-1, xform=wp.transform(wp.vec3(0., 0., -.05), wp.quat_identity()),
                                  hx=8., hy=8., hz=.05)
            builder.end_world()
        result = probe(builder.finalize(device="cpu"), track.detector, camera, 88, 8, planner=(track, actor))
    assert sum(r["scenes"] for r in result.values()) == 8
    for r in result.values():
        # This fixture always requests jump as soon as its forecast gate opens.
        assert r["first_skill"]["jump"] == r["scenes_with_false_commit"] == r["scenes_with_false_forecast"]
        assert sum(r["first_skill"].values()) == r["scenes"]
