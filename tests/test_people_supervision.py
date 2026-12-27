"""CPU checks for offline human distractors. No Isaac Lab or pretrained model needed."""

from types import SimpleNamespace

import pytest
import torch

from scripts.collect_ego_fusion import collect, people_negatives
from scripts.prepare_ego_predictor_50hz import stages
from scripts.train_depth_cnn import load, score, supervision
from shoumen.perception.depth_cnn import DepthCNN
from shoumen.perception.relative_memory import front_toes
from test_ego_depth import render_sphere


def test_people_opt_in_and_rng_isolation(tmp_path):
    mount = tmp_path / "camera.json"
    assert all("--people" not in cmd for cmd in stages(tmp_path, mount))
    commands = list(stages(tmp_path, mount, people=True))
    assert [cmd[0] for cmd in commands if "--people" in cmd] == ["collect_ego_fusion.py"] * 4 + ["train_depth_cnn.py"]
    active = torch.arange(4096) % 2 == 0
    before = torch.get_rng_state()
    mask = people_negatives(active, 1811)
    assert not mask[~active].any() and .20 < mask[active].float().mean() < .30
    assert torch.equal(mask, people_negatives(active, 1811))
    assert not torch.equal(mask, people_negatives(active, 1812))
    assert torch.equal(before, torch.get_rng_state())


def test_collection_parks_behind_camera_and_never_trains_gru_on_empty_lanes(tmp_path, monkeypatch):
    mount = tmp_path / "camera.json"
    mount.write_text('{"translation_m":[0,0,0],"rotation_xyz_deg":[0,0,0]}')
    args = SimpleNamespace(calibration=mount, output=tmp_path / "data.pt", images=True, people=True, seed=1811)
    n = 4
    q, tilt = torch.zeros(n, 12), torch.zeros(n, 3)
    toes = front_toes(q)
    fb = SimpleNamespace(q=q, rpy=tilt, toe_positions=toes,
                         base_pose=torch.tensor([[0., 0., 0., 0., 0., 0., 1.]]).expand(n, -1))
    body = SimpleNamespace(model=None, stance=q[0], manager=SimpleNamespace(get_state_0=lambda: None),
                           feedback=lambda: fb, proprioceptive_rates=lambda _: (q, tilt))
    env = SimpleNamespace(num_envs=n, device="cpu", body=body, front_foot_positions=toes,
                          step_physics=lambda *a, **kw: None, scene=SimpleNamespace(env_origins=tilt),
                          ball_position=torch.zeros(n, 3), robot_touch_tick=torch.zeros(n, dtype=torch.long))

    def reset_ball(ids, positions, *args):
        env.ball_position[ids] = torch.as_tensor(positions)

    def enable(origins, seed):
        assert origins is env.scene.env_origins and seed == args.seed
        camera.people = SimpleNamespace(active=torch.tensor([True, True, False, False]))

    def capture(*args):
        camera.people.occluded = torch.zeros(n, 190, 288, dtype=torch.bool)
        camera.people.occluded[1] = True
        camera.record_depth(torch.ones(n, 190, 288), torch.ones(n, dtype=torch.bool))
        return torch.ones(n, 3), torch.ones(n, dtype=torch.bool)

    env.reset_ball = reset_ball
    camera = SimpleNamespace(enable_people=enable, reset=lambda *a: None, optical_detection=capture,
                             generator=torch.Generator(), buffer=SimpleNamespace(sampled_delay_s=torch.full((n,), .08)),
                             translation=tilt, q=torch.tensor([[-.5, .5, -.5, .5]]).expand(n, -1))
    monkeypatch.setattr("shoumen.perception.ego_camera.EgoDepthCamera", lambda *a, **kw: camera)
    collect(env, args)
    d = torch.load(args.output, weights_only=True)
    empty = d["no_ball"]
    assert empty.any() and (env.ball_position[empty, 0] < -6.).all()
    assert not d["use"][empty].any() and not d["key"][empty].any() and d["use"][~empty].any()
    assert not d["y"][empty].any() and not d["optical_label"][:, empty].any()
    assert camera.people.record_occlusion and d["cap_occluded"].shape == (13, n, 9)
    assert d["cap_occluded"][:, 1].all() and not d["cap_occluded"][:, 2:].any()


def test_people_negatives_occlusion_and_per_scene_scores(tmp_path):
    # The same surface can be a ball, a nearby head or an occluded true label.
    xyz = torch.tensor([[0., 0., 2.]]).repeat(6, 1)
    depth = render_sphere(xyz).reshape(2, 3, 190, 288)
    received = torch.tensor([[True, True, True], [False, True, True]])
    raw = dict(seed=12, calibration_sha256="fixture", depth=depth, received=received,
               optical_label=xyz.reshape(2, 3, 3))
    path = tmp_path / "labels.pt"
    torch.save(raw, path)
    with pytest.raises(ValueError, match="--people"):
        load(path, device="cpu", require_people=True)
    model = DepthCNN().eval().requires_grad_(False)
    model.heatmap.weight.zero_()
    model.heatmap.bias.fill_(30.)  # Always propose, so the head is a guaranteed false alarm.
    assert len(supervision(load(path, device="cpu"), model)[1]) == 6
    occluded = torch.zeros(2, 3, 9, dtype=torch.bool)
    occluded[0, 1] = True
    occluded[1, 1, :5] = True  # Four real cap samples still suffice.
    torch.save(dict(raw, people_active=torch.tensor([True, True, False]),
                    no_ball=torch.tensor([True, False, False]), cap_occluded=occluded), path)
    data = load(path, device="cpu", require_people=True)
    target, rows = supervision(data, model)
    assert rows.tolist() == [0, 2, 4, 5]  # Ignore fully hidden and dropped frames.
    assert not target[0].any() and target[4].any()
    report = score(data, model, [.5], False)
    groups = report["0.5"]["by_scene"]
    assert report["visible"] == 3 and report["absent"] == 1
    assert groups["people_no_ball"]["false_alarm"] == 1 and groups["people_no_ball"]["false_alarm_rate"] == 1.
    assert groups["people_shot"]["visible"] == 1 and groups["people_shot"]["recall5"] == 1.
    assert groups["clear_shot"]["visible"] == 2 and groups["clear_no_ball"]["false_alarm_rate"] is None
