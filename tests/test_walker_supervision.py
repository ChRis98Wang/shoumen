"""Offline-only walker labels, gradients and held-out diagnostics."""
import pytest
import torch

from scripts.encode_depth_cnn import occluded_windows
from scripts.train_depth_cnn import heatmap_loss, load, score, supervision
from shoumen.perception.depth_cnn import DepthCNN, walker_metadata
from shoumen.ego_clock import CAMERA_HZ, PREDICTOR_TIMING
from test_ego_depth import render_sphere


def test_head_penalty_is_local_and_protects_real_ball():
    heads = torch.zeros(3, 2, 3)
    heads[:, 0, 2] = 2.
    logits = torch.zeros(3, 32, 32)
    logits[:, 16, 16] = 4.
    logits[:, 3, 3] = 4.
    logits.requires_grad_()
    gt = torch.zeros_like(logits)
    gt[1:, 16, 16] = 1.
    occluded = torch.tensor([False, True, False])
    plain = heatmap_loss(logits, gt, True)
    hard = heatmap_loss(logits, gt, True, heads, occluded)
    old = torch.autograd.grad(plain, logits)[0]
    new = torch.autograd.grad(hard, logits)[0]
    assert new[0, 16, 16] > old[0, 16, 16] > 0
    torch.testing.assert_close(new[:, 3, 3], old[:, 3, 3])
    torch.testing.assert_close(new[2, 16, 16], old[2, 16, 16])
    assert new[1, 16, 16] < old[1, 16, 16] < 0


def test_labels_exclude_drops_hidden_balls_and_stale_archives(tmp_path):
    xyz = torch.tensor([0., 0., 2.]).repeat(5, 1)
    depth = render_sphere(xyz).unsqueeze(0)
    heads = torch.zeros(1, 5, 2, 3)
    heads[0, :, 0] = xyz
    heads[0, 1, 0, 2] = 3.  # behind the true ball
    xyz[0] = 0.
    covered = torch.zeros(1, 5, 9, dtype=torch.bool)
    covered[0, 1, :5] = True
    covered[0, 2] = True
    raw = dict(seed=41, calibration_sha256="fixture", depth=depth, received=torch.tensor([[1, 1, 1, 0, 1]]).bool(),
               optical_label=xyz.unsqueeze(0), cap_occluded=covered, head_optical=heads, walking_people=True,
               people=True, people_active=torch.ones(5, dtype=torch.bool), no_ball=torch.arange(5) == 0,
               ego_timing=PREDICTOR_TIMING)
    path = tmp_path / "walking.pt"
    torch.save(raw, path)
    with pytest.raises(ValueError, match="current goal"):
        load(path, device="cpu", walking_people=True)
    torch.save(dict(raw, **walker_metadata()), path)
    data = load(path, device="cpu", walking_people=True)
    assert not data[5].heads[1].any()
    model = DepthCNN().eval().requires_grad_(False)
    model.heatmap.weight.zero_()
    model.heatmap.bias.fill_(30.)
    target, rows = supervision(data, model)
    assert rows.tolist() == [0, 1, 4] and not target[0].any()
    groups = score(data, model, [.5], False)["0.5"]["by_scene"]
    assert groups["people_no_ball"]["near_head"] == 1
    assert groups["people_partial_shot"]["visible"] == 1
    assert groups["people_partial_shot"]["recall5"] == 1.
    assert not groups["people_shot"]["near_head"]  # correct hit at head depth


def test_occlusion_labels_only_follow_delivered_slots():
    data = dict(optical_label=torch.tensor([0., 0., 2.]).repeat(8, 4, 1),
                no_ball=torch.tensor([False, False, False, True]),
                delay=torch.tensor([1., 1.5, 1., 1.], dtype=torch.float64) / CAMERA_HZ,
                received=torch.ones(8, 4, dtype=torch.bool), cap_occluded=torch.zeros(8, 4, 9, dtype=torch.bool))
    data["cap_occluded"][1] = True
    data["received"][1, 2] = False
    labels = occluded_windows(data)
    assert labels[0].tolist() == [True, True, True, True, False, False]
    assert labels[1].tolist() == [False, True, True, True, True, False]
    assert not labels[2:].any()
