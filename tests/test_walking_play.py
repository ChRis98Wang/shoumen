"""Walking people are synchronized even on reset, skipped frames and replay."""

import pytest
import torch

from scripts.ego_planner import parse_args
from scripts.inspect_walkers import classify, score
from shoumen.perception.people import PitchPeople
from shoumen.perception.walkers import parts


def test_gui_walkers_default_and_clear_ablation(tmp_path):
    play = ["play", "--checkpoint", __file__, "--out-dir", str(tmp_path), "--seed", "202612227"]
    assert parse_args(play + ["--gui"]).walking_people
    assert not parse_args(play + ["--gui", "--no-people"]).people
    assert not parse_args(play).walking_people
    assert parse_args(play + ["--walking-people"]).people
    assert parse_args(["train", "--walking-people"]).people
    with pytest.raises(SystemExit):
        parse_args(play + ["--walking-people", "--no-people"])


def test_walker_motion_and_camera_replay():
    scene = PitchPeople(torch.zeros(128, 3), 202612220)
    scene.walking = True
    scene.reset(torch.arange(128))
    assert scene.active.all()
    assert ((scene.layout[:, 1, 0] > 0).sum() > 0)
    scene.frame[:] = torch.arange(128) % 12
    t = scene.frame / 10
    shapes = parts(scene.layout, t)
    assert shapes.shape == (128, 2, 13, 10)
    assert (shapes[..., 3:6] > 0).all()
    torch.testing.assert_close(shapes[..., 6:].norm(dim=-1), torch.ones_like(shapes[..., 0]))
    torch.testing.assert_close(shapes[:, :, 0, :3], scene.head_centers()[..., :3])
    assert ((shapes[:, 0, 2, :2] - parts(scene.layout, t + .5)[:, 0, 2, :2]).norm(dim=-1) > .05).all()
    torch.testing.assert_close(shapes[3], parts(scene.layout[3:4], .30)[0])
    scene.mix_with_clear = True
    scene.reset(torch.arange(128))
    assert scene.active.any() and (~scene.active).any()
    scene.reset(torch.tensor([7, 1]))
    assert (scene.frame == 0).all()


def test_head_confusion_cannot_count_a_correct_ball_or_hidden_frame():
    xyz = torch.tensor([[0., 0., 2.]]).expand(4, -1)
    pred = xyz.clone()
    pred[1:, 1] = .3
    heads = pred[:, None]
    flags = classify(pred, torch.tensor([True, True, True, False]), xyz, heads,
                     torch.ones(4, 1, dtype=torch.bool))
    assert score(torch.tensor([True, True, False, True]), flags) == dict(
        frames=3, localized5=1, near_head=1, missed=1, other=0)
