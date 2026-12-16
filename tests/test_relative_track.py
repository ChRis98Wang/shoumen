import gymnasium as gym
import pytest
import torch

from scripts.eval_planner import ready_for_command
from scripts.planner import _parse_args
from shoumen.learning.planner import INTERCEPT_VALID, LAST_SKILL, make_policy
from shoumen.perception.relative_memory import RelativePredictor
from shoumen.perception.relative_track import RelativeTrack, proprioception
from shoumen.planner_run import planner_task, predictor_for_launch


def save_gru(path, steps=(22, 23, 25)):
    torch.save(dict(model=RelativePredictor().state_dict(), protocol="relative-grip-preview-v2",
                    forecast_steps=steps, variant="gru"), path)


def test_22_23_25_forecast_and_latency(tmp_path):
    file = tmp_path / "predictor.pt"
    save_gru(file)
    track = RelativeTrack(2, "cpu", file)
    assert not any(p.requires_grad for p in track.predictor.parameters())
    delay = torch.tensor([.08, .105], dtype=torch.float64)
    ok = torch.ones(2, dtype=torch.bool)
    for t in range(3):
        point = torch.tensor([[1.6-.2*t, 0., .1, 0., 0., .33]]).expand(2, 6)
        track.capture(point, ok, t * .1, delay)
        track.capture(point + 9, ok, t * .1, delay)
    assert track.read(.2)[1].tolist() == [True, True]
    assert not track.read(.2)[1].any()
    f, mask = track.features(.2)
    assert f.shape == (2, 6, 3)
    assert mask[:, -1].tolist() == [True, False]
    expected = torch.tensor([1.4 - 2 * (.1+i/50) for i in (22,23,25)])
    # A flying ball uses the unmodified horizontal speed. Rolling uses drag.
    assert torch.isfinite(f).all()
    assert not f[1, -3:].any()
    track.samples[:, :, 2] = .6
    x = track.slots(.2)
    torch.testing.assert_close(track.predictor(x)[0][0, :, 0], expected)
    ids = torch.tensor([1])
    track.reset(ids)
    assert not track.features(.3)[1][1].any()
    assert track.features(.3)[1][0, -1]
    track.capture(point[ids], ok[ids], .3, delay, ids)
    assert not track.read(.4, ids)[1].any()
    assert track.read(.41, ids)[1].all()
    assert not track.features(.41)[1][1, -1]
    assert not track.features(.61)[1].any()


def test_missing_exposure_and_local_resets(tmp_path):
    file = tmp_path / "predictor.pt"
    save_gru(file)
    track = RelativeTrack(2, "cpu", file)
    for i in range(8):
        track.capture(torch.full((2,6),float(i)), torch.tensor([i != 5, True]), i/10., torch.zeros(2))
    x = track.slots(.7)
    assert x[0,:,0].tolist() == [4.,0.,6.,7.]
    assert x[1,:,0].tolist() == [4.,5.,6.,7.]
    track.reset(torch.tensor([0]))
    assert not track.slots(.7)[0].any()
    assert torch.equal(track.slots(.7)[1], x[1])
    save_gru(file, (13,14,15))
    with pytest.raises(ValueError, match="50 Hz"):
        RelativeTrack(2,"cpu",file)


def test_yaw_not_observed_and_validity_mask():
    s = torch.randn(5,16,15)
    a = proprioception(s)
    s[:, :, 14] += 1.2
    assert all(torch.equal(x, y) for x, y in zip(a, proprioception(s)))
    assert not a[1][...,2].any()
    obs = torch.zeros(2,205)
    obs[:, LAST_SKILL] = 1.
    obs[1, INTERCEPT_VALID] = 1.
    mask = make_policy((0,1,2,3),ego_depth=True)._available_skills(obs)
    assert mask.tolist() == [[True, False, False, False],[True]*4]
    assert torch.equal(mask[:,1],ready_for_command("relative-depth",obs,None))


def test_task_and_launch(tmp_path):
    path = tmp_path / "predictor.pt"
    save_gru(path)
    args = _parse_args(["train","--predictor",str(path),"--out-dir",str(tmp_path)])[1]
    assert args.vision_mode == "relative-depth" and args.planner_reward == "catch_v2"
    assert gym.spec(planner_task(args.vision_mode)).entry_point.endswith(":RelativePlannerEnv")
    assert predictor_for_launch(None, tmp_path/"latest.pt") == str(path)
    for extra in [["--vision-mode","ego-depth"], ["--planner-reward","shot_v1"]]:
        with pytest.raises(SystemExit):
            _parse_args(["train","--out-dir",str(tmp_path),"--predictor",str(path),*extra])
