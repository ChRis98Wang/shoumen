"""Isolated December 22 camera, local IMU and gated PPO checks."""

from types import SimpleNamespace

import pytest
import torch

from scripts.ego_planner import parse_args
from shoumen.ego_training import check_rollout
from shoumen.perception.ego_tof import FmnCamera
from shoumen.sim.ego_control import install_local


def test_cli_defaults_and_incompatible_modes():
    args = parse_args(["train"])
    assert (args.num_envs, args.rollout_steps, args.tof_batch, args.seed, args.updates) == (
        5120,
        16,
        4096,
        1044,
        987,
    )
    assert parse_args(["train", "--num-envs", "8"]).tof_batch == 8
    for extra in (
        ["--vision-mode", "oracle"],
        ["--tof-batch", "5121"],
        ["--warm-start", "https://invalid"],
        ["--warm-start", "x", "--resume", "y"],
        ["--seed", "-1"],
    ):
        with pytest.raises(SystemExit):
            parse_args(["train", *extra])


def test_gyro_integrates_without_absolute_yaw_and_resets_only_selected_lanes():
    class T1GripGPUEnv:
        randomize = False
        obs_dim = 438
        _stance = torch.zeros(12)
        _initial = SimpleNamespace(q=torch.zeros(2, 12), rpy=torch.tensor([[0.0, 0.0, float("nan")]] * 2))
        _initial_feet = torch.full((2, 2, 3), float("nan"))

        def _reset_episodes(self, mask, side):
            self._sensors = self._noisy_feedback(self._initial)[:, None].expand(-1, 16, -1)

    core = T1GripGPUEnv()
    body = SimpleNamespace(proprioceptive_rates=lambda fb: (None, torch.tensor([[0.0, 0.0, 3.0]] * 2)))
    install_local(SimpleNamespace(core=core, body=body, num_envs=2))
    core._reset_episodes(torch.tensor([True, True]))
    torch.testing.assert_close(core._initial_feet[..., 2].mean(1), torch.full((2,), 0.022))
    feedback = SimpleNamespace(**vars(core._initial))
    torch.testing.assert_close(core._noisy_feedback(feedback)[:, 14], torch.tensor([0.05, 0.05]))
    core._reset_episodes(torch.tensor([True, False]))
    torch.testing.assert_close(core._noisy_feedback(feedback)[:, 14], torch.tensor([0.05, 0.15]))


def test_tof_noise_progress_and_invalid_pixels():
    cam = FmnCamera.__new__(FmnCamera)
    cam.device, cam.randomize, cam.record_depth = "cpu", True, None
    cam.profile_rng = torch.Generator().manual_seed(54672)
    cam.steps = torch.zeros(2)
    cam.miss = torch.zeros(2)
    cam.holes = cam.sigma = torch.zeros(2)
    cam.scale = torch.ones(2)
    cam.rect = torch.zeros(2, 4)
    cam.xx = cam.yy = torch.zeros(1, 1, 1)
    cam.detector = lambda z: (z, torch.ones(len(z), dtype=torch.bool))
    z, seen = cam._measure(torch.tensor([[[float("nan"), 0.249, 2.0, 6.001]]]), torch.tensor([1]))
    torch.testing.assert_close(z, torch.tensor([[[0.0, 0.0, 2.0, 0.0]]]))
    assert seen.all() and cam.steps.tolist() == [0.0, 3.0]


def test_observer_rejects_blind_commits_and_invalid_rollouts():
    rollout = tuple(torch.zeros(2, 2, k) for k in (205, 14)) + (torch.zeros(2, 2),) * 2 + (torch.zeros(2, 2, 13),)
    rollout[1][0, 0, 0] = 1
    with pytest.raises(ValueError):
        check_rollout(rollout, {"invalid_transitions": 0})
    rollout[0][0, 0, [158, 186]] = 1
    stats = {"invalid_transitions": 0}
    check_rollout(rollout, stats)
    assert stats["decision_counts"]["commits"] == 1
    with pytest.raises(FloatingPointError):
        check_rollout(rollout, {"invalid_transitions": 1})
