"""Independent protocols, teacher-only snapshots and adaptive sampling."""


import gymnasium as gym
import pytest
import torch

from scripts.intercept import parse_args
from scripts.pack_onboard import pack
from shoumen.intercept_run import FORMAT, load
from shoumen.learning.shot_curriculum import ShotCurriculum
from shoumen.planner_modes import INTERCEPT_TASK_ID


def test_teacher_is_registered_separately():
    assert gym.spec(INTERCEPT_TASK_ID).entry_point.endswith(":InterceptEnv")
    assert gym.spec("Shoumen-Goalkeeper-Planner-T1-Newton-Direct-v0").entry_point.endswith(":RelativePlannerEnv")
    assert not parse_args(["train"]).uniform
    assert parse_args(["train", "--uniform"]).uniform
    for args in (["train", "--paper"], ["train", "--num-envs", "0"], ["train", "--updates", "-1"],
                 ["eval", "--paper", "--residual", "unknown.pt"]):
        with pytest.raises(SystemExit):
            parse_args(args)


def test_immutable_teacher_identity(tmp_path):
    path = tmp_path / "latest.pt"
    spec = {"simulation_only": True, "residual_sha256": "attached"}
    torch.save({"format": FORMAT, "identity": spec}, path)
    assert load(path, spec)["identity"] == spec
    with pytest.raises(ValueError, match="residual_sha256"):
        load(path, {"residual_sha256": None})
    with pytest.raises(ValueError, match="simulation-only"):
        pack(path, tmp_path / "wrong.zip")
    assert not (tmp_path / "wrong.zip").exists()


def test_curriculum_updates_completed_shots_only_and_restores():
    sampler = ShotCurriculum("cpu")
    sampler.update(torch.tensor([1, 1, 3, 4]), torch.tensor([True, False, True, False]),
                   torch.tensor([True, False, False, True]))
    assert sampler.counts.sum() == 2 and sampler.counts[1] == sampler.counts[3] == 1
    assert sampler.difficulty[1] > sampler.difficulty[4] == .5 > sampler.difficulty[3]
    restored = ShotCurriculum("cpu")
    restored.load_state_dict(sampler.state_dict())
    a = sampler.draw(512, torch.Generator().manual_seed(501))
    b = restored.draw(512, torch.Generator().manual_seed(501))
    torch.testing.assert_close(a, b)
    assert a[3].unique().numel() == 18
    assert torch.all(a[1][:, 0] < 0.)
