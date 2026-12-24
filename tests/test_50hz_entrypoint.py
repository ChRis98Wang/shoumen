"""Check the real training CLI before it opens a CUDA simulation."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from shoumen import rsl_cli, rsl_runner
from shoumen.learning.imitation import KEEPER_V1
from shoumen.learning.reward_profiles import FIFTY_HZ
from shoumen.train import SKILL_STEPS, TRAINABLE_SKILLS


@pytest.fixture
def trainer(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    entry = Mock()
    monkeypatch.setattr(rsl_runner, "train_rsl_gpu", entry)
    # Only stub the device boundary. Argument validation uses the training CLI.
    monkeypatch.setitem(sys.modules, "shoumen.tasks.goalkeeper_direct.config.t1.native_train_env",
                        SimpleNamespace(open_native_newton_task=object()))
    return entry


def test_cli_starts_without_old_run_or_parent(trainer, tmp_path):
    old = tmp_path / "incoming/checkpoint"
    old.mkdir(parents=True)
    (old / "manifest.json").write_text(json.dumps({"reward_profile": "grip_v1"}))
    rsl_cli.main(["--from-scratch", "--total-updates", "2"], native_kit=True)
    assert trainer.call_args.args == (TRAINABLE_SKILLS,)
    forwarded = trainer.call_args.kwargs
    assert str(forwarded["output"]) == "runs/50-recovery-realign"
    assert forwarded["tracker_dr"] == {"preset": "deploy-wide", "disable": []}
    assert forwarded["imitation_mode"] == KEEPER_V1 and forwarded["reward_profile"] == FIFTY_HZ
    assert forwarded["physics"] == "newton" and forwarded["resume_from"] is None
    assert "source" not in forwarded and forwarded["num_envs"] == 4096
    assert forwarded["horizon"] == 40 and SKILL_STEPS == 25


@pytest.mark.parametrize("args", [
    ["--reward-profile", "grip_v1"], ["--reward-profile", "grip_v2"],
    ["--imitation-mode", "video_v1"], ["--input", "incoming/checkpoint"],
])
def test_cli_rejects_old_startup_modes(trainer, args):
    with pytest.raises(SystemExit) as exc:
        rsl_cli.main(args, native_kit=True)
    assert exc.value.code == 2
    trainer.assert_not_called()


def test_cli_scratch_never_overwrites_a_run(trainer, tmp_path):
    asset = tmp_path / "runs/50-recovery-realign/jump.pt"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"preserved")
    with pytest.raises(SystemExit):
        rsl_cli.main(["--from-scratch"], native_kit=True)
    assert asset.read_bytes() == b"preserved"
    trainer.assert_not_called()


def test_wide_cli_ablation_and_import_are_explicit(trainer):
    rsl_cli.main(["--dr-disable", "motor_strength"], native_kit=True)
    assert trainer.call_args.kwargs["tracker_dr"] == {"preset": "deploy-wide", "disable": ["motor_strength"]}
    rsl_cli.main(["--resume-from", "old"], native_kit=True)
    assert trainer.call_args.kwargs.get("tracker_dr") is None
    rsl_cli.main(["--resume-from", "old", "--dr-preset", "deploy-wide"], native_kit=True)
    assert trainer.call_args.kwargs["tracker_dr"] == {"preset": "deploy-wide", "disable": []}


def test_cli_realigns_wide_milestone_with_cumulative_budget(trainer):
    source = "runs/50-recovery-wide/milestones/update_0022750"
    dest = "runs/50-recovery-realign"
    rsl_cli.main(["--resume-from", source, "--dr-preset", "deploy-wide", "--output", dest,
                  "--num-envs", "4096", "--horizon", "40", "--total-updates", "30000"], native_kit=True)
    assert trainer.call_args.args == (TRAINABLE_SKILLS,)
    args = trainer.call_args.kwargs
    assert str(args["resume_from"]) == source and str(args["output"]) == dest
    assert args["tracker_dr"] == {"preset": "deploy-wide", "disable": []}
    assert args["total_updates"] == 30000 and args["steps_per_skill"] is None
    assert args["num_envs"] == 4096 and args["horizon"] == 40


def test_soft_landing_is_opt_in_for_new_runs(trainer):
    rsl_cli.main(["--from-scratch"], native_kit=True)
    assert trainer.call_args.kwargs["soft_landing"] is None
    rsl_cli.main(["--resume-from", "update_0030000", "--soft-landing",
                  "--output", "new", "--total-updates", "30002"], native_kit=True)
    args = trainer.call_args.kwargs
    assert args["soft_landing"] is True and args["total_updates"] == 30002
    assert args["reward_profile"] == "50hz" and str(args["output"]) == "new"
