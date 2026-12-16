"""Ensure assisted recovery starts after all 25 skill windows and remains a diagnostic."""

from types import SimpleNamespace

import pytest
import torch

from scripts.probe_recovery import (
    Assist,
    Preview,
    paired_summary,
    preview_actor,
    scaled_actor,
)


def test_preview_reads_only_the_final_wait_windows_before_each_skill():
    core = SimpleNamespace(
        skill_slices={2: slice(1, 6)},
        _frame=torch.tensor([0, 1, 2, 11, 12, 37]),
        _start=torch.full((6,), 12),
        _points=torch.arange(90, dtype=torch.float32).reshape(6, 5, 3),
    )
    actor = preview_actor(lambda x: x, core, 2, Preview(10))
    original = torch.full((5, 438), -1.0)
    after = actor(original)
    torch.testing.assert_close(after[1:3, :15], core._points[2:4].flatten(1))
    torch.testing.assert_close(after[[0, 3, 4]], original[[0, 3, 4]])
    torch.testing.assert_close(after[:, 15:], original[:, 15:])
    assert torch.all(original == -1)
    core._frame = torch.tensor([0, 0, 0, 0, 0, 0])
    torch.testing.assert_close(actor(original), original)
    with pytest.raises(ValueError, match="438"):
        actor(original[:, :436])
    for steps in (0, 11):
        with pytest.raises(ValueError):
            Preview(steps)


def test_preview_first_step_includes_missing_observations_as_misses():
    common = dict.fromkeys(
        (
            "key_hit",
            "combined_key_hit",
            "all_steps_hit",
            "truncated",
            "stable_last_second",
            "episode_pass",
            "strict_pass",
            "strict_facing_pass",
        ),
        False,
    )
    pairs = []
    for skill in ("sidestep", "dive", "jump"):
        for side in ("left", "right"):
            row = dict(
                common, skill=skill, side=side, lane=len(pairs), trial=0, batch_seed=2
            )
            pairs.append(
                (
                    dict(row, error_01_m=None),
                    dict(row, error_01_m=0.10 if side == "left" else 0.11),
                )
            )
    stats = paired_summary(pairs)
    assert stats["all"]["first_step_hit"]["n"] == 6
    assert stats["all"]["first_step_hit"]["gained"] == 3
    assert stats["dive_right"]["first_step_hit"]["gained"] == 0


def test_scale_per_lane_preserves_stance_and_all_active_controls():
    probe = Assist(hold=25, ramp=25, floors=(0.0, 0.2, 1.0))
    elapsed = torch.arange(-40, 52)
    for i, floor in enumerate(probe.floors):
        scale = probe.scale(elapsed, i)
        assert torch.all(scale[elapsed < 25] == 1.0)
        assert scale[elapsed == 25].item() == pytest.approx(1 - (1 - floor) / 25)
        assert torch.all(scale[1:] <= scale[:-1])
        torch.testing.assert_close(scale[elapsed >= 49], torch.full((3,), floor))


def test_actor_reads_new_clocks_after_asynchronous_resets():
    assist = Assist(0, 2, (0.0, 0.2, 0.1))
    task = SimpleNamespace(
        skill_slices={2: slice(2, 5)},
        _start=torch.tensor([9, 4, 7, 8, 9]),
        _frame=torch.tensor([10, 7, 31, 33, 35]),
    )
    policy = scaled_actor(lambda x: x, task, 2, 1, 25, assist)
    initial = torch.ones(3, 12)
    torch.testing.assert_close(policy(initial)[:, 0], torch.tensor([1.0, 0.6, 0.2]))
    task._frame = torch.tensor([3, 5, 32, 0, 36])
    task._start = torch.tensor([9, 4, 7, 21, 9])
    torch.testing.assert_close(policy(initial)[:, 0], torch.tensor([0.6, 1.0, 0.2]))
    assert not (initial != 1).any()


@pytest.mark.parametrize(
    "config",
    [
        (-1, 1, (0.0, 0.0, 0.0)),
        (1, 0, (0.0, 0.0, 0.0)),
        (0, 2, (0.1, 1.1, 0.0)),
        (0, 2, (0.0, float("nan"), 1.0)),
    ],
)
def test_invalid_assistance(config):
    with pytest.raises(ValueError, match="fractions"):
        Assist(*config)
