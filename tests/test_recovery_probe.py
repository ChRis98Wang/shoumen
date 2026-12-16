"""Check preview ablations and extra residual scaling on the recovery controller."""

import json
from types import SimpleNamespace

import pytest
import torch

from scripts.probe_recovery import (
    Assist,
    Preview,
    intervention_metadata,
    paired_summary,
    preview_actor,
    scaled_actor,
    write_results,
)


@pytest.mark.parametrize("steps", [0, 1, 5, 9])
def test_preview_only_masks_the_early_preparation_windows(steps):
    ages = torch.arange(-11, 26)
    core = SimpleNamespace(
        skill_slices={2: slice(1, 1 + len(ages))},
        _frame=torch.cat((torch.tensor([0]), 12 + ages)),
        _start=torch.full((1 + len(ages),), 12),
    )
    actor = preview_actor(lambda x: x, core, 2, Preview(steps))
    original = torch.arange(len(ages) * 438, dtype=torch.float32).reshape(len(ages), 438)
    original[:, 15] = ages / 25
    before = original.clone()
    expected = original.clone()
    for i in range(1, 11 - steps):
        expected[i, :15] = original[i, :3].repeat(5)
        expected[i, 15] = 0
    torch.testing.assert_close(actor(original), expected)
    torch.testing.assert_close(original, before)
    core._frame = torch.zeros_like(core._frame)
    torch.testing.assert_close(actor(original), original)
    with pytest.raises(ValueError, match="438"):
        actor(original[:, :436])


@pytest.mark.parametrize("steps", [-1, 10, 11])
def test_preview_must_be_shorter_than_the_trained_preview(steps):
    with pytest.raises(ValueError):
        Preview(steps)


def diagnostic_pairs():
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
    return pairs


def test_preview_first_step_includes_missing_observations_as_misses():
    stats = paired_summary(diagnostic_pairs())
    assert stats["all"]["first_step_hit"]["n"] == 6
    assert stats["all"]["first_step_hit"]["gained"] == 3
    assert stats["dive_right"]["first_step_hit"]["gained"] == 0


@pytest.mark.parametrize("probe, filename", [
    (Preview(0), "preview.json"),
    (Assist(25, 25, (0., .5, 1.)), "assisted.json"),
])
def test_summary_records_the_intervention_relative_to_the_trained_controller(tmp_path, probe, filename):
    write_results(tmp_path, {"seed": 482901, "update": 100}, probe, diagnostic_pairs(), [(0., 0., 0.)])
    result = json.loads((tmp_path / filename).read_text())
    assert result["standard_acceptance"] is False
    assert result["version"] == intervention_metadata(probe)["version"]
    if isinstance(probe, Preview):
        assert result["baseline_preview_steps"] == 10
        assert result["assist"]["steps"] == 0
    else:
        assert result["floors_relative_to"] == "built_in_recovery_scale"
        assert result["assist"]["floors"] == [0., .5, 1.]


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
