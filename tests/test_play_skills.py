"""Guard the default three-skill play command and checkpoint selection during training."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest

from shoumen.play import _default_checkpoint, main
from shoumen.play_skills import checkpoint_group


def test_three_worlds_default_and_single_world_compatibility():
    with (
        patch("shoumen.play_skills.native_play_runtime"),
        patch("shoumen.play_skills.play_skills") as group,
        patch("shoumen.play.play") as single,
    ):
        main([])
        args, = group.call_args.args
        assert args.traces
        assert not args.full_episode
        assert (args.camera, args.head_skill, args.side, args.cycles) == ("overview", "sidestep", "alternate", None)
        main(["--checkpoint", "dive.pt", "--no-traces"])
        args, = single.call_args.args
        assert not args.traces
        assert args.task == "Shoumen-Goalkeeper-Dive-T1-Direct"
        assert group.call_count == single.call_count == 1
        main(["--full-episode", "--cycles", "1"])
        args, = group.call_args.args
        assert args.full_episode and args.cycles == 1


def test_play_pins_the_generation_published_in_progress():
    with TemporaryDirectory() as root:
        run = Path(root)
        milestone = run / "milestones" / "update_0000250"
        milestone.mkdir(parents=True)
        manifest = {"updates": 250, "all_skills_at_update": True}
        (milestone / "manifest.json").write_text(json.dumps(manifest))
        (run / "progress.json").write_text(json.dumps(manifest))
        # The writer can finish a newer milestone before it updates progress.json.
        unpublished = run / "milestones" / "update_0000500"
        unpublished.mkdir()
        (unpublished / "manifest.json").write_text(json.dumps({**manifest, "updates": 500}))
        assert checkpoint_group(run) == (milestone, manifest)
        assert checkpoint_group(milestone) == (milestone, manifest)


def test_single_skill_follows_the_same_prepared_run_as_the_group():
    with TemporaryDirectory() as root:
        old, new = Path(root) / "grip_v1", Path(root) / "50hz"
        with (
            patch("shoumen.play_skills.PREPARED_RUN", new),
        ):
            for run, update in ((old, 13156), (new, 13250)):
                milestone = run / "milestones" / f"update_{update:07d}"
                milestone.mkdir(parents=True)
                info = json.dumps({"updates": update, "all_skills_at_update": True})
                (milestone / "manifest.json").write_text(info)
                (run / "progress.json").write_text(info)
                if run == old:
                    with pytest.raises(ValueError, match="No three-skill checkpoint"):
                        checkpoint_group(None)
                    continue
                assert checkpoint_group(None)[0] == milestone
                for skill in ("sidestep", "dive", "jump"):
                    assert _default_checkpoint(skill) == milestone / f"{skill}.pt"


if __name__ == "__main__":
    test_three_worlds_default_and_single_world_compatibility()
    test_play_pins_the_generation_published_in_progress()
    test_single_skill_follows_the_same_prepared_run_as_the_group()
