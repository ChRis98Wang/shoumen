"""The 50 Hz run starts with a Keeper table and never needs a parent policy."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1, imitation_identity, saved_imitation_identity
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, SKILL_NAMES
from shoumen.learning.reward_profiles import FIFTY_HZ, reward_identity, saved_reward_identity
from shoumen.rsl_runner import _train_locked
from shoumen.train_gpu import _publish_round


SKILLS = SIDESTEP, DIVE, JUMP


@pytest.fixture
def study(tmp_path, monkeypatch):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("<robot />")
    output = tmp_path / "new"
    output.mkdir()
    reference = Mock()
    reference.return_value.fingerprint = "a" * 64
    monkeypatch.setattr("shoumen.learning.keeper_motion.keeper_reference", reference)
    factory = Mock(side_effect=RuntimeError("stop before simulation"))
    settings = dict(resume_from=None, total_updates=6, steps_per_skill=None, num_envs=48, horizon=40,
                    device="cpu", seed=None, skill_seeds=None, nominal=None, urdf=urdf, milestone_base=None,
                    milestone_every=None, env_factory=factory, view_skill=None, physics="newton",
                    imitation_mode=None, agent_cfg={"actor": {}, "critic": {}, "algorithm": {}})

    def start(**overrides):
        source = overrides.pop("source", None)
        with pytest.raises(RuntimeError, match="stop before simulation"):
            _train_locked(SKILLS, output, source, **(settings | overrides))
        return json.loads((output / "run.json").read_text())

    return output, reference, factory, start


def test_starts_at_zero_from_keeper_without_import(study):
    output, _, factory, start = study
    run = start()
    assert run["source"] is None and run["resume_from"] is None and "reward_migration" not in run
    assert saved_imitation_identity(run) == imitation_identity(KEEPER_V1)
    assert saved_reward_identity(run) == reward_identity(FIFTY_HZ)
    assert (run["control_hz"], run["physics_hz"], run["decimation"]) == (50, 500, 10)
    assert run["action_steps"] == 25 and run["key_steps"] == [13, 15, 12]
    assert factory.call_args.kwargs["imitation_mode"] == KEEPER_V1
    assert factory.call_args.kwargs["reward_profile"] == FIFTY_HZ
    assert factory.call_args.kwargs["skills"] == SKILLS
    assert not (output / "initialization").exists()
    assert start() == run


def test_no_fallback_or_external_transfer(study):
    output, reference, factory, start = study
    reference.side_effect = FileNotFoundError("no keeper")
    with pytest.raises(FileNotFoundError, match="no keeper"):
        start()
    with pytest.raises(ValueError, match="Keeper prior"):
        start(imitation_mode=VIDEO_V1)
    with pytest.raises(ValueError, match="never imports"):
        start(source=Path("legacy"))
    with pytest.raises(ValueError, match="Unknown reward"):
        start(reward_profile="grip_v2")
    factory.assert_not_called()
    assert not (output / "run.json").exists()


def test_resume_verifies_unchanged_reference_and_clock(study):
    output, reference, factory, start = study
    run = start()
    factory.reset_mock()
    reference.return_value.fingerprint = "b" * 64
    with pytest.raises(ValueError, match="fingerprints differ"):
        start()
    reference.return_value.fingerprint = "a" * 64
    for key, wrong in (("physics_hz", 1000), ("control_hz", 30), ("action_steps", 15), ("decimation", 20)):
        (output / "run.json").write_text(json.dumps(run | {key: wrong}))
        with pytest.raises(ValueError, match="500 Hz"):
            start()
    factory.assert_not_called()


@pytest.mark.parametrize("soft", [False, True])
def test_three_actor_generation_and_frozen_resume(study, soft):
    output, _, factory, start = study
    run = start()
    identity = {**saved_imitation_identity(run), **saved_reward_identity(run)}
    lanes = []
    for skill in SKILLS:
        name = SKILL_NAMES[skill]
        entry = dict(checkpoint=f"{name}.pt", seed=42, updates=5, sample_steps=80)
        info = dict(identity, **entry, trainer="rsl_rl", format_version=1, skill_id=skill, obs_dim=438,
                    rsl_updates=5, rsl_sample_steps=80, completed_episodes=1, simulator={"backend": "newton"},
                    urdf=run["urdf"], urdf_sha256=run["urdf_sha256"], randomize=True, last_metric=None,
                    agent_cfg=run["agent_cfgs"][name])
        torch.save({"infos": info, "iter": 4}, output / entry["checkpoint"])
        lane = Mock(updates=5)
        lane.name = name
        lane.metadata.return_value = entry
        lanes.append(lane)
    progress = _publish_round(output, lanes, run, 6, force_milestone=True)
    assert saved_reward_identity(progress) == reward_identity(FIFTY_HZ)
    assert start() == run
    frozen = output / "milestones/update_0000005"
    (output / "jump.pt").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        start()
    # Resume in a different empty run, using the original 50 Hz generation.
    elsewhere = output.with_name("resumed")
    output.rename(elsewhere)
    output.mkdir()
    frozen = elsewhere / frozen.relative_to(output)
    if soft:
        with pytest.raises(ValueError, match="optimizer"):
            start(resume_from=frozen, agent_cfg=None, soft_landing=True)
        for lane in lanes:
            path = frozen / (lane.name + ".pt")
            payload = torch.load(path, weights_only=True)
            payload["infos"].update(torch_rng_state=torch.get_rng_state(), cuda_rng_state=torch.get_rng_state())
            payload["optimizer_state_dict"] = {"state": {1: {}}}
            torch.save(payload, path)
    resumed = start(resume_from=frozen, agent_cfg=None, soft_landing=soft)
    assert resumed["resume_from"] == str(frozen)
    assert saved_reward_identity(resumed) == identity_from_disk(frozen)
    assert ("soft_landing" in resumed) == soft
    assert start(agent_cfg=None) == resumed


def test_soft_landing_generation_cannot_replace_an_existing_objective(study):
    output, _, _, start = study
    assert "soft_landing" not in start()
    with pytest.raises(ValueError, match="separate --output"):
        start(soft_landing=True)
    assert "soft_landing" not in json.loads((output / "run.json").read_text())


def identity_from_disk(directory):
    return saved_reward_identity(json.loads((directory / "manifest.json").read_text()))
