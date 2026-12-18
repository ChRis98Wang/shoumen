"""Old Keeper milestones load on the reviewed DR extension, without relabelling weights."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from shoumen import rsl_runner
from shoumen.evaluate_skills import SKILL_IDS, _frozen_identity, load_policy
from shoumen.learning.imitation import (
    KEEPER_V1, imitation_identity, saved_imitation_identity, verify_imitation_identity,
)
from shoumen.learning.keeper_compat import verify_runtime_imitation_identity
from shoumen.learning.motion import SKILL_NAMES
from shoumen.learning.policy import Policy
from shoumen.learning.reward_profiles import FIFTY_HZ, reward_identity
from shoumen.learning.rsl_models import _ACTOR_KEYS, _CRITIC_KEYS
from shoumen.play_skills import load_skill_actors
from shoumen.sim.tracker_dr import request
from shoumen.train_gpu import _publish_round


@pytest.fixture
def original(monkeypatch):
    # Use the original metadata, without depending on local motion files.
    reference = SimpleNamespace(fingerprint="4cc77a4302bef8395ea33540d5400c0290047a2c9c60961be8067009bed05cf3")
    monkeypatch.setattr("shoumen.learning.keeper_motion.keeper_reference", lambda: reference)
    return {
        **imitation_identity(KEEPER_V1), **reward_identity(FIFTY_HZ), "trainer": "rsl_rl",
        "imitation_reward_sha256": "34f1a493b2d15dc931fe2d88aee2ec4f8bdfd1cdf67309a4667709beaff337a3",
        "reward_profile_sha256": "b1f6c4b31854ba006b2991e9855afd4f72f47d153515f0d5ef2692f43ac14ad2",
        "imitation_controller_sha256": "a734e7aa0a2469ec385f2ae0d5009ad86cc65c75d56301e139c0bf6c0c0c7cb2",
    }


def test_compatibility_is_one_way_and_only_at_runtime(original):
    current = imitation_identity(KEEPER_V1)
    saved = saved_imitation_identity(original)
    assert saved != current
    # A frozen policy can also be evaluated under nominal or baseline DR.
    assert _frozen_identity(original, "old") == saved
    with pytest.raises(ValueError, match="fingerprints differ"):
        verify_imitation_identity(original, current, "mixed generation")
    with pytest.raises(ValueError, match="fingerprints differ"):
        verify_runtime_imitation_identity(original | current, saved, "reverse")
    with pytest.raises(ValueError, match="fingerprints differ"):
        verify_runtime_imitation_identity(original, dict(current, imitation_controller_sha256="d" * 64), "future")


@pytest.mark.parametrize("key,wrong", [
    ("trainer", "external"), ("imitation_reference_sha256", "a" * 64),
    ("imitation_controller_sha256", "b" * 64), ("imitation_reward_sha256", "c" * 64),
    ("imitation_action_scale_rad", [1.] * 12),
])
def test_compatibility_retains_identity_checks(original, key, wrong):
    with pytest.raises(ValueError, match="fingerprints differ"):
        _frozen_identity(original | {key: wrong}, "bad")


def test_old_deploy_run_and_explicit_wide_import(original, tmp_path, monkeypatch):
    urdf = tmp_path / "robot.urdf"
    urdf.write_text("<robot />")
    factory = Mock(side_effect=RuntimeError("stop before simulation"))

    def start(output, *, preset=None, parent=None, scratch=False):
        output.mkdir(exist_ok=True)
        with pytest.raises(RuntimeError, match="stop before simulation"):
            rsl_runner._train_locked(
                SKILL_IDS, output, None, resume_from=parent, total_updates=6, steps_per_skill=None,
                num_envs=48, horizon=40, device=torch.device("cpu"), seed=None, skill_seeds=None, nominal=None, urdf=urdf,
                milestone_base=None, milestone_every=None, env_factory=factory, view_skill=None, physics="newton",
                imitation_mode=None, agent_cfg={"actor": {}, "critic": {}, "algorithm": {}} if scratch else None,
                tracker_dr=request(preset),
            )
        run = json.loads((output / "run.json").read_text())
        assert factory.call_args.kwargs["tracker_dr"] == run["tracker_dr"]
        return run

    root = tmp_path / "deploy"
    run = start(root, preset="deploy", scratch=True) | original
    (root / "run.json").write_text(json.dumps(run))
    lanes = []
    state = Policy(438).state_dict()
    for skill in SKILL_IDS:
        name = SKILL_NAMES[skill]
        entry = dict(checkpoint=name + ".pt", seed=42, updates=5, sample_steps=80)
        info = dict(original, **entry, tracker_dr=request("deploy"), format_version=1, skill_id=skill, obs_dim=438,
                    rsl_updates=5, rsl_sample_steps=80, completed_episodes=1, simulator={"backend": "newton"},
                    urdf=run["urdf"], urdf_sha256=run["urdf_sha256"], randomize=True, last_metric=None,
                    agent_cfg=run["agent_cfgs"][name])
        torch.save(dict(infos=info, iter=4, actor_state_dict={k: state[v] for k, v in _ACTOR_KEYS.items()},
                        critic_state_dict={k: state[v] for k, v in _CRITIC_KEYS.items()}), root / entry["checkpoint"])
        lanes.append(SimpleNamespace(name=name, updates=5, metadata=Mock(return_value=entry)))
    _publish_round(root, lanes, run, 6, force_milestone=True)
    frozen = root / "milestones/update_0000005"
    _, actors, metadata = load_skill_actors(frozen)
    assert len(actors) == 3
    assert all(saved_imitation_identity(m) == saved_imitation_identity(original) for m in metadata.values())
    for key, value, error in [("control_hz", 30, "500 Hz"), ("reward_profile_sha256", "d" * 64, "Reward profile")]:
        payload = torch.load(frozen / "sidestep.pt", weights_only=True)
        payload["infos"][key] = value
        torch.save(payload, tmp_path / "bad.pt")
        with pytest.raises(ValueError, match=error):
            load_policy(tmp_path / "bad.pt", SKILL_IDS[0])
    assert start(root) == run
    with pytest.raises(ValueError, match="Tracker DR changed"):
        start(root, preset="deploy-wide")

    wide = tmp_path / "wide"
    resumed = start(wide, preset="deploy-wide", parent=frozen)
    assert resumed["tracker_dr"] == request("deploy-wide")
    assert saved_imitation_identity(resumed) == imitation_identity(KEEPER_V1)
    assert start(wide) == resumed  # restart after writing run.json but before saving local weights
    # Stop immediately before the first local checkpoint write. The old
    # metric must not enter this run's JSONL as a deploy-wide sample.
    env = SimpleNamespace(reset=lambda: torch.zeros(48, 438), skill_slices=dict.fromkeys(SKILL_IDS))
    factory.side_effect = None
    factory.return_value = nullcontext(env)
    create = Mock(side_effect=lambda skill, *_: SimpleNamespace(name=SKILL_NAMES[skill], updates=5, last_metric={}))
    commit = Mock(side_effect=RuntimeError("stop before simulation"))
    monkeypatch.setattr(rsl_runner._Lane, "create", create)
    monkeypatch.setattr(rsl_runner, "_commit_generation", commit)
    assert start(wide) == resumed
    imported = commit.call_args.args[1]
    assert len(imported) == 3
    for lane in imported:
        assert lane.last_metric is None and lane.origin["tracker_dr"] == request("deploy")
        assert lane.origin["imitation_controller_sha256"] == original["imitation_controller_sha256"]

    manifest = frozen / "manifest.json"
    manifest.write_text(json.dumps(json.loads(manifest.read_text()) | {"tracker_dr": request("deploy-wide")}))
    with pytest.raises(ValueError, match="disagree on Tracker DR"):
        start(tmp_path / "mixed", preset="deploy-wide", parent=frozen)


def test_python_entry_defaults_only_fresh_randomized_keeper_to_wide(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", Mock())
    monkeypatch.setattr(torch, "set_num_threads", Mock())
    monkeypatch.setattr(torch, "set_float32_matmul_precision", Mock())
    start = Mock()
    monkeypatch.setattr(rsl_runner, "_train_locked", start)
    rsl_runner.train_rsl_gpu()
    output = start.call_args.args[1]
    assert output == tmp_path / "runs/50-recovery-wide"
    assert start.call_args.kwargs["tracker_dr"] == request("deploy-wide")
    for options in ({"nominal": True}, {"resume_from": tmp_path / "frozen"}):
        rsl_runner.train_rsl_gpu(**options)
        assert start.call_args.kwargs["tracker_dr"] is None
    (output / "run.json").touch()
    rsl_runner.train_rsl_gpu()
    assert start.call_args.kwargs["tracker_dr"] is None
