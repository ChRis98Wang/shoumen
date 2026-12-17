"""A frozen three-skill package replays without the training stack or prior."""

import json
from types import SimpleNamespace

import pytest
import torch

from scripts.export_keeper import export
from shoumen.assets.t1_joints import LEG_JOINTS, STANDING
from shoumen.keeper_export import SKILLS, load_replay
from shoumen.learning.imitation import KEEPER_V1, imitation_identity
from shoumen.learning.motion import LEG_POSITION_LIMITS
from shoumen.learning.policy import Policy
from shoumen.learning.reward_profiles import FIFTY_HZ, reward_identity
from shoumen.learning.rsl_models import _ACTOR_KEYS, _CRITIC_KEYS
from shoumen.play_skills import load_skill_actors


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setattr("shoumen.learning.keeper_motion.keeper_reference",
                        lambda: SimpleNamespace(fingerprint="a" * 64))
    urdf = tmp_path / "robot.urdf"
    joints = [f'<joint name="{n}"><limit lower="{lo}" upper="{hi}"/></joint>'
              for n, (lo, hi) in zip(LEG_JOINTS, LEG_POSITION_LIMITS, strict=True)]
    urdf.write_text("<robot>" + "".join(joints) + "</robot>")
    identity = {**imitation_identity(KEEPER_V1), **reward_identity(FIFTY_HZ)}
    directory = tmp_path / "milestone"
    directory.mkdir()
    entries = {}
    for skill, name in enumerate(SKILLS, 1):
        entries[name] = dict(checkpoint=name + ".pt", seed=40 + skill, updates=3, sample_steps=120)
        info = dict(identity, **entries[name], obs_dim=438, trainer="rsl_rl", skill_id=skill)
        state = Policy(438).state_dict()
        torch.save(dict(infos=info, actor_state_dict={k: state[v] for k, v in _ACTOR_KEYS.items()},
                        critic_state_dict={k: state[v] for k, v in _CRITIC_KEYS.items()},
                        optimizer={"unused": torch.ones(2)}), directory / entries[name]["checkpoint"])
    manifest = dict(identity, skills=entries, all_skills_at_update=True, updates=3)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory, tmp_path / "keeper.pt", urdf


def test_frozen_actors_are_exact_and_private_training_state_stays_local(frozen, monkeypatch):
    directory, out, urdf = frozen
    _, actors, meta = load_skill_actors(directory, fingerprint=True)
    export(directory, out, urdf)
    with pytest.raises(FileExistsError):
        export(directory, out, urdf)
    # The replay loader may use neither the source files nor the reference.
    urdf.unlink()
    directory.rename(directory.with_name("moved"))
    monkeypatch.setattr("shoumen.learning.keeper_motion.keeper_reference", lambda: pytest.fail("read prior"))
    payload = torch.load(out, weights_only=True)
    assert set(payload) == {"identity", "actors", "low_level_sha256"}
    hashes = {name: meta[name]["sha256"] for name in SKILLS}
    replay = load_replay(out, low_level_sha256=hashes)
    x = torch.randn(9, 438)
    for skill, (name, actor, frozen_actor) in enumerate(zip(SKILLS, actors, replay._actors, strict=True), 1):
        assert set(payload["actors"][name]) == set(actor.state_dict())
        assert not frozen_actor.training and not any(p.requires_grad for p in frozen_actor.parameters())
        torch.testing.assert_close(actor(x), frozen_actor(x), rtol=0, atol=0)
        replay.reset(0., q=STANDING, rpy=[0., 0., 0.])
        step = replay.control(.02, q=STANDING, rpy=[0., 0., 0.], request=[skill] + [0.] * 13)
        assert step.skill == skill and step.target.isfinite().all()
    with pytest.raises(ValueError, match="fingerprints"):
        load_replay(out, low_level_sha256=hashes | {"dive": "b" * 64})
    payload["identity"]["control_hz"] = 30
    torch.save(payload, out)
    with pytest.raises(ValueError, match="interface"):
        load_replay(out)
    payload["identity"]["control_hz"] = 50
    payload["actors"]["jump"]["1.bias"][0] = float("nan")
    torch.save(payload, out)
    with pytest.raises(ValueError, match="jump Actor parameter"):
        load_replay(out)


def test_source_must_match_controller_and_joint_limits(frozen):
    directory, out, urdf = frozen
    original = urdf.read_text()
    urdf.write_text("<robot/>")
    with pytest.raises(ValueError, match="joint limits"):
        export(directory, out, urdf)
    urdf.write_text(original)
    path = directory / "dive.pt"
    payload = torch.load(path, weights_only=True)
    payload["infos"]["imitation_controller_sha256"] = "0" * 64
    torch.save(payload, path)
    with pytest.raises(ValueError, match="fingerprints"):
        export(directory, out, urdf)
    assert not out.exists()
