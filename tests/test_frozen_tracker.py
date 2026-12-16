"""A frozen policy must match the 50 Hz controller, prior, scales and reward."""

from copy import deepcopy

import pytest

from shoumen import evaluate_skills as skills
from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1, imitation_identity
from shoumen.learning.reward_profiles import FIFTY_HZ, reward_identity


@pytest.fixture
def keeper(monkeypatch):
    # No private trajectory files are needed for the fingerprint checks.
    runtime = dict(imitation_identity(VIDEO_V1), imitation_mode=KEEPER_V1, imitation_reference_sha256="e" * 64)
    monkeypatch.setattr(skills, "imitation_identity", lambda mode: runtime)
    return dict(runtime, trainer="rsl_rl", **reward_identity(FIFTY_HZ))


def test_frozen_keeper_preserves_original_and_runtime_identities(keeper):
    before = deepcopy(keeper)
    assert skills._frozen_identity(keeper, "keeper") == skills.imitation_identity(KEEPER_V1)
    assert keeper == before


@pytest.mark.parametrize("key,value", [
    ("imitation_controller_sha256", "b54304183b15b3ff074c13905535a35a87c2707153c87b6ae15fad3f3d89100c"),
    ("imitation_controller_sha256", "9173a506ee2adb9524810eafb677c845e8256419de377ecc32657d9c16741bef"),
    ("imitation_reference_sha256", "b" * 64),
    ("imitation_reward_sha256", "c" * 64),
    ("imitation_action_scale_rad", [1.0] * 12),
])
def test_frozen_keeper_rejects_changed_reference_or_control(keeper, key, value):
    with pytest.raises(ValueError, match="fingerprints differ"):
        skills._frozen_identity(dict(keeper, **{key: value}), "bad")


@pytest.mark.parametrize("profile", ["paper_v1", "grip_v1", "grip_v2"])
def test_keeper_rejects_old_training_profiles(keeper, profile):
    with pytest.raises(ValueError, match="reward profile"):
        skills._frozen_identity(dict(keeper, reward_profile=profile), "old")


def test_fifty_hz_rejects_other_priors(keeper):
    with pytest.raises(ValueError, match="reward profile"):
        skills._frozen_identity(dict(keeper, imitation_mode=VIDEO_V1), "video")


def test_non_grip_diagnostic_rejects_keeper_checkpoints(monkeypatch, tmp_path):
    from scripts import diagnose_reference

    (tmp_path / "sidestep.pt").touch()
    monkeypatch.setattr(diagnose_reference, "load_policy", lambda *_: (None, {"reward_profile": FIFTY_HZ}))
    with pytest.raises(ValueError, match="shoumen.evaluate_skills"):
        diagnose_reference.evaluate_skill(
            1, seed=0, trials=1, urdf=None, randomize=False, pilot=tmp_path, development=tmp_path,
        )
