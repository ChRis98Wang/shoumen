"""Allow only the reviewed controller transition, only when reading frozen actors."""
import copy

import pytest

from shoumen import evaluate_skills as skills
from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1, imitation_identity, verify_imitation_identity


def checkpoint():
    return {
        **copy.deepcopy(imitation_identity(VIDEO_V1)),
        "imitation_controller_sha256": skills._PRE_TRACKER,
        "trainer": "rsl_rl",
        "reward_profile": "grip_v2",
    }


def test_frozen_pre_tracker_preserves_original_and_runtime_identities():
    runtime = copy.deepcopy(imitation_identity(VIDEO_V1))
    assert runtime["imitation_controller_sha256"] == skills._TRACKER
    old = checkpoint()
    original = copy.deepcopy(old)
    info = skills._frozen_identity(old, "old")
    assert info["imitation_controller_sha256"] == skills._PRE_TRACKER
    assert old == original and imitation_identity(VIDEO_V1) == runtime
    assert skills._frozen_identity(runtime, "new") == runtime
    # No compatibility exception when training, or when a manifest disagrees.
    with pytest.raises(ValueError, match="fingerprints differ"):
        verify_imitation_identity(old, runtime, "resume")


@pytest.mark.parametrize("key,value", [
    ("trainer", "other"),
    ("reward_profile", "paper_v1"),
    ("imitation_controller_sha256", "a" * 64),
    ("imitation_reference_sha256", "b" * 64),
    ("imitation_reward_sha256", "c" * 64),
    ("imitation_action_scale_rad", [1.0] * 12),
])
def test_frozen_pre_tracker_rejects_other_changes(key, value):
    with pytest.raises(ValueError, match="fingerprints differ"):
        skills._frozen_identity(dict(checkpoint(), **{key: value}), "bad")


def test_future_runtime_does_not_inherit_compatibility(monkeypatch):
    future = dict(imitation_identity(VIDEO_V1), imitation_controller_sha256="0" * 64)
    monkeypatch.setattr(skills, "imitation_identity", lambda mode: future)
    with pytest.raises(ValueError, match="fingerprints differ"):
        skills._frozen_identity(checkpoint(), "future")


def test_keeper_never_inherits_video_controller_compatibility(monkeypatch):
    keeper = dict(imitation_identity(VIDEO_V1), imitation_mode=KEEPER_V1, imitation_reference_sha256="e" * 64)
    monkeypatch.setattr(skills, "imitation_identity", lambda mode: keeper)
    old = dict(checkpoint(), imitation_mode=KEEPER_V1, imitation_reference_sha256="e" * 64)
    with pytest.raises(ValueError, match="fingerprints differ"):
        skills._frozen_identity(old, "keeper")
    with pytest.raises(ValueError, match="requires the grip_v2"):
        skills._frozen_identity(dict(keeper, reward_profile="grip_v1"), "keeper")


@pytest.mark.parametrize("profile", ["grip_v1", "grip_v2"])
def test_non_grip_diagnostic_rejects_grip_checkpoints(monkeypatch, tmp_path, profile):
    from scripts import diagnose_reference

    (tmp_path / "sidestep.pt").touch()
    monkeypatch.setattr(diagnose_reference, "load_policy", lambda *_: (None, {"reward_profile": profile}))
    with pytest.raises(ValueError, match="shoumen.evaluate_skills"):
        diagnose_reference.evaluate_skill(
            1, seed=0, trials=1, urdf=None, randomize=False, pilot=tmp_path, development=tmp_path,
        )
