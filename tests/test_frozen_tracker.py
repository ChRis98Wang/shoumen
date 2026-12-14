"""Allow only the reviewed controller transition, only when reading frozen actors."""
import copy

import pytest

from shoumen import evaluate_skills as skills
from shoumen.learning.imitation import VIDEO_V1, imitation_identity, verify_imitation_identity


def checkpoint():
    return {
        **copy.deepcopy(imitation_identity(VIDEO_V1)),
        "imitation_controller_sha256": skills._PRE_TRACKER,
        "trainer": "rsl_rl",
        "reward_profile": "grip_v2",
    }


def test_frozen_pre_tracker_preserves_original_and_runtime_identities():
    runtime = copy.deepcopy(imitation_identity(VIDEO_V1))
    assert runtime["imitation_controller_sha256"] == skills._MANAGER_CONTROLLER
    tracker = dict(checkpoint(), imitation_controller_sha256=skills._TRACKER)
    assert skills._frozen_identity(tracker, "tracker")["imitation_controller_sha256"] == skills._TRACKER
    with pytest.raises(ValueError, match="fingerprints differ"):
        verify_imitation_identity(tracker, runtime, "resume")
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
