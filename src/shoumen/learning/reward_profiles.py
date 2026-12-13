"""Training reward identity carried by checkpoints and evaluation reports."""

from hashlib import file_digest, sha256
from pathlib import Path
import re


PAPER_V1 = "paper_v1"
BEZIER_V2 = "bezier_v2"
GRIP_V1 = "grip_v1"
GRIP_V2 = "grip_v2"
GRIP_PROFILES = (GRIP_V1, GRIP_V2)
REWARD_PROFILES = (PAPER_V1, BEZIER_V2, *GRIP_PROFILES)
MIGRATION_PARENTS = {BEZIER_V2: PAPER_V1, GRIP_V2: GRIP_V1}


def reward_profile_from(metadata):
    profile = metadata.get("reward_profile", PAPER_V1)
    if profile not in REWARD_PROFILES:
        raise ValueError(f"Unknown reward profile {profile!r}; choose {' or '.join(REWARD_PROFILES)}")
    return profile


def reward_file_digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def saved_reward_identity(metadata):
    profile = reward_profile_from(metadata)
    if profile == PAPER_V1:
        if any(key in metadata for key in ("reward_profile_sha256", "reward_migration")):
            raise ValueError("Paper reward metadata contains a reward migration fingerprint")
        return {}
    digest = metadata.get("reward_profile_sha256")
    migration = metadata.get("reward_migration")
    if profile == GRIP_V1:
        if not _is_sha256(digest) or "reward_migration" in metadata:
            raise ValueError(f"Missing or invalid reward profile fingerprint for {profile}")
        return {"reward_profile": profile, "reward_profile_sha256": digest}
    if not _is_sha256(digest) or not isinstance(migration, dict):
        raise ValueError(f"Missing or invalid reward profile fingerprint or provenance for {profile}")
    hashes = migration.get("checkpoint_sha256")
    if (migration.get("reward_profile") != MIGRATION_PARENTS[profile] or not isinstance(migration.get("source"), str)
            or not migration["source"] or type(migration.get("updates")) is not int or migration["updates"] < 1
            or not _is_sha256(migration.get("reward_profile_sha256"))
            or not _is_sha256(migration.get("manifest_sha256")) or not isinstance(hashes, dict)
            or not hashes or any(not _is_sha256(value) for value in hashes.values())):
        raise ValueError(f"Invalid parent reward profile provenance for {profile}")
    return {"reward_profile": profile, "reward_profile_sha256": digest, "reward_migration": migration}


def reward_identity(profile, migration=None):
    if reward_profile_from({"reward_profile": profile}) == PAPER_V1:
        return {}
    learning = Path(__file__).parent
    if profile in GRIP_PROFILES:
        digest = sha256()
        sim = learning.parent / "sim"
        paths = [learning / "bezier_reward.py", learning / "front_pair.py", sim / "grip_task.py"]
        if profile == GRIP_V2:
            paths.extend([learning / "grip_v2.py", sim / "grip_v2.py"])
        for path in paths:
            digest.update(bytes.fromhex(reward_file_digest(path)))
        metadata = {"reward_profile": profile, "reward_profile_sha256": digest.hexdigest()}
        if profile == GRIP_V2:
            metadata["reward_migration"] = migration
        return saved_reward_identity(metadata)
    return saved_reward_identity({
        "reward_profile": profile,
        "reward_profile_sha256": reward_file_digest(Path(__file__).with_name("bezier_reward.py")),
        "reward_migration": migration,
    })


def policy_observation_dim(metadata):
    from shoumen.learning.front_pair import GAP_OBS_DIM, LEGACY_OBS_DIM

    return GAP_OBS_DIM if reward_profile_from(metadata) in GRIP_PROFILES else LEGACY_OBS_DIM


def verify_reward_identity(saved, expected, location):
    if saved_reward_identity(saved) != expected:
        raise ValueError(f"Reward profile, fingerprint or migration differs at {location} "
                         f"(saved {reward_profile_from(saved)}, requested {reward_profile_from(expected)})")


def reward_provenance(metadata):
    """Describe the reward of a frozen policy, including unlabeled video runs."""
    return saved_reward_identity(metadata) or {
        "reward_profile": PAPER_V1,
        "reward_profile_sha256": metadata.get("imitation_reward_sha256"),
    }
