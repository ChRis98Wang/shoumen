"""Training reward identity carried by checkpoints and evaluation reports."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
import re

from shoumen.timing import ACTION_STEPS, CONTROL_HZ, KEY_STEPS, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL


PAPER_V1 = "paper_v1"
BEZIER_V2 = "bezier_v2"
GRIP_V1 = "grip_v1"
FIFTY_HZ = "50hz"
# Internal adapters still import GRIP_V2 to select the prepared pair controller.
# No old Grip checkpoint, parent manifest or training phase is part of this profile.
GRIP_V2 = FIFTY_HZ
GRIP_PROFILES = (FIFTY_HZ,)
REWARD_PROFILES = (PAPER_V1, BEZIER_V2, GRIP_V1, FIFTY_HZ)
MIGRATION_PARENTS = {BEZIER_V2: PAPER_V1}

# 50-recovery/2210c98. The legacy decoder is retained behind a profile
# switch. Reproduce its historical source hash without exempting the other
# components from the normal per-file fingerprint checks.
_LEGACY_FRONT_PAIR = "81f0948b642d83ec1134b98102b6a1b53370c390290da84b18297d5e860e6154"
_DUAL_FRONT_PAIR = "15e3ee94b11c6b6a166a0954e54ad48a3e11828846ae7d1ffd4e164866fc914a"
_LEGACY_KEEPER = "3b06a384ab8891252644f5ebdbd140483d8369c5ceb30a661357a6518bf77272"


def clock_identity():
    return dict(physics_hz=PHYSICS_HZ, control_hz=CONTROL_HZ, decimation=PHYSICS_STEPS_PER_CONTROL,
                action_steps=ACTION_STEPS, key_steps=list(KEY_STEPS[1:]))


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
    curve = {}
    if "curve_profile" in metadata or "curve_parent_sha256" in metadata:
        if profile != FIFTY_HZ or metadata.get("curve_profile") != "goal180":
            raise ValueError("Unknown or incompatible Keeper curve profile")
        curve["curve_profile"] = "goal180"
        if "curve_parent_sha256" in metadata:
            hashes = metadata["curve_parent_sha256"]
            if (not isinstance(hashes, dict) or set(hashes) != {"sidestep", "dive", "jump"}
                    or not all(_is_sha256(h) for h in hashes.values())):
                raise ValueError("Expected SHA-256 fingerprints of all three Keeper curve parents")
            curve["curve_parent_sha256"] = hashes.copy()
    if profile == PAPER_V1:
        if any(key in metadata for key in ("reward_profile_sha256", "reward_migration")):
            raise ValueError("Paper reward metadata contains a reward migration fingerprint")
        return {}
    digest = metadata.get("reward_profile_sha256")
    migration = metadata.get("reward_migration")
    if profile == FIFTY_HZ:
        if not _is_sha256(digest) or "reward_migration" in metadata:
            raise ValueError("50hz requires its own reward fingerprint and no parent migration")
        clock = clock_identity()
        if any(metadata.get(k) != value for k, value in clock.items()):
            raise ValueError("Missing or incompatible 500 Hz physics / 50 Hz control metadata")
        return {"reward_profile": profile, "reward_profile_sha256": digest, **clock, **curve}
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


def reward_identity(profile, migration=None, *, curve_profile=None, curve_parent_sha256=None):
    if reward_profile_from({"reward_profile": profile}) == PAPER_V1:
        return {}
    learning = Path(__file__).parent
    if profile in (GRIP_V1, FIFTY_HZ):
        digest = sha256()
        curve = {}
        sim = learning.parent / "sim"
        paths = [learning / "bezier_reward.py", learning / "front_pair.py", sim / "grip_task.py"]
        if profile == FIFTY_HZ:
            from shoumen.learning.goal_curve import CURVE_PROFILE

            if curve_profile is None:
                curve_profile = CURVE_PROFILE
            if curve_profile == "goal180":
                from shoumen.soccer.shooting import BALL, GOAL_HEIGHT, GOAL_WIDTH

                paths.append(learning / "goal_curve.py")
                curve["curve_profile"] = curve_profile
                if curve_parent_sha256 is not None:
                    curve["curve_parent_sha256"] = curve_parent_sha256
                digest.update(json.dumps([curve_profile, GOAL_WIDTH, GOAL_HEIGHT, BALL.radius]).encode())
            elif curve_profile != "legacy" or curve_parent_sha256 is not None:
                raise ValueError("Unexpected Keeper curve profile or parent for this run")
            if migration is not None:
                raise ValueError("50hz starts from scratch without a parent migration")
            paths.extend([learning / "grip_v2.py", sim / "grip_v2.py", learning.parent / "timing.py",
                          learning / "symmetry.py", sim / "drive_window.py",
                          learning.parent / "tasks/goalkeeper_direct/config/t1/native_train_env.py"])
        for path in paths:
            part = reward_file_digest(path)
            if not curve and path.name == "front_pair.py" and part == _DUAL_FRONT_PAIR:
                # Only the reviewed dual decoder is equivalent. Any further
                # edit must change the live fingerprint, even on legacy.
                part = _LEGACY_FRONT_PAIR
            digest.update(bytes.fromhex(part))
        metadata = {"reward_profile": profile, "reward_profile_sha256": digest.hexdigest(), **curve}
        if profile == FIFTY_HZ:
            metadata.update(clock_identity())
        return saved_reward_identity(metadata)
    return saved_reward_identity({
        "reward_profile": profile,
        "reward_profile_sha256": reward_file_digest(Path(__file__).with_name("bezier_reward.py")),
        "reward_migration": migration,
    })


def legacy_curve_reward():
    """Allow only the reviewed 50 Hz generation to cross into goal180."""
    expected = reward_identity(FIFTY_HZ, curve_profile="legacy")
    if expected["reward_profile_sha256"] != _LEGACY_KEEPER:
        raise ValueError("Keeper runtime differs from the reviewed legacy curve parent")
    return expected


def policy_observation_dim(metadata):
    from shoumen.learning.front_pair import GAP_OBS_DIM, LEGACY_OBS_DIM

    return GAP_OBS_DIM if reward_profile_from(metadata) in GRIP_PROFILES else LEGACY_OBS_DIM


def verify_reward_identity(saved, expected, location):
    if saved_reward_identity(saved) != expected:
        raise ValueError(f"Reward profile, fingerprint or migration differs at {location} "
                         f"(saved {reward_profile_from(saved)}, requested {reward_profile_from(expected)})")


def verify_keeper_evaluation(metadata, location):
    """Keep checkpoint provenance intact for a frozen test of the wider commands."""
    expected = reward_identity(FIFTY_HZ, curve_parent_sha256=metadata.get("curve_parent_sha256"))
    if expected.get("curve_profile") == "goal180" and "curve_profile" not in metadata:
        expected = legacy_curve_reward()
    verify_reward_identity(metadata, expected, location)


def reward_provenance(metadata):
    """Describe the reward of a frozen policy, including unlabeled video runs."""
    return saved_reward_identity(metadata) or {
        "reward_profile": PAPER_V1,
        "reward_profile_sha256": metadata.get("imitation_reward_sha256"),
    }
