"""Runtime identity and metadata for low-level imitation references."""

from functools import lru_cache
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import re


LEGACY = "legacy"
VIDEO_V1 = "video_v1"
IMITATION_MODES = (LEGACY, VIDEO_V1)
FINGERPRINT_FIELDS = ("imitation_reference_sha256", "imitation_reward_sha256", "imitation_controller_sha256")
VIDEO_ACTION_SCALE_RAD = (0.42, 1.50, 1.35) * 2 + (0.66, 1.50, 1.35) * 2


def validate_imitation_mode(mode):
    if mode not in IMITATION_MODES:
        raise ValueError(f"Unknown imitation mode {mode!r}; choose {' or '.join(IMITATION_MODES)}")
    return mode


def imitation_mode_from(metadata):
    return validate_imitation_mode(metadata.get("imitation_mode", LEGACY))


def saved_imitation_identity(metadata):
    mode = imitation_mode_from(metadata)
    if mode == LEGACY:
        if any(field in metadata for field in (*FINGERPRINT_FIELDS, "imitation_action_scale_rad")):
            raise ValueError("Legacy imitation metadata contains video fingerprints")
        return {}
    identity = {"imitation_mode": mode}
    for field in FINGERPRINT_FIELDS:
        digest = metadata.get(field)
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"Missing or invalid {field} for {mode}")
        identity[field] = digest
    scales = metadata.get("imitation_action_scale_rad")
    if (not isinstance(scales, list) or len(scales) != 12
            or any(type(scale) not in (float, int) or not math.isfinite(scale) or scale <= 0 for scale in scales)):
        raise ValueError(f"Missing or invalid imitation_action_scale_rad for {mode}")
    identity["imitation_action_scale_rad"] = scales
    return identity


@lru_cache(maxsize=len(IMITATION_MODES))
def imitation_identity(mode):
    """Keep unlabeled runs byte-compatible and fingerprint every video run."""
    if validate_imitation_mode(mode) == LEGACY:
        return {}
    from shoumen.learning import rewards
    from shoumen.learning.motion import _CURVE_SCALE, curve_offsets
    from shoumen.learning.video_motion import REFERENCE_FINGERPRINT

    with Path(rewards.__file__).open("rb") as stream:
        reward_digest = file_digest(stream, "sha256").hexdigest()
    controller_params = {
        "action_scale_rad": VIDEO_ACTION_SCALE_RAD,
        "curve_offsets_m": curve_offsets(mode),
        "curve_scale_m": _CURVE_SCALE,
    }
    controller_digest = sha256(json.dumps(controller_params, sort_keys=True).encode())
    sim = Path(__file__).resolve().parents[1] / "sim"
    for filename in ("gpu_task.py", "low_level.py"):
        controller_digest.update((sim / filename).read_bytes())
    return {
        "imitation_mode": mode,
        "imitation_reference_sha256": REFERENCE_FINGERPRINT,
        "imitation_reward_sha256": reward_digest,
        "imitation_controller_sha256": controller_digest.hexdigest(),
        "imitation_action_scale_rad": list(VIDEO_ACTION_SCALE_RAD),
    }


def verify_imitation_identity(saved, expected, location):
    if saved_imitation_identity(saved) != expected:
        raise ValueError(f"Imitation mode or fingerprints differ at {location} "
                         f"(saved {imitation_mode_from(saved)}, requested {imitation_mode_from(expected)})")
