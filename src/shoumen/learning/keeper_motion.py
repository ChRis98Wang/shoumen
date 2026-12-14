"""Build the Grip V2 reference once, without exposing clip data to either policy."""

from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import NamedTuple
from zipfile import BadZipFile, ZipFile

import numpy as np

from shoumen.assets.t1_joints import LEG_JOINTS, STANDING
from shoumen.learning.bezier_reward import ACTION_STEPS, KEY_STEPS
from shoumen.learning.motion import DIVE, JUMP, LEG_POSITION_LIMITS, SIDESTEP, SKILL_NAMES


ARCHIVE = Path(__file__).resolve().parents[3] / "T1_Keeper_Motions.zip"
PORTABLE = Path("incoming/keeper_v1.npz")
_CLIPS = ((SIDESTEP, "left"), (SIDESTEP, "right"), (DIVE, "left"), (DIVE, "right"), (JUMP, "center"))
_SHAPE = (len(SKILL_NAMES), 2, ACTION_STEPS + 1, 16)


class KeeperReference(NamedTuple):
    table: np.ndarray
    fingerprint: str
    source_sha256: str
    events: dict[str, tuple[int, int, int]]


def _resample(q, xyz, rpy, intercept, step):
    """Align source interception exactly and preserve the preparation/recovery order."""
    n = len(q)
    if q.shape != (n, 12) or xyz.shape != (n, 3) or rpy.shape != (n, 3):
        raise ValueError("Expected synchronized leg angles, base XYZ and base RPY")
    if not 0 < intercept < n - 1:
        raise ValueError("Expected a single interior interception frame")
    angles = np.unwrap(rpy, axis=0)
    poses = np.column_stack((q, xyz[:, 2] - xyz[0, 2], angles - angles[0]))
    if not np.isfinite(poses).all() or not np.isfinite(xyz).all():
        raise ValueError("Non-finite motion sample")
    low, high = LEG_POSITION_LIMITS.T
    if np.any(q < low - 1e-5) or np.any(q > high + 1e-5):
        raise ValueError("T1 joint limit exceeded. Check names, angle units and ordering")
    # Trim only the static lead-in/out and keep the onset and landing samples.
    moving = np.flatnonzero(np.max(np.abs(np.diff(poses, axis=0)), axis=1) > 1e-6)
    if not moving.size:
        raise ValueError("Empty motion")
    start, end = min(moving[0], intercept - 1), max(moving[-1] + 1, intercept + 1)
    frames = np.interp(np.arange(ACTION_STEPS + 1), [0, step, ACTION_STEPS], [start, intercept, end])
    return np.stack([np.interp(frames, np.arange(n), col) for col in poses.T], axis=1)


def _reference(source_sha256, table, events):
    table.setflags(write=False)
    fingerprint = sha256(bytes.fromhex(source_sha256) + table.tobytes()).hexdigest()
    return KeeperReference(table, fingerprint, source_sha256, events)


def _assemble(source_sha256, clips):
    table = np.zeros(_SHAPE, dtype="<f4")
    table[:, :, :, :12] = STANDING
    events = {}
    for skill, side in _CLIPS:
        q, xyz, rpy, index = clips[skill, side]
        step = KEY_STEPS[skill]
        table[skill, int(side == "right")] = _resample(q, xyz, rpy, index, step)
        events[f"{SKILL_NAMES[skill]}_{side}"] = (len(q), int(index), step)
    table[JUMP, 1] = table[JUMP, 0]
    return _reference(source_sha256, table, events)


def _clip_name(filename):
    name = Path(filename).stem.casefold()
    if "jump" in name:
        return JUMP, "center"
    skill = SIDESTEP if "sidestep" in name else DIVE if "dive" in name else None
    if skill is None:
        return None
    for side in ("left", "right"):
        if side in name:
            return skill, side
    raise ValueError(f"Missing side for {name}")


def _angles(quat):
    if quat.ndim != 2 or quat.shape[1] != 4:
        raise ValueError("Expected quaternions with four components per frame")
    norm = np.linalg.norm(quat, axis=1, keepdims=True)
    if not np.allclose(norm, 1, atol=1e-3):
        raise ValueError("Expected unit quaternions")
    w, x, y, z = (quat / norm).T
    return np.column_stack((
        np.arctan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
        np.arcsin(np.clip(2 * (w*y - z*x), -1, 1)),
        np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)),
    ))


def _read_clip(data):
    def pick(*names):
        for name in names:
            if name in data.files:
                return data[name]
        raise ValueError(f"Missing {names[0]}, found {data.files}")

    names = pick("joint_names", "dof_names").astype(str).tolist()
    if len(set(names)) != len(names) or not set(LEG_JOINTS).issubset(names):
        raise ValueError(f"Missing or repeated T1 leg joints: {names}")
    joints = pick("q", "joint_pos", "joint_positions", "q_rad")
    if joints.ndim != 2 or joints.shape[1] != len(names):
        raise ValueError("Expected one angle per joint per frame")
    q = joints[:, [names.index(name) for name in LEG_JOINTS]]
    xyz = pick("base_xyz", "base_pos", "root_pos", "base_pos_m", "base_xyz_m")
    if "base_quat_wxyz" in data.files:
        rpy = _angles(data["base_quat_wxyz"])
    elif "base_quat_xyzw" in data.files:
        rpy = _angles(data["base_quat_xyzw"][:, [3, 0, 1, 2]])
    else:
        rpy = pick("base_rpy", "base_rpy_rad", "root_rpy")
    time = pick("time", "time_s", "t", "t_s")
    if time.shape != (len(q),) or not np.allclose(np.diff(time), 0.005, atol=1e-6):
        raise ValueError("Expected a 200 Hz motion clip")
    if "intercept_time_s" in data.files:
        stamp = data["intercept_time_s"].item()
        if not time[0] < stamp < time[-1]:
            raise ValueError("Invalid interception timestamp")
        index = np.argmin(abs(time - stamp))
    else:
        ball = pick("ball_pos", "ball_xyz", "ball_pos_m", "ball_xyz_m")
        feet = pick("foot_pos", "feet_pos", "feet_xyz", "foot_pos_m", "foot_xyz_m")
        if ball.shape != xyz.shape or feet.shape != (len(q), 4, 3):
            raise ValueError("Ball and foot data must share the pose time axis")
        # Only offline source clips use ball geometry. Never keep it in the table.
        distance = np.linalg.norm(feet[:, :2] - ball[:, None], axis=-1)
        if not np.isfinite(distance).any():
            raise ValueError("No simultaneous ball and front-foot positions")
        index = np.where(np.isfinite(distance), distance, np.inf).min(axis=1).argmin()
    return q, xyz, rpy, index


def read_keeper_archive(path):
    return _archive(Path(path).read_bytes())


@lru_cache(maxsize=1)
def _archive(raw):
    """Cache conversion by actual bytes so replacing a ZIP at the same path takes effect."""
    clips = {}
    try:
        with ZipFile(BytesIO(raw)) as z:
            for f in z.infolist():
                if not f.filename.lower().endswith(".npz") or f.filename.startswith("__MACOSX/"):
                    continue
                key = _clip_name(f.filename)
                if key is None:
                    continue
                if key in clips:
                    raise ValueError(f"Duplicate clip {key}")
                try:
                    with np.load(BytesIO(z.read(f)), allow_pickle=False) as data:
                        clips[key] = _read_clip(data)
                except (TypeError, ValueError, IndexError) as exc:
                    raise ValueError(f"{f.filename}: {exc}") from exc
    except BadZipFile as exc:
        raise ValueError("Invalid Keeper ZIP or embedded NPZ") from exc
    if len(clips) != len(_CLIPS):
        raise ValueError(f"Expected both sidesteps, both dives and one jump, got {list(clips)}")
    return _assemble(sha256(raw).hexdigest(), clips)


def _read_portable(path):
    """Read only the compact pose representation. Never deserialize Python objects."""
    try:
        with np.load(path, allow_pickle=False) as data:
            if sorted(data.files) != ["events", "fingerprint", "source_sha256", "table"]:
                raise ValueError("Unexpected Keeper table fields")
            table, rows = data["table"], data["events"]
            source, expected = data["source_sha256"].item(), data["fingerprint"].item()
    except (BadZipFile, TypeError, ValueError, KeyError, EOFError) as exc:
        raise ValueError(f"Invalid Keeper table at {path}: {exc}") from exc
    if (table.shape != _SHAPE or table.dtype != np.dtype("<f4") or not np.isfinite(table).all()
            or rows.shape != (len(_CLIPS), 3) or rows.dtype.kind not in "iu"
            or not isinstance(source, str) or len(source) != 64 or len(bytes.fromhex(source)) != 32):
        raise ValueError("Invalid Keeper table dimensions, dtype or source")
    events = {}
    for (skill, side), row in zip(_CLIPS, rows, strict=True):
        n, index, step = map(int, row)
        if step != KEY_STEPS[skill] or not 0 < index < n - 1:
            raise ValueError("Keeper interception window differs")
        events[f"{SKILL_NAMES[skill]}_{side}"] = (n, index, step)
    ref = _reference(source, table, events)
    if ref.fingerprint != expected:
        raise ValueError("Keeper table fingerprint differs")
    return ref


def _installed(root):
    archive, compact = root / ARCHIVE.name, root / PORTABLE
    for path in (archive, compact):
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError(f"Unexpected symbolic link for Keeper source at {path}")
    if not archive.is_file() and not compact.is_file():
        raise FileNotFoundError(f"keeper_v1 requires {archive} or {compact}")
    if not archive.is_file():
        return _read_portable(compact)
    reference = read_keeper_archive(archive)
    if compact.is_file() and _read_portable(compact).fingerprint != reference.fingerprint:
        raise ValueError(f"Conflicting Keeper references at {archive} and {compact}")
    return reference


def portable_reference(root, *, expected=None):
    """Encode only poses and timing for moving a private run between machines."""
    ref = _installed(Path(root))
    if expected is not None and expected != ref.fingerprint:
        raise ValueError("Keeper reference fingerprint differs from checkpoint")
    return encode_reference(ref)


def encode_reference(ref):
    """Use the same compact format for an archive and a verified T1 player export."""
    buffer = BytesIO()
    np.savez_compressed(buffer, table=ref.table, events=np.asarray(list(ref.events.values()), dtype="<i8"),
                        source_sha256=ref.source_sha256, fingerprint=ref.fingerprint)
    return buffer.getvalue()


def keeper_reference():
    return _installed(ARCHIVE.parent)


if __name__ == "__main__":
    try:
        reference = keeper_reference()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    print(f"Source SHA-256 {reference.source_sha256}")
    print(f"Reference SHA-256 {reference.fingerprint}")
    print(f"Table {reference.table.shape}")
    for name, (frames, index, step) in reference.events.items():
        print(f"{name}  frames={frames}  source_index={index}  interception_step={step}")
