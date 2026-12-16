"""Build the 50 Hz T1 prior from the original 200 Hz player or a verified legacy table."""

import argparse
from base64 import b64decode
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shoumen.learning.keeper_motion import (
    ARCHIVE, PORTABLE, LegacyKeeperTable, _angles, _assemble, _clip_name, _read_portable,
    convert_30hz, encode_reference,
)


def _leg_columns(joints):
    """Check the four chains and the encoder ordering before dropping the rear wheels."""
    if len(joints) != 16:
        raise ValueError("Expected four T1 leg chains")
    columns = []
    for leg, offset in enumerate((7, 10, 13, 17)):
        base = leg * 4
        x, y = joints[base][1][:2]
        if x * (1 if leg < 2 else -1) <= 0 or y * (1 if leg % 2 == 0 else -1) <= 0:
            raise ValueError("Expected FL, FR, RL, RR order")
        for j in range(4):
            parent, _, axis, column = joints[base + j]
            expected = offset + j if j < 3 or leg >= 2 else -1
            if parent != (base + j if j else 0) or column != expected:
                raise ValueError("Incompatible T1 qpos layout")
            if j < 3:
                if axis != ([1, 0, 0] if j == 0 else [0, 1, 0]):
                    raise ValueError("Expected hip roll, hip pitch and knee axes")
                columns.append(column)
    return columns


def read_player(path):
    raw = Path(path).read_bytes()
    prefix = "const model="
    declarations = [line for line in raw.decode("utf-8").splitlines() if line.startswith(prefix)]
    if len(declarations) != 1:
        raise ValueError("Expected one static T1 player model")
    model = json.loads(declarations[0][len(prefix):].removesuffix(";"))
    columns = _leg_columns(model["joints"])
    ids = {"jump", "sidestep_left", "sidestep_right", "dive_left", "dive_right"}
    clips = {}
    for take in model["takes"]:
        name = take["id"]
        if name not in ids:
            raise ValueError(f"Unexpected or duplicate clip {name}")
        ids.remove(name)
        if take["dt"] != 0.005 or type(take["n"]) is not int or take["n"] < 3:
            raise ValueError(f"Invalid 200 Hz clip {name}")
        samples = np.frombuffer(b64decode(take["frames"], validate=True), dtype="<f4").reshape(take["n"], 26)
        frame = take["save"] / take["dt"]
        if not math.isfinite(frame) or abs(frame - round(frame)) > 1e-6:
            raise ValueError(f"Off-grid interception time for {name}")
        # 0:21 = base xyz, wxyz and 14 encoders. Discard ball, visibility and contact data.
        clips[_clip_name(name)] = samples[:, columns], samples[:, :3], _angles(samples[:, 3:7]), round(frame)
    if ids:
        raise ValueError(f"Missing clips {sorted(ids)}")
    return _assemble(sha256(raw).hexdigest(), clips)


def install(path, root=ROOT, *, from_30hz=False):
    dest = root / PORTABLE
    archive = root / ARCHIVE.name
    checksum = dest.with_name("keeper.sha256")
    backup = dest.with_name("keeper_30hz.npz")
    if archive.exists() or archive.is_symlink():
        raise ValueError(f"Existing archive at {archive}. Use the archive importer.")
    if dest.parent.is_symlink() or any(file.is_symlink() for file in (dest, checksum, backup)):
        raise ValueError("Unexpected link in Keeper destination")
    if from_30hz and dest.exists() and dest.samefile(path):
        try:
            # A repeated in-place migration must leave the original backup intact.
            return _read_portable(dest)
        except LegacyKeeperTable:
            pass
    ref = convert_30hz(path) if from_30hz else read_player(path)
    dest.parent.mkdir(exist_ok=True)
    migrate = False
    if dest.exists():
        try:
            existing = _read_portable(dest)
        except LegacyKeeperTable:
            existing = _read_portable(dest, legacy=True)
            migrate = existing.source_sha256 == ref.source_sha256
        if not migrate and existing.fingerprint != ref.fingerprint:
            raise ValueError(f"Refusing to replace a different Keeper reference at {dest}")
    if migrate or not dest.exists():
        with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            temp.write_bytes(encode_reference(ref))
            if _read_portable(temp).fingerprint != ref.fingerprint:
                raise ValueError("Keeper conversion did not round trip")
            if migrate:
                if backup.exists():
                    if backup.read_bytes() != dest.read_bytes():
                        raise ValueError(f"Existing backup differs at {backup}")
                else:
                    os.link(dest, backup)
                os.replace(temp, dest)
            else:
                os.link(temp, dest)
        finally:
            temp.unlink(missing_ok=True)
    digest = sha256(dest.read_bytes()).hexdigest()
    with NamedTemporaryFile(mode="w", dir=dest.parent, delete=False) as tmp:
        tmp.write(f"{digest}  {PORTABLE}\n")
    os.replace(tmp.name, checksum)
    return ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to T1_Keeper_Player.html or, with --from-30hz, keeper_v1.npz")
    parser.add_argument("--from-30hz", action="store_true",
                        help="Use only if original data is unavailable. Save an in-place backup as keeper_30hz.npz")
    args = parser.parse_args()
    try:
        reference = install(args.source, from_30hz=args.from_30hz)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{ROOT / PORTABLE}  {reference.fingerprint}")
