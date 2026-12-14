"""Import the five 200 Hz clips in a T1 keeper player without running any JavaScript."""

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
    ARCHIVE, PORTABLE, _angles, _assemble, _clip_name, _read_portable, encode_reference,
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


def install(path, root=ROOT):
    dest = root / PORTABLE
    archive = root / ARCHIVE.name
    if archive.exists() or archive.is_symlink():
        raise ValueError(f"Existing archive at {archive}. Use the archive importer.")
    if dest.parent.is_symlink() or dest.is_symlink():
        raise ValueError("Unexpected link in Keeper destination")
    ref = read_player(path)
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        if _read_portable(dest).fingerprint != ref.fingerprint:
            raise ValueError(f"Refusing to replace a different Keeper reference at {dest}")
    else:
        with NamedTemporaryFile(dir=dest.parent) as tmp:
            tmp.write(encode_reference(ref))
            tmp.flush()
            if _read_portable(tmp.name).fingerprint != ref.fingerprint:
                raise ValueError("Keeper conversion did not round trip")
            os.link(tmp.name, dest)
    return ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player", type=Path)
    try:
        reference = install(parser.parse_args().player)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{ROOT / PORTABLE}  {reference.fingerprint}")
