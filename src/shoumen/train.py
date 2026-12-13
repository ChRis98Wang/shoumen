"""CUDA training entry point and shared checkpoint utilities."""

import json
import os
from pathlib import Path
import tempfile

import torch

from shoumen.learning.motion import DIVE, JUMP, MOTION_DURATION, SIDESTEP, SKILL_NAMES


OBS_DIM = 436
ACTION_DIM = 12
SKILL_STEPS = round(30 * MOTION_DURATION)
TRAINABLE_SKILLS = (SIDESTEP, DIVE, JUMP)


def _save_checkpoint(path: Path, payload: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        temporary = Path(file.name)
        try:
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _append_metric(path: Path, row: dict) -> None:
    encoded = json.dumps(row, sort_keys=True, allow_nan=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _reconcile_metrics(path: Path, checkpoint: dict) -> None:
    if path.exists():
        with path.open("r+b") as stream:
            last = None
            for line in iter(stream.readline, b""):
                if not line.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(line))
                    break
                row = json.loads(line)
                if (row["skill_id"], row["seed"]) != (checkpoint["skill_id"], checkpoint["seed"]):
                    raise ValueError(f"{path} belongs to a different training run")
                if last is not None and row["updates"] != last["updates"] + 1:
                    raise ValueError(f"Nonconsecutive updates in {path}")
                last = row
        if last is not None:
            if last["updates"] > checkpoint["updates"]:
                raise ValueError(f"Metrics at {path} are ahead of the checkpoint")
            if last["updates"] == checkpoint["updates"]:
                if last != checkpoint["last_metric"]:
                    raise ValueError(f"Latest metrics at {path} differ from the checkpoint")
                return
            if last["updates"] < checkpoint["updates"] - 1:
                raise ValueError(f"Multiple updates are missing from {path}")
    # A crash after the checkpoint rename can leave just this last row unwritten.
    _append_metric(path, checkpoint["last_metric"])


def main(argv=None):
    from shoumen.rsl_cli import main as rsl_main

    return rsl_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
