"""Rebuild the exact 12/22 launch state from two privately supplied, hash-pinned snapshots."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

ORIGINS = {
    283: "8e3396aadbeab9e5e7775ca889f9d9cdd38b6bbb6c4838516b2f0286e6c5cf03",
    296: "480b5ef7cb0e57813bc9ac25b0c883f466df9ee7dffd29a04b0dcb816f651fa9",
}


def load_pinned(path, update):
    from shoumen.planner_run import _load_checkpoint

    raw = path.read_bytes()
    if sha256(raw).hexdigest() != ORIGINS[update]:
        raise ValueError(f"Expected the archived #{update} snapshot at {path}")
    saved = _load_checkpoint(BytesIO(raw))
    if saved["updates"] != update:
        raise ValueError(f"Unexpected update in {path}")
    return saved


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("private/ego"))
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    torch.set_num_threads(1)
    base = load_pinned(args.directory / "baseline.pt", 283)
    prior = load_pinned(args.directory / "clock296.pt", 296)
    for key in base["identity"].keys() | prior["identity"].keys():
        if key not in ("num_envs", "rollout_steps") and base["identity"][key] != prior["identity"][key]:
            raise ValueError(f"Incompatible source field {key}")
    # As in the frozen observer, keep chronology and the PPO generator only.
    # This is a launch boundary, not a scored #296 policy.
    seed = dict(
        prior, policy=base["policy"], optimizer=base["optimizer"], last_metric=None, low_level_directory=None
    )
    output = args.directory / "start.pt"
    with output.open("xb") as stream:
        torch.save(seed, stream)
    print(f"{output}: policy+Adam #283, counters+PPO RNG #296")


if __name__ == "__main__":
    main()
