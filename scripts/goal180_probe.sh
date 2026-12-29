#!/usr/bin/env bash
# Reuse the exact three-skill directory from an existing paired evaluation.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
launch=${1:?Pass the original seed directory baseline_launch.json}
kit=${SHOUMEN_ISAACSIM_PYTHON:-$PWD/.runtime/isaaclab-3.0-kit/bin/python}
if [[ ! -x "$kit" ]]; then
    echo 'Set SHOUMEN_ISAACSIM_PYTHON to the Python used for the original low-level Isaac Lab Kit training.' >&2
    exit 1
fi
export SHOUMEN_ISAACSIM_PYTHON="$kit" SHOUMEN_KEEPER_CURVE=goal180
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
low=$("$kit" -B - "$launch" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys
import torch

launch = json.loads(Path(sys.argv[1]).read_text())
cmd = launch["command"]
directory = Path(cmd[cmd.index("--low-level-dir") + 1]).resolve(strict=True)
planner = Path(cmd[cmd.index("--checkpoint") + 1])
def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()
if digest(planner) != launch["checkpoint_sha256"]:
    raise SystemExit("The Planner changed after evaluation. Use its original frozen snapshot.")
saved = torch.load(planner, weights_only=True, map_location="cpu")
manifest = json.loads((directory / "manifest.json").read_text())
if saved["updates"] != 20000 or manifest["updates"] != 35000 or not manifest.get("soft_landing"):
    raise SystemExit("Expected a 20000 Planner and 35000 soft-landing milestone")
if {k: digest(directory / f"{k}.pt") for k in ("sidestep","dive","jump")} != saved["identity"]["low_level_sha256"]:
    raise SystemExit("Skill files differ from the evaluated Planner")
print(directory)
PY
)
tag="$(date +%Y%m%d-%H%M%S)-$$"
out="$PWD/runs/goal180-probe-$tag"
echo "Source: $low"
echo "Output: $out"
"$kit" -B scripts/check_goal_coverage.py
bash scripts/train_50hz.sh --check
"$kit" -u scripts/eval.py --checkpoint-dir "$low" --num-envs 192 --trials-per-side 128 \
    --seed 482901 --dr-preset deploy-wide-3kg --landing-report --out-dir "$out/eval"
bash scripts/train_50hz.sh --resume-from "$low" --skill all --soft-landing --headless \
    --dr-preset deploy-wide-3kg --num-envs 192 --horizon 40 --total-updates 35002 --output "$out/low"
echo "Review $out/eval/summary.md and $out/low before a longer run."
