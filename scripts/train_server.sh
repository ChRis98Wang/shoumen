#!/usr/bin/env bash
# Run the three controllers to their paper budget, then evaluate the frozen set.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root="$PWD"
kit="${SHOUMEN_ISAACSIM_PYTHON:-$root/.runtime/isaaclab-3.0-kit/bin/python}"
eval_python="${SHOUMEN_EVAL_PYTHON:-$kit}"
asset="${SHOUMEN_T1_URDF:-$root/.cache/assets/primebot-t1-urdf/urdf/T1-V2.urdf}"
run="$(realpath -m -- "${1:-runs/leg50_kd1/paper_newton_gpu4096}")"
snapshot="${SHOUMEN_RESUME_FROM:-$root/incoming/checkpoint}"
export SHOUMEN_ISAACSIM_PYTHON="$kit"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ! -x "$kit" || ! -x "$eval_python" || ! -r "$asset" || $# -gt 1 ]]; then
    echo "Usage: bash scripts/train_server.sh [output_dir]. Check Python and the T1 asset with SERVER_REPRODUCTION.md." >&2
    exit 2
fi
mkdir -p -- "$(dirname -- "$run")"
exec 9>"$run.server.lock"
flock -n 9 || { echo "A server workflow is already running for $run" >&2; exit 1; }

if [[ -f "$run/run.json" ]]; then
    start=()
elif [[ -f "$snapshot/manifest.json" ]]; then
    start=(--resume-from "$snapshot")
elif [[ -e "$snapshot" || -n "${SHOUMEN_RESUME_FROM:-}" ]]; then
    echo "Missing manifest.json in $snapshot" >&2
    exit 2
else
    start=(--from-scratch --seed 42)
fi
echo "Output: $run"
command=("$kit" -u scripts/train_native.py --physics newton --headless --device cuda:0 --skill all
         --num-envs 4096 --horizon 24 --urdf "$asset" --milestone-base 0 --milestone-every 250
         --steps-per-skill 1000000000 --output "$run" "${start[@]}")

final_milestone() {
    "$eval_python" - "$run/progress.json" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.is_file():
    sys.exit(0)
p = json.loads(path.read_text())
if not p.get("complete"):
    sys.exit(0)
skills = p["skills"]
if (p.get("steps_per_skill") != 1_000_000_000 or set(skills) != {"sidestep", "dive", "jump"}
        or any(s["sample_steps"] < 1_000_000_000 for s in skills.values())):
    sys.exit("The committed checkpoint does not cover the three paper budgets.")
print(p["final_milestone"])
PY
}
final_rel="$(final_milestone)"
if [[ -z "$final_rel" ]]; then
    printf '%q ' "${command[@]}" >> "$run.launch-command"
    printf '\n' >> "$run.launch-command"
    "${command[@]}"
    final_rel="$(final_milestone)"
    if [[ -z "$final_rel" ]]; then
        echo "Stopped before the budget. Rerun the same command to continue." >&2
        exit 130
    fi
fi
final="$run/$final_rel"
if [[ ! -s "$run/final_evaluation.json" || ! -s "$run/final.sha256" ]] ||
   ! (cd -- "$final" && sha256sum -c --status "$run/final.sha256"); then
    report="$(mktemp -- "$run/.eval-seed2718-XXXXXX")"
    trap 'rm -f -- "$report"' EXIT
    CUDA_VISIBLE_DEVICES='' "$eval_python" -m shoumen.evaluate_skills "$final" --urdf "$asset" \
        --seed 2718 --episodes-per-side 8 --workers 3 --output "$report" > "$run/final_evaluation.log"
    mv -- "$report" "$run/final_evaluation.json"
    trap - EXIT
    (cd -- "$final" && sha256sum manifest.json sidestep.pt dive.pt jump.pt) > "$run/final.sha256"
fi
"$eval_python" - "$run/final_evaluation.json" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
report = json.loads(path.read_text())
for side in report["table"]:
    print(f"{side['skill']} {side['side']}: {side['accepted_episodes']}/{side['episodes']} accepted")
print(f"Evaluation: {path}")
if not report["all_three_randomized_accepted"]:
    sys.exit("Sample budget reached. Low-level motion criteria were not met.")
PY
