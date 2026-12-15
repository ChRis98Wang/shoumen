#!/usr/bin/env bash
# One T1 Planner run. The frozen trio and sensor-only Planner directories are read-only inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
export WARP_CACHE_PATH=${WARP_CACHE_PATH:-"$PWD/.runtime/warp"}
py=${KIT_PY:-.runtime/isaaclab-3.0-kit/bin/python}
low=${LOW_LEVEL_DIR:-runs/leg50_kd1/paper_newton_gpu4096_grip_v2/milestones/update_0013910}
out=${OUT:-runs/planner/paper_ball_grip_v2_u13910}
cmd=${1:-train}
envs=${NUM_ENVS:-1024}
device=${DEVICE:-cuda:0}
if [[ ! -x "$py" ]]; then
  echo "Set KIT_PY to the Isaac Lab 3.0 Python executable." >&2
  exit 2
fi
for f in sidestep.pt dive.pt jump.pt manifest.json; do
  if [[ ! -s "$low/$f" ]]; then
    echo "Missing $low/$f. Set LOW_LEVEL_DIR to a frozen Grip milestone." >&2
    exit 2
  fi
done
common=(--vision-mode privileged-ball --planner-reward paper --low-level-dir "$low" --headless --seed "${SEED:-1044}")
case "$cmd" in
  train|resume)
    options=(--device "$device" --num-envs "$envs" --out-dir "$out" --rollout-steps 32
             --ppo-samples "${PPO_SAMPLES:-10000000}" --save-every 25)
    if [[ "$cmd" == resume ]]; then
      options+=(--resume "$out/latest.pt")
    elif [[ -e "$out/latest.pt" || -e "$out/run.json" ]]; then
      echo "Run already exists. Use bash scripts/train_paper_planner.sh resume or set a new OUT." >&2
      exit 2
    fi
    ;;
  smoke)
    export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
    options=(--device cpu --usd-cache "${USD_CACHE:-.cache/isaaclab-newton-kit-t1-usd}"
             --num-envs 4 --rollout-steps 10 --updates 1
             --out-dir "runs/planner/smoke_paper_ball_$(date +%Y%m%d_%H%M%S)_$$")
    ;;
  eval)
    exec "$py" -u scripts/eval_planner.py --checkpoint "$out/latest.pt" --low-level-dir "$low" \
      --device "$device" --num-envs 200 --seed "${EVAL_SEED:-482901}"
    ;;
  *) echo "Usage: bash scripts/train_paper_planner.sh [train|resume|smoke|eval]" >&2; exit 2 ;;
esac
exec "$py" -u scripts/planner.py train "${common[@]}" "${options[@]}"
