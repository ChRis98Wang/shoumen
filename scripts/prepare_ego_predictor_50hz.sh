#!/usr/bin/env bash
# Use the same Kit interpreter as the low-level 50 Hz training script.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
kit="${SHOUMEN_ISAACSIM_PYTHON:-}"
if [[ -z "$kit" ]]; then
    kit="$PWD/.runtime/isaaclab-3.0-kit/bin/python"
    if [[ ! -x "$kit" ]]; then kit="$(command -v python)"; fi
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$kit" -B -u scripts/prepare_ego_predictor_50hz.py "$@"
