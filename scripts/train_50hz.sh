#!/usr/bin/env bash
# Run in the checkout that owns the prior and the local URDF, never a parent run.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
kit="${SHOUMEN_ISAACSIM_PYTHON:-}"
if [[ -z "$kit" ]]; then
    kit="$PWD/.runtime/isaaclab-3.0-kit/bin/python"
    if [[ ! -x "$kit" ]]; then kit="$(command -v python)"; fi
fi
export SHOUMEN_ISAACSIM_PYTHON="$kit"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ "${1:-}" == "--check" ]]; then
    "$kit" -m shoumen.learning.keeper_motion
    exec "$kit" - <<'PY'
from pathlib import Path
import torch
from shoumen.assets.asset import DEFAULT_URDF
from shoumen.learning.reward_profiles import FIFTY_HZ, reward_identity
from shoumen.learning.imitation import KEEPER_V1, imitation_identity
from shoumen.timing import ACTION_STEPS, CONTROL_HZ, EPISODE_STEPS, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL

assert PHYSICS_HZ == CONTROL_HZ * PHYSICS_STEPS_PER_CONTROL == 500
assert CONTROL_HZ == 50 and ACTION_STEPS == 25 and EPISODE_STEPS == 500
print("URDF", Path(DEFAULT_URDF).resolve(strict=True))
print("Profile", reward_identity(FIFTY_HZ))
print("Controller", imitation_identity(KEEPER_V1)["imitation_controller_sha256"])
print("CUDA", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unavailable (training requires CUDA)")
PY
fi
exec "$kit" -u scripts/train_native.py "$@"
