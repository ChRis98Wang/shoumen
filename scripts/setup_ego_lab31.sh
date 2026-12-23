#!/usr/bin/env bash
# Keep the source checkout next to the venv. The official lock installs editable packages.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
venv="$root/.runtime/isaaclab-3.1"
repo=https://github.com/isaac-sim/IsaacLab.git
release=ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278
dry_run=0
usage() {
    cat <<'HELP'
Usage: bash scripts/setup_ego_lab31.sh [--dry-run] [--venv PATH] [--source LOCAL_GIT_REPO]
Creates a Python 3.12 environment with Isaac Lab v3.1.0, standalone URDF
importers, Newton XPBD and the official CUDA 13.0 PyTorch wheels. No Kit.
Default PATH is .runtime/isaaclab-3.1. Keep PATH.src beside it.
--source clones a local checkout containing tag v3.1.0 without editing it.
HELP
}
while (( $# )); do
    case "$1" in
        --dry-run) dry_run=1; shift ;;
        --venv) venv="${2:?--venv needs a new directory}"; shift 2 ;;
        --source) repo="$(cd -- "${2:?--source needs a local Git checkout}" && pwd -P)"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
[[ "$venv" = /* ]] || venv="$PWD/$venv"
venv="${venv%/}"
src="$venv.src"
for dst in "$venv" "$src"; do
    if [[ -z "$dst" || -e "$dst" || -L "$dst" ]]; then
        echo "Choose a fresh --venv. Refusing to overwrite $dst" >&2
        exit 2
    fi
done
clone=(git clone --branch v3.1.0 --depth 1 --single-branch --no-local -- "$repo" "$src")
# The upstream uv.lock pins Torch 2.11 + cu130, Newton 1.9 and Warp 1.20.1.
# Its overrides keep the standalone importer's USD libraries on the same ABI.
sync=(uv sync --frozen --no-dev --python 3.12 --extra importers)
if (( dry_run )); then
    printf 'Isaac Lab 3.1.0 at %s | Newton XPBD | torch 2.11.0+cu130 | no Kit\n' "$release"
    printf '%q ' "${clone[@]}"
    printf '\ncd %q\nUV_PROJECT_ENVIRONMENT=%q ' "$src" "$venv"
    printf '%q ' "${sync[@]}"
    printf '\nPython: %s/bin/python\n' "$venv"
    exit 0
fi

command -v uv >/dev/null || { echo 'Install uv first.' >&2; exit 1; }
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX UV_SYSTEM_PYTHON UV_PROJECT UV_PROJECT_ENVIRONMENT \
      UV_TARGET UV_PREFIX UV_CLEAR UV_PYTHON UV_ACTIVE UV_TORCH_BACKEND UV_EXTRA UV_ALL_EXTRAS
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
mkdir -p -- "$(dirname -- "$venv")"
"${clone[@]}"
cd -- "$src"
if [[ "$(git rev-parse HEAD)" != "$release" || "$(<VERSION)" != 3.1.0 ]]; then
    echo 'The source does not match the pinned Isaac Lab v3.1.0 release.' >&2
    exit 1
fi
UV_PROJECT_ENVIRONMENT="$venv" "${sync[@]}"
"$venv/bin/python" -I - <<'PY'
from importlib.metadata import version
import sys

if sys.version_info[:2] != (3, 12):
    raise SystemExit("Expected Python 3.12")
# Source distributions use individual package versions, not the Lab release number.
for name, expected in {"isaaclab": "52.2.1", "isaaclab-newton": "21.1.2", "newton": "1.9.0",
                       "warp-lang": "1.20.1", "torch": "2.11.0+cu130", "usd-exchange": "3.0.1",
                       "mujoco": "4.1.0", "mujoco-core": "4.1.0", "mujoco-studio": "4.1.0"}.items():
    if version(name) != expected:
        raise SystemExit(f"Expected {name} {expected}, got {version(name)}")
from isaaclab.utils.version import standalone_importers_available
from isaaclab_newton.physics import XPBDSolverCfg
import mujoco._specs
from isaaclab_newton.assets.articulation import Articulation

if not standalone_importers_available() or XPBDSolverCfg().solver_type != "xpbd":
    raise SystemExit("Missing standalone URDF importer or Newton XPBD")
print(f"Isaac Lab 3.1 package check passed. Python: {sys.executable}")
PY
