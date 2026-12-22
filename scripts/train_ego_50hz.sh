#!/usr/bin/env bash
# One command on the server. Never write to the supplied Keeper milestone.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
kit="${SHOUMEN_ISAACSIM_PYTHON:-$PWD/.runtime/isaaclab-3.0-kit/bin/python}"
if [[ ! -x "$kit" && -z "${SHOUMEN_ISAACSIM_PYTHON:-}" ]]; then kit="$(command -v python)"; fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$kit" -B -u scripts/ego_planner.py train --prepare-if-missing "$@"
