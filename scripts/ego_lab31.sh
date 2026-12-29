#!/usr/bin/env bash
# Isolate the kitless Lab 3.1 process from a previously activated 3.0 Kit environment.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
probe_steps=16
case "${SHOUMEN_EGO_TIMING:-}" in reactive|reactive200) probe_steps=80 ;; esac
case "${1:-}" in
    train)   entry=(scripts/ego_planner.py train --prepare-if-missing) ;;
    probe)   entry=(scripts/ego_planner.py train --num-envs 128 --tof-batch 128 --rollout-steps "$probe_steps"
                    --out-dir "runs/planner/ego31-probe-$(date +%Y%m%d-%H%M%S)-$$") ;;
    smoke)   entry=(scripts/ego_planner.py train --smoke) ;;
    play)    entry=(scripts/ego_planner.py play --gui) ;;
    eval)    entry=(scripts/eval_ego_pair.py) ;;
    prepare) entry=(scripts/prepare_ego_predictor_50hz.py) ;;
    -h|--help) echo "Usage: bash scripts/ego_lab31.sh {smoke|probe|train|play|eval|prepare} [options]"; exit 0 ;;
    *) echo "Expected smoke, probe, train, play, eval or prepare." >&2; exit 2 ;;
esac
mode=$1
shift
if [[ "$mode" = probe ]]; then
    # Never turn a probe into a long run when reusing a training argument list.
    set -- "$@" --lab31-probe --updates 2
fi
python="${SHOUMEN_LAB31_PYTHON:-$PWD/.runtime/isaaclab-3.1/bin/python}"
if [[ ! -x "$python" ]]; then
    echo "Missing $python. Run bash scripts/setup_ego_lab31.sh or set SHOUMEN_LAB31_PYTHON." >&2
    exit 1
fi
unset PYTHONHOME ISAAC_PATH CARB_APP_PATH EXP_PATH SHOUMEN_ISAACSIM_PYTHON
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/src" SHOUMEN_EGO_LAB=3.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Verify even before eval/prepare can create any output or launch a subprocess.
"$python" -B -c 'from shoumen.lab_runtime import runtime_info; runtime_info()'
exec "$python" -B -u "${entry[@]}" "$@"
