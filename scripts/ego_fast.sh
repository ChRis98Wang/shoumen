#!/usr/bin/env bash
# Select one clock before Python registers the task or loads a predictor.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
usage() {
    echo 'Usage: bash scripts/ego_fast.sh {standard|fast10|fast|reactive} {budget|prepare|smoke|probe|train|play|eval|no-ball} [options]'
    echo 'reactive uses 10 Hz ToF, 50 Hz decisions and the fast10 predictor.'
    echo 'fast10 uses real 10 Hz frames, fast requires real 25 Hz frames. Both use a 100 ms preview.'
}
case "${1:-}" in
    standard|fast10|fast|reactive) export SHOUMEN_EGO_TIMING="$1" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
mode="${2:-}"
[[ -n "$mode" ]] || { usage >&2; exit 2; }
shift 2
predictor_profile="$SHOUMEN_EGO_TIMING"
if [[ "$predictor_profile" = reactive ]]; then predictor_profile=fast10; fi
assets="private/ego-50hz-people-$predictor_profile"
sensor=(--predictor "$assets/predictor.pt" --calibration "$assets/head_camera.json")
python="${SHOUMEN_LAB31_PYTHON:-$PWD/.runtime/isaaclab-3.1/bin/python}"
if [[ ! -x "$python" && -z "${SHOUMEN_LAB31_PYTHON:-}" ]]; then
    python="$PWD/.runtime/isaaclab-3.0-kit/bin/python"
    [[ -x "$python" ]] || python=python3
fi
case "$mode" in
    budget)
        export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
        exec "$python" -B -m shoumen.ego_budget "$@" ;;
    no-ball)
        exec "$python" -B scripts/probe_people.py --weights "$assets/predictor.pt" \
            --calibration "$assets/head_camera.json" "$@" ;;
    prepare)
        args=(--output-dir "$assets" --people)
        for arg in "$@"; do
            if [[ "$arg" = --dry-run ]]; then
                exec "$python" -B scripts/prepare_ego_predictor_50hz.py "${args[@]}" "$@"
            fi
        done ;;
    smoke|probe|train)
        args=("${sensor[@]}" --people --require-people-training)
        if [[ "$mode" = train ]]; then
            args+=(--out-dir "runs/planner/ego-50hz-people-$SHOUMEN_EGO_TIMING")
        fi ;;
    play) args=("${sensor[@]}") ;;
    eval)
        args=("${sensor[@]}" --people)
        for arg in "$@"; do
            if [[ "$arg" = --people-ab ]]; then args=("${sensor[@]}"); fi
        done ;;
    *) usage >&2; exit 2 ;;
esac
exec bash scripts/ego_lab31.sh "$mode" "${args[@]}" "$@"
