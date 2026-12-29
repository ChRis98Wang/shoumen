#!/usr/bin/env bash
# Select one clock before Python registers the task or loads a predictor.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
usage() {
    echo 'Usage: bash scripts/ego_fast.sh {goal180|goal180-full|standard|fast10|fast|reactive} {budget|prepare|smoke|probe|train|play|eval|no-ball} [options]'
    echo 'goal180 selects 1.80 x 1.20 m commands, 100 ms preview, walkers, jump timing and steady rolling saves.'
    echo 'goal180-full uses the full 200 ms preview at 50 Hz with a separate [22,23,25] predictor.'
    echo 'reactive uses 10 Hz ToF, 50 Hz decisions and the fast10 predictor.'
    echo 'fast10 uses real 10 Hz frames, fast requires real 25 Hz frames. Both use a 100 ms preview.'
}
profile="${1:-}"
case "$profile" in
    goal180) export SHOUMEN_EGO_TIMING=reactive SHOUMEN_KEEPER_CURVE=goal180 ;;
    goal180-full) export SHOUMEN_EGO_TIMING=reactive200 SHOUMEN_KEEPER_CURVE=goal180 ;;
    standard|fast10|fast|reactive) export SHOUMEN_EGO_TIMING="$profile" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
mode="${2:-}"
[[ -n "$mode" ]] || { usage >&2; exit 2; }
shift 2
predictor_profile="$profile"
if [[ "$profile" = reactive ]]; then predictor_profile=fast10; fi
assets="private/ego-50hz-people-$predictor_profile"
sensor=(--predictor "$assets/predictor.pt" --calibration "$assets/head_camera.json")
python="${SHOUMEN_LAB31_PYTHON:-$PWD/.runtime/isaaclab-3.1/bin/python}"
if [[ ! -x "$python" && -z "${SHOUMEN_LAB31_PYTHON:-}" ]]; then
    python="$PWD/.runtime/isaaclab-3.0-kit/bin/python"
    [[ -x "$python" ]] || python=python3
fi
walk=()
if [[ "$profile" = goal180* ]]; then
    walk=(--walking-people)
fi
case "$mode" in
    budget)
        export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
        exec "$python" -B -m shoumen.ego_budget "$@" ;;
    no-ball)
        if [[ "$profile" = goal180* ]]; then set -- --paired "${walk[@]}" "$@"; fi
        exec "$python" -B scripts/probe_people.py --weights "$assets/predictor.pt" \
            --calibration "$assets/head_camera.json" "$@" ;;
    prepare)
        args=(--output-dir "$assets" --people "${walk[@]}")
        for arg in "$@"; do
            if [[ "$arg" = --dry-run ]]; then
                exec "$python" -B scripts/prepare_ego_predictor_50hz.py "${args[@]}" "$@"
            fi
        done ;;
    smoke|probe|train)
        args=("${sensor[@]}" --people --require-people-training)
        if [[ "$profile" = goal180* ]]; then
            args+=("${walk[@]}" --goal-aim --save-reward combined --jump-timing --steady-roll)
        fi
        if [[ "$mode" = train ]]; then
            args+=(--out-dir "runs/planner/ego-50hz-people-$profile")
        fi ;;
    play)
        args=("${sensor[@]}")
        if [[ "$profile" = goal180* ]]; then args+=(--tof-profile full); fi ;;
    eval)
        args=("${sensor[@]}" --people "${walk[@]}")
        for arg in "$@"; do
            if [[ "$arg" = --people-ab ]]; then args=("${sensor[@]}"); fi
        done
        if [[ "$profile" = goal180* ]]; then args+=(--tof-profile full); fi ;;
    *) usage >&2; exit 2 ;;
esac
exec bash scripts/ego_lab31.sh "$mode" "${args[@]}" "$@"
