"""Screen explicit crouch, thrust and tuck commands through the existing T1 task."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import multiprocessing
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shoumen.learning.imitation import IMITATION_MODES, LEGACY
from shoumen.learning.motion import JUMP
from shoumen.sim.gym_env import GymSkillEnv
from shoumen.sim.low_level import ACTIVE_STEPS, action_scale

SEEDS = ((1, 174420302), (-1, 3267966084))
RECOVERY_FRAMES = 45
# Each tuple contains (front pitch, front knee, rear pitch, rear knee) in rad.
# Hip roll stays at its nominal value and left/right legs are symmetric.
SHALLOW = (0.90, -1.85, 1.08, -2.15)
DEEP = (1.10, -2.24, 1.25, -2.37)
EXTENDED = (0.06, -0.18, 0.17, -0.35)
MODERATE = (0.24, -0.48, 0.37, -0.72)
SOFT = (0.40, -0.80, 0.52, -1.05)
NOMINAL = (0.58, -1.25, 0.84, -1.66)
TUCK = (0.77, -1.65, 1.02, -1.96)
STRONG_TUCK = (0.98, -2.03, 1.14, -2.18)
CANDIDATES = {
    "shallow_long_thrust": ((4, SHALLOW), (10, EXTENDED), (13, TUCK)),
    "deep_long_thrust": ((6, DEEP), (12, EXTENDED), (14, TUCK)),
    "deep_early_tuck": ((5, DEEP), (9, EXTENDED), (13, STRONG_TUCK)),
    "deep_moderate_thrust": ((5, DEEP), (10, MODERATE), (13, TUCK)),
    "shallow_no_tuck": ((4, SHALLOW), (14, EXTENDED)),
    "deep_asymmetric_thrust": ((5, DEEP), (10, (0.17, -0.32, 0.18, -0.37)), (13, TUCK)),
    "deep_fast_push": ((4, DEEP), (8, EXTENDED), (12, TUCK)),
    "shallow_soft": ((4, SHALLOW), (8, SOFT), (11, TUCK)),
    "shallow_moderate": ((4, SHALLOW), (8, MODERATE), (11, TUCK)),
    "shallow_return": ((4, SHALLOW), (9, NOMINAL), (11, TUCK)),
    "deep_return": ((4, DEEP), (9, NOMINAL), (11, TUCK)),
}


def action_for(stance, key, scale=None):
    if key is None:
        return np.zeros(12, dtype=np.float32)
    f_hip, f_knee, r_hip, r_knee = key
    target = np.asarray((0, f_hip, f_knee) * 2 + (0, r_hip, r_knee) * 2)
    return np.clip((target - stance) / (action_scale() if scale is None else scale), -1, 1).astype(np.float32)


def run_trial(env, side, seed, schedule, recovery_frames):
    env.reset(side=side, seed=seed)
    core = env.core
    baseline_z = None
    rows = []
    for frame in range(core.start + ACTIVE_STEPS + recovery_frames):
        age = frame - core.start
        key = next((key for stop, key in schedule if age < stop), None) if age >= 0 else None
        _, _, done, trunc, info = env.step(action_for(core.stance, key, core.action_scale))
        if age == -1:
            baseline_z = info["base_z_m"]
        if age >= 0:
            rows.append({
                "frame_after_skill_start": age + 1,
                "stage": info["stage"],
                "rise_m": info["base_z_m"] - baseline_z,
                "toe_mean_z_m": float(np.asarray(info["toe_xyz_m"])[:, 2].mean()),
                "base_rpy_rad": np.asarray(info["rpy_rad"]).tolist(),
                "airborne_window": info["single_step_airborne"],
                "supported": all(info["foot_load"]),
                "recovered": info["recovered"],
                "tracking_error_m": info["tracking_error_m"],
                "failure": info["failure"],
            })
        if done or trunc:
            break
    skill = [row for row in rows if row["stage"] == "skill"]
    air = [row for row in skill if row["airborne_window"]]
    recovery = [row for row in rows if row["stage"] == "recover"]
    max_rise = max((row["rise_m"] for row in skill), default=None)
    return {
        "seed": seed,
        "side": side,
        "wait_steps": core.start,
        "observed_skill_frames": len(skill),
        "skill_rise_m": max_rise,
        "skill_airborne_windows": len(air),
        "skill_airborne_peak_end_of_window_rise_m": max((row["rise_m"] for row in air), default=None),
        "motion_pass": max_rise is not None and max_rise >= 0.06 and bool(air),
        "tracking_error_mean_m": float(np.mean([r["tracking_error_m"] for r in skill])) if skill else None,
        "recovery_windows": len(recovery),
        "recovered_windows": sum(row["recovered"] for row in recovery),
        "recovered_at_1p5_s": len(recovery) >= RECOVERY_FRAMES and recovery[RECOVERY_FRAMES - 1]["recovered"],
        "recovered_at_horizon": len(recovery) == recovery_frames and recovery[-1]["recovered"],
        "failure": info["failure"],
        "rows": rows,
    }


def evaluate(pair, names, nominal, recovery_frames, imitation_mode=LEGACY):
    side, seed = pair
    with redirect_stdout(sys.stderr), GymSkillEnv(JUMP, seed=seed, randomize=not nominal,
                                                 imitation_mode=imitation_mode) as env:
        results = {}
        episode_parameters = None
        for name in names:
            result = run_trial(env, side, seed, CANDIDATES[name], recovery_frames)
            if episode_parameters is None:
                episode_parameters = env.episode_parameters
            elif env.episode_parameters != episode_parameters:
                raise RuntimeError("Episode settings changed across paired trials")
            results[name] = {**result, "stages": CANDIDATES[name]}
            print(side, name, [result[k] for k in ("skill_rise_m", "skill_airborne_windows",
                                                   "recovered_at_1p5_s", "failure")], file=sys.stderr, flush=True)
        return {"seed": seed, "side": side, "versions": env.versions, "results": results}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=tuple(CANDIDATES), action="append")
    parser.add_argument("--nominal", action="store_true")
    parser.add_argument("--imitation-mode", choices=IMITATION_MODES, default=LEGACY)
    parser.add_argument("--extra-seeds", action="store_true", help="Use the other two development seeds")
    parser.add_argument("--recovery-frames", type=int, default=RECOVERY_FRAMES)
    args = parser.parse_args()
    if not 1 <= args.recovery_frames <= 240:
        parser.error("--recovery-frames must be in 1..240")
    seeds = ((1, 127532271), (-1, 2568306944)) if args.extra_seeds else SEEDS
    names = args.candidate or list(CANDIDATES)
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        trials = list(pool.map(evaluate, seeds, (names, names), (args.nominal, args.nominal),
                               (args.recovery_frames, args.recovery_frames), (args.imitation_mode,) * len(seeds)))
    print(json.dumps({"nominal": args.nominal, "recovery_frames": args.recovery_frames, "trials": trials}, indent=2, allow_nan=False))
