"""Compare fixed standing, a joint reference, and frozen policies on paired T1 trials."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from functools import partial
from hashlib import file_digest
from pathlib import Path
import json
import multiprocessing
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch

from shoumen.evaluate_skills import (SKILL_IDS, SKILL_STEPS, SkillCriteria, extract_sample,
                                     load_policy, summarize_episode)
from shoumen.learning.bezier import bezier
from shoumen.learning.imitation import VIDEO_V1, imitation_mode_from, saved_imitation_identity, verify_imitation_identity
from shoumen.learning.motion import SIDESTEP, SKILL_NAMES, reference
from shoumen.learning.reward_profiles import GRIP_PROFILES, reward_profile_from
from shoumen.assets.asset import DEFAULT_URDF


@torch.inference_mode()
def run_trial(env, actor, controller, skill, side, seed):
    observation = env.reset(side=side, seed=seed)
    core = env.core
    baseline = None
    samples, errors, airborne, loads, rewards, action_sizes, saturation = [], [], [], [], [], [], []
    zeros = np.zeros(12, dtype=np.float32)
    for frame in range(core.start + SKILL_STEPS):
        age = frame - core.start
        action = zeros
        if actor is not None:
            action, _, _ = actor.act(torch.from_numpy(observation[None]), deterministic=True)
            action = action[0].numpy()
        elif controller == "reference" and age >= 0:
            phase = (age + 1) / SKILL_STEPS
            if core.imitation_mode == VIDEO_V1:
                from shoumen.learning.video_motion import sample

                pose = sample(skill, side, phase, core.stance, core.initial.base_pose[2], core.initial.rpy)
                q_ref = pose.joint_position
            else:
                q_ref, _, _ = reference(skill, side, phase, core.stance, core.initial.base_pose[2], core.initial.rpy)
            action = np.clip((q_ref - core.stance) / core.action_scale, -1, 1).astype(np.float32)

        observation, reward, terminated, truncated, info = env.step(action)
        if info["stage"] == "wait":
            baseline = extract_sample(info)
        elif info["stage"] == "skill":
            samples.append(extract_sample(info))
            errors.append(info["tracking_error_m"])
            airborne.append(info["single_step_airborne"])
            loads.append(info["foot_load"])
            rewards.append((reward, info["tracking"], info["imitation"], info["smoothing"]))
            action_sizes.append(float(np.linalg.norm(action) / np.sqrt(action.size)))
            saturation.append(float(np.mean(np.abs(action) >= 0.999)))
        if terminated or truncated:
            break

    result = summarize_episode(skill, side, baseline, samples, errors, airborne, loads, [],
                               info["failure"], terminated, truncated, frame + 1, SkillCriteria())
    curve, _ = bezier(core.points, np.arange(1, SKILL_STEPS + 1) / SKILL_STEPS)
    curve -= core.points[0]
    return {
        "side": result["side"],
        "episode_seed": seed,
        "wait_steps": core.start,
        "observed_skill_steps": result["measured_skill_steps"],
        "failure": result["failure"],
        "skill_motion_pass": result["skill_motion_pass"],
        "airborne_windows": result["airborne_control_windows"],
        "toe_lateral_m": result["swing_toe_lateral" if skill == SIDESTEP else "front_toe_midpoint_lateral"],
        "base_lateral_m": result["base_lateral"],
        "toe_rise_m": result["end_effector_height_rise_m"],
        "base_rise_m": result["base_height_rise_m"],
        "tracking_error_mean_m": result["tracking_error_mean_m"],
        "target_peak_commanded_lateral_m": max(0.0, float(np.max(side * curve[:, 1]))),
        "target_peak_rise_m": max(0.0, float(np.max(curve[:, 2]))),
        "action_rms": float(np.mean(action_sizes)) if action_sizes else None,
        "action_saturation_fraction": float(np.mean(saturation)) if saturation else None,
        "reward_means": dict(zip(("total", "tracking", "imitation", "smoothing"),
                                 np.mean(rewards, axis=0).tolist(), strict=True)) if rewards else None,
    }


def evaluate_skill(skill, *, seed, trials, urdf, randomize, pilot, development):
    from shoumen.sim.gym_env import GymSkillEnv

    torch.set_num_threads(1)
    name = SKILL_NAMES[skill]
    actors = {"stand": None, "reference": None}
    metadata = {}
    for label, directory in (("pilot", pilot), ("development", development)):
        checkpoint = directory / f"{name}.pt"
        with checkpoint.open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
            handle.seek(0)
            actors[label], metadata[label] = load_policy(handle, skill)
        if reward_profile_from(metadata[label]) in GRIP_PROFILES:
            raise ValueError(f"{checkpoint} uses Grip observations. This reference diagnostic only supports "
                             "436D policies. Use python -m shoumen.evaluate_skills for Grip checkpoints.")
        metadata[label].update(path=str(checkpoint), sha256=digest)
    identity = saved_imitation_identity(metadata["pilot"])
    verify_imitation_identity(metadata["development"], identity, metadata["development"]["path"])
    with redirect_stdout(sys.stderr), GymSkillEnv(skill, seed=seed, randomize=randomize, urdf=urdf,
                                                 imitation_mode=imitation_mode_from(identity)) as env:
        episodes = []
        for trial in range(trials):
            for side_index, side in enumerate((1, -1)):
                episode_seed = int(np.random.SeedSequence([seed, skill, trial, side_index]).generate_state(1)[0])
                pairs = {}
                parameters = None
                for label, actor in actors.items():
                    pairs[label] = run_trial(env, actor, label, skill, side, episode_seed)
                    if parameters is None:
                        parameters = env.episode_parameters
                    elif env.episode_parameters != parameters:
                        raise RuntimeError("Paired controllers received different episode parameters")
                episodes.append({"trial": trial + 1, "controllers": pairs})
                print(f"{name} trial {trial + 1} side {side:+d} done", file=sys.stderr, flush=True)
        return name, {"versions": env.versions, "checkpoints": metadata, "episodes": episodes}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--episodes-per-side", type=int, default=2)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--nominal", action="store_true", help="Disable dynamics randomization")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--pilot", type=Path, default=ROOT / "runs/pilot")
    parser.add_argument("--development", type=Path, default=ROOT / "runs/development")
    args = parser.parse_args()
    if args.episodes_per_side < 1:
        parser.error("--episodes-per-side must be positive")

    run = partial(evaluate_skill, seed=args.seed, trials=args.episodes_per_side, urdf=args.urdf,
                  randomize=not args.nominal, pilot=args.pilot, development=args.development)
    if args.workers == 1:
        skills = dict(map(run, SKILL_IDS))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            skills = dict(pool.map(run, SKILL_IDS))
    print(json.dumps({"base_eval_seed": args.seed, "randomize": not args.nominal,
                      "episodes_per_side": args.episodes_per_side, "skills": skills}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
