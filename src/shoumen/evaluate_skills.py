"""Evaluate frozen low-level T1 controllers on held-out Isaac Lab episodes."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from functools import partial
import json
import math
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch

from shoumen.learning.bezier_metrics import summarize_bezier_attainment
from shoumen.learning.bezier_reward import KEY_STEPS
from shoumen.learning.front_pair import ALIGNMENT_TOLERANCE_M, GAP_TOLERANCE_M
from shoumen.learning.imitation import (
    imitation_identity, imitation_mode_from, saved_imitation_identity, verify_imitation_identity,
)
from shoumen.learning.motion import DIVE, JUMP, MOTION_DURATION, SIDESTEP, SKILL_NAMES
from shoumen.learning.policy import Policy
from shoumen.learning.reward_profiles import (
    GRIP_PROFILES, policy_observation_dim, reward_identity, reward_profile_from, saved_reward_identity, verify_reward_identity,
)
from shoumen.assets.asset import DEFAULT_URDF


SKILL_IDS = (SIDESTEP, DIVE, JUMP)
CONTROL_HZ = 30
SKILL_STEPS = round(CONTROL_HZ * MOTION_DURATION)
EPISODE_STEPS = 300
PAPER_REFERENCE = {
    "mean_tracking_error_m": 0.11,
    "platform": "Mini Cheetah",
    "measurement": "Real-world motion capture, paper §V-B2 / Figure 6",
    "source": "https://hybrid-robotics.berkeley.edu/publications/IROS2023_Dynamic_Goalkeeper_RL.pdf#page=7",
}


@dataclass(frozen=True)
class SkillCriteria:
    """T1 engineering thresholds for interpreting an independent evaluation."""

    max_tracking_error_m: float = 0.18
    min_accepted_episode_rate_per_side: float = 0.75
    sidestep_swing_toe_lateral_m: float = 0.08
    dive_toe_midpoint_lateral_m: float = 0.12
    dive_base_lateral_m: float = 0.05
    jump_base_rise_m: float = 0.06
    jump_min_airborne_control_windows: int = 1


# Tracker DR added switches for feedback noise and delay. The default draws,
# history layout, action scaling and control law are unchanged. This is a
# directional compatibility rule for frozen native skills only. The trainer
# and all checkpoint-to-manifest comparisons retain exact identity checks.
_PRE_TRACKER = "b54304183b15b3ff074c13905535a35a87c2707153c87b6ae15fad3f3d89100c"
_TRACKER = "9173a506ee2adb9524810eafb677c845e8256419de377ecc32657d9c16741bef"

# Manager migration removed the standalone simulator constructor and viewer.
# Control equations and observation ordering are checked in paired replay.
_MANAGER_CONTROLLER = "5d6e7297156bb09103f8c9eb9a6997fe8ff3e37f6ca80d3267b8599b8d7a6be7"


def _frozen_identity(metadata, checkpoint):
    expected = imitation_identity(imitation_mode_from(metadata))
    if (
        metadata.get("trainer") == "rsl_rl"
        and metadata.get("reward_profile") in GRIP_PROFILES
        and metadata.get("imitation_controller_sha256") in (_PRE_TRACKER, _TRACKER)
        and expected.get("imitation_controller_sha256") == _MANAGER_CONTROLLER
    ):
        # Do not modify the cached runtime identity or the original checkpoint.
        expected = {**expected, "imitation_controller_sha256": metadata["imitation_controller_sha256"]}
    verify_imitation_identity(metadata, expected, checkpoint)
    return expected


def load_policy(checkpoint, skill):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    infos = payload.get("infos")
    native = isinstance(infos, dict) and infos.get("trainer") == "rsl_rl"
    metadata = infos if native else payload
    fields = ("skill_id", "sample_steps", "updates", "seed", "obs_dim")
    model_fields = {"actor_state_dict", "critic_state_dict"} if native else {"policy"}
    missing = (set(fields) - metadata.keys()) | (model_fields - payload.keys())
    if missing:
        raise ValueError(f"{checkpoint} missing {', '.join(sorted(missing))}")
    if int(metadata["skill_id"]) != skill:
        raise ValueError(f"{checkpoint} declares skill {metadata['skill_id']}, expected {skill}")
    meta = {key: int(metadata[key]) for key in fields}
    identity = _frozen_identity(metadata, checkpoint)
    meta.update(identity)
    meta.update(saved_reward_identity(metadata))
    if reward_profile_from(meta) in GRIP_PROFILES:
        verify_reward_identity(meta, reward_identity(reward_profile_from(meta), meta.get("reward_migration")), checkpoint)
    if meta["sample_steps"] < 0 or meta["updates"] < 0 or meta["obs_dim"] != policy_observation_dim(meta):
        raise ValueError(f"{checkpoint} has invalid training metadata")
    if native:
        from shoumen.learning.rsl_models import rsl_policy_to_legacy_state_dict

        weights = rsl_policy_to_legacy_state_dict(payload["actor_state_dict"], payload["critic_state_dict"])
    else:
        weights = payload["policy"]
    actor = Policy(meta["obs_dim"])
    actor.load_state_dict(weights, strict=True)
    actor.eval()
    return actor, meta


@dataclass(frozen=True)
class Sample:
    base_y_m: float
    base_z_m: float
    rpy_rad: np.ndarray
    toe_xyz_m: np.ndarray


def extract_sample(info):
    sample = Sample(
        base_y_m=float(info["base_y_m"]),
        base_z_m=float(info["base_z_m"]),
        rpy_rad=np.asarray(info["rpy_rad"], dtype=float).copy(),
        toe_xyz_m=np.asarray(info["toe_xyz_m"], dtype=float).copy(),
    )
    if sample.rpy_rad.shape != (3,) or sample.toe_xyz_m.shape != (2, 3):
        raise ValueError("Environment feedback must contain rpy_rad[3] and toe_xyz_m[FL,FR;xyz]")
    if not all((
        np.isfinite([sample.base_y_m, sample.base_z_m]).all(),
        np.isfinite(sample.rpy_rad).all(),
        np.isfinite(sample.toe_xyz_m).all(),
    )):
        raise FloatingPointError("Non-finite base or toe pose in evaluation")
    return sample


def front_key_pose_hit(skill, sample):
    """Single definition shared by the independent and batched evaluators."""
    tolerance = 0.09 if skill == SIDESTEP else ALIGNMENT_TOLERANCE_M
    return bool(sample and sample["error_m"] <= GAP_TOLERANCE_M
                and sample["misalignment_m"] <= tolerance and sample["signed_lateral_m"] > 0)


def displacement(y: np.ndarray, side: int):
    """Summarize displacement in signed world Y and in the commanded direction."""
    y = np.asarray(y)
    if not y.size:
        return None
    largest = int(np.argmax(np.abs(y)))
    return {
        "largest_absolute_excursion_signed_y_m": float(y[largest]),
        "peak_commanded_side_m": float(max(0.0, float(np.max(side * y)))),
        "peak_opposite_side_m": float(max(0.0, float(np.max(-side * y)))),
        "final_skill_signed_y_m": float(y[-1]),
    }


def summarize_episode(skill, side, baseline, samples, errors, airborne, loads, recoveries, failure,
                      terminated, truncated, elapsed_steps, criteria):
    n = len(errors)
    errors_sum = math.fsum(errors)
    if samples and baseline is None:
        raise ValueError("First skill step needs the immediately preceding waiting state as a baseline")
    # Skill identity and phase completion are scored separately from the subset
    # of valid tracking samples. Early failed episodes keep their actual count.
    skill_completed = n == SKILL_STEPS
    final_recovered = bool(recoveries and recoveries[-1])
    report = {
        "side": "left" if side == 1 else "right",
        "side_sign": side,
        "control_steps": elapsed_steps,
        "skill_completed": skill_completed,
        "expected_skill_steps": SKILL_STEPS,
        "measured_skill_steps": n,
        "tracking_errors_m": list(errors),
        "tracking_error_sum_m": errors_sum,
        "tracking_error_mean_m": errors_sum / n if n else None,
        "tracking_error_max_m": max(errors) if n else None,
        "airborne_control_windows": sum(airborne),
        "four_feet_loaded_skill_control_windows": sum(all(row) for row in loads),
        "recovery_control_steps": len(recoveries),
        "recovered_on_some_recovery_step": any(recoveries),
        "recovered_at_episode_end": final_recovered,
        "terminated": terminated,
        "truncated": truncated,
        "failure": failure,
    }
    if not samples:
        report.update(swing_toe_lateral=None, front_toe_midpoint_lateral=None,
                      base_lateral=None, base_height_rise_m=None, end_effector_height_rise_m=None,
                      max_tilt_deg=None, max_yaw_change_deg=None, skill_motion_pass=False, episode_pass=False)
        return report

    toes = np.stack([sample.toe_xyz_m for sample in samples])
    offset = toes - baseline.toe_xyz_m
    front_midpoint = offset.mean(axis=1)
    swing_toe = offset[:, 0 if side == 1 else 1]
    torso = np.array([sample.base_y_m - baseline.base_y_m for sample in samples])
    base_z = np.array([sample.base_z_m - baseline.base_z_m for sample in samples])
    angles = np.stack([sample.rpy_rad for sample in samples])
    level = np.cos(angles[:, 0]) * np.cos(angles[:, 1])
    yaw = angles[:, 2] - baseline.rpy_rad[2]
    yaw = (yaw + np.pi) % (2.0 * np.pi) - np.pi

    swing_lateral = displacement(swing_toe[:, 1], side)
    midpoint_lateral = displacement(front_midpoint[:, 1], side)
    base_lateral = displacement(torso, side)
    rise = float(max(0.0, np.max(base_z)))
    end_effector = swing_toe if skill == SIDESTEP else front_midpoint
    if skill == SIDESTEP:
        motion_pass = swing_lateral["peak_commanded_side_m"] >= criteria.sidestep_swing_toe_lateral_m
    elif skill == DIVE:
        motion_pass = (
            midpoint_lateral["peak_commanded_side_m"] >= criteria.dive_toe_midpoint_lateral_m
            and base_lateral["peak_commanded_side_m"] >= criteria.dive_base_lateral_m
        )
    else:
        motion_pass = (
            sum(airborne) >= criteria.jump_min_airborne_control_windows and rise >= criteria.jump_base_rise_m
        )
    report.update(
        swing_toe_lateral=swing_lateral,
        front_toe_midpoint_lateral=midpoint_lateral,
        base_lateral=base_lateral,
        base_height_rise_m=rise,
        end_effector_height_rise_m=float(max(0.0, np.max(end_effector[:, 2]))),
        max_tilt_deg=math.degrees(float(np.max(np.arccos(np.clip(level, -1.0, 1.0))))),
        max_yaw_change_deg=math.degrees(float(np.max(np.abs(yaw)))),
        skill_motion_pass=motion_pass,
        episode_pass=bool(skill_completed and final_recovered and failure is None and motion_pass),
    )
    return report


@torch.inference_mode()
def episode(env, actor, skill, side, criteria, *, episode_seed):
    obs = env.reset(side=side, seed=episode_seed)
    baseline = None
    samples, errors, airborne, loads, recoveries, pair_trace = [], [], [], [], [], []
    failure = None
    terminated = truncated = False
    previous_stage = None
    elapsed_steps = 0
    order = {"wait": 0, "skill": 1, "recover": 2}
    for elapsed_steps in range(1, EPISODE_STEPS + 1):
        inputs = torch.as_tensor(obs, dtype=torch.float32)
        if inputs.shape != (actor.obs_dim,) or not torch.isfinite(inputs).all():
            raise ValueError(f"Invalid actor input shape or values, expected {(actor.obs_dim,)}")
        action, _, _ = actor.act(inputs.unsqueeze(0), deterministic=True)
        obs, _, terminated, truncated, info = env.step(action[0].numpy())
        stage = info["stage"]
        if stage not in order or (previous_stage is not None and order[stage] < order[previous_stage]):
            raise ValueError(f"Unexpected low-level stage transition {previous_stage!r} → {stage!r}")
        previous_stage = stage
        if info["failure"] is not None:
            failure = failure or str(info["failure"])
        if stage == "wait":
            baseline = extract_sample(info)
        elif stage == "skill":
            value = float(info["tracking_error_m"])
            if not math.isfinite(value) or value < 0.0:
                raise ValueError("Each physical skill step needs a finite, nonnegative tracking error")
            sample_loads = np.asarray(info["foot_load"], dtype=bool)
            if sample_loads.shape != (4,):
                raise ValueError("foot_load must represent FL, FR, RL and RR")
            samples.append(extract_sample(info))
            errors.append(value)
            airborne.append(bool(info["single_step_airborne"]))
            loads.append(sample_loads.copy())
            if "pair_gap_command_m" in info:
                pair_trace.append({key.removeprefix("pair_gap_"): float(value)
                                   for key, value in info.items() if key.startswith("pair_gap_")})
        else:
            recoveries.append(bool(info["recovered"]))
        if terminated or truncated:
            break
    else:
        failure = failure or "no_episode_end_at_300_steps"
    if terminated and failure is None:
        failure = "terminated_without_reason"
    if len(samples) > SKILL_STEPS:
        raise ValueError(f"Environment marked {len(samples)} skill steps, expected at most {SKILL_STEPS}")
    result = summarize_episode(
        skill, side, baseline, samples, errors, airborne, loads, recoveries, failure,
        bool(terminated), bool(truncated), elapsed_steps, criteria,
    ) | {"episode_seed": episode_seed}
    if "pair_gap_command_m" in getattr(env, "episode_parameters", {}):
        key = KEY_STEPS[skill]
        alignment_tolerance = 0.09 if skill == SIDESTEP else ALIGNMENT_TOLERANCE_M
        key_sample = pair_trace[key - 1] if len(pair_trace) >= key else None
        result["front_pair"] = {
            "command_m": env.episode_parameters["pair_gap_command_m"],
            "interception_window": key,
            "gap_tolerance_m": GAP_TOLERANCE_M,
            "alignment_tolerance_m": alignment_tolerance,
            "key_pose_hit": front_key_pose_hit(skill, key_sample),
            "trace": pair_trace,
        }
    return result


def summarize_side(skill, side, episodes, criteria):
    valid = sum(ep["measured_skill_steps"] for ep in episodes)
    count = len(episodes)
    passes = sum(ep["episode_pass"] for ep in episodes)
    tracking = math.fsum(ep["tracking_error_sum_m"] for ep in episodes) / valid if valid else None
    accepted = (
        tracking is not None and tracking <= criteria.max_tracking_error_m
        and passes / count >= criteria.min_accepted_episode_rate_per_side
    )
    return {
        "skill": SKILL_NAMES[skill],
        "side": "left" if side == 1 else "right",
        "episodes": count,
        "tracking_error_mean_m": tracking,
        "tracking_step_denominator": valid,
        "tracking_step_expected": count * SKILL_STEPS,
        "completed_episodes": sum(ep["skill_completed"] for ep in episodes),
        "recovered_episodes": sum(ep["recovered_at_episode_end"] for ep in episodes),
        "motion_pass_episodes": sum(ep["skill_motion_pass"] for ep in episodes),
        "airborne_episodes": sum(ep["airborne_control_windows"] > 0 for ep in episodes),
        "failed_episodes": sum(ep["failure"] is not None for ep in episodes),
        "failure_reasons": dict(Counter(ep["failure"] for ep in episodes if ep["failure"] is not None)),
        "accepted_episodes": passes,
        "accepted": accepted,
    }


def _evaluate_skill(job, *, urdf, seed, trials, randomize, criteria):
    skill, checkpoint = job
    name = SKILL_NAMES[skill]
    torch.set_num_threads(1)
    actor, meta = load_policy(checkpoint, skill)
    eval_seed = int(np.random.SeedSequence([seed, skill]).generate_state(1)[0])
    if eval_seed == meta["seed"] or seed == meta["seed"]:
        raise ValueError(f"Choose a held-out seed distinct from training seed {meta['seed']} for {name}")

    episodes = []
    # Spawned evaluators start with independent stdio and simulator state.
    with redirect_stdout(sys.stderr):
        from shoumen.sim.reference_eval import scalar_skill_env

        with scalar_skill_env(skill, seed=eval_seed, randomize=randomize, urdf=urdf,
                              imitation_mode=imitation_mode_from(meta), reward_profile=reward_profile_from(meta)) as env:
            # Give each trial its own stream so early termination cannot
            # change the command or randomization of a later paired trial.
            for index in range(trials):
                for side_index, side in enumerate((1, -1)):
                    episode_seed = int(np.random.SeedSequence([seed, skill, index, side_index]).generate_state(1)[0])
                    ep = episode(env, actor, skill, side, criteria, episode_seed=episode_seed)
                    episodes.append(ep | {"trial_per_side": index + 1})
    sides = [summarize_side(skill, side, [ep for ep in episodes if ep["side_sign"] == side], criteria)
             for side in (1, -1)]
    trained = meta["sample_steps"] > 0 and meta["updates"] > 0
    for row in sides:
        row["metrics_pass"] = row["accepted"]
        row["accepted"] = trained and row["metrics_pass"]
        pair = [ep["front_pair"] for ep in episodes if ep["side"] == row["side"] and "front_pair" in ep]
        if pair:
            hits = sum(ep["key_pose_hit"] for ep in pair)
            row["front_pair_key_pose"] = {"hits": hits, "denominator": len(pair), "rate": hits / len(pair)}
    result = {
        "status": "evaluated",
        "checkpoint": str(checkpoint),
        "checkpoint_metadata": meta,
        "environment_seed": eval_seed,
        "has_training_updates": trained,
        "episodes": episodes,
        "accepted": trained and all(row["accepted"] for row in sides),
    }
    return result, sides


def evaluate(checkpoint_dir, skills, urdf, *, seed, trials, randomize, criteria, workers=1):
    if workers not in (1, 2, 3):
        raise ValueError("workers must be 1, 2 or 3")
    report = {
        "protocol": "deterministic low-level actor, single native T1 environment per skill",
        "base_eval_seed": seed,
        "randomize": randomize,
        "control_hz": CONTROL_HZ,
        "skill_duration_s": MOTION_DURATION,
        "tracking_aggregation": "pooled Euclidean errors on observed skill steps only, including interrupted skills",
        "lateral_coordinate": "Y aligned with the frozen initial robot frame; positive is the robot's left",
        "criteria": asdict(criteria),
        "paper_reference": PAPER_REFERENCE,
        "skills": {},
        "table": [],
    }
    jobs = [(skill, checkpoint_dir / f"{SKILL_NAMES[skill]}.pt") for skill in skills]
    available = [job for job in jobs if job[1].is_file()]
    run_skill = partial(_evaluate_skill, urdf=urdf, seed=seed, trials=trials, randomize=randomize, criteria=criteria)
    if workers > 1 and available:
        # Each task owns a fresh Isaac SimulationContext in its own child.
        with ProcessPoolExecutor(max_workers=min(workers, len(available)),
                                 mp_context=multiprocessing.get_context("spawn"),
                                 max_tasks_per_child=1) as pool:
            results = list(pool.map(run_skill, available))
    else:
        results = list(map(run_skill, available))
    by_job = dict(zip(available, results, strict=True))
    if results:
        metadata = results[0][0]["checkpoint_metadata"]
        identity = saved_imitation_identity(metadata)
        reward = saved_reward_identity(metadata)
        manifest = checkpoint_dir / "manifest.json"
        if manifest.is_file():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            verify_imitation_identity(saved, identity, manifest)
            verify_reward_identity(saved, reward, manifest)
        for result, _ in results:
            verify_imitation_identity(result["checkpoint_metadata"], identity, result["checkpoint"])
            verify_reward_identity(result["checkpoint_metadata"], reward, result["checkpoint"])
        report.update(identity, **reward)
    for job in jobs:
        skill, checkpoint = job
        name = SKILL_NAMES[skill]
        if job not in by_job:
            report["skills"][name] = {"status": "missing_checkpoint", "path": str(checkpoint), "accepted": False}
            continue
        result, sides = by_job[job]
        report["table"].extend(sides)
        report["skills"][name] = result
    # Evaluating a subset is a diagnostic and cannot establish all-three acceptance.
    report["all_three_controllers_accepted"] = all(
        report["skills"].get(SKILL_NAMES[skill], {}).get("accepted", False) for skill in SKILL_IDS
    )
    report["all_three_randomized_accepted"] = randomize and report["all_three_controllers_accepted"]
    report["bezier_attainment"] = summarize_bezier_attainment(report)
    return report


def verify_evaluation_output(output, identity, reward):
    """Protect an existing evaluation report whose checkpoint version differs."""
    if output.is_file() and output.stat().st_size:
        try:
            previous = json.loads(output.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return
        if isinstance(previous, dict) and "base_eval_seed" in previous and "skills" in previous:
            verify_imitation_identity(previous, identity, output)
            verify_reward_identity(previous, reward, output)


def print_table(report):
    print("skill       side    error(m)  skill steps  completed  recovered  motion  fails  accepted", file=sys.stderr)
    for row in report["table"]:
        error = row["tracking_error_mean_m"]
        text = "—" if error is None else f"{error:.3f}"
        n, expected = row["tracking_step_denominator"], row["tracking_step_expected"]
        print(f"{row['skill']:<11} {row['side']:<7} {text:>8}  {n:>5}/{expected:<5}"
              f" {row['completed_episodes']:>8}/{row['episodes']:<2}"
              f" {row['recovered_episodes']:>8}  {row['motion_pass_episodes']:>6}"
              f"  {row['failed_episodes']:>5}  {str(row['accepted']):>8}", file=sys.stderr)
    for name, result in report["skills"].items():
        if result["status"] == "missing_checkpoint":
            print(f"{name}: missing checkpoint {result['path']}", file=sys.stderr)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--skills", nargs="+", choices=[SKILL_NAMES[skill] for skill in SKILL_IDS],
                        default=[SKILL_NAMES[skill] for skill in SKILL_IDS])
    parser.add_argument("--episodes-per-side", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1,
                        help="Number of skills to evaluate concurrently in separate processes")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--nominal", action="store_true", help="Disable domain randomization for a diagnostic")
    parser.add_argument("--output", type=Path, help="Optionally write the same JSON report to this path")
    args = parser.parse_args()
    if args.episodes_per_side < 1 or args.seed < 0:
        parser.error("--episodes-per-side must be positive and --seed must be nonnegative")
    skills = tuple(SKILL_NAMES.index(name) for name in dict.fromkeys(args.skills))
    # Isaac Lab's Python diagnostics can otherwise precede the JSON document.
    with redirect_stdout(sys.stderr):
        result = evaluate(
            args.checkpoint_dir, skills, args.urdf.resolve(), seed=args.seed, trials=args.episodes_per_side,
            randomize=not args.nominal, criteria=SkillCriteria(), workers=args.workers,
        )
    print_table(result)
    serialized = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        verify_evaluation_output(args.output, saved_imitation_identity(result), saved_reward_identity(result))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
