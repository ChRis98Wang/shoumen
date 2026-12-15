"""Measure how the saved 10 Hz planner hands a shot to the 30 Hz controller.

One randomized shot per lane, scored up to its first terminal event. This
diagnostic does not use an empty goal, so it does not estimate a save rate.
"""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime
from hashlib import file_digest
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shoumen.planner_modes import PRIVILEGED_BALL, RELATIVE_DEPTH

NAMES = ("stand", "sidestep", "dive", "jump")
KEYS = np.array((0, 8, 9, 7), dtype=int)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def summarize(data, preparation=0):
    """Take the first shot of every lane, discarding all following auto-resets."""
    terminal = data["end"] | data["invalid"] | data["goal"] | data["fell"]
    if not terminal.any(axis=0).all():
        raise ValueError("Missing terminal events")
    rows = []
    for i, stop in enumerate(terminal.argmax(axis=0)):

        def series(k):
            return data[k][: stop + 1, i]

        skill = series("skill")
        moving = np.flatnonzero(skill)
        first = int(moving[0]) if moving.size else None
        chosen = int(skill[-1]) if first is not None else 0
        if first is not None and (not np.all(skill[first:] == chosen) or first % 3):
            raise ValueError("Unexpected skill change within one shot")
        if first is not None and not np.array_equal(
            series("age")[first:], np.arange(1, stop - first + 2) - preparation
        ):
            raise ValueError(
                "The committed action did not start on the decision boundary"
            )
        key = first + preparation + int(KEYS[chosen]) - 1 if first is not None else None
        measured = key is not None and key <= stop and not series("invalid")[key]
        error = float(series("midpoint_error")[key]) if measured else None
        gap = float(series("gap")[key]) if measured else None
        target = float(series("target_gap")[first]) if first is not None else None
        seen = np.flatnonzero(series("visible"))
        ready = np.flatnonzero(series("ready"))
        contact = series("touch_tick")
        front = series("front_tick")
        first_contact = int(contact[contact > 0].min()) if (contact > 0).any() else None
        first_front = int(front[front > 0].min()) if (front > 0).any() else None
        available = int(seen[0] // 3) if seen.size else None
        visible = (
            first is not None and available is not None and available <= first // 3
        )
        rows.append(
            dict(
                lane=i,
                skill=NAMES[chosen],
                side=("", "left", "right")[int(series("side")[-1])],
                control_steps=int(stop) + 1,
                decision=None if first is None else first // 3,
                first_visible_decision=available,
                first_ready_decision=int(ready[0] // 3) if ready.size else None,
                seen_before_or_at_commit=visible,
                committed_without_detection=first is not None and not visible,
                committed_without_gate=first is not None
                and not bool(series("ready")[first]),
                key_reached=bool(measured),
                key_error_m=error,
                key_hit=measured and error <= 0.1,
                target_gap_m=target,
                key_gap_m=gap,
                key_gap_ok=measured and abs(gap - target) <= 0.035,
                touched=bool(series("touch").any()),
                first_touch_tick=first_contact,
                first_front_tick=first_front,
                front_touched=first_front is not None,
                bilateral_contact=bool((series("bilateral_ticks") > 0).any()),
                held=bool(series("held").any()),
                retained_at_timeout=bool(series("held")[-1] and not (
                    series("fell")[-1] or series("goal")[-1] or series("invalid")[-1]
                )),
                fell=bool(series("fell")[-1]),
                scored=bool(series("goal")[-1]),
                invalid=bool(series("invalid")[-1]),
            )
        )
    for key in ("key_reached", "key_hit", "key_gap_ok"):
        for row in rows:
            row[key] = bool(row[key])

    def counts(group):
        metrics = (
            "committed_without_detection",
            "committed_without_gate",
            "seen_before_or_at_commit",
            "key_reached",
            "key_hit",
            "key_gap_ok",
            "touched",
            "front_touched",
            "bilateral_contact",
            "held",
            "retained_at_timeout",
            "fell",
            "scored",
            "invalid",
        )
        gaps = [abs(r["key_gap_m"] - r["target_gap_m"]) for r in group if r["key_reached"]]
        return dict(
            episodes=len(group),
            key_gap_samples=len(gaps),
            key_gap_mae_m=sum(gaps) / len(gaps) if gaps else None,
            **{k: sum(r[k] for r in group) for k in metrics},
        )

    shots = [r for r in rows if r["skill"] != "stand"]
    return rows, dict(
        overall=counts(rows),
        committed=len(shots),
        decisions=dict(Counter(str(r["decision"]) for r in shots)),
        skills={k: counts([r for r in rows if r["skill"] == k]) for k in NAMES},
    )


def ready_for_command(mode, policy_input, detections=None):
    """The last valid bit denotes a relative forecast or a current simulated ball position."""
    if mode not in (RELATIVE_DEPTH, PRIVILEGED_BALL):
        raise ValueError(f"Unsupported handoff observation protocol {mode!r}")
    from shoumen.perception.relative_track import forecast_ready

    return forecast_ready(policy_input)


def _configure_observation(cfg, identity, args, out):
    """Use the saved observation protocol and return its low-level preparation time."""
    cfg.vision_mode = identity["vision_mode"]
    cfg.planner_reward = identity["planner_reward"]
    if cfg.vision_mode == PRIVILEGED_BALL:
        if args.predictor is not None or args.calibration is not None:
            raise ValueError("privileged-ball uses simulator truth without --predictor or --calibration")
        return identity["preparation_steps"]
    if cfg.vision_mode != RELATIVE_DEPTH:
        raise ValueError(f"Unsupported handoff observation protocol {cfg.vision_mode!r}")

    from shoumen.planner_run import predictor_for_launch

    calibration = args.calibration or ROOT / "runs/calibration/head_camera.json"
    cfg.calibration = str(calibration.expanduser().resolve(strict=True))
    path = predictor_for_launch(args.predictor, args.checkpoint)
    shutil.copyfile(path, out / "predictor.pt")
    cfg.predictor_path = str(out / "predictor.pt")
    return identity["catch"]["preparation_steps"]


def record(env, app, args, checkpoint):
    """Read an unmodified native step after each internal control, before reset."""
    import torch
    from shoumen.planner_run import (
        _environment_identity,
        _verify_identity,
        make_env_policy,
        policy_observation,
    )
    from shoumen.learning.bezier_reward import KEY_STEPS

    if tuple(KEYS) != tuple(KEY_STEPS):
        raise ValueError("Interception steps changed")
    _verify_identity(checkpoint["identity"], _environment_identity(env))
    policy = make_env_policy(env, tuple(checkpoint["identity"]["skills"])).eval()
    policy.load_state_dict(checkpoint["policy"])
    policy.requires_grad_(False)
    obs, _ = env.reset(seed=args.seed)
    torch.manual_seed(args.seed)
    low = env.core
    original = env._run_control
    log = []
    n = env.num_envs
    done = torch.zeros(n, dtype=torch.bool, device=env.device)

    def observe(acquire):
        result = original(acquire)
        _, fell, held, invalid = result
        age = low._frame - low._start
        expected = (low._weights[age.clamp(0, 15), 0, None, :] @ low._points).squeeze(1)
        feet = low._actual_feet
        log.append(
            dict(
                skill=low.skill_ids.clone(),
                side=low._side.clone(),
                age=age,
                visible=visible,
                ready=ready,
                midpoint_error=(expected - feet.mean(1)).norm(dim=-1),
                gap=(feet[:, 0] - feet[:, 1]).norm(dim=-1),
                target_gap=low._gap_command.clone(),
                touch=env.robot_touched.clone(),
                touch_tick=env.robot_touch_tick.clone(),
                front_tick=env.front_ball_touch_tick.clone(),
                bilateral_ticks=env.max_bilateral_contact_ticks.clone(),
                held=held.clone(),
                goal=env.scored.clone(),
                fell=fell.clone(),
                invalid=invalid.clone(),
                end=torch.zeros_like(done),
            )
        )
        return result

    env._run_control = observe
    try:
        for _ in range(env.max_episode_length):
            if not app.is_running():
                raise InterruptedError("Kit was closed before the batch ended")
            visible = env._visible_history.any(1).clone()
            policy_input = policy_observation(obs, n)
            ready = ready_for_command(env.cfg.vision_mode, policy_input)
            action = policy.act(
                policy_input, deterministic=not args.sample
            )[0]
            t = len(log)
            obs, _, terminated, truncated, info = env.step(action)
            if len(log) != t + 3:
                raise ValueError(
                    "Expected three low-level controls per planner decision"
                )
            log[-1]["end"] = terminated | truncated
            done |= log[-1]["end"]
            if done.all():
                break
    finally:
        del env._run_control
    return {k: torch.stack([frame[k] for frame in log]).cpu().numpy() for k in log[0]}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", required=True, type=Path, help="Relative-depth or privileged-ball Planner checkpoint"
    )
    parser.add_argument(
        "--low-level-dir", type=Path, help="Use the trio expected by this Planner"
    )
    parser.add_argument(
        "--calibration", type=Path, help="Override the relative-depth head camera calibration"
    )
    parser.add_argument(
        "--num-envs", type=int, default=200, help="Number of one-shot worlds"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--usd-cache", type=Path, help="Preconverted Isaac Lab USD for privileged-ball CPU evaluation")
    parser.add_argument("--predictor", type=Path, help="Override the frozen relative-depth predictor path")
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Sample the policy instead of deterministic Play actions",
    )
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if args.num_envs < 1 or not 0 <= args.seed < 2**31:
        parser.error(
            "Choose a positive number of environments and a nonnegative 31-bit seed"
        )
    if not args.checkpoint.is_file():
        parser.error(f"--checkpoint file does not exist: {args.checkpoint}")
    command = list(sys.argv)
    sys.argv[:] = sys.argv[:1]
    import torch
    from shoumen.planner_session import planner_session

    torch.set_num_threads(1)
    if args.usd_cache is not None:
        args.usd_cache = args.usd_cache.expanduser().resolve()
        if args.device != "cpu" or not (args.usd_cache / ".asset_hash").is_file():
            parser.error("Use --device cpu and an existing Isaac Lab --usd-cache directory")
    elif torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        parser.error("Use CUDA, or --device cpu --usd-cache for privileged-ball")
    destination = args.out_dir or ROOT / "runs/eval" / datetime.now().strftime(
        "planner_%Y%m%d_%H%M%S_%f"
    )
    out = destination.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    snapshot = out / "planner.pt"
    shutil.copyfile(args.checkpoint, snapshot)
    with planner_session(args.device, True, args.num_envs, args.usd_cache) as (app, cfg):
        import gymnasium as gym
        from isaaclab_tasks.utils import parse_env_cfg

        from shoumen.planner_run import _load_checkpoint, frozen_directory_for_launch
        from shoumen.planner_run import planner_task

        checkpoint = _load_checkpoint(snapshot)
        identity = checkpoint["identity"]
        if args.seed == identity["seed"]:
            raise ValueError("Use a separate held-out seed")
        task_id = planner_task(identity["vision_mode"])
        if cfg is None:
            cfg = parse_env_cfg(task_id, device=args.device, num_envs=args.num_envs)
        elif identity["vision_mode"] != PRIVILEGED_BALL:
            raise ValueError("Cached USD evaluation is limited to privileged-ball")
        cfg.seed = args.seed
        preparation = _configure_observation(cfg, identity, args, out)
        cfg.allow_legacy_skills = False
        cfg.randomize = True
        cfg.low_level_dir = frozen_directory_for_launch(args.low_level_dir, snapshot)
        env = gym.make(task_id, cfg=cfg).unwrapped
        try:
            with torch.no_grad():
                data = record(env, app, args, checkpoint)
            rows, stats = summarize(data, preparation)
            mask = np.arange(len(data["end"]))[:, None] >= np.array(
                [r["control_steps"] for r in rows]
            )
            for values in data.values():
                values[mask] = 0
            report = dict(
                protocol=f"{identity['vision_mode']}-handoff-v1",
                ball_source=("simulated position truth" if identity["vision_mode"] == PRIVILEGED_BALL
                             else "relative-depth camera"),
                command=command,
                policy_sha256=sha(snapshot),
                planner_update=checkpoint["updates"],
                identity=identity,
                low_level=env.low_level_metadata,
                deterministic=not args.sample,
                seed=args.seed,
                runtime=env.body.versions,
                **stats,
            )
        finally:
            env.close()
        np.savez_compressed(out / "controls.npz", **data)
        with (out / "shots.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report["checksums"] = {
            name: sha(out / name) for name in ("shots.csv", "controls.npz")
        }
        (out / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(json.dumps(stats), out, flush=True)


if __name__ == "__main__":
    main()
