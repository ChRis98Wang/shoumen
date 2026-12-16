"""Shorten curve preview or reduce the residual relative to the trained controller.

Run with the Isaac Lab Kit interpreter. This diagnostic never edits a policy,
never runs an optimizer, and cannot serve as the standard acceptance report.
"""

import json
import shlex
import shutil
import sys
import time
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

if __package__:
    from .compare_eval import check_commands, digest, metadata, paired_score, read_part
else:
    from compare_eval import check_commands, digest, metadata, paired_score, read_part

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shoumen.timing import ACTION_STEPS, PREPARATION_STEPS
from shoumen.learning.reward_profiles import FIFTY_HZ


@dataclass(frozen=True)
class Assist:
    hold: int
    ramp: int
    floors: tuple[float, float, float]

    def __post_init__(self):
        if (
            self.hold < 0
            or self.ramp <= 0
            or len(self.floors) != 3
            or any(not 0 <= x <= 1 for x in self.floors)
        ):
            raise ValueError(
                "Use a nonnegative hold, positive ramp and three fractions in [0,1]"
            )

    def scale(self, finished, index):
        # finished counts recovery windows BEFORE the current control.
        mix = ((finished + 1 - self.hold) / self.ramp).clamp(0, 1)
        return 1 - (1 - self.floors[index]) * mix


def scaled_actor(actor, core, skill, index, steps, assist):
    """The core still applies its own recovery scale after this extra multiplier."""
    lane = core.skill_slices[skill]

    def act(obs):
        finished = core._frame[lane] - core._start[lane] - steps
        return actor(obs) * assist.scale(finished, index)[:, None]

    return act


@dataclass(frozen=True)
class Preview:
    steps: int

    def __post_init__(self):
        if not 0 <= self.steps < PREPARATION_STEPS:
            raise ValueError(f"Keep 0 to {PREPARATION_STEPS - 1} final preparation windows")


def preview_actor(actor, core, skill, preview):
    """Hide the early part of the regular preview, including its negative phase."""
    import torch

    lane = core.skill_slices[skill]

    def act(obs):
        if obs.ndim != 2 or obs.shape[1] != 438:
            raise ValueError("Curve preview requires the 438-feature grip controller")
        age = core._frame[lane] - core._start[lane]
        hide = (age >= -PREPARATION_STEPS) & (age < -preview.steps)
        # Use only the actor's P0. Never inject new points from the simulator.
        waiting = torch.cat((obs[:, :3].repeat(1, 5), torch.zeros_like(obs[:, 15:16])), dim=1)
        command = torch.where(hide[:, None], waiting, obs[:, :16])
        return actor(torch.cat((command, obs[:, 16:]), dim=1))

    return act


def intervention_metadata(assist):
    """Give both the replay configuration and its standalone summary the same units."""
    if isinstance(assist, Preview):
        return dict(version="preparation-preview-v2", action="shortened curve and phase preview, tanh(mean)",
                    assist=asdict(assist), baseline_preview_steps=PREPARATION_STEPS)
    return dict(version="assisted-recovery-v2", action="additional residual scaling, tanh(mean)",
                assist=asdict(assist), floors_relative_to="built_in_recovery_scale")


def paired_summary(pairs):
    metrics = (
        "key_hit",
        "combined_key_hit",
        "all_steps_hit",
        "truncated",
        "stable_last_second",
        "episode_pass",
        "strict_pass",
        "strict_facing_pass",
    )
    groups = {"all": pairs}
    for a, b in pairs:
        keys = ("skill", "side", "batch_seed", "lane", "trial")
        if any(a[k] != b[k] for k in keys):
            raise ValueError("Different lanes in intervention and reference")
        groups.setdefault(a["skill"] + "_" + a["side"], []).append((a, b))
    if len(groups) != 7:
        raise ValueError("Need both sides for three skills")
    summary = {
        k: {m: paired_score(rows, m) for m in metrics} for k, rows in groups.items()
    }
    for name, rows in groups.items():

        def event(row):
            error = row["error_01_m"]
            return {"first_step_hit": error is not None and error <= 0.10}

        summary[name]["first_step_hit"] = paired_score(
            ((event(a), event(b)) for a, b in rows), "first_step_hit"
        )
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "reference", type=Path, help="A complete randomized scripts/eval.py output"
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="New, separate diagnostic directory"
    )
    parser.add_argument(
        "--hold", type=int, help=f"Recovery controls before extra scaling (default {ACTION_STEPS})"
    )
    parser.add_argument(
        "--ramp", type=int, help=f"Controls to reach the extra multipliers (default {ACTION_STEPS})"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--floors", type=float, nargs=3, metavar=("SIDE", "DIVE", "JUMP"),
        help="Multiply the built-in recovery scale by these fractions in [0,1]. "
             "Use 1 to preserve the trained schedule, 0 to fade to stance.",
    )
    mode.add_argument(
        "--preview-steps",
        type=int,
        choices=range(PREPARATION_STEPS),
        help=f"Keep this many of the final {PREPARATION_STEPS} preview steps. Use 0 to mask all preview.",
    )
    parser.add_argument("--save-traces", action="store_true")
    args = parser.parse_args()
    preview = args.preview_steps is not None
    if preview and (args.hold is not None or args.ramp is not None):
        parser.error("--hold and --ramp are only available with --floors")
    assist = (
        Preview(args.preview_steps)
        if preview
        else Assist(
            ACTION_STEPS if args.hold is None else args.hold,
            ACTION_STEPS if args.ramp is None else args.ramp,
            tuple(args.floors),
        )
    )
    reference = args.reference.resolve()
    report, source = metadata(reference)
    cfg = report["config"]
    if not cfg["randomize"] or cfg["suppress_pulse"] or cfg["action"] != "tanh(mean)":
        parser.error("Use an unmodified randomized policy evaluation")
    if any(digest(ROOT / k) != value for k, value in source.items()):
        parser.error("Evaluation source changed. Use the matching source snapshot")
    command = shlex.join([sys.executable, *sys.argv])
    sys.argv[:] = sys.argv[:1]

    import torch
    from evaluate_milestone import asset_identity, milestone_hashes, validate_milestone

    from shoumen.eval_metrics import score_batch
    from shoumen.eval_native import collect, set_evaluation_curves, validate_trace
    from shoumen.eval_report import EvaluationOutput
    from shoumen.evaluate_skills import SKILL_IDS, SKILL_STEPS
    from shoumen.kit_process import open_native_kit
    from shoumen.play_skills import load_skill_actors

    torch.set_num_threads(1)
    device = cfg["device"]
    if (
        not device.startswith("cuda")
        or torch.cuda.get_device_name(device) != cfg["gpu"]
    ):
        parser.error("Repeat on the reference CUDA device")
    checkpoint, urdf = Path(cfg["checkpoint_dir"]), Path(cfg["urdf"])
    asset = asset_identity(urdf)
    if asset != cfg["asset"] or milestone_hashes(checkpoint) != cfg["weights"]:
        parser.error("Reference asset or checkpoint fingerprint changed")
    validate_milestone(checkpoint, asset)
    _, actors, actor_meta = load_skill_actors(checkpoint, fingerprint=True)
    if actor_meta != cfg["checkpoint_metadata"]:
        parser.error("Actor metadata differs from the reference")
    if any(m["reward_profile"] != FIFTY_HZ for m in actor_meta.values()):
        parser.error("Use the 50 Hz Keeper evaluation for this diagnostic")
    output = args.out_dir.resolve()
    if output.is_relative_to(reference) or output.is_relative_to(checkpoint):
        parser.error("Choose a separate output directory")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(__file__, output / "probe_recovery.py")
    record = EvaluationOutput(output, False)
    protocol = {
        k: v for k, v in cfg.items() if k not in ("source", "command", "started")
    }
    protocol.update(
        **intervention_metadata(assist),
        reference=str(reference),
        reference_sha256=digest(reference / "report.json"),
        source_sha256=cfg["source"]["sha256"],
        intervention_sha256=digest(Path(__file__)),
        save_traces=args.save_traces,
    )
    record.configure(protocol, command, datetime.now().astimezone().isoformat())
    pairs = []
    maxima = []
    n = cfg["num_envs"]
    meta = next(iter(actor_meta.values()))
    with open_native_kit(device, True, num_envs=n, physics="newton") as app:
        from shoumen.tasks.goalkeeper_direct.config.t1.native_train_env import (
            open_native_newton_task,
        )

        with open_native_newton_task(
            n,
            skills=SKILL_IDS,
            seed=cfg["batch_plan"][0]["seed"],
            randomize=True,
            urdf=urdf,
            device=device,
            imitation_mode=meta["imitation_mode"],
            reward_profile=meta["reward_profile"],
            tracker_dr=cfg.get("tracker_dr"),
        ) as env:
            set_evaluation_curves(env.core, cfg.get("baseline_curves", False))
            record.runtime(env)
            if json.loads((output / "runtime.json").read_text()) != report["runtime"]:
                raise ValueError("Simulation runtime does not match")
            wrappers = [
                preview_actor(a.to(device).requires_grad_(False), env.core, s, assist)
                if preview
                else scaled_actor(
                    a.to(device).requires_grad_(False),
                    env.core,
                    s,
                    i,
                    SKILL_STEPS,
                    assist,
                )
                for i, (a, s) in enumerate(zip(actors, SKILL_IDS, strict=True))
            ]
            for batch in report["batches"]:
                spec = batch["spec"]
                refinputs, original = read_part(reference, batch)
                started = time.monotonic()
                if not app.is_running():
                    raise InterruptedError("Kit closed")
                inputs, trace = collect(env, wrappers, spec)
                validate_trace(inputs, trace)
                maxima.append(check_commands(refinputs, inputs, False))
                rows = score_batch(inputs, trace, spec)
                pairs.extend(zip(original, rows, strict=True))
                record.save_batch(
                    {"spec": spec, "seconds": time.monotonic() - started},
                    rows,
                    inputs,
                    trace if args.save_traces else None,
                )
                print(f"Completed {len(pairs)} intervention comparisons", flush=True)
        # Kit may end the Python process when it closes. Publish while it is still open.
        if (
            milestone_hashes(checkpoint) != cfg["weights"]
            or asset_identity(urdf) != asset
        ):
            raise ValueError("Weights or asset changed during the probe")
        write_results(output, cfg, assist, pairs, maxima)


def write_results(output, cfg, assist, pairs, maxima):
    preview = isinstance(assist, Preview)
    results = {
        "assisted": True,
        "standard_acceptance": False,
        **intervention_metadata(assist),
        "seed": cfg["seed"],
        "update": cfg["update"],
        "groups": paired_summary(pairs),
        "max_origin_mm_shape_um_height_mm": np.max(maxima, axis=0).tolist(),
    }
    (output / ("preview.json" if preview else "assisted.json")).write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    print("Diagnostic only. Keep the standard evaluation separate.")
    print(json.dumps(results["groups"]["all"]), flush=True)


if __name__ == "__main__":
    main()
