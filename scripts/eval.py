"""Evaluate three frozen T1 controllers in Isaac Lab Newton on CUDA."""

from argparse import ArgumentParser
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def arguments():
    from shoumen.assets.asset import DEFAULT_URDF
    from shoumen.play_skills import PREPARED_RUN
    from shoumen.timing import PHYSICS_HZ

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=ROOT / PREPARED_RUN,
                        help="Training run or fixed milestone. The latest committed trio is pinned once.")
    parser.add_argument("--trials-per-side", type=int, default=2048,
                        help="Per skill AND side. Default 2048 gives 12,288 assigned episodes.")
    parser.add_argument("--num-envs", "--num_envs", type=int, default=3072,
                        help="CUDA batch size. At most 6 x trials-per-side worlds are created.")
    parser.add_argument("--seed", type=int, default=20261212, help="Independent base seed for the trial batches")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    from shoumen.sim import tracker_dr
    tracker_dr.add_arguments(parser, evaluation=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--nominal", action="store_true", help="Disable dynamics and sensor randomization")
    mode.add_argument("--no-pulse", action="store_true", help="Keep randomization except the 50 ms external wrench")
    parser.add_argument("--baseline-curves", action="store_true",
                        help="Use the original branch 50 target curves to compare the same physical commands")
    parser.add_argument("--out-dir", type=Path, help="Use a new directory outside the training run")
    parser.add_argument("--save-traces", action="store_true", help="Keep per-control motion and recovery feedback (.npz)")
    parser.add_argument("--landing-report", action="store_true",
                        help=f"Save {PHYSICS_HZ} Hz braking, foot load and descent peaks in landing.json")
    parser.add_argument("--diagnostic-trials-per-side", type=int, default=0, metavar="N",
                        help=f"Keep {PHYSICS_HZ} Hz Newton joint, inertial and contact diagnostics "
                        "for the first N trials per skill and side")
    parser.add_argument("--resume", action="store_true", help="Verify and continue the unfinished batches in --out-dir")
    args = parser.parse_args()
    # A new one-factor ablation must keep all the other deployment domains.
    # Resume an unfinished report with the exact original preset.
    if not (args.nominal or args.no_pulse or args.dr_preset or args.resume):
        args.dr_preset = tracker_dr.DEFAULT_PRESET
    try:
        args.tracker_dr = tracker_dr.request(args.dr_preset, args.dr_disable, nominal=args.nominal,
                                             evaluation=True, no_pulse=args.no_pulse)
    except ValueError as exc:
        parser.error(str(exc))
    if args.no_pulse and not args.resume:
        # Preserve the sampled wrench in inputs.npz for matched comparisons.
        args.tracker_dr = tracker_dr.request(tracker_dr.DEFAULT_PRESET)
    if args.num_envs < 6 or args.trials_per_side < 1 or not 0 <= args.seed < 2**31:
        parser.error("Expected at least 6 environments, positive trials and a 31-bit seed")
    if not 0 <= args.diagnostic_trials_per_side <= args.trials_per_side:
        parser.error("Diagnostic trial count must be between zero and --trials-per-side")
    if args.resume and not args.out_dir:
        parser.error("--resume needs the original --out-dir")
    if args.resume and not (args.out_dir / "config.json").is_file():
        parser.error("The requested output has no config.json")
    if args.out_dir and not args.resume and args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("Output is not empty. Choose a new directory or use --resume.")
    args.num_envs = min(args.num_envs, 6 * args.trials_per_side)
    args.urdf = args.urdf.expanduser().resolve(strict=True)
    return args


def main():
    args = arguments()
    from shoumen.kit_process import native_lab_python, _kit_environment, open_native_kit

    kit = native_lab_python(ROOT).absolute()
    if kit.is_file() and kit != Path(sys.executable).absolute():
        os.execve(str(kit), [str(kit), "-u", str(Path(__file__).resolve()), *sys.argv[1:]], _kit_environment())

    import torch
    from evaluate_milestone import asset_identity, milestone_hashes, validate_milestone, publish
    from shoumen.eval_metrics import CRITERIA, score_batch, summarize_all
    from shoumen.eval_native import collect, inputs_hash, set_evaluation_curves, trial_plan, validate_trace
    from shoumen.eval_report import EvaluationOutput, NATIVE_PROTOCOL, source_snapshot
    from shoumen.evaluate_skills import SKILL_IDS
    from shoumen.timing import EPISODE_STEPS
    from shoumen.learning.front_pair import PAIR_REWARD_WEIGHTS, GAP_TOLERANCE_M, ALIGNMENT_TOLERANCE_M
    from shoumen.learning.grip_v2 import reward_settings
    from shoumen.learning.imitation import KEEPER_V1
    from shoumen.learning.reward_profiles import FIFTY_HZ, clock_identity, reward_identity
    from shoumen.learning.goal_curve import CURVE_PROFILE
    from shoumen.play_skills import checkpoint_group, load_skill_actors

    torch.set_num_threads(1)
    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        raise ValueError("This is a native Newton CUDA evaluation. A working GPU is required.")
    if args.resume:
        record = json.loads((args.out_dir / "config.json").read_text())
        args.landing_report = args.landing_report or record.get("landing_report", False)
        if not args.baseline_curves:
            args.baseline_curves = record.get("baseline_curves", False)
        if args.tracker_dr is None and not args.nominal:
            args.tracker_dr = record.get("tracker_dr")
            args.no_pulse = args.no_pulse or record.get("suppress_pulse", False)
        if "--checkpoint-dir" not in sys.argv and not any(s.startswith("--checkpoint-dir=") for s in sys.argv):
            args.checkpoint_dir = Path(record["checkpoint_dir"])
    directory, manifest = checkpoint_group(args.checkpoint_dir)
    if (not manifest or not manifest.get("all_skills_at_update") or manifest.get("reward_profile") != FIFTY_HZ
            or manifest.get("imitation_mode") != KEEPER_V1):
        raise ValueError("Supply a 50 Hz Keeper milestone with all three skills at one update")
    profile = manifest["reward_profile"]
    asset = asset_identity(args.urdf)
    hashes = milestone_hashes(directory)
    entries = validate_milestone(directory, asset)
    plan = trial_plan(args.num_envs, args.trials_per_side, args.seed)
    training_seeds = {entry["seed"] for entry in entries.values()}
    if training_seeds.intersection([args.seed, *(p["seed"] for p in plan)]):
        raise ValueError("Choose a held-out seed different from the training seeds")
    _, actors, meta = load_skill_actors(directory, fingerprint=True)
    if any(meta[name]["sha256"] != hashes[f"{name}.pt"] for name in entries):
        raise RuntimeError("The checkpoint changed during loading")
    update = manifest["updates"]
    now = datetime.now().astimezone()
    out = args.out_dir or ROOT / "runs/eval" / f"u{update:07d}_{now:%Y%m%d_%H%M%S_%f}"
    out = out.expanduser().resolve()
    if out == directory or directory in out.parents:
        raise ValueError("Use a separate output directory, outside the frozen weights")
    output = EvaluationOutput(out, args.resume)
    settings = reward_settings()
    protocol = dict(
        version=NATIVE_PROTOCOL, checkpoint_dir=str(directory), update=update, weights=hashes,
        checkpoint_metadata=meta, urdf=str(args.urdf), asset=asset, batch_plan=plan,
        seed=args.seed, trials_per_side=args.trials_per_side, num_envs=args.num_envs, baseline_curves=args.baseline_curves,
        evaluation_curve_profile="video_v1" if args.baseline_curves else CURVE_PROFILE,
        evaluation_reward_sha256=reward_identity(FIFTY_HZ)["reward_profile_sha256"],
        randomize=not args.nominal, suppress_pulse=args.no_pulse, save_traces=args.save_traces,
        device=args.device, gpu=torch.cuda.get_device_name(args.device), physics="Newton XPBD",
        episode_steps=EPISODE_STEPS, **clock_identity(),
        actor=str(actors[0]), action="tanh(mean)",
        criteria=asdict(CRITERIA), gap_tol_m=GAP_TOLERANCE_M,
        alignment_tol_m=[0.09, ALIGNMENT_TOLERANCE_M, ALIGNMENT_TOLERANCE_M],
        reward=dict(bezier=settings["base"], keeper=settings["grip"], pair_weights=PAIR_REWARD_WEIGHTS),
        source=source_snapshot(ROOT, out, args.resume),
    )
    if args.diagnostic_trials_per_side:
        protocol["diagnostic_trials_per_side"] = args.diagnostic_trials_per_side
    if args.landing_report:
        protocol["landing_report"] = True
    if "soft_landing" in manifest:
        protocol["soft_landing"] = manifest["soft_landing"]
    if args.tracker_dr:
        protocol["tracker_dr"] = args.tracker_dr
    output.configure(protocol, shlex.join([sys.executable, *sys.argv]), now.isoformat())
    print(f"Frozen update {update} | {6*args.trials_per_side} trials | results {out}", flush=True)
    sys.argv[:] = sys.argv[:1]
    rows, batches = output.completed(plan)
    with open_native_kit(args.device, True, num_envs=args.num_envs, physics="newton") as app:
        from shoumen.tasks.goalkeeper_direct.config.t1.native_train_env import open_native_newton_task
        with open_native_newton_task(args.num_envs, skills=SKILL_IDS, seed=plan[0]["seed"],
                                     randomize=not args.nominal, urdf=args.urdf, device=args.device,
                                     imitation_mode=manifest["imitation_mode"], reward_profile=profile,
                                     tracker_dr=args.tracker_dr) as env:
            actors = [actor.to(args.device).requires_grad_(False) for actor in actors]
            set_evaluation_curves(env.core, args.baseline_curves)
            output.runtime(env)
            for spec in plan[len(batches):]:
                tag = f"Batch {spec['index']+1}/{len(plan)}"

                def progress(step, remaining, elapsed):
                    if not app.is_running():
                        raise InterruptedError("Kit stopped during evaluation")
                    print(f"{tag} | tick {step}/{EPISODE_STEPS} | first episodes active {remaining}"
                          f" | {elapsed:.1f}s", flush=True)

                started = time.monotonic()
                def record_reset():
                    from shoumen.sim.tracker_dr import record
                    record(out, env, role="eval", spec=args.tracker_dr, no_pulse=args.no_pulse,
                           generation=spec["index"], checkpoint={"dir": str(directory), "hashes": hashes},
                           seeds={"evaluation": args.seed, "batch": spec, "plan": plan},
                           asset={"urdf": str(args.urdf), **asset})

                diagnostics = None
                diagnostic_count = min(spec["count"], args.diagnostic_trials_per_side - spec["offset"])
                if diagnostic_count > 0:
                    from shoumen.eval_diagnostics import NewtonDiagnostics

                    diagnostics = NewtonDiagnostics(env, diagnostic_count)
                landing_monitor = None
                if args.landing_report:
                    from shoumen.sim.landing_contact import LandingMonitor

                    landing_monitor = LandingMonitor(env.num_envs, env.device, delegate=diagnostics)
                env.physics_diagnostics = landing_monitor if args.landing_report else diagnostics
                try:
                    cfg, trace = collect(env, actors, spec, progress=progress, no_pulse=args.no_pulse,
                                         on_reset=record_reset, landing_monitor=landing_monitor)
                finally:
                    env.physics_diagnostics = None
                validate_trace(cfg, trace)
                scoring = score_batch(cfg, trace, spec)
                if args.landing_report:
                    from shoumen.eval_landing import add_landing_metrics

                    add_landing_metrics(scoring, trace)
                metadata = dict(spec=spec, inputs_sha256=inputs_hash(cfg), seconds=time.monotonic()-started)
                diagnostic_trace = diagnostics.finish(cfg, trace) if diagnostics is not None else None
                output.save_batch(metadata, scoring, cfg, trace if args.save_traces else None,
                                  diagnostics=diagnostic_trace)
                rows.extend(scoring)
                batches.append(metadata)
                del cfg, trace, diagnostic_trace, diagnostics, landing_monitor
                counts = {k: sum(r[k] for r in rows) for k in ("key_hit", "pair_hit", "episode_pass")}
                publish(out / "progress.json", dict(completed=len(rows), planned=6*args.trials_per_side,
                                                     completed_batches=len(batches), **counts))
                print(f"{tag} | scored {len(rows)} | {counts}", flush=True)
            if len(rows) != args.trials_per_side * 6:
                raise RuntimeError("Evaluation coverage mismatch")
            if milestone_hashes(directory) != hashes or asset_identity(args.urdf) != asset:
                raise RuntimeError("Pinned checkpoint or T1 asset changed during evaluation")
            if args.landing_report:
                from shoumen.eval_landing import landing_report

                publish(out / "landing.json", landing_report(rows, protocol))
                print(f"Landing diagnostics saved at {out / 'landing.json'}", flush=True)
            output.finish(rows, batches, summarize_all(rows))


if __name__ == "__main__":
    main()
