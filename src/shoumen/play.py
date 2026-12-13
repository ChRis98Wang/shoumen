"""Run a goalkeeper policy online and display its live state in NVIDIA Isaac Sim."""

from argparse import ArgumentParser, SUPPRESS
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from time import sleep

import numpy as np
import torch

from shoumen.kit_process import _finish_viewer, _kit_environment, _kit_python
from shoumen.evaluate_skills import load_policy
from shoumen.learning.imitation import imitation_mode_from
from shoumen.learning.motion import SKILL_NAMES
from shoumen.learning.reward_profiles import reward_profile_from
from shoumen.assets.asset import DEFAULT_URDF
from shoumen.sim.gym_env import resolve_skill, scalar_skill_env, task_id


def _default_checkpoint(skill):
    from shoumen.play_skills import GRIP_RUN, PREPARED_RUN, checkpoint_group

    for run in (PREPARED_RUN, GRIP_RUN):
        if (run / "progress.json").is_file():
            return checkpoint_group(run)[0] / f"{skill}.pt"
    experiment = Path("runs/leg50_kd1")
    for gpu in (experiment / "rsl_rl_gpu8192", experiment / "gpu8192", experiment / "gpu4096"):
        evaluation = gpu / "latest_evaluation.json"
        if evaluation.is_file():
            directory = Path(json.loads(evaluation.read_text(encoding="utf-8"))["directory"])
            checkpoint = directory / f"{skill}.pt"
            if checkpoint.is_file():
                return checkpoint
        checkpoint = gpu / f"{skill}.pt"
        if (gpu / "progress.json").is_file() and checkpoint.is_file():
            return checkpoint
    day_status = experiment / "day" / "day_status.json"
    if day_status.is_file():
        completed = json.loads(day_status.read_text(encoding="utf-8")).get("latest_completed_stage")
        if completed:
            checkpoint = Path(completed) / f"{skill}.pt"
            if checkpoint.is_file():
                return checkpoint
    return experiment / "first" / f"{skill}.pt"


def _publish(path, *, poses, names, index, skill, stage, side, samples, trace=None):
    pending = path.with_suffix(".pending")
    with pending.open("wb") as stream:
        np.savez(stream, poses=poses, names=names, frame=index, skill=skill, stage=stage,
                 side=side, checkpoint_steps=samples, **({"trace": trace.pack()} if trace is not None else {}))
    os.replace(pending, path)


@torch.inference_mode()
def play(args):
    from shoumen.perception.d435i import d435i_profile
    from shoumen.perception.usd_replay import write_replay

    torch.set_num_threads(1)
    skill = resolve_skill(args.task)
    name = SKILL_NAMES[skill]
    checkpoint = args.checkpoint or _default_checkpoint(name)
    actor, metadata = load_policy(checkpoint, skill)
    profile = d435i_profile(intrinsics=args.camera_intrinsics)
    kit = _kit_python(args.kit_python)
    with ExitStack() as stack:
        if args.work_dir is None:
            work = Path(stack.enter_context(TemporaryDirectory(prefix="shoumen-kit-")))
        else:
            work = args.work_dir.absolute()
            work.mkdir(parents=True, exist_ok=True)
            # Each invocation owns its control channel; other live viewports stay independent.
            work = Path(mkdtemp(dir=work, prefix="session-"))
        env = stack.enter_context(scalar_skill_env(
            skill, seed=args.seed, randomize=not args.nominal, urdf=args.urdf,
            imitation_mode=imitation_mode_from(metadata), reward_profile=reward_profile_from(metadata),
            sample_gap_commands=False,
        ))
        counter = 0
        episode = 0
        def reset():
            nonlocal episode
            side = (1 if episode % 2 == 0 else -1) if args.side == "alternate" else (1 if args.side == "left" else -1)
            seed = int(np.random.SeedSequence([args.seed, skill, episode, int(side < 0)]).generate_state(1)[0])
            episode += 1
            return env.reset(side=side, seed=seed)

        obs = reset()
        robot = env.core.robot
        ordered = sorted(robot.body_ids, key=robot.body_ids.get)
        ids = [robot.body_ids[n] for n in ordered]
        names = np.asarray(ordered)
        def poses():
            return env.core.manager.get_state_0().body_q.numpy()[ids].copy()

        stage, stream, control = work / "t1.usdc", work / "poses.npz", work / "timeline.txt"
        control.write_text("pause\n", encoding="utf-8")
        initial = poses()
        write_replay(stage, args.urdf, ordered, initial[None], fps=30, camera_profile=profile)
        def publish(values, mode, info=None):
            trace = None
            if args.traces and info is not None:
                from shoumen.play_traces import scalar_frame
                trace = scalar_frame(env, info)
            _publish(stream, poses=values, names=names, index=counter, skill=name, stage=mode,
                     side=int(env.core.side), samples=metadata["sample_steps"], trace=trace)
        publish(initial, "wait")
        command = [str(kit), str(Path(__file__).with_name("kit_view.py")), "--stage", str(stage),
                   "--stream", str(stream), "--control", str(control), "--calibration",
                   str(args.calibration.expanduser().absolute()), "--camera", args.camera]
        if args.headless_smoke:
            command.append("--headless-smoke")
        print(f"Task {args.task} · update {metadata['updates']} · {metadata['sample_steps']} samples\n"
              f"Checkpoint {checkpoint}\nSession {work}\nCalibration {args.calibration.expanduser().absolute()}",
              flush=True)
        process = subprocess.Popen(command, env=_kit_environment())
        stack.callback(_finish_viewer, process)
        pending_reset = False
        while process.poll() is None:
            signal = control.read_text(encoding="utf-8").strip()
            if signal == "stop":
                break
            if signal != "play":
                sleep(0.04)
                continue
            counter += 1
            if pending_reset:
                obs = reset()
                publish(poses(), "wait")
                pending_reset = False
                continue
            action, _, _ = actor.act(torch.from_numpy(obs[None]), deterministic=True)
            obs, _, ended, timed_out, info = env.step(action[0].numpy())
            publish(poses(), info["stage"], info)
            pending_reset = ended or timed_out
        code = process.wait(timeout=60)
        if code != 0:
            raise RuntimeError(f"Isaac Sim exited with code {code}")
        print(json.dumps({"task": args.task, "updates": metadata["updates"], "live_frames": counter,
                          "checkpoint_samples": metadata["sample_steps"], "session": str(work)}), flush=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    from shoumen.tasks.goalkeeper_direct.config.t1 import NEWTON_BATCH_TASK_ID, NEWTON_PLAY_TASK_ID

    group_tasks = ("all", NEWTON_BATCH_TASK_ID, NEWTON_PLAY_TASK_ID)
    parser.add_argument("--task", choices=[*group_tasks, *(task_id(i) for i in (1, 2, 3))],
                        help="Show all three skills (default) or play one named skill")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", type=Path, help="Single-skill .pt, or a three-skill directory")
    weights.add_argument("--checkpoint-dir", type=Path, help="Committed run or frozen milestone with all three .pt files")
    parser.add_argument("--side", choices=("left", "right", "alternate"), default="alternate")
    parser.add_argument("--camera", choices=("overview", "head"), default="overview", help="Main Kit viewport")
    parser.add_argument("--head-skill", choices=SKILL_NAMES[1:], default=None,
                        help="Robot for the D435i preview in the three-environment scene (default: sidestep)")
    parser.add_argument("--calibration", type=Path, default=Path("runs/calibration/head_camera.json"))
    parser.add_argument("--camera-intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"),
                        help="RealSense D435i rectified depth intrinsics for the 848x480 stream")
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--full-episode", action="store_true",
                        help="In three-world Play, keep the original 300-control limit instead of looping after 1 s of recovery")
    parser.add_argument("--nominal", action="store_true", help="Disable dynamics randomization")
    parser.add_argument("--no-traces", dest="traces", action="store_false",
                        help="Hide the Bézier, toe and measured path guides")
    parser.add_argument("--num_envs", "--num-envs", type=int, choices=(1, 3),
                        help="Three native environments by default; one environment for an individual skill")
    parser.add_argument("--device", default="cuda:0", help="CUDA device for native three-environment playback")
    parser.add_argument("--cycles", type=int, help="Exit once each of the three environments completes this many episodes")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--kit-python", type=Path, help="Python from the Isaac Sim installation")
    parser.add_argument("--work-dir", type=Path, help="Retain the playback summary or single-world USD session")
    parser.add_argument("--headless-smoke", action="store_true", help="Verify headless playback and exit")
    parser.add_argument("--record-control", type=Path, help=SUPPRESS)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    single_task = args.task is not None and args.task not in group_tasks
    single_file = args.checkpoint is not None and (
        args.checkpoint.is_file() or (not args.checkpoint.is_dir() and args.checkpoint.suffix == ".pt")
    )
    if args.record_control is not None and (
        single_task or single_file or args.num_envs == 1 or args.headless_smoke or args.cycles is None
    ):
        parser.error("Recording requires three-environment GUI playback with --cycles.")
    if (args.task in group_tasks or args.num_envs == 3 or args.checkpoint_dir) and (
        single_task or single_file or args.num_envs == 1
    ):
        parser.error("Use a three-skill checkpoint directory for three environments, or a single skill and .pt for one.")
    if single_task or single_file or args.num_envs == 1:
        if args.cycles is not None or args.head_skill is not None or (args.checkpoint and args.checkpoint.is_dir()):
            parser.error("--cycles, --head-skill and checkpoint directories apply to three-environment playback.")
        args.task = args.task or task_id(SKILL_NAMES.index(args.checkpoint.stem)
                                        if single_file and args.checkpoint.stem in SKILL_NAMES[1:] else 1)
        play(args)
        return
    if args.cycles is not None and args.cycles < 1:
        parser.error("--cycles must be positive")
    try:
        device = torch.device(args.device)
    except RuntimeError as exc:
        parser.error(str(exc))
    if device.type != "cuda":
        parser.error("Select a CUDA device for native three-environment playback.")
    args.head_skill = args.head_skill or "sidestep"
    from shoumen.play_skills import native_play_runtime, play_skills

    try:
        native_play_runtime(args.kit_python, argv)
        # Kit consumes process arguments as extension and application settings.
        previous = sys.argv
        sys.argv = previous[:1]
        try:
            play_skills(args)
        finally:
            sys.argv = previous
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
