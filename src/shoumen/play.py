"""Play one or all three goalkeeper skills in a live Isaac Lab Newton scene."""

from argparse import ArgumentParser, SUPPRESS
import json
from pathlib import Path
import sys

import torch

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.evaluate_skills import SKILL_IDS
from shoumen.learning.motion import SIDESTEP, SKILL_NAMES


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


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    from shoumen.tasks.manager_based.goalkeeper import NEWTON_BATCH_TASK_ID, NEWTON_PLAY_TASK_ID, NEWTON_TASK_IDS

    group_tasks = ("all", NEWTON_BATCH_TASK_ID, NEWTON_PLAY_TASK_ID)
    single_tasks = {NEWTON_TASK_IDS[SKILL_NAMES[skill].capitalize()]: skill for skill in SKILL_IDS}
    parser.add_argument("--task", choices=[*group_tasks, *single_tasks],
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
                        help="Keep the 300-control limit in three-world playback instead of looping after 1 s of recovery")
    parser.add_argument("--nominal", action="store_true", help="Disable dynamics randomization")
    parser.add_argument("--no-traces", dest="traces", action="store_false",
                        help="Hide the Bézier, toe and measured path guides")
    parser.add_argument("--num_envs", "--num-envs", type=int, choices=(1, 3),
                        help="Three native environments by default; one environment for an individual skill")
    parser.add_argument("--device", default="cuda:0", help="CUDA device for native Newton playback")
    parser.add_argument("--cycles", type=int, help="Exit once each environment completes this many episodes")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--kit-python", type=Path, help="Python from the Isaac Sim installation")
    parser.add_argument("--work-dir", type=Path, help="Retain the playback summary")
    parser.add_argument("--headless-smoke", action="store_true", help="Verify headless playback and exit")
    parser.add_argument("--record-control", type=Path, help=SUPPRESS)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    single_task = args.task in single_tasks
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
        if args.checkpoint is not None and args.checkpoint.is_dir():
            parser.error("Choose a .pt checkpoint for single-skill playback.")
        if single_task:
            skill = single_tasks[args.task]
        elif single_file and args.checkpoint.stem in SKILL_NAMES[1:]:
            skill = SKILL_NAMES.index(args.checkpoint.stem)
        else:
            skill = SIDESTEP
        name = SKILL_NAMES[skill]
        if args.head_skill and args.head_skill != name:
            parser.error(f"The only head camera in this scene is on {name}.")
        args.skills = (skill,)
        args.task = NEWTON_TASK_IDS[name.capitalize()]
        args.head_skill = name
        args.full_episode = True
    else:
        args.skills = SKILL_IDS
        args.head_skill = args.head_skill or "sidestep"
    if args.cycles is not None and args.cycles < 1:
        parser.error("--cycles must be positive")
    try:
        device = torch.device(args.device)
    except RuntimeError as exc:
        parser.error(str(exc))
    if device.type != "cuda":
        parser.error("Select a CUDA device for native Newton playback.")
    from shoumen.play_skills import native_play_runtime, play_skills

    try:
        native_play_runtime(args.kit_python, argv)
        # Kit consumes process arguments as extension and application settings.
        previous = sys.argv
        sys.argv = previous[:1]
        try:
            if len(args.skills) == 1 and args.checkpoint is None:
                args.checkpoint = _default_checkpoint(args.head_skill)
            play_skills(args)
        finally:
            sys.argv = previous
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
