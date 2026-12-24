"""Train the T1 goalkeeper with the installed RSL-RL PPO implementation."""

from argparse import ArgumentParser
from contextlib import suppress
import json
import os
from pathlib import Path
import sys

import torch

from shoumen.learning.imitation import KEEPER_V1, imitation_mode_from
from shoumen.learning.motion import SKILL_NAMES
from shoumen.learning.reward_profiles import FIFTY_HZ, reward_profile_from
from shoumen.rsl_budget import PAPER_STEPS_PER_SKILL, resolve_target
from shoumen.tasks.goalkeeper_direct.config.t1 import NEWTON_BATCH_TASK_ID, NEWTON_TASK_IDS
from shoumen.train import TRAINABLE_SKILLS


DEFAULT_RUN = Path("runs/50-recovery-realign")


def main(argv=None, *, native_kit=False):
    parser = ArgumentParser(description=__doc__)
    names = {SKILL_NAMES[skill]: skill for skill in TRAINABLE_SKILLS}
    tasks = {NEWTON_BATCH_TASK_ID: TRAINABLE_SKILLS,
             **{name: (names[key.lower()],) for key, name in NEWTON_TASK_IDS.items()}}
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task", choices=tasks)
    selection.add_argument("--skill", choices=["all", *names], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=4096)
    parser.add_argument("--horizon", type=int, default=40)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps-per-skill", type=int,
                        help=f"Cumulative valid control samples used by PPO per skill (default {PAPER_STEPS_PER_SKILL:,})")
    budget.add_argument("--total-updates", "--max_iterations", type=int,
                        help="Stop after this cumulative number of PPO updates per skill")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--physics", choices=("newton",), default="newton")
    parser.add_argument("--imitation-mode", choices=(KEEPER_V1,), default=KEEPER_V1,
                        help="Use the 50 Hz Keeper prior from the very first rollout.")
    parser.add_argument("--reward-profile", choices=(FIFTY_HZ,), default=FIFTY_HZ,
                        help="Train a single 50 Hz policy per skill with 500 Hz physics.")
    parser.add_argument("--soft-landing", action="store_true", default=None,
                        help="Reduce abrupt braking, foot load and descent after Dive/Jump interception. Use a new output.")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--resume-from", type=Path, help="Resume a matching frozen 50 Hz PPO milestone")
    sources.add_argument("--from-scratch", action="store_true", help="Require an empty output directory")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="Use the same training seed for all selected skills")
    seeds.add_argument("--skill-seeds", type=int, nargs=3, metavar=("SIDESTEP", "DIVE", "JUMP"),
                       help="Choose one training seed for each of the three skills")
    from shoumen.sim import tracker_dr
    tracker_dr.add_arguments(parser)
    randomization = parser.add_mutually_exclusive_group()
    randomization.add_argument("--nominal", action="store_true", default=None)
    randomization.add_argument("--randomize", action="store_false", dest="nominal")
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--milestone-base", type=int)
    parser.add_argument("--milestone-every", "--save-interval", type=int,
                        help="Save weights, Adam and a frozen milestone every N updates (new runs: 250)")
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--gui", action="store_true", help="Open the Isaac Lab training scene in Isaac Sim")
    display.add_argument("--headless", action="store_false", dest="gui", default=False)
    parser.add_argument("--view-skill", choices=[*names, "all"], help="Show one world of a skill, or all worlds")
    args = vars(parser.parse_args(argv))
    try:
        args["total_updates"], args["steps_per_skill"] = resolve_target(args["total_updates"], args["steps_per_skill"])
    except ValueError as exc:
        parser.error(str(exc))
    task, skill = args.pop("task"), args.pop("skill")
    skills = tasks[task] if task else TRAINABLE_SKILLS if skill == "all" else (names[skill],)
    if args["skill_seeds"] is not None:
        if set(skills) != set(TRAINABLE_SKILLS):
            parser.error("--skill-seeds requires all three skills")
        args["skill_seeds"] = dict(zip(TRAINABLE_SKILLS, args["skill_seeds"], strict=True))
    gui = args.pop("gui")
    physics = args.pop("physics")
    try:
        preset, disabled = args.pop("dr_preset"), args.pop("dr_disable")
        if disabled and preset is None:
            preset = tracker_dr.DEFAULT_PRESET
        custom = tracker_dr.request(preset, disabled, nominal=args["nominal"])
    except ValueError as exc:
        parser.error(str(exc))
    if custom:
        args["tracker_dr"] = custom
        args["nominal"] = False
    if not native_kit:
        from shoumen.kit_process import _kit_environment, native_lab_python
        root = Path(__file__).resolve().parents[2]
        kit = Path(os.environ.get("SHOUMEN_ISAACSIM_PYTHON", native_lab_python(root)))
        if not kit.is_file():
            parser.error("Install Isaac Lab 3.0 with its Isaac Sim extra and set SHOUMEN_ISAACSIM_PYTHON")
        os.execve(str(kit), [str(kit), "-u", str(root / "scripts/train_native.py"),
                            *(sys.argv[1:] if argv is None else argv)], _kit_environment())
    if args["output"] is None:
        args["output"] = DEFAULT_RUN
    if args["view_skill"] is not None and not gui:
        parser.error("--view-skill requires --gui")
    if gui and args["view_skill"] is None:
        args["view_skill"] = "all"
    if args["view_skill"] not in (None, "all") and names[args["view_skill"]] not in skills:
        parser.error("--view-skill must select one of the skills being trained")
    try:
        device = torch.device(args["device"])
    except RuntimeError as exc:
        parser.error(str(exc))
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("The T1 trainer requires CUDA. Use --device cuda:0 with a visible GPU.")
    output = args["output"].expanduser().resolve()
    scratch = args.pop("from_scratch")
    if scratch and output.exists() and any(output.iterdir()):
        parser.error("--from-scratch requires an empty output directory")
    if (output / "run.json").is_file():
        options = json.loads((output / "run.json").read_text())
        if (imitation_mode_from(options) != KEEPER_V1 or reward_profile_from(options) != FIFTY_HZ
                or options.get("physics") != physics or options.get("trainer") != "rsl_rl"):
            parser.error("Use a separate --output for a new 50hz Keeper run.")
    elif custom is None and args["resume_from"] is None and not args["nominal"]:
        # An existing run resumes with its saved spec, even if it was an ablation.
        args["tracker_dr"] = tracker_dr.request(tracker_dr.DEFAULT_PRESET)
        args["nominal"] = False
    from shoumen.rsl_runner import train_rsl_gpu
    from shoumen.tasks.goalkeeper_direct.config.t1.native_train_env import open_native_newton_task

    with suppress(KeyboardInterrupt):
        train_rsl_gpu(skills, physics=physics, env_factory=open_native_newton_task, **args)
