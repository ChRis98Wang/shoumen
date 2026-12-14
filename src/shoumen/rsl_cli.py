"""Train the T1 goalkeeper with the installed RSL-RL PPO implementation."""

from argparse import ArgumentParser
from contextlib import suppress
import errno
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch

from shoumen.learning.imitation import IMITATION_MODES, KEEPER_V1, LEGACY, imitation_mode_from
from shoumen.learning.motion import SKILL_NAMES
from shoumen.learning.reward_profiles import (
    BEZIER_V2, GRIP_PROFILES, GRIP_V1, GRIP_V2, MIGRATION_PARENTS, PAPER_V1, REWARD_PROFILES, reward_profile_from,
)
from shoumen.rsl_budget import PAPER_STEPS_PER_SKILL, resolve_target
from shoumen.sim.gym_env import task_id
from shoumen.tasks.goalkeeper_direct.config.t1 import (
    GPU_TASK_ID, NEWTON_BATCH_TASK_ID, NEWTON_TASK_IDS, PHYSX_BATCH_TASK_ID, PHYSX_TASK_IDS,
)
from shoumen.train import TRAINABLE_SKILLS


DEFAULT_RUN = Path("runs/leg50_kd1/rsl_rl_gpu8192")


def _freeze_original(old_run, new_run):
    """Take a consistent immutable snapshot only after the original trainer releases its lock."""
    from shoumen.train_gpu import _restore_committed

    frozen = new_run / "initialization"
    if (frozen / "manifest.json").is_file():
        return frozen
    with (old_run / ".gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("The previous GPU trainer is still running. Press Ctrl+C in its terminal, "
                               "wait for it to exit, then start this command again.") from exc
        _restore_committed(old_run)
        new_run.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=".initialization-", dir=new_run))
        try:
            metadata = {}
            for skill in TRAINABLE_SKILLS:
                name = SKILL_NAMES[skill]
                path = old_run / f"{name}.pt"
                destination = temporary / path.name
                # Both directories normally reside on the same filesystem. Copy if needed.
                try:
                    os.link(path, destination)
                except OSError:
                    shutil.copy2(path, destination)
                previous = torch.load(destination, map_location="cpu", weights_only=True)
                if previous["skill_id"] != skill:
                    raise ValueError(f"Wrong skill in {path}")
                metadata[name] = {field: previous[field] for field in ("updates", "sample_steps", "seed")}
                metadata[name]["checkpoint"] = path.name
            updates = {row["updates"] for row in metadata.values()}
            if len(updates) != 1:
                raise ValueError("The source checkpoints refer to different PPO updates")
            (temporary / "manifest.json").write_text(json.dumps(dict(
                updates=updates.pop(), all_skills_at_update=True, skills=metadata, source=str(old_run.resolve())
            ), indent=2) + "\n", encoding="utf-8")
            temporary.rename(frozen)
        finally:
            if temporary.exists():
                shutil.rmtree(temporary)
    return frozen


def _freeze_rsl_weights(old_run, new_run):
    """Pin one published generation while the source trainer can keep running."""
    frozen = new_run / "initialization"
    if (frozen / "manifest.json").is_file():
        return frozen
    from shoumen.rsl_runner import _read_source

    new_run.mkdir(parents=True, exist_ok=True)
    for _ in range(3):
        with tempfile.TemporaryDirectory(prefix=".transfer-", dir=new_run) as tmp:
            stage = Path(tmp) / "initialization"
            stage.mkdir()
            progress = json.loads((old_run / "progress.json").read_text())
            if not (progress["all_skills_at_update"] or progress.get("complete")):
                break
            (stage / "manifest.json").write_text(json.dumps({**progress, "source": str(old_run.resolve())}))
            for skill in TRAINABLE_SKILLS:
                name = f"{SKILL_NAMES[skill]}.pt"
                try:
                    os.link(old_run / name, stage / name)
                except OSError as exc:
                    if exc.errno != errno.EXDEV:
                        raise
                    shutil.copyfile(old_run / name, stage / name)
            try:
                for skill in TRAINABLE_SKILLS:
                    _read_source(stage, skill)
            except ValueError:
                # A new source generation can be published between two links.
                continue
            try:
                stage.rename(frozen)
            except OSError:
                if not (frozen / "manifest.json").is_file():
                    raise
            return frozen
    milestones = sorted(p for p in (old_run / "milestones").glob("update_*") if (p / "manifest.json").is_file())
    if milestones:
        return milestones[-1]
    raise RuntimeError(f"No consistent set of skill checkpoints is available in {old_run}")


def main(argv=None, *, native_kit=False):
    parser = ArgumentParser(description=__doc__)
    names = {SKILL_NAMES[skill]: skill for skill in TRAINABLE_SKILLS}
    tasks = {GPU_TASK_ID: TRAINABLE_SKILLS, PHYSX_BATCH_TASK_ID: TRAINABLE_SKILLS, NEWTON_BATCH_TASK_ID: TRAINABLE_SKILLS,
             **{name: (names[key.lower()],) for key, name in NEWTON_TASK_IDS.items()},
             **{task_id(skill): (skill,) for skill in TRAINABLE_SKILLS},
             **{name: (names[key.lower()],) for key, name in PHYSX_TASK_IDS.items()}}
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--task", choices=tasks)
    selection.add_argument("--skill", choices=["all", *names], default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=8192)
    parser.add_argument("--horizon", type=int, default=24)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--steps-per-skill", type=int,
                        help=f"Cumulative valid control samples used by PPO per skill (default {PAPER_STEPS_PER_SKILL:,})")
    budget.add_argument("--total-updates", "--max_iterations", type=int,
                        help="Stop after this cumulative number of PPO updates per skill")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--physics", choices=("newton", "physx", "newton-legacy"),
                        help="Native Isaac Lab Newton XPBD (default), native PhysX, or the original batch trainer.")
    parser.add_argument("--imitation-mode", choices=IMITATION_MODES,
                        help="Resume the saved reference. New grip_v2 runs require keeper_v1 by default. "
                             "Pass video_v1 explicitly for the old reference. New grip_v1 runs use video_v1. "
                             "Other profiles default to legacy.")
    parser.add_argument("--reward-profile", choices=REWARD_PROFILES,
                        help="Training reward profile. Default: saved profile when resuming, paper_v1 for fresh runs.")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--input", dest="source", type=Path, help="Import weights and counters from a frozen milestone")
    sources.add_argument("--resume-from", type=Path, help="Resume native PPO state from a frozen milestone on the same backend")
    sources.add_argument("--from-scratch", action="store_true", help="Initialize new policies in an empty output directory")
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
    if task in (*PHYSX_TASK_IDS.values(), PHYSX_BATCH_TASK_ID):
        task_physics = "physx"
    elif task in (*NEWTON_TASK_IDS.values(), NEWTON_BATCH_TASK_ID) or task is None:
        task_physics = "newton"
    else:
        task_physics = "newton-legacy"
    physics = args.pop("physics") or task_physics
    try:
        custom = tracker_dr.request(args.pop("dr_preset"), args.pop("dr_disable"), nominal=args["nominal"])
    except ValueError as exc:
        parser.error(str(exc))
    if custom:
        if physics != "newton":
            parser.error("Tracker DR requires --physics newton")
        args["tracker_dr"] = custom
        args["nominal"] = False
    if task and task_physics != physics:
        parser.error("The selected task and physics backend differ")
    profile = args["reward_profile"]
    if profile in (BEZIER_V2, *GRIP_PROFILES) and physics != "newton":
        parser.error(f"{profile} requires the native Newton backend")
    if args["imitation_mode"] == KEEPER_V1 and profile not in (None, GRIP_V2):
        parser.error("keeper_v1 requires --reward-profile grip_v2")
    if profile in GRIP_PROFILES:
        if args["imitation_mode"] == LEGACY:
            parser.error(f"{profile} does not support the legacy reference")
        if profile == GRIP_V1 and (args["source"] is not None or args["resume_from"] is not None):
            parser.error("grip_v1 starts a new run and resumes from its own output directory")
    if physics != "newton-legacy" and not native_kit:
        from shoumen.kit_process import _kit_environment, native_lab_python
        root = Path(__file__).resolve().parents[2]
        kit = Path(os.environ.get("SHOUMEN_ISAACSIM_PYTHON", native_lab_python(root)))
        if not kit.is_file():
            parser.error("Install Isaac Lab 3.0 with its Isaac Sim extra and set SHOUMEN_ISAACSIM_PYTHON")
        os.execve(str(kit), [str(kit), "-u", str(root / "scripts/train_native.py"),
                            *(sys.argv[1:] if argv is None else argv)], _kit_environment())
    if args["output"] is None:
        # With an explicit output, the runner reads the saved mode under lock.
        if profile in GRIP_PROFILES and args["imitation_mode"] is None:
            from shoumen.rsl_runner import default_grip_mode

            args["imitation_mode"] = default_grip_mode(profile)
        default_run = DEFAULT_RUN if physics == "newton-legacy" else DEFAULT_RUN.parent / f"{physics}_gpu{args['num_envs']}"
        mode = args["imitation_mode"]
        initial = args["resume_from"] or args["source"]
        if mode is None and initial is not None:
            manifest = initial.expanduser() / "manifest.json"
            if manifest.is_file():
                mode = imitation_mode_from(json.loads(manifest.read_text(encoding="utf-8")))
        suffixes = ([mode] if mode not in (None, LEGACY) else [])
        if profile in (BEZIER_V2, *GRIP_PROFILES):
            suffixes.append(profile)
        args["output"] = default_run.with_name("_".join((default_run.name, *suffixes)))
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
    auto_import = (not scratch and args["imitation_mode"] in (None, LEGACY)
                   and args["reward_profile"] in (None, PAPER_V1)
                   and args["source"] is None and args["resume_from"] is None)
    if (output / "run.json").is_file():
        options = json.loads((output / "run.json").read_text())
        if args["imitation_mode"] is not None and args["imitation_mode"] != imitation_mode_from(options):
            parser.error("The imitation mode differs from this run. Use a separate --output for a new mode.")
        if args["reward_profile"] is not None and args["reward_profile"] != reward_profile_from(options):
            parser.error("The reward profile differs from this run. Use a separate --output for a new reward.")
        if options.get("physics", "newton-legacy") != physics:
            parser.error("Choose a separate output directory for the new physics backend")
        if options.get("trainer") == "gpu_batch":
            parser.error("Use a separate --output for RSL-RL. The selected directory contains the original PPO run.")
    elif profile in MIGRATION_PARENTS and args["resume_from"] is None:
        parser.error(f"Starting {profile} requires --resume-from with a frozen native {MIGRATION_PARENTS[profile]} milestone")
    elif auto_import and physics != "newton-legacy":
        if (DEFAULT_RUN / "progress.json").is_file():
            args["source"] = _freeze_rsl_weights(DEFAULT_RUN, output)
            count = json.loads((args["source"] / "manifest.json").read_text())["updates"]
            print(f"Starting native {physics} from committed skill weights at update {count}. Output: {output}", flush=True)
    elif auto_import and output == DEFAULT_RUN.resolve():
        old_run = output.parent / "gpu8192"
        if (old_run / "progress.json").is_file():
            try:
                args["source"] = _freeze_original(old_run, output)
            except (OSError, RuntimeError, ValueError) as exc:
                parser.error(str(exc))
    from shoumen.rsl_runner import train_rsl_gpu

    if physics != "newton-legacy":
        from shoumen.tasks.goalkeeper_direct.config.t1.native_train_env import open_native_newton_task, open_physx_task

        args["env_factory"] = open_native_newton_task if physics == "newton" else open_physx_task
    with suppress(KeyboardInterrupt):
        train_rsl_gpu(skills, physics=physics, **args)
