"""Run the three frozen goalkeeper controllers together in one native Newton scene."""

from contextlib import ExitStack
from hashlib import file_digest
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import monotonic, sleep

import torch
from torch import nn

from shoumen.evaluate_skills import SKILL_IDS, load_policy
from shoumen.kit_process import _kit_environment, native_lab_python, open_native_kit
from shoumen.learning.imitation import imitation_mode_from, saved_imitation_identity, verify_imitation_identity
from shoumen.learning.reward_profiles import reward_profile_from, saved_reward_identity, verify_reward_identity
from shoumen.learning.motion import SKILL_NAMES


DEFAULT_RUN = Path("runs/leg50_kd1/paper_newton_gpu4096")
GRIP_RUN = Path("runs/leg50_kd1/paper_newton_gpu4096_grip_v1")
PREPARED_RUN = GRIP_RUN.with_name("paper_newton_gpu4096_grip_v2")


def checkpoint_group(directory):
    """Pin one committed generation before reading the three policy files."""
    if directory is None:
        incoming = Path("incoming/checkpoint")
        directory = next((p for p in (PREPARED_RUN, GRIP_RUN, DEFAULT_RUN) if (p / "progress.json").is_file()), incoming)
    directory = Path(directory).expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"No three-skill checkpoint directory at {directory}. Choose a run or milestone with --checkpoint-dir.")
    manifest = directory / "manifest.json"
    if manifest.is_file():
        return directory, json.loads(manifest.read_text())
    progress = directory / "progress.json"
    if not progress.is_file():
        return directory, None  # A separately exported group of three .pt files.
    committed = json.loads(progress.read_text())
    update = f"update_{committed['updates']:07d}"
    if not committed["all_skills_at_update"]:
        generation = sum(info["updates"] for info in committed["skills"].values())
        update += f"_g{generation:07d}"
    snapshot = directory / committed.get("final_milestone", f"milestones/{update}")
    if (snapshot / "manifest.json").is_file():
        return snapshot, json.loads((snapshot / "manifest.json").read_text())
    # Some runs only have rolling files (e.g. immediately after an import).
    # Comparing each loaded file to the same progress record detects a concurrent save.
    return directory, committed


def load_skill_actors(directory, *, fingerprint=False):
    directory, manifest = checkpoint_group(directory)
    actors, metadata = [], {}
    identity = saved_imitation_identity(manifest) if manifest is not None else None
    reward = saved_reward_identity(manifest) if manifest is not None else None
    for skill in SKILL_IDS:
        name = SKILL_NAMES[skill]
        checkpoint = directory / f"{name}.pt"
        if fingerprint:
            with checkpoint.open("rb") as stream:
                sha256 = file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
                policy, info = load_policy(stream, skill)
            info.update(checkpoint=str(checkpoint), sha256=sha256)
        else:
            policy, info = load_policy(checkpoint, skill)
        if identity is None:
            identity = saved_imitation_identity(info)
            reward = saved_reward_identity(info)
        verify_imitation_identity(info, identity, checkpoint)
        verify_reward_identity(info, reward, checkpoint)
        if manifest is not None:
            entry = manifest["skills"].get(name, {})
            if entry.get("checkpoint") != f"{name}.pt" or any(
                entry.get(key) != info[key] for key in ("updates", "sample_steps", "seed")
            ):
                raise ValueError(f"{name}.pt does not match the committed group at {directory}. Choose a frozen milestone.")
        # Same deterministic tanh(mean) action as Policy.act, without the critic or exploration.
        actors.append(nn.Sequential(policy.actor, policy.mean, nn.Tanh()).eval())
        metadata[name] = info
    if manifest is None and len({info["updates"] for info in metadata.values()}) != 1:
        raise ValueError("The exported policies have different updates. Supply their published milestone and manifest.")
    return directory, actors, metadata


def native_play_runtime(option, argv):
    """Select the Kit release before importing native training assets or opening USD."""
    root = Path(__file__).resolve().parents[2]
    requested = option or os.environ.get("SHOUMEN_ISAACSIM_PYTHON")
    try:
        paired = version("isaaclab") == "3.0.0" and version("isaacsim") == "6.2.0.0"
    except PackageNotFoundError:
        paired = False
    current = Path(sys.executable).absolute()
    kit = current if paired else native_lab_python(root)
    if requested:
        kit = Path(requested).expanduser().absolute()
    if not kit.is_file() or (kit == current and not paired):
        raise ValueError("Three-environment play requires Isaac Lab 3.0.0 with Isaac Sim 6.2.0.0. Select its Python with --kit-python.")
    if kit != current:
        script = root / "scripts/play.py"
        entry = [str(script)] if script.is_file() else ["-m", "shoumen.play"]
        os.execve(str(kit), [str(kit), "-u", *entry, *argv], _kit_environment())


def _record_boundary(app, control, signal, acknowledgement):
    """Keep the rendered windows live while the recorder starts or closes."""
    (control / signal).touch()
    deadline = monotonic() + 45
    while not (control / acknowledgement).is_file():
        if not app.is_running() or monotonic() >= deadline:
            raise RuntimeError(f"Recorder did not acknowledge {signal}")
        app.update()
        sleep(0.02)


@torch.inference_mode()
def _loop(app, env, actors, view, cycles, smoke, recording=None, guides=None):
    from shoumen.sim.low_level import CONTROL_HZ, EPISODE_STEPS

    observations, _ = env.reset()
    actors = [actor.to(env.device) for actor in actors]
    rows = [env.core.skill_slices[skill] for skill in SKILL_IDS]
    if rows != [slice(i, i + 1) for i in range(3)]:
        raise RuntimeError(f"Unexpected environment-to-policy assignment: {rows}")
    # Render after the camera rig has followed this frame's robot pose.
    env.render_enabled = False
    frames = 0
    completed = [0, 0, 0]
    active_steps = [0, 0, 0]
    episode_steps = [0, 0, 0]
    last_lengths = [0, 0, 0]
    if guides:
        from shoumen.play_traces import native_frames
    stage_names = ("wait", "skill", "recover")
    timeline = None
    if view is not None:
        import omni.timeline

        timeline = omni.timeline.get_timeline_interface()
        timeline.play()
        view.update(["wait"] * 3, env.episode_sides.tolist(), env.episode_counts.tolist())
        env.sim.render()
        print("Isaac Sim playback ready. Use the timeline to pause or resume all three environments.", flush=True)
        if recording is not None:
            _record_boundary(app, recording, "ready", "capturing")
    while app.is_running() and (cycles is None or min(completed) < cycles):
        if timeline is not None and not timeline.is_playing():
            app.update()
            sleep(0.01)
            continue
        started = monotonic()
        inputs = observations["policy"]
        actions = torch.cat([actor(inputs[lane]) for actor, lane in zip(actors, rows, strict=True)])
        observations, _, terminated, truncated, info = env.step(actions)
        frames += 1
        status = torch.stack((info["stage"], env.episode_sides, env.episode_counts, terminated | truncated)).T.tolist()
        stages, sides, episodes = [], [], []
        for i, (stage, side, episode, done) in enumerate(status):
            completed[i] += int(done)
            episode_steps[i] += 1
            if done:
                last_lengths[i] = episode_steps[i]
                episode_steps[i] = 0
            active_steps[i] += int(stage == 1)
            stages.append("wait" if done else stage_names[stage])
            sides.append(side)
            episodes.append(episode)
        if guides:
            labels = [guide.update(frame) for guide, frame in zip(guides, native_frames(env, 3), strict=True)]
            if view is not None:
                view.update_traces(labels)
        if view is not None:
            view.update(stages, sides, episodes)
            env.sim.render()
            sleep(max(0, 1 / CONTROL_HZ - (monotonic() - started)))
        if (smoke or recording is not None) and (
            bool(info["simulation_invalid"].any()) or frames > (cycles + 1) * EPISODE_STEPS
        ):
            raise RuntimeError("Three-skill playback encountered an invalid state or failed to repeat.")
    if (smoke or recording is not None) and (min(completed) < cycles or min(active_steps) == 0):
        raise RuntimeError("The three controllers did not all execute a skill and repeat their episodes.")
    if recording is not None:
        _record_boundary(app, recording, "finished", "captured")
    return dict(control_frames=frames, control_hz=CONTROL_HZ, completed_episodes=completed, last_episode_steps=last_lengths,
                active_control_steps=active_steps, trace_samples=[g.max_samples for g in guides or []])


def play_skills(args):
    from shoumen.perception.d435i import d435i_profile

    recording = args.record_control
    directory, actors, metadata = load_skill_actors(args.checkpoint_dir or args.checkpoint,
                                                   fingerprint=recording is not None)
    first_policy = metadata[SKILL_NAMES[SKILL_IDS[0]]]
    identity = saved_imitation_identity(first_policy)
    reward = saved_reward_identity(first_policy)
    print(f"Isaac Sim three-skill play · {directory}", flush=True)
    for i, (name, info) in enumerate(metadata.items()):
        print(f"env_{i}: {name} · update {info['updates']} · {info['sample_steps']:,} samples", flush=True)
    cycles = args.cycles or (2 if args.headless_smoke else None)
    torch.set_num_threads(1)
    kit_args = "--/app/settings/persistent=0" if recording is not None else ""
    with open_native_kit(args.device, args.headless_smoke, num_envs=3, physics="newton", kit_args=kit_args) as app:
        from shoumen.tasks.goalkeeper_direct.config.t1.native_play_env import open_skill_play_task

        with open_skill_play_task(seed=args.seed, randomize=not args.nominal, urdf=args.urdf,
                                  device=args.device, side=args.side, full_episode=args.full_episode,
                                  imitation_mode=imitation_mode_from(identity),
                                  reward_profile=reward_profile_from(reward)) as env:
            with ExitStack() as stack:
                view, guides = None, None
                if args.traces:
                    from shoumen.play_traces import play_traces
                    guides = stack.enter_context(play_traces(env.sim.stage, 3))
                if not args.headless_smoke:
                    from shoumen.play_scene import play_scene

                    view = stack.enter_context(play_scene(
                        env, camera=args.camera, calibration=args.calibration,
                        camera_profile=d435i_profile(intrinsics=args.camera_intrinsics),
                        head_skill=args.head_skill, traces=args.traces))
                report = _loop(app, env, actors, view, cycles, args.headless_smoke, recording, guides)
                # Kit can exit the process at shutdown, so persist the result while it is alive.
                report.update(checkpoint_dir=str(directory), policies=metadata, side=args.side, seed=args.seed,
                              full_episode=args.full_episode,
                              **identity, **reward)
                if args.work_dir:
                    args.work_dir.mkdir(parents=True, exist_ok=True)
                    path = Path(mkdtemp(prefix="session-", dir=args.work_dir)) / "playback.json"
                    path.write_text(json.dumps(report, indent=2) + "\n")
                    print(f"Playback summary: {path}")
                print(json.dumps(report), flush=True)
