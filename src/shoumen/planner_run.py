"""Training and playback sessions for the native Newton high-level policy."""

from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
from hashlib import file_digest, sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from shoumen.learning.motion import SKILL_NAMES
from shoumen.learning.front_pair import GAP_MIN_M, GAP_MAX_M
from shoumen.learning.rewards import PlannerRewardConfig
from shoumen.learning.grip_v2 import GRIP
from shoumen.learning.shot_reward import catch_identity
from shoumen.planner_modes import PLANNER_REWARDS, PRIVILEGED_BALL, RELATIVE_DEPTH, PAPER_REWARD
from shoumen.learning.planner import (
    ACTION_DIM, CONTINUOUS_ACTION_DIM, CONTROL_HZ, CONTROLS_PER_STEP, OBS_DIM, PLANNER_HZ, SKILLS,
    UpdateVerification, collect_rollout, make_policy, policy_observation, update_policy,
)
from shoumen.perception.relative_track import RelativeTrack
from shoumen.rsl_checkpoints import stop_at_update_boundary
from shoumen.train import _append_metric, _save_checkpoint


CHECKPOINT_FORMAT = "shoumen-planner-ppo-v1"
ROOT = Path(__file__).resolve().parents[2]


def planner_task(mode):
    from shoumen.tasks.goalkeeper_direct.config.t1 import PAPER_PLANNER_TASK_ID, RELATIVE_PLANNER_TASK_ID

    if mode == PRIVILEGED_BALL:
        return PAPER_PLANNER_TASK_ID
    if mode != RELATIVE_DEPTH:
        raise ValueError(f"Invalid Planner vision_mode {mode!r}")
    return RELATIVE_PLANNER_TASK_ID


def _check_protocol(mode, reward, legacy):
    planner_task(mode)
    if reward != PLANNER_REWARDS[mode]:
        raise ValueError(f"{mode} planner_reward must be {PLANNER_REWARDS[mode]}")
    if legacy is not False:
        raise ValueError("The Planner requires grip skills without legacy_baseline")


def _require_environment(env):
    cfg = env.cfg
    _check_protocol(cfg.vision_mode, getattr(cfg, "planner_reward", None), cfg.allow_legacy_skills)
    if cfg.vision_mode == PRIVILEGED_BALL:
        if (env._track is not None or env._camera is not None or getattr(cfg, "predictor_path", None)
                or cfg.calibration or env.catching or not env.gap_conditioned
                or (cfg.paper_reward_per_control_scale, cfg.retention_bonus, cfg.goal_penalty, cfg.fall_penalty)
                != (1.0, 0.0, 0.0, 0.0)):
            raise ValueError("Expected the camera-free paper Planner with frozen Grip skills")
        return
    if not isinstance(getattr(env, "_track", None), RelativeTrack):
        raise ValueError("The relative-depth Planner requires an active RelativeTrack predictor")
    predictor_for_launch(getattr(cfg, "predictor_path", None), None)
    predictor = env._track.predictor
    if predictor.training or any(p.requires_grad or p.grad is not None for p in predictor.parameters()):
        raise RuntimeError("Relative predictor must be frozen")
    if env._track.cnn and (env._camera.detector is not env._track.detector
                           or predictor.image_encoder.training
                           or env._camera.detector.model is not predictor.image_encoder):
        raise RuntimeError("The frozen CNN is not the active camera detector")


def predictor_for_launch(explicit, checkpoint):
    if explicit is None and checkpoint is None:
        raise ValueError("Pass --predictor with the frozen 13/14/15 GRU")
    path = Path(explicit) if explicit is not None else Path(checkpoint).with_name("predictor.pt")
    if not path.is_file():
        raise ValueError("Missing predictor.pt next to the Planner. Supply --predictor.")
    return str(path.resolve())


def _store_predictor(path, cfg, expected_sha):
    data = Path(cfg.predictor_path).read_bytes()
    if sha256(data).hexdigest() != expected_sha:
        raise ValueError("Frozen predictor changed after initialization")
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Output already contains a different predictor.pt")
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(path)


def _relative_identity(env) -> dict:
    from shoumen.perception.ego_depth import EGO
    from shoumen.perception.ego_fusion import FORECAST_STEPS, fusion_layout

    if sha256(Path(env.cfg.predictor_path).read_bytes()).hexdigest() != env._track.sha256:
        raise ValueError("Frozen predictor changed after initialization")
    with Path(env.cfg.calibration).open("rb") as stream:
        calibration_hash = file_digest(stream, "sha256").hexdigest()
    if env._track.fused and env._track.calibration_sha256 != calibration_hash:
        raise ValueError("Predictor calibration_sha256 differs from the active camera")
    vision = {"ego_depth": json.loads(json.dumps(asdict(EGO)))}
    vision["ego_depth"].pop("plane_m")
    vision.update(observation_protocol="relative-front-midpoint-imu-gru-v1",
                  action_protocol="wait-for-relative-forecast-conditional-command-v1",
                  predictor_sha256=env._track.sha256, predictor_protocol=env._track.protocol,
                  forecast_steps=list(FORECAST_STEPS), predictor_frozen=True,
                  predictor_shape=[4, env._track.input_dim], gru_hidden_size=64, encoder_imu_noise_rad=.005)
    if env._track.fused:
        vision.update(observation_protocol="relative-front-midpoint-proprio-gru-v2",
                      fused_sensors=fusion_layout(cnn=env._track.cnn, pooled=env._track.pooled))
    if env._track.cnn:
        encoder = env._track.detector.model
        vision.update(observation_protocol=("relative-depth-pool32-proprio-gru-v4" if encoder.pooled
                                            else "relative-depth-cnn-proprio-gru-v3"),
                      cnn_input=[1, *encoder.input_hw], cnn_feature_map=[16, *encoder.output_hw],
                      cnn_threshold=env._track.detector.threshold, cnn_frozen=True)
    return vision | catch_identity() | {"calibration_sha256": calibration_hash}


def _paper_identity():
    root = Path(__file__).parent
    tasks = root / "tasks/goalkeeper_direct/config/t1"
    digest = sha256()
    for path in (root / "learning/rewards.py", root / "learning/observations.py",
                 root / "learning/front_pair.py", root / "learning/planner.py",
                 tasks / "planner_env.py", tasks / "planner_pitch.py", tasks / "paper_planner_env.py"):
        digest.update(path.read_bytes())
    return {
        "planner_reward": PAPER_REWARD, "paper_sha256": digest.hexdigest(),
        "observation_protocol": "sim-initial-frame-xyz-6x30hz-v1",
        "action_protocol": "single-grip-midpoint-gap-v1", "simulation_only": True,
        "calibration_sha256": None, "preparation_steps": GRIP.preparation_steps,
        "ball_history_hz": CONTROL_HZ, "ball_history_length": 6,
    }


def _environment_identity(env) -> dict:
    _require_environment(env)
    vision = _paper_identity() if env.cfg.vision_mode == PRIVILEGED_BALL else _relative_identity(env)
    return {
        "task": planner_task(env.cfg.vision_mode), "vision_mode": env.cfg.vision_mode,
        "low_level_sha256": {name: info["sha256"] for name, info in env.low_level_metadata.items()},
        "legacy_baseline": env.cfg.allow_legacy_skills,
        "obs_dim": OBS_DIM, "action_dim": ACTION_DIM, "continuous_action_dim": CONTINUOUS_ACTION_DIM,
        "planner_hz": PLANNER_HZ, "control_hz": CONTROL_HZ,
        **vision,
        "gap_command_m": [GAP_MIN_M, GAP_MAX_M],
        "retention_protocol": "opposed-front-toes-120deg-100ticks-3controls-v1",
        "paper_reward": getattr(env.cfg, "paper_reward", asdict(PlannerRewardConfig())),
        "paper_reward_per_control_scale": getattr(env.cfg, "paper_reward_per_control_scale", 1 / 180),
        "retention_bonus": getattr(env.cfg, "retention_bonus", 1.0),
        "goal_penalty": getattr(env.cfg, "goal_penalty", 2.0),
        "fall_penalty": getattr(env.cfg, "fall_penalty", 1.0),
    }


def _load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} high-level checkpoint")
    identity = checkpoint.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("Planner checkpoint is missing its identity")
    _check_protocol(identity.get("vision_mode"), identity.get("planner_reward"), identity.get("legacy_baseline"))
    if identity["vision_mode"] == PRIVILEGED_BALL:
        _verify_identity(identity, _paper_identity() | {"task": planner_task(PRIVILEGED_BALL)})
        if "predictor_sha256" in identity:
            raise ValueError("A privileged-ball checkpoint cannot contain a predictor")
    elif not identity.get("predictor_sha256") or identity.get("simulation_only"):
        raise ValueError("Planner checkpoint is missing its frozen predictor identity")
    return checkpoint


def frozen_directory_for_launch(explicit, checkpoint):
    if explicit is not None or checkpoint is None:
        return explicit
    recorded = _load_checkpoint(checkpoint).get("low_level_directory")
    if recorded and Path(recorded).is_dir():
        return recorded
    return None  # Use the packaged or local group and verify its hashes.


def _verify_identity(saved, requested):
    if saved.get("planner_reward") != requested.get("planner_reward"):
        raise ValueError("Planner checkpoint configuration differs: planner_reward")
    differences = [f"{key} (checkpoint {saved.get(key)!r}, requested {value!r})"
                   for key, value in requested.items() if saved.get(key) != value]
    if differences:
        raise ValueError("Planner checkpoint configuration differs: " + ", ".join(differences))


def launch_reward(requested, checkpoint, *, mode=RELATIVE_DEPTH):
    planner_task(mode)
    reward = PLANNER_REWARDS[mode]
    if requested not in (None, reward):
        raise ValueError(f"planner_reward must be {reward}")
    if checkpoint is not None and _load_checkpoint(checkpoint)["identity"]["vision_mode"] != mode:
        raise ValueError("Planner checkpoint configuration differs: vision_mode")
    return reward


def make_env_policy(env, allowed_skills):
    _require_environment(env)
    # This mask only tests column 158 and STAND. For paper the flag is the
    # newest global sample, for relative-depth it is the GRU forecast gate.
    return make_policy(allowed_skills, ego_depth=True).to(env.device)


def _git(*args, required=True) -> bytes:
    try:
        result = subprocess.run(("git", *args), cwd=ROOT, capture_output=True, check=False)
    except FileNotFoundError:
        return b""
    if required and result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip())
    return result.stdout if result.returncode == 0 else b""


def _versions() -> dict:
    versions = {"python": sys.version.split()[0], "torch_cuda": torch.version.cuda}
    for package in ("shoumen", "isaaclab", "isaaclab-newton", "isaacsim", "newton", "torch", "warp-lang",
                    "numpy", "gymnasium", "rsl-rl-lib"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _record_launch(path, run_id, identity, checkpoint, env, launch_seed, command, usd_cache=None,
                   *, checkpoint_format=CHECKPOINT_FORMAT, entry_script='scripts/planner.py'):
    output = path.parent
    launches = json.loads(path.read_text())["launches"] if path.is_file() else []
    launch_dir = output / "launches" / uuid4().hex
    launch_dir.mkdir(parents=True)
    revision = _git("rev-parse", "--verify", "HEAD", required=False).decode().strip() or None
    has_worktree = _git("rev-parse", "--is-inside-work-tree", required=False).strip() == b"true"
    if has_worktree:
        (launch_dir / "worktree.patch").write_bytes(_git("diff", "--binary"))
        (launch_dir / "staged.patch").write_bytes(_git("diff", "--cached", "--binary"))
    if identity["calibration_sha256"] is not None:
        shutil.copyfile(env.cfg.calibration, launch_dir / "calibration.json")
    with ZipFile(launch_dir / "source.zip", "w", compression=ZIP_DEFLATED) as bundle:
        paths = sorted((ROOT / "src" / "shoumen").rglob("*.py"))
        for source in (*paths, ROOT / entry_script, ROOT / "pyproject.toml"):
            bundle.write(source, source.relative_to(ROOT))
    launches.append({
        "utc": datetime.now(timezone.utc).isoformat(), "command": shlex.join(command),
        "git_commit": revision, "git_worktree": has_worktree,
        "git_status": _git("status", "--short", required=False).decode(errors="replace").splitlines(),
        "source_snapshot": str((launch_dir / "source.zip").relative_to(output)),
        "versions": _versions(), "environment_reset_seed": launch_seed,
        "resume_checkpoint": str(checkpoint) if checkpoint is not None else None,
        "low_level_directory": str(env.low_level_directory), "low_level": env.low_level_metadata,
        "environment_config": json.loads(json.dumps(env.cfg.to_dict(), default=str), parse_constant=str),
    })
    if usd_cache is not None:
        launches[-1]["usd_cache"] = {"directory": str(usd_cache), "asset_hash": (usd_cache / ".asset_hash").read_text().strip()}
    record = {"format": checkpoint_format, "run_id": run_id, "training": identity, "launches": launches}
    with NamedTemporaryFile(dir=output, mode="w", encoding="utf-8", prefix=".run-", delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(record, file, indent=2, default=str, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def _lock_output(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".planner.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"A planner trainer is already writing to {output}") from None
        yield


def _reconcile_metrics(path, checkpoint):
    """Keep the committed prefix and archive metrics from a lost partial interval."""
    last = None
    if path.is_file():
        with path.open("r+b") as stream:
            while line := stream.readline():
                row = json.loads(line) if line.endswith(b"\n") else None
                if row is None or row["updates"] > checkpoint["updates"]:
                    offset = stream.tell() - len(line)
                    stream.seek(offset)
                    archive = path.with_name(f"metrics-uncommitted-{uuid4().hex}.jsonl")
                    archive.write_bytes(stream.read())
                    stream.truncate(offset)
                    break
                if row["run_id"] != checkpoint["run_id"] or (last and row["updates"] != last["updates"] + 1):
                    raise ValueError(f"Invalid training metric history in {path}")
                last = row
    expected = checkpoint["last_metric"]
    if expected is None or last == expected:
        return
    if last is not None and last["updates"] != expected["updates"] - 1:
        raise ValueError(f"Metrics and checkpoint disagree in {path.parent}")
    _append_metric(path, expected)


def train(env, app, args, command):
    _require_environment(env)
    with _lock_output(args.out_dir):
        _train(env, app, args, command)


def _train(env, app, args, command):
    from isaaclab_tasks.utils import load_cfg_from_registry

    config = load_cfg_from_registry(planner_task(env.cfg.vision_mode), "shoumen_ppo_cfg_entry_point")
    allowed_skills = SKILLS[args.skills or "all"]
    identity = _environment_identity(env) | {
        "skills": list(allowed_skills), "seed": args.seed, "randomize": env.cfg.randomize,
        "num_envs": env.num_envs, "rollout_steps": args.rollout_steps, "device": str(env.device),
        "ppo": asdict(config), "actor_widths": [256, 128], "critic_widths": [256, 128], "activation": "ELU",
    }
    latest = args.out_dir / "latest.pt"
    metrics = args.out_dir / "metrics.jsonl"
    run_path = args.out_dir / "run.json"
    checkpoint = _load_checkpoint(args.resume) if args.resume is not None else None
    if checkpoint is not None:
        # A new run can change lane count at the fresh episode boundary. Keep
        # the original rollout and optimizer settings and disallow in-place resizing.
        expected = identity.copy()
        if args.resume != latest:
            expected.pop("num_envs")
        _verify_identity(checkpoint["identity"], expected)
    if latest.exists() and args.resume != latest:
        raise ValueError(f"Use --resume {latest} to continue this output directory or choose a new --out-dir")
    if metrics.exists() and not latest.exists():
        raise ValueError(f"Metrics exist without a checkpoint in {args.out_dir}")
    previous_run = json.loads(run_path.read_text()) if run_path.is_file() else None
    same_run = checkpoint is not None and args.resume == latest
    if previous_run is not None:
        _verify_identity(previous_run["training"], identity)
        if same_run and previous_run["run_id"] != checkpoint["run_id"]:
            raise ValueError(f"The run metadata and checkpoint disagree in {args.out_dir}")
        if not same_run and previous_run["launches"][-1]["resume_checkpoint"] != (str(args.resume) if args.resume else None):
            raise ValueError(f"The existing run in {args.out_dir} started from a different checkpoint")
    run_id = previous_run["run_id"] if previous_run is not None else uuid4().hex

    torch.manual_seed(args.seed)
    policy = make_env_policy(env, allowed_skills)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.lr)
    generator = torch.Generator(device=env.device).manual_seed(args.seed)
    updates = planner_samples = control_samples = ppo_samples = 0
    if checkpoint is not None:
        policy.load_state_dict(checkpoint["policy"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.set_state(checkpoint["generator_state"])
        updates = checkpoint["updates"]
        planner_samples = checkpoint["planner_decisions"]
        ppo_samples = checkpoint["ppo_samples"]
        control_samples = checkpoint["control_transitions"]
        if same_run:
            _reconcile_metrics(metrics, checkpoint)

    # Checkpointed PPO state is exact. The simulator starts fresh episodes on resume.
    launch_seed = (args.seed + updates) % (2 ** 31)
    predictor_path = args.out_dir / "predictor.pt"
    predictor = None
    if env.cfg.vision_mode == RELATIVE_DEPTH:
        _store_predictor(predictor_path, env.cfg, identity["predictor_sha256"])
        predictor = env._track.predictor
        before_predictor = [p.detach().clone() for p in predictor.parameters()]
        before_buffers = [v.detach().clone() for v in predictor.buffers()]
    elif predictor_path.exists():
        raise ValueError("Choose a separate privileged-ball output directory without predictor.pt")
    _record_launch(run_path, run_id, identity, args.resume, env, launch_seed, command, getattr(args, "usd_cache", None))
    def save(last_metric):
        _save_checkpoint(latest, {
            "format": CHECKPOINT_FORMAT, "run_id": run_id, "identity": identity,
            "low_level_directory": str(env.low_level_directory),
            "policy": policy.state_dict(), "optimizer": optimizer.state_dict(), "generator_state": generator.get_state(),
            "updates": updates, "control_transitions": control_samples, "planner_decisions": planner_samples,
            "ppo_samples": ppo_samples, "last_metric": last_metric,
        })

    # A starting checkpoint also makes a hard stop before the first interval recoverable.
    if not latest.exists():
        save(None)
    last_saved = updates
    row = None
    target_samples = getattr(args, "ppo_samples", None)
    target_updates = None if target_samples is not None else updates + args.updates
    save_every = getattr(args, "save_every", 250)
    print(json.dumps({"mode": "train", "identity": identity, "low_level_directory": str(env.low_level_directory),
                      "start_update": updates, "environment_reset_seed": launch_seed}), flush=True)
    verifier = UpdateVerification(policy, env.low_level_actors, optimizer)
    observation, _ = env.reset(seed=launch_seed)
    obs = policy_observation(observation, env.num_envs)
    with stop_at_update_boundary() as stop_requested:
        while not stop_requested() and app.is_running():
            steps = args.rollout_steps
            if target_samples is not None:
                remaining = target_samples - ppo_samples
                if remaining <= 0:
                    break
                steps = min(steps, (remaining + env.num_envs - 1) // env.num_envs)
            elif updates >= target_updates:
                break
            obs, rollout, diagnostics = collect_rollout(env, policy, obs, steps, generator)
            stats = update_policy(policy, optimizer, rollout, config, generator)
            if verifier is not None:
                diagnostics["first_update_verification"] = verifier.verify()
                if predictor is not None:
                    if any(p.grad is not None or not torch.equal(p, old)
                           for p, old in zip(predictor.parameters(), before_predictor, strict=True)):
                        raise RuntimeError("The frozen GRU changed during a Planner update")
                    if any(not torch.equal(v, old) for v, old in zip(predictor.buffers(), before_buffers, strict=True)):
                        raise RuntimeError("Frozen predictor normalization buffers changed")
                    if env._track.cnn:
                        if predictor.image_encoder.training or env._camera.detector.model is not predictor.image_encoder:
                            raise RuntimeError("CNN must be frozen and active in the camera")
                        diagnostics["first_update_verification"]["cnn_frozen_and_unchanged"] = True
                    diagnostics["first_update_verification"]["predictor_frozen_and_unchanged"] = True
                verifier = None
            updates += 1
            samples = steps * env.num_envs
            planner_samples += samples
            control_samples += CONTROLS_PER_STEP * samples
            ppo_samples += diagnostics["valid_ppo_samples"]
            row = {
                "run_id": run_id, "updates": updates, "control_transitions": control_samples,
                "planner_decisions": planner_samples, "ppo_samples": ppo_samples, "batch_samples": samples,
                "ppo": stats, **diagnostics,
            }
            # Validate metric serialization before replacing the last recoverable checkpoint.
            encoded = json.dumps(row, sort_keys=True, allow_nan=False)
            target_met = ppo_samples >= target_samples if target_samples is not None else updates >= target_updates
            if updates % save_every == 0 or target_met or stop_requested():
                save(row)
                last_saved = updates
            _append_metric(metrics, row)
            print(encoded, flush=True)
        if updates != last_saved:
            save(row)


@contextmanager
def _play_guides(env, enabled):
    if not enabled:
        yield None
        return
    from shoumen.play_traces import PlannerGuides, play_traces

    with play_traces(env.sim.stage, min(env.num_envs, 3)) as lanes:
        env.play_guides = PlannerGuides(env, lanes)
        try:
            yield env.play_guides
        finally:
            env.play_guides = None


@contextmanager
def _play_hud(headless, guides=None):
    if headless:
        yield None
        return
    from omni import ui

    window = ui.Window("Planner Telemetry · env_0", width=370, height=316 if guides else 205)
    window.setPosition(max(0, round(ui.Workspace.get_main_window_width()) - 405), 104)
    try:
        with window.frame, ui.VStack(spacing=5):
            labels = [ui.Label("", height=24) for _ in range(6)]
            if guides:
                from shoumen.play_traces import LEGEND, FEET_LEGEND
                ui.Label(LEGEND, height=19)
                ui.Label(FEET_LEGEND, height=19)
                ui.Label("Gap: reference / measured", height=19)
                guides.label = ui.Label("Waiting for a command", height=22)
        yield labels
    finally:
        window.destroy()


def _update_hud(labels, telemetry):
    keys = ("skill_id", "command_gap_m", "actual_gap_m", "left_contact", "right_contact", "held", "scored")
    skill, goal, actual, left, right, held, scored = torch.stack([telemetry[key][0] for key in keys]).tolist()
    texts = (
        f"Skill   {SKILL_NAMES[int(skill)].capitalize()}",
        f"Commanded toe gap   {goal:.3f} m",
        f"Measured toe gap   {actual:.3f} m",
        f"Toe contact   Left {'yes' if left else 'no'} / Right {'yes' if right else 'no'}",
        f"Ball held   {'yes' if held else 'no'}",
        f"Goal scored   {'yes' if scored else 'no'}",
    )
    for label, value in zip(labels, texts, strict=True):
        label.text = value


@torch.inference_mode()
def play(env, app, args):
    if getattr(args, "demo", False) or not getattr(args, "checkpoint", None):
        raise ValueError("Play requires a trained Planner checkpoint")
    identity = _environment_identity(env)
    checkpoint = _load_checkpoint(args.checkpoint)
    if args.skills is not None:
        identity["skills"] = list(SKILLS[args.skills])
    _verify_identity(checkpoint["identity"], identity)
    allowed_skills = tuple(checkpoint["identity"]["skills"])
    policy = make_env_policy(env, allowed_skills).eval()
    policy.load_state_dict(checkpoint["policy"])
    print(json.dumps({"mode": "policy", "identity": identity, "seed": args.seed,
                      "randomize": env.cfg.randomize, "skills": allowed_skills,
                      "low_level_directory": str(env.low_level_directory),
                      "checkpoint": str(args.checkpoint)}), flush=True)
    observation, _ = env.reset(seed=args.seed)
    steps = 0
    ended = torch.zeros(2, dtype=torch.long, device=env.device)
    with _play_guides(env, getattr(args, "traces", False)) as guides, _play_hud(args.headless, guides) as hud:
        while app.is_running() and (args.steps is None or steps < args.steps):
            obs = policy_observation(observation, env.num_envs)
            action = policy.act(obs, deterministic=True)[0]
            observation, _, terminated, truncated, info = env.step(action)
            steps += 1
            ended[0] += terminated.sum()
            ended[1] += (truncated & ~terminated).sum()
            if hud is not None:
                _update_hud(hud, info["play"])
    decisions = steps * env.num_envs
    terminations, timeouts = ended.tolist()
    print(json.dumps({"trace_samples": [lane.max_samples for lane in guides.lanes] if guides else [],
                      "planner_decisions": decisions, "control_transitions": decisions * CONTROLS_PER_STEP,
                      "terminated_episodes": terminations, "truncated_episodes": timeouts}), flush=True)
