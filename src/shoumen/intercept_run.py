"""Training, strict restart and held-out evaluation for the simulation teacher."""

from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import torch

from shoumen.learning.intercept_policy import InterceptPolicy
from shoumen.learning.intercept_ppo import AUX_COEF, collect_rollout, update_policy
from shoumen.learning.planner import UpdateVerification
from shoumen.learning.shot_reward import catch_identity
from shoumen.planner_run import _lock_output, _reconcile_metrics, _record_launch
from shoumen.rsl_checkpoints import stop_at_update_boundary
from shoumen.tasks.goalkeeper_direct.config.t1 import INTERCEPT_TASK_ID
from shoumen.tasks.goalkeeper_direct.config.t1.agents.shoumen_ppo_cfg import PpoConfig
from shoumen.train import _append_metric, _save_checkpoint

FORMAT = "shoumen-intercept-v2"


def identity(env, residual):
    root = Path(__file__).parent
    sources = ("learning/intercept_features.py", "learning/intercept_policy.py", "learning/intercept_ppo.py",
               "learning/shot_curriculum.py", "tasks/goalkeeper_direct/config/t1/intercept_env.py")
    return {
        "task": INTERCEPT_TASK_ID, "simulation_only": True, "vision_mode": "privileged-intercept",
        "protocol_sha256": sha256(b"".join((root / name).read_bytes() for name in sources)).hexdigest(),
        "low_level_sha256": {k: v["sha256"] for k, v in env.low_level_metadata.items()},
        "residual_sha256": sha256(residual.read_bytes()).hexdigest() if residual else None,
        "calibration_sha256": None, "obs_dim": 214, "action_dim": 15, "hidden": [256, 128],
        "activation": "ELU", "delays": [0, 1, 2], "horizons": [13, 14, 15, 16, 17],
        "aux_coef": AUX_COEF, "ppo": asdict(PpoConfig()), **catch_identity(),
    }


def load(path, expected):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved.get("format") != FORMAT:
        raise ValueError("Expected a simulation-only intercept teacher")
    found = saved["identity"]
    for key, value in expected.items():
        if found.get(key) != value:
            raise ValueError(f"Incompatible intercept checkpoint field {key}")
    return saved


def verify(verifier, stats):
    """Actor batches may be empty, so last-minibatch gradients need not all exist."""
    if any(p.grad is not None or not torch.equal(p, verifier.before_low[k]) for k, p in verifier.low.items()):
        raise RuntimeError("Frozen controller changed")
    if any(not torch.equal(b, verifier.before_low_buffers[k]) for k, b in verifier.low_buffers.items()):
        raise RuntimeError("Frozen controller buffer changed")
    changed = []
    for k, p in verifier.high.items():
        if not p.isfinite().all() or (p.grad is not None and not p.grad.isfinite().all()):
            raise FloatingPointError(f"Nonfinite parameter or gradient {k}")
        if not torch.equal(p, verifier.before_high[k]):
            changed.append(k)
    if not any(k.startswith("critic.") for k in changed):
        raise RuntimeError("Critic received no update")
    if stats["decision_samples"] and not any(k.startswith("actor.") for k in changed):
        raise RuntimeError("Actor received no update on eligible decisions")
    gap = verifier.high["mean.weight"][12::13] != verifier.before_high["mean.weight"][12::13]
    return {"updated_parameters": changed, "frozen_unchanged": True, "finite_gradients": True,
            "gap_updated_by_skill": gap.any(1).tolist()}


def train(env, app, args, command):
    with _lock_output(args.out_dir), stop_at_update_boundary() as stop:
        output = args.out_dir
        latest, metrics, meta = output / "latest.pt", output / "metrics.jsonl", output / "run.json"
        if not args.resume and any(p.exists() for p in (latest, metrics, meta)):
            raise FileExistsError("Use resume or a fresh output directory")
        spec = identity(env, args.residual) | dict(seed=args.seed, num_envs=env.num_envs,
            rollout_steps=args.rollout_steps, adaptive_shots=env.curriculum is not None, device=str(env.device))
        torch.manual_seed(args.seed)
        policy = InterceptPolicy().to(env.device)
        generator = torch.Generator(device=env.device).manual_seed(args.seed)
        config = PpoConfig()
        optimizer = torch.optim.Adam(policy.parameters(), lr=config.lr)
        updates = samples = decisions = controls = 0
        run_id, row = uuid4().hex, None
        if args.resume:
            saved = load(latest, spec)
            previous = json.loads(meta.read_text())
            run_id = saved["run_id"]
            if previous["run_id"] != run_id or previous["training"] != spec:
                raise ValueError("Metadata disagree with the saved run")
            policy.load_state_dict(saved["policy"])
            optimizer.load_state_dict(saved["optimizer"])
            generator.set_state(saved["generator_state"])
            updates, samples, decisions, controls = (saved[k] for k in (
                "updates", "ppo_samples", "decision_samples", "control_transitions"))
            if env.curriculum is not None:
                env.curriculum.load_state_dict(saved["curriculum"])
            row = saved["last_metric"]
            _reconcile_metrics(metrics, saved)
        seed = (args.seed + updates) % (2 ** 31)
        _record_launch(meta, run_id, spec, latest if args.resume else None, env, seed, command, args.usd_cache,
                       checkpoint_format=FORMAT, entry_script="scripts/intercept.py")
        obs = env.reset(seed=seed)[0]["policy"]
        verifier = UpdateVerification(policy, env.low_level_actors, optimizer)

        def save():
            _save_checkpoint(latest, {
                "format": FORMAT, "run_id": run_id, "identity": spec, "updates": updates,
                "low_level_directory": str(env.low_level_directory), "policy": policy.state_dict(),
                "optimizer": optimizer.state_dict(), "generator_state": generator.get_state(),
                "curriculum": env.curriculum.state_dict() if env.curriculum is not None else None,
                "ppo_samples": samples, "decision_samples": decisions, "control_transitions": controls,
                "last_metric": row,
            })

        target = updates + args.updates if args.updates else None
        if not args.resume:
            save()
        saved_at = updates
        while app.is_running() and not stop():
            if (updates >= target if target else samples >= args.ppo_samples):
                break
            steps = args.rollout_steps
            if not target:
                steps = min(steps, (args.ppo_samples - samples + env.num_envs - 1) // env.num_envs)
            obs, rollout, diag = collect_rollout(env, policy, obs, steps, generator)
            stats = update_policy(policy, optimizer, rollout, config, generator)
            if verifier is not None:
                diag["first_update_verification"] = verify(verifier, stats)
                verifier = None
            updates += 1
            samples += diag["valid_ppo_samples"]
            decisions += stats["decision_samples"]
            controls += 3 * steps * env.num_envs
            row = {"run_id": run_id, "updates": updates, "ppo_samples": samples,
                   "decision_samples": decisions, "control_transitions": controls, "ppo": stats, **diag}
            line = json.dumps(row, allow_nan=False)
            if updates % args.save_every == 0:
                save()
                saved_at = updates
            _append_metric(metrics, row)
            print(line, flush=True)
        if updates != saved_at:
            save()


def evaluate_teacher(env, args):
    from shoumen.intercept_eval import evaluate

    path = args.out_dir / "latest.pt"
    if args.paper:
        from shoumen.planner_run import _environment_identity, _load_checkpoint, _verify_identity, make_env_policy
        saved = _load_checkpoint(path)
        _verify_identity(saved["identity"], _environment_identity(env))
        policy = make_env_policy(env, saved["identity"]["skills"]).eval()
    else:
        saved = load(path, identity(env, args.residual))
        policy = InterceptPolicy().to(env.device).eval()
    if args.seed == saved["identity"]["seed"]:
        raise ValueError("Select a held-out evaluation seed")
    policy.load_state_dict(saved["policy"])
    out = args.eval_dir
    out.mkdir(parents=True, exist_ok=False)
    _save_checkpoint(out / "teacher.pt", saved)
    (out / "evaluation.json").write_text(json.dumps({
        "checkpoint": str(path), "run_id": saved["run_id"], "updates": saved["updates"],
        "ppo_samples": saved["ppo_samples"], "training": saved["identity"], "seed": args.seed,
        "num_envs": env.num_envs, "adaptive_shots": False,
    }, indent=2) + "\n")
    print(json.dumps(evaluate(env, policy, args.seed, out), allow_nan=False), flush=True)
