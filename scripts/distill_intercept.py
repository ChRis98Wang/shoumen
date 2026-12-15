"""Train a 205D egocentric actor online with a frozen 214D Intercept teacher."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_args():
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--teacher", type=Path, help="Frozen Intercept teacher to distill")
    mode.add_argument("--evaluate-student", type=Path, help="Evaluate a saved student without a teacher")
    for name in ("predictor", "calibration", "low-level-dir", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--residual", type=Path, help="Use exactly the residual paired with the teacher")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--updates", type=int, default=500, help="Number of online collection batches")
    parser.add_argument("--rollout-steps", type=int, default=32)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--usd-cache", type=Path, help="Preconverted T1 directory for CPU checks")
    args = parser.parse_args()
    if args.seed is None:
        args.seed = 482901 if args.evaluate_student else 1044
    if args.num_envs is None:
        args.num_envs = 200 if args.evaluate_student else 256
    if min(args.updates, args.num_envs, args.rollout_steps) <= 0 or not 0 <= args.seed < 2**31:
        parser.error("Expected positive counts and a nonnegative 31-bit seed")
    if args.device == "cpu":
        args.usd_cache = (args.usd_cache or ROOT / ".cache/isaaclab-newton-kit-t1-usd").resolve()
        if not (args.usd_cache / ".asset_hash").is_file():
            parser.error("CPU requires a preconverted T1 --usd-cache")
    if args.usd_cache and args.device != "cpu":
        parser.error("--usd-cache requires --device cpu")
    return args


def load_teacher(args, env, identity):
    from shoumen.intercept_run import identity as teacher_identity, load
    from shoumen.learning.intercept_policy import InterceptPolicy

    data = args.teacher.read_bytes()
    expected = teacher_identity(env, args.residual)
    checkpoint = load(BytesIO(data), expected)
    if not checkpoint["updates"]:
        raise ValueError("Train the teacher before distilling a student")
    residual_hash = expected["residual_sha256"]
    if args.residual:
        from shoumen.learning.grip_residual import install_residual
        install_residual(env, args.residual)
    teacher = InterceptPolicy()
    teacher.load_state_dict(checkpoint["policy"])
    identity.update(teacher_sha256=sha256(data).hexdigest(), residual_sha256=residual_hash)
    return teacher.eval().requires_grad_(False).to(env.device)


def train(app, env, args, command):
    import torch
    from shoumen.learning.intercept_student import (
        STUDENT_FORMAT, distill_rollout, make_student, student_checkpoint,
    )
    from shoumen.planner_run import _environment_identity, _record_launch
    from shoumen.train import _append_metric, _save_checkpoint

    identity = _environment_identity(env)
    identity.update(task="relative-depth-intercept-student", action_dim=15,
                    action_protocol="skill-curve-gap-delay", widths=[256, 128], activation="ELU",
                    seed=args.seed, rollout_steps=args.rollout_steps, batches=args.updates,
                    loss="joint-forward-kl", lr=3e-4, max_grad_norm=.5)
    teacher = load_teacher(args, env, identity)
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=env.device).manual_seed(args.seed)
    student = make_student(env.device)
    optimizer = torch.optim.Adam([p for p in student.parameters() if p.requires_grad], lr=identity["lr"])
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    log = out / "run.json"
    _record_launch(log, out.name, identity, None, env, args.seed, command, args.usd_cache,
                   checkpoint_format=STUDENT_FORMAT, entry_script="scripts/distill_intercept.py")
    obs = env.reset(seed=args.seed)[0]["policy"]
    updates = 0
    for batch in range(1, args.updates + 1):
        if not app.is_running():
            break
        obs, metrics = distill_rollout(env, student, teacher, optimizer, obs, args.rollout_steps, generator)
        updates += int(metrics["decisions"] > 0)
        metrics.update(batch=batch, updates=updates, transitions=batch * args.num_envs * args.rollout_steps)
        print(json.dumps(metrics), flush=True)
        _append_metric(out / "metrics.jsonl", metrics)
        if metrics["decisions"] and (updates == 1 or updates % 25 == 0):
            _save_checkpoint(out / "student.pt", student_checkpoint(student, identity, updates))
    if not updates:
        raise RuntimeError("No eligible relative forecasts. Check the predictor and calibration.")
    _save_checkpoint(out / "student.pt", student_checkpoint(student, identity, updates))


def evaluate_student(env, args, command):
    import torch
    from shoumen.intercept_eval import evaluate
    from shoumen.learning.intercept_student import restore_student
    from shoumen.planner_run import _environment_identity

    data = args.evaluate_student.read_bytes()
    checkpoint = torch.load(BytesIO(data), weights_only=True, map_location="cpu")
    identity = _environment_identity(env)
    identity["residual_sha256"] = sha256(args.residual.read_bytes()).hexdigest() if args.residual else None
    policy = restore_student(checkpoint, identity, env.device)
    if args.seed == checkpoint["identity"]["seed"]:
        raise ValueError("Choose a held-out seed for student evaluation")
    if args.residual:
        from shoumen.learning.grip_residual import install_residual
        install_residual(env, args.residual)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    run = dict(command=command, student_sha256=sha256(data).hexdigest(), identity=checkpoint["identity"])
    (args.out_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    print(json.dumps(evaluate(env, policy, args.seed, args.out_dir)), flush=True)


def main():
    args = parse_args()
    command = [sys.executable, *sys.argv]
    sys.argv[:] = sys.argv[:1]
    os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".runtime/warp"))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from shoumen.planner_session import planner_session

    task_id = None
    if args.usd_cache:
        from shoumen.tasks.goalkeeper_direct.config.t1 import RELATIVE_PLANNER_TASK_ID
        task_id = RELATIVE_PLANNER_TASK_ID
    with planner_session(args.device, True, args.num_envs, args.usd_cache, task_id=task_id) as (app, cfg):
        from isaaclab_tasks.utils import parse_env_cfg
        from shoumen.learning.intercept_student import DelayedSubmission, PairedCapture
        from shoumen.planner_run import planner_task
        from shoumen.tasks.goalkeeper_direct.config.t1.relative_planner_env import RelativePlannerEnv

        capture = DelayedSubmission if args.evaluate_student else PairedCapture

        class StudentEnv(capture, RelativePlannerEnv):
            pass

        if cfg is None:
            cfg = parse_env_cfg(planner_task("relative-depth"), device=args.device, num_envs=args.num_envs)
        cfg.seed = args.seed
        cfg.low_level_dir = str(args.low_level_dir.resolve())
        cfg.predictor_path = str(args.predictor.resolve())
        cfg.calibration = str(args.calibration.resolve())
        env = StudentEnv(cfg)
        try:
            if args.evaluate_student:
                evaluate_student(env, args, command)
            else:
                train(app, env, args, command)
        finally:
            env.close()


if __name__ == "__main__":
    main()
