"""One deterministic shot per lane, paired with the project's empty Newton pitch."""

from contextlib import contextmanager
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import torch

from shoumen.learning.bezier_reward import ACTION_STEPS, KEY_STEPS
from shoumen.learning.grip_v2 import GRIP
from shoumen.learning.motion import SKILL_NAMES
from shoumen.soccer.replay import DURATION_S, load_empty_goal_fixture
from shoumen.soccer.shooting import BALL, ShotOutcome, classify_shots


@contextmanager
def _override(env, name, method):
    """Observe a single run without mutating the environment class or later runs."""
    previous = vars(env).get(name)
    setattr(env, name, method)
    try:
        yield
    finally:
        if previous is None:
            delattr(env, name)
        else:
            setattr(env, name, previous)


def _launch(env, shots, seed):
    # Substitute the saved states before the very first camera/history update.
    # Torch GPU and CPU RNGs need not generate identical shots for the same seed.
    vectors = tuple(x.to(env.device) for x in (shots.position, shots.velocity, shots.angular_velocity))
    reset_ball = env.reset_ball

    def launch(mask, position=None, velocity=None, angular_velocity=None):
        if position is None:
            return reset_ball(mask)
        return reset_ball(mask, *vectors)

    with _override(env, "reset_ball", launch):
        observation, _ = env.reset(seed=seed)
    # The live scenes have nonzero clone origins. Account for float32 rounding
    # when adding the origin to the saved field coordinate and subtracting it.
    xyz = vectors[0] + env.scene.env_origins - env.scene.env_origins
    torch.testing.assert_close(env.ball_position, xyz, atol=2e-6, rtol=0)
    torch.testing.assert_close(env.ball_velocity, vectors[1], atol=2e-6, rtol=0)
    torch.testing.assert_close(env.ball_angular_velocity, vectors[2], atol=2e-6, rtol=0)
    return observation


def _record(env, policy, observation):
    """Read each 30 Hz control before its 10 Hz step can autoreset."""
    original = env._run_control
    core = env.core
    frames = []
    finished = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    def observe(acquire):
        response = original(acquire)
        _, fell, held, invalid = response
        age = core._frame - core._start
        weights = core._weights[age.clamp(0, ACTION_STEPS), 0, None, :]
        expected = (weights @ core._points).squeeze(1)
        feet = core._actual_feet
        # Contacts may continue for the remainder of a 33 ms control window
        # after the 1 kHz scorer latches a goal. Ignore those late touches.
        goal = env.goal_tick
        touch = env.robot_touch_tick
        front = env.front_ball_touch_tick
        touch = touch.masked_fill((goal > 0) & (touch > goal), 0)
        front = ((front > 0) & ((goal[:, None] == 0) | (front <= goal[:, None]))).any(1)
        frames.append(dict(
            skill=core.skill_ids.clone(), age=age, target=core._gap_command.clone(),
            gap=(feet[:, 0] - feet[:, 1]).norm(dim=1),
            error=(expected - feet.mean(1)).norm(dim=1),
            xyz=env.ball_position.clone(), speed=env.ball_velocity.norm(dim=1),
            touch=touch, front=front,
            goal=env.goal_tick.clone(), fell=fell.clone(), held=held.clone(), invalid=invalid.clone(),
            end=torch.zeros_like(finished),
        ))
        return response

    with _override(env, "_run_control", observe):
        for step in range(env.max_episode_length):
            action = policy.act_with_latent(observation["policy"], deterministic=True)[0]
            observation, _, terminated, truncated, _ = env.step(action)
            if len(frames) != 3 * (step + 1):
                raise RuntimeError("Expected three controls per decision")
            frames[-1]["end"] = terminated | truncated
            finished |= terminated | truncated
            if finished.all():
                break
    if not finished.all():
        raise RuntimeError("Incomplete shot batch")
    return {key: torch.stack([f[key] for f in frames]).cpu() for key in frames[0]}


def _summarize(data, on_target):
    # Every vectorized lane can have several shots. Index only through the
    # first stopping control, even if it was the first of three subwindows.
    terminal = data["end"] | data["invalid"] | data["fell"] | (data["goal"] > 0)
    if not terminal.any(0).all() or on_target.shape != terminal.shape[1:]:
        raise ValueError("Missing terminal event or mismatched empty-goal fixture")
    end = terminal.long().argmax(0)
    lane = torch.arange(len(end))
    last = {k: v[end, lane] for k, v in data.items()}
    invalid = last["invalid"]
    scored = last["goal"] > 0
    touched = last["touch"] > 0
    # Conservative clearance at the end of the 3 s shot. An in-play rebound
    # still moving at timeout remains unresolved, even if a foot touched it.
    x, y, z = last["xyz"].unbind(1)
    out = (x < -BALL.radius) | (x > 15 + BALL.radius) | (y.abs() > 10 + BALL.radius)
    tail = (end[:, None] - torch.arange(3)).clamp_min(0)
    stationary = (data["speed"][tail, lane[:, None]] <= 0.05).all(1) & (end >= 2)
    clear = (out | ((x >= BALL.radius) & (last["held"] | stationary))) & ~(
        scored | last["fell"] | invalid
    )
    outcomes = classify_shots(on_target, scored, touched, last["fell"], clear)
    rows = []
    for i, stop in enumerate(end.tolist()):
        skills = data["skill"][:stop+1, i]
        starts = torch.nonzero(skills).flatten()
        skill = int(skills[starts[0]]) if len(starts) else 0
        first = int(starts[0]) if skill else None
        delay = target = decision = gap = error = None
        if first is not None:
            decision = first // 3
            delay = 1 - int(data["age"][first, i]) - GRIP.preparation_steps
            if first % 3 or delay not in (0, 1, 2):
                raise ValueError("Invalid skill start time")
            target = float(data["target"][first, i])
            key = first + GRIP.preparation_steps + delay + KEY_STEPS[skill] - 1
            if key <= stop and not data["invalid"][key, i]:
                if int(data["age"][key, i]) != KEY_STEPS[skill]:
                    raise ValueError("Skill timing changed after commitment")
                gap = float(data["gap"][key, i])
                error = float(data["error"][key, i])
        outcome = "invalid" if invalid[i] else ShotOutcome(int(outcomes[i])).name.lower()
        rows.append(dict(
            lane=i, on_target=bool(on_target[i]), outcome=outcome, control_steps=stop+1,
            skill=SKILL_NAMES[skill], decision=decision, delay=delay, target_gap_m=target,
            key_gap_m=gap, key_error_m=error, first_touch_tick=int(last["touch"][i]) or None,
            goal_tick=int(last["goal"][i]) or None, front_touched=bool(last["front"][i]),
            held_at_end=bool(last["held"][i]), cleared=bool(clear[i]), fell=bool(last["fell"][i]),
            final_x_m=float(x[i]), final_y_m=float(y[i]), final_z_m=float(z[i]),
            final_speed_mps=float(last["speed"][i]), stationary=bool(stationary[i]), out_of_play=bool(out[i]),
            invalid=bool(invalid[i]), scored=bool(scored[i]), touched=bool(touched[i]),
        ))
    measured = [r for r in rows if r["key_gap_m"] is not None and not r["invalid"]]
    n = len(measured)
    denominator = int(on_target.sum())
    saves = sum(r["outcome"] == "save" for r in rows)
    return rows, dict(
        shots=len(rows), on_target=denominator, saves=saves,
        save_rate=saves / denominator if denominator and not invalid.any() else None,
        invalid=int(invalid.sum()), goals=int(scored.sum()), falls=int(last["fell"].sum()),
        touched=int(touched.sum()), front_touched=int(last["front"].sum()),
        cleared=int(clear.sum()), held_at_end=int(last["held"].sum()),
        unresolved=sum(r["outcome"] == "unresolved" for r in rows),
        own_goals=sum(r["outcome"] == "own_goal" for r in rows),
        key_gap_samples=n,
        key_gap_mae_m=sum(abs(r["key_gap_m"] - r["target_gap_m"]) for r in measured) / n if n else None,
        key_midpoint_error_m=sum(r["key_error_m"] for r in measured) / n if n else None,
    )


@torch.no_grad()
def evaluate(env, policy, seed, out_dir):
    """Evaluate either a frozen paper baseline or a delayed intercept policy."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if env.max_episode_length * env.step_dt != DURATION_S:
        raise ValueError("The shot duration must match the empty-goal protocol")
    if getattr(env, "curriculum", None) is not None:
        raise ValueError("Disable adaptive shots for fixed held-out evaluation")
    fixture = out / "empty_goal.json"
    # A separate process owns the robot-free simulator. Never start a second
    # SimulationContext inside the live Kit / Newton session.
    script = Path(__file__).resolve().parents[2] / "scripts/replay_empty_goal.py"
    subprocess.run([sys.executable, "-B", str(script), "--seed", str(seed),
                    "--count", str(env.num_envs), "--output", str(fixture)], check=True)
    shots, on_target = load_empty_goal_fixture(fixture)
    observation = _launch(env, shots, seed)
    data = _record(env, policy.eval(), observation)
    rows, report = _summarize(data, on_target)
    with (out / "shots.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report.update(
        seed=seed, protocol="empty-newton-paired-v1", deterministic=True,
        fixture_sha256=sha256(fixture.read_bytes()).hexdigest(),
        shots_sha256=sha256((out / "shots.csv").read_bytes()).hexdigest(),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
