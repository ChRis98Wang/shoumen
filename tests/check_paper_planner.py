"""Exercise the registered Planner with Newton, a cached T1 and actual Grip actors."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".runtime/warp"))
os.environ.setdefault("OMP_NUM_THREADS", "1")

import gymnasium as gym
import torch

from shoumen.planner_modes import PRIVILEGED_BALL
from shoumen.planner_session import planner_session


def check_history(env):
    observation, _ = env.reset(seed=1044)
    assert observation["policy"].shape == (9, 205)
    frames = observation["policy"][:, :186].reshape(9, 6, 31)
    assert not frames[:, :-1, 3].any() and frames[:, -1, 3].all()
    run_control = env._run_control
    samples = []

    def capture(acquire):
        result = run_control(acquire)
        samples.append(env._ball_in_g().clone())
        return result

    with patch.object(env, "_run_control", capture):
        for _ in range(2):
            obs, _, ended, truncated, _ = env.step(torch.zeros(9, 14))
            assert not (ended | truncated).any()
    frames = obs["policy"][:, :186].reshape(9, 6, 31)
    assert len(samples) == 6 and frames[:, :, 3].all()
    torch.testing.assert_close(frames[:, :, :3], torch.stack(samples, 1))
    env._reset_idx(torch.tensor([1]))
    new = env._get_observations()["policy"][:, :186].reshape(9, 6, 31)
    assert not new[1, :-1, :4].any() and new[1, -1, 3]
    torch.testing.assert_close(new[1, -1, :3], env._ball_in_g()[1])
    keep = torch.arange(9) != 1
    torch.testing.assert_close(new[keep], frames[keep])
    print("Six ordered 30 Hz samples and independent reset passed")


def check_gap(env):
    from shoumen.learning.bezier_reward import KEY_STEPS
    from shoumen.learning.grip_v2 import GRIP
    from shoumen.learning.motion import SKILL_NAMES

    env.reset(seed=1044)
    env.reset_ball(torch.arange(9))  # Park the ball to isolate gap tracking.
    command = torch.zeros(9, 14)
    command[:, 0] = torch.tensor([1, 2, 3]).repeat_interleave(3)
    command[:, 13] = torch.tensor([-1, 0, 1]).repeat(3)
    expected = torch.tensor([.20, .25, .30]).repeat(3)
    measured = torch.full_like(expected, torch.nan)
    run_control = env._run_control

    def capture(acquire):
        result = run_control(acquire)
        age = env.core._frame - env.core._start
        for lane in range(9):
            if age[lane] == KEY_STEPS[lane // 3 + 1]:
                measured[lane] = env.front_foot_distance[lane]
        return result

    with patch.object(env, "_run_control", capture):
        for step in range(5):
            _, _, ended, truncated, _ = env.step(command)
            assert not (ended | truncated).any()
            torch.testing.assert_close(env.core._gap_command, expected)
            torch.testing.assert_close(env._command_gap, expected)
            if step == 0:
                assert (env.core._start == GRIP.preparation_steps).all()
                command[:, 13].neg_()  # Later actions must not override the commitment.
    assert measured.isfinite().all()
    for skill, distances in enumerate(measured.reshape(3, 3), start=1):
        print(SKILL_NAMES[skill], "actual cm for requested 20/25/30 cm", (100 * distances).tolist())


@torch.no_grad()
def main():
    cache = Path(os.getenv("USD_CACHE", ROOT / ".cache/isaaclab-newton-kit-t1-usd"))
    low = Path(os.getenv("LOW_LEVEL_DIR", ROOT / "runs/leg50_kd1/paper_newton_gpu4096_grip_v2/milestones/update_0013910"))
    with planner_session("cpu", True, 9, cache) as (_, cfg):
        from shoumen.planner_run import planner_task

        cfg.randomize = False
        cfg.seed = 1044
        cfg.low_level_dir = str(low.resolve())
        env = gym.make(planner_task(PRIVILEGED_BALL), cfg=cfg).unwrapped
        try:
            assert env._camera is None and env._track is None
            check_history(env)
            check_gap(env)
        finally:
            env.close()


if __name__ == "__main__":
    main()
