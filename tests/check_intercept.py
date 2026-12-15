"""Run teacher timing, traces and partial reset against actual Newton contacts."""

from pathlib import Path
import sys
import os

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("WARP_CACHE_PATH", str(ROOT / ".runtime/warp"))

import gymnasium as gym
import torch

from shoumen.planner_session import planner_session
from shoumen.tasks.goalkeeper_direct.config.t1 import INTERCEPT_TASK_ID


def check(env):
    obs = env.reset(seed=1044)[0]["policy"]
    assert obs.shape == (6, 214)
    assert obs[:, 158].all() and not obs[:, 127].any()
    torch.testing.assert_close(obs[:, 205:208], (env.ball_velocity[:, None] @ env.body.axes).squeeze(1))
    torch.testing.assert_close(obs[:, 208:], env.core._local(env.body.feedback().toe_positions).flatten(1))
    cmd = torch.zeros(6, 15)
    cmd[:, 0] = torch.tensor([1, 2, 3, 0, 0, 0])
    cmd[:, 14] = torch.tensor([0, 1, 2, 0, 0, 0])
    cmd[:, 13] = torch.tensor([-1, 0, 1, 0, 0, 0])
    obs, _, end, trunc, info = env.step(cmd)
    assert not (end | trunc).any() and info["ball_trace_valid"].all()
    torch.testing.assert_close(info["ball_trace"], obs["policy"][:, :186].reshape(6, 6, 31)[:, -3:, :3])
    torch.testing.assert_close(info["play"]["actual_gap_m"], env.front_foot_distance)
    cmd[:, 14] = 2
    cmd[:, 13].neg_()
    env.step(cmd)
    torch.testing.assert_close(env.core._start[:3], torch.tensor([6, 7, 8]))
    torch.testing.assert_close(env.core._gap_command[:3], torch.tensor([.2, .25, .3]))
    keep = env._ball_history[0].clone()
    env._reset_idx(torch.tensor([1]))
    assert env._visible_history[1].sum() == 1 and not env.core.skill_ids[1]
    torch.testing.assert_close(keep, env._ball_history[0])
    print("Teacher [6,214], 15D command, delay 0/1/2, gap, traces and partial reset passed")


if __name__ == "__main__":
    cache = Path(os.getenv("USD_CACHE", ROOT / ".cache/isaaclab-newton-kit-t1-usd"))
    with planner_session("cpu", True, 6, cache, task_id=INTERCEPT_TASK_ID) as (_, cfg):
        cfg.low_level_dir = os.getenv("LOW_LEVEL_DIR", str(
            ROOT / "runs/leg50_kd1/paper_newton_gpu4096_grip_v2/milestones/update_0013910"))
        cfg.seed = 1044
        cfg.adaptive_shots = True
        env = gym.make(INTERCEPT_TASK_ID, cfg=cfg).unwrapped
        try:
            check(env)
        finally:
            env.close()
