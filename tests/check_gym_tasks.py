"""Exercise the registered T1 manager terms on live CUDA articulations."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

from shoumen.kit_process import open_native_kit


def run_smoke(urdf, device="cuda:0", backend="newton", profile="paper_v1"):
    import gymnasium as gym
    import torch
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab_tasks.utils import parse_env_cfg
    from shoumen.tasks.manager_based.goalkeeper import NEWTON_BATCH_TASK_ID, PHYSX_BATCH_TASK_ID

    task_id = NEWTON_BATCH_TASK_ID if backend == "newton" else PHYSX_BATCH_TASK_ID
    cfg = parse_env_cfg(task_id, device=device, num_envs=6, use_fabric=False)
    if urdf:
        cfg.urdf = urdf
    cfg.seed = 2718
    cfg.reward_profile = profile
    if profile != "paper_v1":
        from shoumen.learning.bezier_reward import BezierReward
        from shoumen.learning.grip_v2 import GripRewardV2, score_window

        cfg.imitation_mode = "video_v1"
        scorer = (GripRewardV2 if profile == "grip_v2" else BezierReward)(6, device)
    task = gym.make(task_id, cfg=cfg)
    try:
        env = task.unwrapped
        assert isinstance(env, ManagerBasedRLEnv)
        assert env.max_episode_length == 300 and env.step_dt == 1 / 30
        assert env.physics_dt == 0.001
        sides = torch.tensor([1, -1] * 3, device=device)
        first, _ = task.reset(seed=2718, options={"side": sides})
        assert first["policy"].shape == (6, 438 if profile.startswith("grip") else 436)
        assert torch.isfinite(first["policy"]).all()
        assert torch.equal(env.core._side, sides)
        assert list(env.core.skill_slices) == [1, 2, 3]
        assert env.command_manager.get_command("trajectory").shape == (6, 15)
        clock = []
        action = torch.full((6, 12), 0.05, device=device)
        start = env._sim_step_counter
        for ticks in (33, 33, 34):
            obs, reward, terminated, timed_out, info = task.step(action)
            assert (info["physics_steps"] == ticks).all()
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(reward).all()
            assert not (terminated & timed_out).any()
            if profile == "paper_v1":
                expected = env.action_manager.get_term("legs").finish()[0]
            else:
                expected, _ = score_window(
                    scorer, info, env.core.skill_ids, terminated, timed_out, info["simulation_invalid"]
                )
            torch.testing.assert_close(reward, expected)
            assert obs["policy"].shape == first["policy"].shape
            clock.append(ticks)
        assert env._sim_step_counter - start == 100
        keep = env.core._frame[1:].clone()
        points = env.core._points[1:].clone()
        env.reset(env_ids=torch.tensor([0], device=device, dtype=torch.int32))
        assert env.core._frame[0] == 0 and torch.equal(keep, env.core._frame[1:])
        assert torch.equal(points, env.core._points[1:])
        repeated, _ = env.reset(seed=2718, options={"side": sides})
        torch.testing.assert_close(repeated["policy"], first["policy"])
        return {"task": task_id, "profile": profile, "physics_ticks": clock, "envs": env.num_envs, "status": "pass"}
    finally:
        task.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physics", choices=("newton", "physx"), default="newton")
    parser.add_argument("--profile", choices=("paper_v1", "bezier_v2", "grip_v1", "grip_v2"), default="paper_v1")
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    with open_native_kit(args.device, True, num_envs=6, physics=args.physics):
        print(json.dumps(run_smoke(args.urdf, args.device, args.physics, args.profile)))
