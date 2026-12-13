"""Smoke the three registered Isaac Lab tasks on their real CPU Newton world."""

import json
import os
import sys
from argparse import ArgumentParser
from contextlib import redirect_stdout
from pathlib import Path


def run_smoke(urdf: Path | None = None) -> dict:
    import gymnasium as gym
    import numpy as np
    import torch

    import shoumen.tasks
    from isaaclab.app import launch_simulation
    from isaaclab.envs import DirectRLEnv
    from isaaclab_tasks.utils import load_cfg_from_registry
    from shoumen.learning.motion import DIVE, JUMP, SIDESTEP
    from shoumen.learning.policy import PpoConfig

    result = {}
    for name, skill, side in (("Sidestep", SIDESTEP, 1), ("Dive", DIVE, -1), ("Jump", JUMP, 1)):
        task = f"Shoumen-Goalkeeper-{name}-T1-Direct"
        cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        assert isinstance(load_cfg_from_registry(task, "shoumen_ppo_cfg_entry_point"), PpoConfig)
        assert cfg.skill == skill and cfg.scene.num_envs == 1 and cfg.sim.device == "cpu"
        assert cfg.auto_reset and cfg.compute_final_obs
        if urdf is not None:
            cfg.urdf = urdf
        with launch_simulation(cfg.sim, {"headless": True, "visualizer": []}):
            env = gym.make(task, cfg=cfg)
            try:
                native = env.unwrapped
                core = native.core
                assert isinstance(native, DirectRLEnv)
                assert native.physics_dt == 0.001 and native.step_dt == 1 / 30
                assert native.max_episode_length == 300
                assert native.sim is core.sim and core.manager.__name__ == "NewtonXPBDManager"
                assert str(core.manager.get_model().device) == "cpu"
                observation, reset_info = env.reset(seed=2718, options={"side": side})
                first = observation["policy"].clone()
                assert first.shape == (1, 436) and first.isfinite().all()
                assert reset_info["episode_parameters"]["side"] == side
                pose = core.manager.get_state_0().body_q.numpy().copy()
                action = torch.full((1, 12), 0.15)
                dynamics = reset_info["episode_parameters"]["dynamics"]
                kp = 50.0 * np.asarray(dynamics["leg_kp_scale"])
                kd = 1.0 * np.asarray(dynamics["leg_kd_scale"])
                window = core.begin_control(action[0].numpy())
                q = core.robot.feedback(core.manager).q
                qd = core.manager.get_state_0().joint_qd.numpy()[core.robot.leg_qd]
                limits = core.robot.leg_effort_limits
                expected = np.clip(kp * (core.filtered - q) - kd * qd, -limits, limits)
                core.apply_control(window)
                np.testing.assert_allclose(window.torque, expected, rtol=1e-6, atol=1e-6)
                np.testing.assert_array_equal(window.torque, core.manager.get_control().joint_f.numpy()[core.robot.leg_qd])
                env.reset(seed=2718, options={"side": side})

                for frame, ticks in enumerate((33, 33, 34), 1):
                    observation, reward, terminated, truncated, info = env.step(action)
                    assert observation["policy"].shape == (1, 436) and observation["policy"].isfinite().all()
                    assert reward.shape == (1,) and reward.isfinite().all()
                    assert not terminated.item() and not truncated.item()
                    assert info["physics_steps"] == ticks and core.tick == frame * 1000 // 30
                    active_efforts = core.manager.get_control().joint_f.numpy()
                    assert np.any(np.abs(active_efforts[core.robot.leg_qd]) > 0.0)
                    np.testing.assert_array_equal(active_efforts[core.robot.wheel_qd], 0.0)
                assert np.max(np.abs(pose - core.manager.get_state_0().body_q.numpy())) > 1e-7
                result[task] = {"skill": skill, "control_steps": core.frame, "physics_steps": core.tick,
                                "sampled_leg_kp": kp.tolist(), "sampled_leg_kd": kd.tolist()}

                observation, repeat_info = env.reset(seed=2718, options={"side": side})
                torch.testing.assert_close(observation["policy"], first, rtol=0, atol=0)
                assert repeat_info["episode_parameters"] == reset_info["episode_parameters"]
            finally:
                env.close()

    return {"status": "pass", "tasks": result}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with redirect_stdout(sys.stderr):
        report = run_smoke(args.urdf)
    print(json.dumps(report))
