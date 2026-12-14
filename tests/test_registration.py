"""Check the public task entry points without launching the simulator."""

from importlib.metadata import entry_points

import gymnasium as gym


def test_task_registrations():
    plugin, = entry_points(group="isaaclab.tasks", name="shoumen")
    plugin.load()
    module = "shoumen.tasks.goalkeeper_direct.config.t1"
    for skill in ("Sidestep", "Dive", "Jump"):
        task = gym.spec(f"Shoumen-Goalkeeper-{skill}-T1-Direct")
        assert task.entry_point == f"{module}.env:GoalkeeperEnv"
        assert task.kwargs["env_cfg_entry_point"] == f"{module}.env_cfg:{skill}EnvCfg"
        assert task.kwargs["shoumen_ppo_cfg_entry_point"] == f"{module}.agents.shoumen_ppo_cfg:PpoConfig"
    for backend, env_type in (("Newton", "Newton"), ("PhysX", "Physx")):
        for skill in ("Sidestep", "Dive", "Jump", "Skills"):
            task = gym.spec(f"Shoumen-Goalkeeper-{skill}-T1-{backend}-Direct")
            config = f"Goalkeeper{env_type}BatchEnvCfg" if skill == "Skills" else f"{skill}{env_type}EnvCfg"
            assert task.entry_point == f"{module}.native_train_env:Goalkeeper{env_type}Env"
            assert task.kwargs["env_cfg_entry_point"] == f"{module}.native_train_cfg:{config}"
            assert task.kwargs["rsl_rl_cfg_entry_point"] == f"{module}.agents.rsl_rl_ppo_cfg:ShoumenRslRlPPORunnerCfg"
    playback = gym.spec("Shoumen-Goalkeeper-Skills-T1-Newton-Play-Direct")
    assert playback.entry_point == f"{module}.native_play_env:GoalkeeperNewtonPlayEnv"
    assert playback.kwargs["env_cfg_entry_point"] == f"{module}.native_play_env:GoalkeeperNewtonPlayEnvCfg"
    planner = gym.spec("Shoumen-Goalkeeper-Planner-T1-Newton-Direct-v0")
    assert planner.entry_point == f"{module}.relative_planner_env:RelativePlannerEnv"
    assert planner.kwargs["env_cfg_entry_point"] == f"{module}.relative_planner_env:RelativePlannerEnvCfg"
    assert planner.kwargs["shoumen_ppo_cfg_entry_point"] == f"{module}.agents.shoumen_ppo_cfg:PpoConfig"


if __name__ == "__main__":
    test_task_registrations()
