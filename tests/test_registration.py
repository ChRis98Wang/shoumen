"""Registration stays importable without starting Isaac Sim."""

import gymnasium as gym

from shoumen.tasks.manager_based import goalkeeper as registry


def test_task_registrations():
    module = registry.__name__
    ids = set()
    for backend, suffix in (("Newton", "Newton"), ("PhysX", "Physx")):
        for skill in ("Sidestep", "Dive", "Jump", "Skills"):
            task = gym.spec(f"Shoumen-Goalkeeper-{skill}-T1-{backend}-v0")
            ids.add(task.id)
            config = f"Goalkeeper{suffix}BatchEnvCfg" if skill == "Skills" else f"{skill}{suffix}EnvCfg"
            assert task.entry_point == f"{module}.goalkeeper_env:GoalkeeperManagerEnv"
            assert task.kwargs["env_cfg_entry_point"] == f"{module}.goalkeeper_env_cfg:{config}"
            assert task.kwargs["rsl_rl_cfg_entry_point"] == f"{module}.agents.rsl_rl_ppo_cfg:ShoumenRslRlPPORunnerCfg"
    for task_id, path, name in (
        (registry.NEWTON_PLAY_TASK_ID, "play_env", "GoalkeeperNewtonPlayEnv"),
        (registry.INSPECT_TASK_ID, "inspect_env", "GoalkeeperInspectEnv"),
        (registry.PLANNER_TASK_ID, "planner.planner_env", "PlannerEnv"),
        (registry.RELATIVE_PLANNER_TASK_ID, "planner.relative_planner_env", "RelativePlannerEnv"),
    ):
        ids.add(task_id)
        spec = gym.spec(task_id)
        assert spec.entry_point == f"{module}.{path}:{name}"
        assert spec.kwargs["env_cfg_entry_point"].endswith(f":{name}Cfg")
        if name.endswith("PlannerEnv"):
            assert spec.kwargs["shoumen_ppo_cfg_entry_point"] == f"{module}.agents.shoumen_ppo_cfg:PpoConfig"
    assert {key for key in gym.registry if key.startswith("Shoumen-Goalkeeper-")} == ids


if __name__ == "__main__":
    test_task_registrations()
