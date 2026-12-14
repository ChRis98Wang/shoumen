"""Gym registrations for the T1 goalkeeper, discovered through shoumen.tasks."""

import gymnasium as gym


def _register(name, module, cls, *, cfg=None, agent=None):
    opts = {"env_cfg_entry_point": f"{__name__}.{cfg or module + ':' + cls + 'Cfg'}"}
    if agent == "rsl_rl":
        opts["rsl_rl_cfg_entry_point"] = f"{__name__}.agents.rsl_rl_ppo_cfg:ShoumenRslRlPPORunnerCfg"
    elif agent == "planner":
        opts["shoumen_ppo_cfg_entry_point"] = f"{__name__}.agents.shoumen_ppo_cfg:PpoConfig"
    task_id = f"Shoumen-Goalkeeper-{name}-v0"
    gym.register(id=task_id, entry_point=f"{__name__}.{module}:{cls}", disable_env_checker=True, kwargs=opts)
    return task_id


def _skills(backend, suffix):
    tasks = {}
    for skill in ("Sidestep", "Dive", "Jump", "Skills"):
        stem = f"Goalkeeper{suffix}Batch" if skill == "Skills" else f"{skill}{suffix}"
        tasks[skill] = _register(
            f"{skill}-T1-{backend}", "goalkeeper_env", "GoalkeeperManagerEnv",
            cfg=f"goalkeeper_env_cfg:{stem}EnvCfg", agent="rsl_rl",
        )
    return tasks, tasks.pop("Skills")


NEWTON_TASK_IDS, NEWTON_BATCH_TASK_ID = _skills("Newton", "Newton")
PHYSX_TASK_IDS, PHYSX_BATCH_TASK_ID = _skills("PhysX", "Physx")
NEWTON_PLAY_TASK_ID = _register("Skills-T1-Newton-Play", "play_env", "GoalkeeperNewtonPlayEnv")
INSPECT_TASK_ID = _register("T1-Inspect", "inspect_env", "GoalkeeperInspectEnv", cfg="inspect_cfg:GoalkeeperInspectEnvCfg")
PLANNER_TASK_ID = _register("Planner-T1-Newton", "planner.planner_env", "PlannerEnv", agent="planner")
RELATIVE_PLANNER_TASK_ID = _register(
    "RelativeDepth-T1-Newton", "planner.relative_planner_env", "RelativePlannerEnv", agent="planner"
)
