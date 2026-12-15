"""Register Primebot T1 training, playback, and inspection tasks."""

import gymnasium as gym
from shoumen.planner_modes import INTERCEPT_TASK_ID


PHYSX_TASK_IDS = {}
NEWTON_TASK_IDS = {}
for skill in ("Sidestep", "Dive", "Jump"):
    gym.register(
        id=f"Shoumen-Goalkeeper-{skill}-T1-Direct",
        entry_point=f"{__name__}.env:GoalkeeperEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.env_cfg:{skill}EnvCfg",
            "shoumen_ppo_cfg_entry_point": f"{__name__}.agents.shoumen_ppo_cfg:PpoConfig",
        },
    )
    physx_id = f"Shoumen-Goalkeeper-{skill}-T1-PhysX-Direct"
    PHYSX_TASK_IDS[skill] = physx_id
    gym.register(
        id=physx_id,
        entry_point=f"{__name__}.native_train_env:GoalkeeperPhysxEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.native_train_cfg:{skill}PhysxEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:ShoumenRslRlPPORunnerCfg",
        },
    )
    newton_id = f"Shoumen-Goalkeeper-{skill}-T1-Newton-Direct"
    NEWTON_TASK_IDS[skill] = newton_id
    gym.register(
        id=newton_id,
        entry_point=f"{__name__}.native_train_env:GoalkeeperNewtonEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.native_train_cfg:{skill}NewtonEnvCfg",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:ShoumenRslRlPPORunnerCfg",
        },
    )

GPU_TASK_ID = "Shoumen-Goalkeeper-Skills-T1-CUDA-Direct"
gym.register(
    id=GPU_TASK_ID,
    entry_point=f"{__name__}.gpu_env:GoalkeeperBatchEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:GoalkeeperBatchEnvCfg",
        "shoumen_ppo_cfg_entry_point": f"{__name__}.agents.shoumen_ppo_cfg:PpoConfig",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:ShoumenRslRlPPORunnerCfg",
    },
)

PHYSX_BATCH_TASK_ID = "Shoumen-Goalkeeper-Skills-T1-PhysX-Direct"
gym.register(
    id=PHYSX_BATCH_TASK_ID,
    entry_point=f"{__name__}.native_train_env:GoalkeeperPhysxEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.native_train_cfg:GoalkeeperPhysxBatchEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:ShoumenRslRlPPORunnerCfg",
    },
)

NEWTON_BATCH_TASK_ID = "Shoumen-Goalkeeper-Skills-T1-Newton-Direct"
gym.register(
    id=NEWTON_BATCH_TASK_ID,
    entry_point=f"{__name__}.native_train_env:GoalkeeperNewtonEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.native_train_cfg:GoalkeeperNewtonBatchEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:ShoumenRslRlPPORunnerCfg",
    },
)

NEWTON_PLAY_TASK_ID = "Shoumen-Goalkeeper-Skills-T1-Newton-Play-Direct"
gym.register(
    id=NEWTON_PLAY_TASK_ID,
    entry_point=f"{__name__}.native_play_env:GoalkeeperNewtonPlayEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.native_play_env:GoalkeeperNewtonPlayEnvCfg"},
)

INSPECT_TASK_ID = "Shoumen-Goalkeeper-T1-Inspect-Direct"
gym.register(
    id=INSPECT_TASK_ID,
    entry_point=f"{__name__}.inspect_env:GoalkeeperInspectEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.inspect_cfg:GoalkeeperInspectEnvCfg"},
)

# Keep the old Gym ID as an alias with the same egocentric input contract.
PLANNER_TASK_ID = "Shoumen-Goalkeeper-Planner-T1-Newton-Direct-v0"
RELATIVE_PLANNER_TASK_ID = "Shoumen-Goalkeeper-RelativeDepth-T1-Newton-Direct-v0"
for planner_id in (PLANNER_TASK_ID, RELATIVE_PLANNER_TASK_ID):
    gym.register(
        id=planner_id,
        entry_point=f"{__name__}.relative_planner_env:RelativePlannerEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.relative_planner_env:RelativePlannerEnvCfg",
            "shoumen_ppo_cfg_entry_point": f"{__name__}.agents.shoumen_ppo_cfg:PpoConfig",
        },
    )

# Separate simulation-only registration. The two original IDs stay sensor-only.
PAPER_PLANNER_TASK_ID = "Shoumen-Goalkeeper-PrivilegedBall-T1-Newton-Direct-v0"
gym.register(
    id=PAPER_PLANNER_TASK_ID,
    entry_point=f"{__name__}.paper_planner_env:PaperPlannerEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.paper_planner_env:PaperPlannerEnvCfg",
        "shoumen_ppo_cfg_entry_point": f"{__name__}.agents.shoumen_ppo_cfg:PpoConfig",
    },
)

gym.register(
    id=INTERCEPT_TASK_ID,
    entry_point=f"{__name__}.intercept_env:InterceptEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.intercept_env:InterceptEnvCfg",
        "shoumen_ppo_cfg_entry_point": f"{__name__}.agents.shoumen_ppo_cfg:PpoConfig",
    },
)
