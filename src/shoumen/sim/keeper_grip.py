"""Select the Grip motion prior for native training, evaluation and playback."""

import torch

from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1
from shoumen.sim.grip_task import T1GripGPUEnv
from shoumen.sim.grip_v2 import PreparedGripEnv


def grip_controller_mode(imitation_mode, *, prepared):
    """Keep the calibrated midpoint curves, joint scales and reward kernel."""
    if imitation_mode == KEEPER_V1:
        if not prepared:
            raise ValueError("keeper_v1 requires grip_v2")
        return VIDEO_V1
    return imitation_mode


def make_grip_env(num_envs, *, prepared, imitation_mode, **kwargs):
    """Use a private device copy of the motion target shared by both reward terms."""
    controller = grip_controller_mode(imitation_mode, prepared=prepared)
    task = PreparedGripEnv if prepared else T1GripGPUEnv
    env = task(num_envs, imitation_mode=controller, **kwargs)
    if imitation_mode == KEEPER_V1:
        from shoumen.learning.keeper_motion import keeper_reference

        table = keeper_reference().table
        if table.shape != env._pose_table.shape:
            raise ValueError(f"Expected Grip reference shape {tuple(env._pose_table.shape)}, got {table.shape}")
        env._pose_table = torch.tensor(table, dtype=env._pose_table.dtype, device=env.device)
        env.imitation_mode = imitation_mode
    return env
