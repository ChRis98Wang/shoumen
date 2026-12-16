"""Select the low-level task for native training, evaluation and playback."""

from shoumen.learning.imitation import KEEPER_V1
from shoumen.sim.grip_task import T1GripGPUEnv
from shoumen.sim.grip_v2 import PreparedGripEnv


def grip_controller_mode(imitation_mode, *, prepared):
    """Pass Keeper directly to the pose loader, with no intermediate video prior."""
    if imitation_mode == KEEPER_V1 and not prepared:
        raise ValueError("keeper_v1 requires the prepared 50 Hz controller")
    return imitation_mode


def make_grip_env(num_envs, *, prepared, imitation_mode, **kwargs):
    controller = grip_controller_mode(imitation_mode, prepared=prepared)
    task = PreparedGripEnv if prepared else T1GripGPUEnv
    return task(num_envs, imitation_mode=controller, **kwargs)
