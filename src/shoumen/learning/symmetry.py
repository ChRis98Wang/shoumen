"""Training-only sagittal reflection for the 438-input Keeper policy."""

from functools import lru_cache

import torch
from tensordict import TensorDict

from shoumen.learning.front_pair import GAP_OBS_DIM


def keeper_symmetry_cfg():
    """RSL-RL computes MSE(actor(M obs), stop_gradient(M actor(obs)))."""
    return {
        "data_augmentation_func": "shoumen.learning.symmetry:mirror_keeper",
        "use_data_augmentation": False,
        "use_mirror_loss": True,
        "mirror_loss_coeff": 0.05,
    }


@lru_cache(maxsize=16)
def _reflection(width, device, dtype):
    """Build a single gather and sign map per input layout on the training device."""
    order, sign = list(range(width)), [1] * width

    def legs(start):
        # FL, FR, RL, RR. Hip roll changes sign under reflection.
        order[start:start+12] = (start + i for i in (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8))
        sign[start:start+12] = [-1, 1, 1] * 4

    if width == 12:
        legs(0)
    else:
        # P0..4 xyz in the initial heading frame. Keep phase and both gaps.
        sign[1:15:3] = [-1] * 5
        for start in range(16, 256, 15):
            legs(start)
            sign[start+12:start+15] = [-1, 1, -1]  # roll, pitch, yaw
        for start in range(256, 436, 12):
            legs(start)  # target history, oldest first
    return torch.tensor(order, device=device), torch.tensor(sign, device=device, dtype=dtype)


def _with_reflection(values, width):
    if values.ndim != 2 or values.shape[1] != width:
        raise ValueError(f"Expected a Keeper minibatch of shape [B, {width}]")
    order, sign = _reflection(width, values.device, values.dtype)
    reflected = values.index_select(1, order).mul_(sign)
    return torch.cat((values, reflected), dim=0)


@torch.no_grad()
def mirror_keeper(env, obs=None, actions=None):
    """RSL-RL requests observations and detached target actions separately.

    Only the auxiliary actor forward pass sees the mirrored inputs. The original
    PPO minibatch keeps its sampled actions, log probabilities and advantages.
    """
    if obs is not None:
        policy = _with_reflection(obs["policy"], GAP_OBS_DIM)
        obs = TensorDict({"policy": policy}, batch_size=[len(policy)], device=policy.device)
    if actions is not None:
        actions = _with_reflection(actions, 12)
    return obs, actions
