"""Replay the sensor stream of a batched Keeper rollout without exposing simulator state."""

from types import SimpleNamespace

import numpy as np
import torch

from shoumen.assets.t1_joints import STANDING
from shoumen.learning.front_pair import decode_gap
from shoumen.learning.imitation import KEEPER_V1
from shoumen.low_level_replay import KeeperReplay
from shoumen.sim.grip_v2 import PreparedGripEnv
from shoumen.timing import ACTION_STEPS, CONTROL_HZ, PREPARATION_STEPS
from test_front_pair import _GripPhysics


def test_shadow_matches_batched_controller_from_idle_to_recovery(monkeypatch):
    poses = np.zeros((4, 2, ACTION_STEPS + 1, 16), dtype=np.float32)
    poses[..., :12] = STANDING
    monkeypatch.setattr("shoumen.learning.keeper_motion.keeper_reference", lambda: SimpleNamespace(table=poses))
    physics = _GripPhysics(4, device="cpu")
    physics.dr = {"enabled": ("bias", "action_delay", "noise", "delay")}
    env = PreparedGripEnv(4, randomize=True, device="cpu", physics=physics, imitation_mode=KEEPER_V1)
    env.reset(seed=407)
    env._delay[:] = torch.tensor([False, True, False, True])
    env._action_delay[:] = torch.tensor([False, False, True, True])
    assert env._sensor_bias.any()
    commit = 2
    env._start.fill_(commit + PREPARATION_STEPS)
    coefficients = torch.linspace(-1., 1., 48).reshape(4, 4, 3)
    env._side, env._points = env._decode_curves(coefficients)
    gap = torch.tensor([-1., 1., 0.3, -0.6])
    env._gap_command = decode_gap(gap)
    requests = torch.cat((env.skill_ids[:, None], coefficients.flatten(1), gap[:, None]), 1)

    def actor(bias):
        def predict(obs):
            # Use the command, latest encoders and target history. Force a rear hip limit.
            action = torch.tanh(bias + obs[:, 3:15] + obs[:, 241:253] - 0.1 * obs[:, 424:436])
            action[:, 7] = -1.
            return action
        return predict

    actors = tuple(actor(bias) for bias in (-0.3, 0., 0.3))
    replays = [KeeperReplay(actors) for _ in range(4)]
    for replay, sample in zip(replays, env._sensors[:, -1], strict=True):
        replay.reset(0., q=sample[:12], rpy=sample[12:])

    # The first window is standing. Drive the real begin/finish pair directly
    # to keep the mocked collision lane in the same episode for this comparison.
    control = env.begin_control(torch.zeros(4, 12))
    previous = [torch.tensor(STANDING) for _ in replays]
    for tick in range(1, commit + PREPARATION_STEPS + ACTION_STEPS + 2 * CONTROL_HZ):
        env.finish_control(control, env.physics.step(control.filtered, control.substeps))
        obs = env._observation()
        actions = torch.cat([actors[skill - 1](obs[rows]) for skill, rows in env.skill_slices.items()])
        control = env.begin_control(actions)
        for i, replay in enumerate(replays):
            sample = env._sensors[i, -1]
            step = replay.control(tick / CONTROL_HZ, q=sample[:12], rpy=sample[12:],
                                  request=requests[i] if tick == commit else None)
            assert step.skill == (int(env.skill_ids[i]) if tick >= commit else 0)
            assert step.age == (tick - commit - PREPARATION_STEPS if tick >= commit else None)
            torch.testing.assert_close(step.observation, obs[i], atol=1e-6, rtol=0)
            torch.testing.assert_close(step.target, control.target[i], atol=1e-6, rtol=0)
            # Issued setpoints match before transport. An unobservable command
            # lag only changes which setpoint reaches the simulated actuator.
            torch.testing.assert_close(step.filtered, env._filtered[i], atol=1e-6, rtol=0)
            applied = previous[i] if env._action_delay[i] else step.filtered
            torch.testing.assert_close(applied, control.filtered[i], atol=1e-6, rtol=0)
            previous[i] = step.filtered
            if tick == commit:
                assert step.target[7] == env.physics.lower_limits[7]
