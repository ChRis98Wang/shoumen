"""Exercise the shared Isaac Lab Newton pitch on CUDA, optionally with Kit GUI."""

import argparse
from contextlib import closing
import json

from shoumen.kit_process import open_native_kit
from shoumen.timing import PHYSICS_HZ


def check_pitch(env, ball, torch):
    env.reset(seed=1044)
    count = env.num_envs

    def tensor(rows):
        return torch.tensor(rows, device=env.device, dtype=torch.float32)

    # Direct goal, clean miss, touch then goal, deflection, post, left toe, right toe.
    # Lift the last two robots briefly so the ball can strike each sole from below.
    toes = torch.arange(5, 7, device=env.device)
    poses = env.body.initial.base_pose[toes].clone()
    poses[:, 2] += 0.25
    env.robot.write_root_link_pose_to_sim_index(root_pose=poses, env_ids=toes)
    env.sim.forward()
    feet = env.front_foot_positions
    starts = tensor([(1.2, 0.60, 0.35), (1.2, 1.10, 0.35), (1.2, 0.19, 0.41),
                     (1.2, 0.0, 0.35), (1.2, 0.8, 0.35), (0, 0, 0), (0, 0, 0)])
    starts[toes] = feet[toes, torch.arange(2, device=env.device)]
    starts[toes, 2] -= ball.radius + 0.04
    velocities = tensor([(-6.0, 0.0, 1.0)] * 5 + [(0, 0, 3.0)] * 2)
    spins = tensor([(0, 0, 0)] * 5 + [(0.0, 1.0, 0.0)] * 2)
    env.reset_ball(torch.ones(count, device=env.device, dtype=torch.bool), starts, velocities, spins)
    torch.testing.assert_close(env.ball_position, starts, rtol=0, atol=3e-6)
    torch.testing.assert_close(env.ball_velocity, velocities, rtol=0, atol=1e-6)
    torch.testing.assert_close(env.ball_angular_velocity, spins, rtol=0, atol=1e-5)
    mass = env.ball.data.body_mass.torch
    inertia = env.ball.data.body_inertia.torch.reshape(count, 3, 3)
    torch.testing.assert_close(mass, torch.full_like(mass, ball.mass))
    torch.testing.assert_close(inertia, torch.diag(tensor([ball.inertia] * 3)).expand_as(inertia))
    torch.testing.assert_close(env.front_foot_distance, (feet[:, 0] - feet[:, 1]).square().sum(dim=1).sqrt())

    target = env.body.stance.expand(count, -1)
    # The launch reaches the plane at 200 ms. At 212 ms only part of the ball has crossed.
    env.step_physics(target, ticks=round(.212 * PHYSICS_HZ))
    assert -ball.radius < float(env.ball_position[0, 0]) < 0
    assert not env.scored[0]
    env.step_physics(target, ticks=round(.010 * PHYSICS_HZ))
    assert float(env.ball_position[0, 0]) < -ball.radius
    assert env.scored[0]
    env.step_physics(target, ticks=round(.300 * PHYSICS_HZ))

    assert env.scored[:5].tolist() == [True, False, True, False, False]
    assert env.robot_touched[:5].tolist() == [False, False, True, True, False]
    assert env.robot_touch_tick[2] < env.goal_tick[2]
    assert env.ball_position[1, 0] < -ball.radius and env.ball_position[1, 1] > 1.0
    assert env.ball_velocity[3, 0] > 0
    assert env.frame_touch_tick[:5].gt(0).tolist() == [False, False, False, False, True]
    assert env.front_ball_touch_tick[5:].gt(0).tolist() == [[True, False], [False, True]]

    result = {
        "goal_ticks": env.goal_tick.tolist(), "robot_touch_ticks": env.robot_touch_tick.tolist(),
        "frame_touch_ticks": env.frame_touch_tick.tolist(), "front_ball_touch_ticks": env.front_ball_touch_tick.tolist(),
    }
    position, velocity = env.ball_position, env.ball_velocity
    mask = torch.zeros(count, device=env.device, dtype=torch.bool)
    mask[0] = True
    env.reset_ball(mask, starts[:1], velocities[:1], spins[:1])
    assert not env.scored[0] and env.scored[2]
    torch.testing.assert_close(env.ball_position[0], starts[0], atol=3e-6, rtol=0)
    torch.testing.assert_close(env.ball_position[1:], position[1:], atol=0, rtol=0)
    torch.testing.assert_close(env.ball_velocity[1:], velocity[1:], atol=0, rtol=0)
    env.step_physics(target)
    assert env.ball_position[0, 0] < starts[0, 0]
    assert env.scored[2]
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gui", action="store_true")
    args = parser.parse_args()
    with open_native_kit("cuda:0", not args.gui, num_envs=7, physics="newton"):
        import torch

        from shoumen.soccer.shooting import BALL
        from shoumen.tasks.goalkeeper_direct.config.t1.planner_pitch import PlannerPitchEnv, PlannerPitchEnvCfg

        cfg = PlannerPitchEnvCfg()
        cfg.scene.num_envs = 7
        with closing(PlannerPitchEnv(cfg)) as env:
            check_pitch(env, BALL, torch)


if __name__ == "__main__":
    main()
