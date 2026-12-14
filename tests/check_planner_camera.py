"""Check 10 Hz pixel-derived ball centres and independent reset of the T1 head cameras."""

import argparse
import json
from pathlib import Path

import torch

from shoumen.kit_process import open_native_kit


@torch.no_grad()
def check_view(env, calibration):
    from shoumen.perception.planner_camera import PlannerHeadCamera

    device = env.device
    ids = torch.arange(2, device=device)
    generator = torch.Generator(device=device).manual_seed(2718)
    camera = PlannerHeadCamera(env.body.model, calibration, randomize=False, generator=generator)
    camera.reset(0., ids)
    position = torch.tensor([[1.60, 0.10, 0.44], [1.80, -0.21, 0.51]], device=device)
    zeros = torch.zeros_like(position)
    env.reset_ball(ids, position, zeros)

    def capture(time_s, rows=None):
        camera.capture(time_s, env.body.manager.get_state_0(), env.body.feedback().base_pose,
                       env.body.origin, env.body.axes, rows)
        return camera.buffer.read(time_s)

    initial = capture(0.)
    assert initial.valid.all()
    actual = ((env.ball_position + env.scene.env_origins - env.body.origin)[:, None] @ env.body.axes).squeeze(1)
    errors = (initial.points_g - actual).norm(dim=1)
    assert (errors < 0.035).all(), errors.tolist()

    behind = position[:1].clone()
    behind[:, 0] = -1.60
    env.reset_ball(ids[:1], behind, zeros[:1])
    held = capture(0.033)
    torch.testing.assert_close(held.points_g, initial.points_g, rtol=0, atol=0)
    second = capture(0.100)
    assert second.valid.tolist() == [False, True]
    camera.reset(0.100, ids[:1])
    reset = camera.buffer.read(0.100)
    assert reset.received.tolist() == [False, True]
    torch.testing.assert_close(reset.points_g[1], second.points_g[1], rtol=0, atol=0)
    print(json.dumps({"centre_error_m": errors.tolist(), "next_valid": second.valid.tolist(),
                      "received_after_partial_reset": reset.received.tolist()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=Path("runs/calibration/head_camera.json"))
    args = parser.parse_args()
    with open_native_kit("cuda:0", True, num_envs=2, physics="newton"):
        from shoumen.tasks.manager_based.goalkeeper.planner.planner_pitch import PlannerPitchEnv, PlannerPitchEnvCfg

        cfg = PlannerPitchEnvCfg()
        cfg.scene.num_envs = 2
        env = PlannerPitchEnv(cfg)
        try:
            env.reset(seed=2718)
            check_view(env, args.calibration)
        finally:
            env.close()


if __name__ == "__main__":
    main()
