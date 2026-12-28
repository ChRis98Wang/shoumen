"""Check launch states and scoring separately from numerical contact dynamics."""

import json
import math

import torch

from shoumen.soccer.shooting import BALL, GOAL_HEIGHT, GOAL_WIDTH, GRAVITY, GoalLine, ShotOutcome, classify_shots, sample_shots


def main():
    shots = sample_shots(200, generator=torch.Generator().manual_seed(1044))
    repeat = sample_shots(200, generator=torch.Generator().manual_seed(1044))
    torch.testing.assert_close(shots.velocity, repeat.velocity)
    air = ~shots.rolling
    t = -shots.position[air, 0] / shots.velocity[air, 0]
    endpoint = shots.position[air, 1:] + shots.velocity[air, 1:] * t[:, None]
    endpoint[:, 1] -= 0.5 * GRAVITY * t.square()
    torch.testing.assert_close(endpoint, shots.target_yz[air], atol=1e-6, rtol=0)
    ground = shots.rolling
    offset = torch.tensor([0.0, 0.0, -BALL.radius]).expand(ground.sum(), 3)
    slip = shots.velocity[ground] + torch.linalg.cross(shots.angular_velocity[ground], offset)
    torch.testing.assert_close(slip, torch.zeros_like(slip), atol=1e-6, rtol=0)
    assert math.isclose(BALL.inertia, 0.002073588683832264, rel_tol=1e-8)

    # Direct, outside post, above bar, rolling. Centre-plane crossing alone
    # cannot score. Reverse crossings toward the shooter cannot score either.
    y = torch.tensor([0.0, GOAL_WIDTH / 2, 0.0, 0.3])
    z = torch.tensor([0.45, 0.4, GOAL_HEIGHT + 0.03, BALL.radius])
    def position(x):
        return torch.stack((torch.full_like(y, x), y, z), dim=1)

    line = GoalLine(4)
    assert not line.step(position(0.2), position(-0.03)).any()
    assert line.step(position(-0.03), position(-0.15)).tolist() == [True, False, False, True]
    line.reset([0, 3])
    assert not line.step(position(-0.2), position(0.2)).any()
    assert line.step(position(0.3), position(-0.3)).tolist() == [True, False, False, True]

    # A robot touch does not distinguish a goal from a save.
    def mask(bits):
        return torch.tensor(bits, dtype=torch.bool)

    result = classify_shots(
        mask([1, 1, 0, 1, 1, 0]), mask([0, 1, 0, 0, 0, 1]), mask([1, 1, 0, 0, 0, 1]),
        mask([0, 0, 0, 1, 0, 0]), mask([1, 0, 1, 0, 0, 0]),
    )
    assert result.tolist() == list(range(len(ShotOutcome)))
    print(json.dumps({
        "launches": len(air), "rolling": int(ground.sum()), "airborne": int(air.sum()),
        "max_analytic_target_error_m": float((endpoint - shots.target_yz[air]).abs().max()),
        "max_initial_rolling_slip_mps": float(slip.abs().max()),
        "radius_m": BALL.radius, "inertia_kg_m2": BALL.inertia, "outcome_cases": len(ShotOutcome),
    }))


if __name__ == "__main__":
    main()
