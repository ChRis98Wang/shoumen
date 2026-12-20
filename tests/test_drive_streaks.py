"""A partially reset vectorized simulator must never share a limit streak between shots."""
import pytest
import torch

from shoumen.sim.drive_window import DriveWindow


def test_limits_are_per_joint_and_per_lane_across_policy_windows():
    state = torch.zeros(2, 3, 12)
    limits = torch.full((12,), 32.)
    saved = []
    for k in range(2):
        window = DriveWindow(limits, limits, 3, 10, streaks=state)
        for tick in range(10):
            torque = torch.zeros(3, 12)
            speed = torch.zeros_like(torque)
            torque[0, 0] = -32   # same axis in both controls
            torque[1, tick % 2] = 33  # alternating axes
            speed[1:, 3] = 40
            window.command(torque, speed)
            window.contact(torch.ones(3, 4, dtype=torch.bool))
            window.slip(torch.tensor([0., 1., float(tick)]))
        saved.append(window.diagnostics())
        state[:, 2] = 0  # only this lane reset
    for i, s in enumerate(saved, 1):
        torch.testing.assert_close(s["grip_torque_streak_ms"], torch.tensor([20.*i, 2., 0.]))
        torch.testing.assert_close(s["grip_speed_streak_ms"], torch.tensor([0., 20.*i, 20.]))
        torch.testing.assert_close(s["grip_front_slip_mps"], torch.tensor([0., 1., 4.5]))
    # Silence in a later window must not be charged for a past streak.
    quiet = DriveWindow(limits, limits, 3, 10, streaks=state)
    for _ in range(10):
        quiet.command(torch.zeros(3, 12), torch.zeros(3, 12))
    assert not quiet.diagnostics()["grip_torque_streak_ms"].any()
    assert not quiet.diagnostics()["grip_speed_streak_ms"].any()
    quiet.slip(torch.ones(3))
    with pytest.raises(RuntimeError, match="Incomplete"):
        quiet.diagnostics()
