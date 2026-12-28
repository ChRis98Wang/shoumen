"""End-to-end P0-relative Keeper curve checks including the two high corners."""
import pytest
import torch

from scripts.check_goal_coverage import audit
from shoumen.learning import goal_curve
from shoumen.learning.front_pair import decode_midpoint_curves
from shoumen.learning.keeper_timing import KeeperTiming
from shoumen.learning.selection import _command_bounds


def test_goal180_grid_and_planner_bounds(monkeypatch):
    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", "goal180")
    summary = audit()
    assert summary["covered"] == summary["grid_points"] > 16000
    assert summary["goal_m"] == [1.8, 1.2]
    low, high = _command_bounds()
    for i, band in enumerate(goal_curve.BANDS[1:]):
        assert (*low[i, 1:], *high[i, 1:]) == pytest.approx((band[0], band[2], band[1], band[3]), abs=1e-8)


def test_shape_mirror_and_stand(monkeypatch):
    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", "goal180")
    g = torch.Generator().manual_seed(194)
    ids = torch.arange(4).repeat(128)
    coeff = 2 * torch.rand(len(ids), 4, 3, generator=g) - 1
    feet = torch.randn(len(ids), 2, 3, generator=g)
    timing = KeeperTiming("cpu")
    sign, pts = decode_midpoint_curves(ids, coeff, feet, tables=timing.tables)
    mirror = torch.tensor([1., -1., 1.])
    flipped, refl = decode_midpoint_curves(ids, coeff * mirror, feet.flip(1) * mirror)
    torch.testing.assert_close(flipped, -sign)
    torch.testing.assert_close(refl, pts * mirror)
    torch.testing.assert_close(pts[:, 0], feet.mean(1))
    torch.testing.assert_close(pts[ids == 0], pts[ids == 0, :1].expand(-1, 5, -1))
    assert (pts[:, :, 2] >= pts[:, :1, 2]).all()
    delta = ((pts - pts[:, :1]) * timing.weights[ids, :, None]).sum(1)
    lo, hi, bottom, top = torch.tensor(goal_curve.BANDS)[ids].T[:4]
    torch.testing.assert_close(delta[:, 1], sign * (lo + (hi - lo) * coeff[:, 1, 1].abs()))
    torch.testing.assert_close(delta[:, 2], bottom + (top - bottom) * (coeff[:, 1, 2] + 1) * .5)
    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", "legacy")
    _, legacy = decode_midpoint_curves(ids, coeff, feet)
    torch.testing.assert_close(pts[:, :, 0], legacy[:, :, 0], atol=1e-6, rtol=0.)


def test_native_sampling_covers_corner_commands(monkeypatch):
    from shoumen.learning.imitation import KEEPER_V1
    from shoumen.learning.motion import SIDESTEP, DIVE, JUMP
    from shoumen.sim.grip_v2 import PreparedGripEnv
    from test_front_pair import _GripPhysics

    monkeypatch.setattr(goal_curve, "CURVE_PROFILE", "goal180")
    monkeypatch.setattr("shoumen.sim.gpu_task.reference_table", lambda mode: torch.zeros(4, 2, 26, 16).numpy())
    n = 1536
    env = PreparedGripEnv(n, device="cpu", physics=_GripPhysics(n, device="cpu"),
                          skills=(SIDESTEP, DIVE, JUMP), imitation_mode=KEEPER_V1, randomize=False)
    env.reset(seed=194)
    t = KeeperTiming("cpu")
    key = ((env._points - env._points[:, :1]) * t.weights[env.skill_ids, :, None]).sum(1)
    for side in (-1, 1):
        outer = key[:, 1] * side > .7
        assert ((env.skill_ids == JUMP) & outer & (key[:, 2] > 1.0)).any()
        assert ((env.skill_ids == DIVE) & outer & (key[:, 2] < .12)).any()
