"""CPU tests of post-key credit assignment and the optional objective boundary."""

import pytest
import torch

from shoumen.learning.motion import DIVE, JUMP, SIDESTEP
from shoumen.learning.soft_landing import CFG, landing_identity, landing_terms, resolve_landing


def test_post_key_only_mask_and_independent_episode_resets():
    skill = torch.tensor([SIDESTEP, DIVE, DIVE, JUMP, JUMP, JUMP, DIVE, DIVE])
    age = torch.tensor([20, 15, 16, 12, 13, 50, 51, 17])
    load = torch.full_like(age, 3.0, dtype=torch.float32)
    valid = torch.arange(len(skill)) != 7
    done = torch.arange(len(skill)) == 4
    braking = torch.full_like(load, .15)
    terms, peak = landing_terms(skill, age, load, load, braking, torch.zeros_like(load), valid, done)
    for name, value in terms.items():
        assert name.startswith("grip_") and name.endswith("_penalty")
        assert (value < 0).tolist() == [False, False, True, False, True, True, False, False]
    torch.testing.assert_close(peak, torch.tensor([0., 0., .5, 0., 0., 0., 0., 0.]))


def test_sharper_contacts_cost_more_and_peak_cost_is_bounded_per_episode():
    load = torch.tensor([.25, 1., 2., 4., 20., 10000.])
    speed = torch.tensor([0., .45, .5, 1., 2., 100.])
    skill = torch.full_like(load, DIVE, dtype=torch.long)
    valid = skill == DIVE
    peak = torch.zeros_like(load)
    total = 0
    for age in range(16, CFG.end_step + 1):
        terms, peak = landing_terms(skill, age, load, speed, speed * .06, peak, valid, ~valid)
        cost = -sum(terms.values())
        assert (cost[:2] == 0).all() and (cost[2:] > cost[1:-1]).all()
        peak_cost = -terms["grip_touchdown_braking_penalty"]
        if age > 16:
            assert not peak_cost.any()
        total = total + peak_cost
    assert total.max() <= CFG.peak_cost and not peak.any()


def test_resume_and_mixed_generation_guards():
    base = {"reward_profile": "50hz"}
    opt = landing_identity()
    soft = dict(base, soft_landing=opt)
    assert resolve_landing(None, base, [base], importing=False) is None
    assert resolve_landing(True, {}, [base] * 3, importing=True) == opt
    assert resolve_landing(None, soft, [soft], importing=False) == opt
    for requested, prior, lanes in (
        (True, base, [base]), (False, soft, [soft]), (None, soft, [base]),
        (None, {}, [base, soft]), (True, {"soft_landing": {"version": 0}}, [soft]),
    ):
        with pytest.raises(ValueError):
            resolve_landing(requested, prior, lanes, importing=False)


def test_same_approach_speed_gentler_braking_costs_less_even_with_a_larger_solver_peak():
    # The XPBD normal force estimate alone can understate a faster collision.
    skill = torch.tensor([DIVE, DIVE])
    valid = skill == DIVE
    terms, _ = landing_terms(skill, 27, torch.tensor([12., 2.]), torch.tensor([.8, .8]),
                             torch.tensor([.08, .80]), torch.zeros(2), valid, ~valid)
    gentle, abrupt = sum(terms.values())
    assert abrupt < gentle < 0
