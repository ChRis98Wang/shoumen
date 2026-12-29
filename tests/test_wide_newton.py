"""Exercise the native 2 ms controller and real DR paths with CPU tensor fixtures."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from shoumen.assets.t1_body import HIP_KNEE_KD, HIP_KNEE_KP, WHEEL_DAMPING_KD
from shoumen.sim import randomization as bounds
from shoumen.sim.newton_feedback import T1NewtonBody
from shoumen.sim.tracker_dr import describe, request, resolve
from shoumen.timing import PHYSICS_HZ


def _body(n=4, *, shared=False, preset="deploy-wide", disabled=()):
    b = T1NewtonBody.__new__(T1NewtonBody)
    b.num_envs, b.device, b.randomize = n, torch.device("cpu"), True
    b.dr = resolve(True, request(preset, disabled, evaluation=True))
    b.manager, b.robot = Mock(), Mock(num_bodies=3)
    b._rng = torch.Generator().manual_seed(17)
    b._all_ids = torch.arange(n)
    b._tick = torch.zeros_like(b._all_ids)
    b._pulse_start = torch.zeros_like(b._tick)
    b._pulse = torch.zeros(n, 6)
    b._staged_pulse = torch.zeros_like(b._pulse)
    b._episode_ticks, b._pulse_duration = 5000, 25
    b.stance = torch.zeros(12)
    b.lower_limits, b.upper_limits = -torch.ones(12), torch.ones(12)
    b._max_effort = torch.full((12,), 32.)
    b._gain = torch.ones(n, 2, 12)
    b._leg_ids = b._backend_legs = [*range(9), 10, 11, 12]
    b._joint_pos, b._joint_vel = torch.zeros(n, 14), torch.zeros(n, 14)
    b._joint_values = lambda: (b._joint_pos, b._joint_vel)
    b._body_names = ("left", "BASELINK", "right")
    b._nominal_mass = torch.tensor([1., 6.6, 2.]).repeat(n, 1)
    b._nominal_inertia = torch.eye(3).reshape(1, 1, 9).repeat(n, 3, 1)
    b._nominal_com = torch.zeros(n, 3, 3)
    b.initial = SimpleNamespace(base_pose=torch.zeros(n, 7), base_velocity=torch.zeros(n, 6))
    # One ground or n cloned grounds, n robot shapes and one unrelated body.
    floors = [-1] if shared else list(range(n))
    worlds = floors + list(range(n)) + [0]
    b.model = SimpleNamespace(
        shape_world=torch.tensor(worlds), shape_body=torch.tensor([-1] * len(floors) + list(range(n + 1))),
        shape_material_mu=torch.full((len(worlds),), .85),
        shape_material_restitution=torch.full((len(worlds),), .2),
        shape_material_mu_rolling=torch.full((len(worlds),), .01),
    )
    if "payload_kg" in b.dr:
        b._configure_payload(17)
    with patch("shoumen.sim.newton_feedback.wp.to_torch", side_effect=lambda x: x):
        b._configure_materials(np.arange(len(worlds)) < len(floors), np.array([*range(n), -1]))
    return b


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("preset,edge", [("deploy-wide-low", 0), ("deploy-wide-high", 1)])
def test_xpbd_contact_pair_endpoints(shared, preset, edge):
    b = _body(shared=shared, preset=preset)
    b.reset()
    for material, limits, nominal in (
        (b._material_mu, bounds.WIDE_GROUND_FRICTION, .85),
        (b._material_restitution, bounds.WIDE_RESTITUTION, .2),
        (b._material_rolling, bounds.WIDE_ROLLING_FRICTION, .01),
    ):
        floor = material[:1 if shared else b.num_envs]
        robot = material[-1-b.num_envs:-1]
        mean = (floor + robot) / 2
        torch.testing.assert_close(mean, torch.full_like(robot, limits[edge]))
        assert material[-1] == nominal
    assert b._material_restitution.max() <= 1


@pytest.mark.parametrize("preset,parent", [("deploy-wide-3kg", "deploy-wide"), ("deploy-3kg", "deploy")])
@pytest.mark.parametrize("shared", [True, False])
def test_payload_only_changes_base_mass(preset, parent, shared):
    loaded, disabled, old = (_body(1024, shared=shared, preset=p, disabled=d) for p, d in (
        (preset, ()), (preset, ("payload",)), (parent, ())))
    versions = dict(leg_kp_nm_per_rad=40., leg_kd_nm_s_per_rad=.5)
    desc = describe(loaded.dr, versions, "test")
    assert desc["payload"]["baseline"] == [0., 3.] and desc["payload"]["enabled"]
    assert not describe(disabled.dr, versions, "test")["payload"]["enabled"]
    for b in (loaded, disabled, old):
        b.reset(seed=47)
    payload = loaded._payload_kg.clone()
    assert 0 <= payload.min() < .03 and 2.97 < payload.max() <= 3
    assert abs(payload.mean() - 1.5) < .1 and not disabled._payload_kg.any()
    for other in (disabled, old):
        # Preserve the entire unrelated physics stream, including ball-ground materials.
        for key in ("_material_mu", "_material_restitution", "_gain", "_pulse", "_pulse_start"):
            assert torch.equal(getattr(loaded, key), getattr(other, key))
        assert torch.equal(loaded._rng.get_state(), other._rng.get_state())
        masses = other.robot.set_masses_index.call_args.kwargs["masses"].clone()
        if parent == "deploy-wide":
            masses[:, 1] -= other._payload_kg
            for key in ("_motor_strength", "_action_delay_ticks", "_material_rolling", "_pd_bias"):
                assert torch.equal(getattr(loaded, key), getattr(other, key))
        masses[:, 1] += payload
        torch.testing.assert_close(loaded.robot.set_masses_index.call_args.kwargs["masses"], masses)
        for setter, key in (("set_coms_index", "coms"), ("set_inertias_index", "inertias")):
            assert torch.equal(getattr(loaded.robot, setter).call_args.kwargs[key],
                               getattr(other.robot, setter).call_args.kwargs[key])
    loaded.reset([0])
    assert payload[0] != loaded._payload_kg[0] and torch.equal(payload[1:], loaded._payload_kg[1:])
    loaded.reset(seed=47)
    assert torch.equal(payload, loaded._payload_kg)


def test_wide_distribution_and_payload_on_base_link_only():
    b = _body(1024)
    b.reset()
    assert .1 <= b._mu.min() < .2 and 4.0 < b._mu.max() <= 4.5
    assert .70 < (b._mu <= 1.5).float().mean() < .80
    assert .005 <= b._rolling.min() < b._rolling.max() <= .03
    assert -.5 <= b._payload_kg.min() < 0 < b._payload_kg.max() <= 1.
    assert .9 <= b._motor_strength.min() < 1 < b._motor_strength.max() <= 1.2
    assert .009 < b._pd_bias.abs().max() <= .01
    assert set(b._action_delay_ticks.tolist()) == {0, 4, 5, 6, 7, 8, 10}
    assert 9. < b._pulse[:, :3].abs().max() <= 10.
    mass = b.robot.set_masses_index.call_args.kwargs["masses"].clone()
    mass[:, 1] -= b._payload_kg
    scale = mass / b._nominal_mass
    assert .8 <= scale.min() < .9 and 1.1 < scale.max() <= 1.2
    inertia = b.robot.set_inertias_index.call_args.kwargs["inertias"]
    assert .8 <= inertia[..., 0].min() < .9 and 1.1 < inertia[..., 0].max() <= 1.2
    torch.testing.assert_close(inertia, b._nominal_inertia * inertia[..., :1])
    com = b.robot.set_coms_index.call_args.kwargs["coms"]
    assert .009 < (com - b._nominal_com).abs().max() <= .01
    assert abs(1 - WHEEL_DAMPING_KD / (PHYSICS_HZ * .000837 * bounds.WIDE_MASS_INERTIA[0])) < 1


@pytest.mark.parametrize("shared", [False, True])
def test_disabled_domains_do_not_change_others_or_nominal_materials(shared):
    full = _body(shared=shared)
    reduced = _body(shared=shared, disabled=("friction", "rolling_friction", "mass_inertia", "motor_strength",
                                            "pd_bias", "action_delay", "pulse"))
    for b in (full, reduced):
        b.reset(seed=100)
    for field in ("_payload_kg", "_gain", "_material_restitution", "_pulse_start"):
        assert torch.equal(getattr(full, field), getattr(reduced, field))
    for generator in ("_rng", "_wide_rng"):
        assert torch.equal(getattr(full, generator).get_state(), getattr(reduced, generator).get_state())
    assert reduced._material_mu.eq(.85).all() and reduced._material_rolling.eq(.01).all()
    assert reduced._motor_strength.eq(1).all() and not reduced._pd_bias.any()
    assert not reduced._action_delay_ticks.any() and not reduced._pulse.any()
    expected = reduced._nominal_mass.clone()
    expected[:, 1] += reduced._payload_kg
    torch.testing.assert_close(reduced.robot.set_masses_index.call_args.kwargs["masses"], expected)
    assert not reduced.robot.set_inertias_index.called


@pytest.mark.parametrize("shared", [False, True])
def test_selected_reset_and_seed_replay(shared):
    b = _body(shared=shared)
    b.reset(seed=47)
    fields = ("_mu", "_rolling", "_restitution", "_payload_kg", "_motor_strength", "_pd_bias", "_pulse")
    first = {key: getattr(b, key).clone() for key in fields}
    material = b._material_mu.clone()
    b.reset([1])
    for key, original in first.items():
        current = getattr(b, key)
        assert torch.equal(current[[0, 2, 3]], original[[0, 2, 3]]) and not torch.equal(current[1], original[1])
    rows = b._material_rows[b._material_lanes != 1]
    assert torch.equal(b._material_mu[rows], material[rows])
    assert torch.equal(b._material_mu[b._shared_ground_rows], material[b._shared_ground_rows])
    b.reset(seed=47)
    assert torch.equal(material, b._material_mu)
    for key, original in first.items():
        assert torch.equal(getattr(b, key), original)


def test_real_tick_transport_live_pd_and_selective_history_clear():
    b = _body(n=7)
    # Before the first reset, settling must not see the wide distribution.
    assert b._material_mu.eq(.85).all() and b._material_restitution.eq(.2).all()
    assert b.control(torch.full((7, 12), .2)).eq(10.).all()
    b.reset()
    b._action_delay_ticks[:] = torch.tensor([0, 4, 5, 6, 7, 8, 10])
    b._gain.fill_(1.)
    b._pd_bias.fill_(.01)
    b._motor_strength.fill_(1.2)
    for tick in range(22):
        target = torch.full((7, 12), (tick + 1) / 100)
        b._joint_vel.fill_(tick / 10)
        torque = b.control(target)
        delivered = (tick + 1 - b._action_delay_ticks).clamp_min(0).float()[:, None].expand_as(target) / 100
        torch.testing.assert_close(b._delivered_target, delivered)
        expected = 1.2 * (HIP_KNEE_KP * (delivered + .01) - HIP_KNEE_KD * tick / 10)
        torch.testing.assert_close(torque, expected)
    b.reset([1])
    b._action_delay_ticks[1] = 4
    b.control(torch.full((7, 12), .5))
    assert b._delivered_target[1].eq(0).all()
    assert b._delivered_target[2].eq(.18).all()
    b._action_delay_ticks.zero_()
    b._joint_vel.zero_()
    diagnostics = Mock()
    torque = b.control(torch.ones(7, 12), diagnostics=diagnostics)
    command, limited, saturated = diagnostics.command.call_args.args
    assert command[0].eq(1.).all() and limited[0].all() and saturated[0].all()
    assert torque[0].eq(32.).all()


def test_friction_probes_keep_every_other_sample_paired():
    with pytest.raises(ValueError):
        request("deploy-wide-slick")
    with pytest.raises(ValueError):
        request("deploy-wide-grip", ["friction"], evaluation=True)
    a, b = _body(preset="deploy-wide-slick"), _body(preset="deploy-wide-grip")
    a.reset(seed=482901)
    b.reset(seed=482901)
    assert a._mu.eq(.2).all() and b._mu.eq(1.).all()
    for field in ("_rolling", "_restitution", "_gain", "_payload_kg", "_motor_strength", "_pd_bias",
                  "_action_delay_ticks", "_pulse", "_pulse_start"):
        assert torch.equal(getattr(a, field), getattr(b, field))
    for method, key in (("set_masses_index", "masses"), ("set_inertias_index", "inertias"), ("set_coms_index", "coms")):
        assert torch.equal(getattr(a.robot, method).call_args.kwargs[key], getattr(b.robot, method).call_args.kwargs[key])
