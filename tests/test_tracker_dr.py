"""CPU coverage of selected Newton material, reset, sensor and timing paths."""
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
import pytest
import torch
from test_gpu_task import _TestPhysics
from shoumen.sim.gpu_task import T1GPUEnv
from shoumen.sim.newton_feedback import T1NewtonBody
from shoumen.sim.tracker_dr import DOMAINS, GROUPS, request, resolve, training_spec


def test_flags_and_resume():
    assert request() is None
    assert set(resolve(True)["enabled"]) == set(DOMAINS)
    assert resolve(False)["enabled"] == []
    assert "pulse" not in resolve(True,no_pulse=True)["enabled"]
    for g,values in GROUPS.items():
        assert sorted(values)==resolve(True,request(g))["enabled"]
    for kw in [dict(preset="contact-high"),dict(preset="contact",disabled=["noise"]),
               dict(disabled=["typo"]),dict(disabled=["noise"],nominal=True), dict(disabled=["noise"],no_pulse=True)]:
        with pytest.raises(ValueError):
            request(**kw)
    custom=request("actuator")
    assert training_spec(None,{"tracker_dr":custom},[{"tracker_dr":custom}],True,"newton")==custom
    for old in [{"tracker_dr":request("contact")},{"trainer":"old"}]:
        with pytest.raises(ValueError):
            training_spec(custom,old,[],True,"newton")
    with pytest.raises(ValueError):
        training_spec(custom,{},[],True,"physx")


def make_body(spec=None,shared=False):
    body=T1NewtonBody.__new__(T1NewtonBody)
    body.num_envs=2
    body.device=torch.device("cpu")
    body.dr=resolve(True,spec)
    body.stance=torch.ones(12)
    body._rng=torch.Generator().manual_seed(123)
    body.robot=Mock(num_bodies=3)
    body.manager=Mock()
    body._gain=torch.ones(2,2,12)
    body._pulse=torch.zeros(2,6)
    body._pulse_start=torch.zeros(2,dtype=torch.long)
    body._episode_ticks=5000
    body._pulse_duration=25
    body._nominal_mass=torch.ones(2,3)
    body._nominal_inertia=torch.ones(2,3,9)
    body._nominal_com=torch.zeros(2,3,3)
    body.model=SimpleNamespace(shape_world=torch.tensor([-1 if shared else 0,1,0,1]),
        shape_body=torch.tensor([-1,-1,0,1]),shape_material_mu=torch.tensor([1.,1.,.2,1.2]),
        shape_material_restitution=torch.tensor([.2,.2,.9,.0]))
    with patch("shoumen.sim.newton_feedback.wp.to_torch",side_effect=lambda x:x):
        body._configure_materials(np.array([True,not shared,False,False]),np.array([0,1]))
    body._randomize(torch.arange(2))
    return body


def test_sample_order_and_reset():
    a,b=make_body(),make_body(request("contact"))
    assert torch.equal(a._mu,b._mu) and torch.equal(a._restitution,b._restitution)
    assert torch.equal(a._rng.get_state(),b._rng.get_state())
    assert b._gain.eq(1).all() and b._pulse.eq(0).all()
    assert a.robot.set_masses_index.called and not b.robot.set_masses_index.called
    assert not b.robot.set_inertias_index.called and not b.robot.set_coms_index.called
    assert torch.equal(a._material_mu[:2],a._mu)
    before=a._material_mu.clone()
    a._randomize(torch.tensor([1]))
    assert a._material_mu[1]!=before[1] and a._material_mu[0]==before[0]
    assert torch.equal(a._material_mu[2:],before[2:])
    assert torch.equal(make_body()._material_mu,before)


@pytest.mark.parametrize("shared",[True,False])
@pytest.mark.parametrize("edge",["contact-low","contact-high"])
def test_material_target_and_clamp(shared,edge):
    body=make_body(request(edge,evaluation=True),shared)
    high=edge=="contact-high"
    mu,e=(4.5,.5) if high else (.5,0.)
    assert body._mu.eq(mu).all() and body._restitution.eq(e).all()
    actual=body.model
    if shared:
        torch.testing.assert_close(actual.shape_material_mu,torch.tensor([1.,1.,max(0.,mu-.8),mu+.2]))
        torch.testing.assert_close(actual.shape_material_restitution,torch.tensor([.2,.2,min(1.,e+.7),max(0.,e-.2)]))
    else:
        torch.testing.assert_close(actual.shape_material_mu,torch.tensor([mu,mu,.2,1.2]))
        torch.testing.assert_close(actual.shape_material_restitution,torch.tensor([e,e,.9,.0]))


def test_feedback_commands_and_time():
    def make(spec):
        p=_TestPhysics(4,device="cpu")
        p.dr=resolve(True,spec)
        t=T1GPUEnv(4,device="cpu",physics=p,randomize=True)
        t.reset(seed=71)
        return t
    a,b=make(None),make(request("actuator"))
    assert torch.equal(a._points,b._points) and torch.equal(a._rng.get_state(),b._rng.get_state())
    assert not b._delay.any()
    nominal=torch.cat((b._initial.q,b._initial.rpy),1)
    assert torch.equal(b._previous_sample,nominal)
    assert not torch.equal(a._previous_sample,nominal)
    a._delay[:]=torch.tensor([True,False,True,False])
    old=a._previous_sample.clone()
    for _ in range(3):
        a.step(torch.zeros(4,12))
        assert a.physics.last_substeps==10
        assert torch.equal(a._sensors[0,-1],old[0])
        assert torch.equal(a._sensors[3,-1],a._previous_sample[3])
        assert torch.equal(a._sensors[1],a._previous_sample[1].expand(16,-1))
        old=a._previous_sample.clone()
        b.step(torch.zeros(4,12))
        assert torch.equal(a._points,b._points)
        assert torch.equal(a._rng.get_state(),b._rng.get_state())


def test_legacy_sampling_order():
    rng = torch.Generator().manual_seed(123)
    body = make_body()

    def uniform(n, lo, hi):
        return torch.rand(n, generator=rng) * (hi - lo) + lo

    assert torch.equal(body._gain, uniform((2, 2, 12), .8, 1.2))
    assert torch.equal(body._pulse_start, torch.randint(4976, (2,), generator=rng))
    assert torch.equal(body._pulse, uniform((2, 6), -1., 1.) * torch.tensor([1,1,1,12.5,3,3]))
    assert torch.equal(body.robot.set_masses_index.call_args.kwargs["masses"], uniform((2,3), .9, 1.1))
    assert torch.equal(body.robot.set_inertias_index.call_args.kwargs["inertias"],
                       uniform((2,3,1), .9, 1.1).expand(-1,-1,9))
    assert torch.equal(body.robot.set_coms_index.call_args.kwargs["coms"], uniform((2,3,3), -.003, .003))
    assert torch.equal(body._mu, uniform((2,), .5, 4.5))
    assert torch.equal(body._restitution, uniform((2,), 0., .5))


def test_single_domain_disabled_preserves_others():
    base = make_body()
    for name in DOMAINS:
        body = make_body(request(disabled=[name]))
        assert torch.equal(base._rng.get_state(), body._rng.get_state())
        assert body.robot.set_masses_index.called == (name != "mass_inertia")
        assert body.robot.set_inertias_index.called == (name != "mass_inertia")
        assert body.robot.set_coms_index.called == (name != "com")
        for k, attr, nominal in (("friction","_material_mu",1.), ("restitution","_material_restitution",.2),
                                 ("pulse","_pulse",0.), ("pd","_gain",1.)):
            value = getattr(body,attr)[:2]
            if name == k:
                assert value.eq(nominal).all()
            else:
                assert torch.equal(getattr(base,attr)[:2],value)


def _transport(preset, disabled=()):
    physics = _TestPhysics(4, device="cpu")
    physics.dr = resolve(True, request(preset, disabled))
    env = T1GPUEnv(4, device="cpu", physics=physics, randomize=True)
    env.reset(seed=71)
    return env


def test_deployment_dr_is_independent_of_commands_and_feedback_noise():
    original = _transport("baseline")
    deployed = _transport("deploy")
    no_bias = _transport("deploy", ["bias"])
    no_delay = _transport("deploy", ["action_delay"])
    assert not original._action_delay.any() and not original._sensor_bias.any()
    assert not no_delay._action_delay.any() and not no_bias._sensor_bias.any()
    assert torch.equal(deployed._action_delay, no_bias._action_delay)
    assert deployed._sensor_bias.abs().sum() > 0
    assert not deployed._sensor_bias[:, 14].any()
    assert torch.equal(deployed._sensor_bias, no_delay._sensor_bias)
    for env in (deployed, no_bias, no_delay):
        assert torch.equal(env._rng.get_state(), original._rng.get_state())
        for k in ("_delay", "_points", "_start"):
            assert torch.equal(getattr(original, k), getattr(env, k))
    bias = deployed._sensor_bias.clone()
    torch.testing.assert_close(deployed._sensors[:, -1], original._sensors[:, -1] + bias)
    deployed.step(torch.zeros(4, 12))
    # Only lane one has an automatic self-contact reset.
    assert torch.equal(bias[[0, 2, 3]], deployed._sensor_bias[[0, 2, 3]])
    assert not torch.equal(bias[1], deployed._sensor_bias[1])
    deployed.reset(seed=71)
    assert torch.equal(deployed._sensor_bias, bias)
    assert torch.equal(deployed._action_delay, no_bias._action_delay)


def test_transport_delay_holds_filtered_target_without_changing_issued_history():
    env = _transport("deploy")
    env._action_delay[:] = torch.tensor([True, True, False, False])
    old = env._filtered.clone()
    env.step(torch.full((4, 12), .25))
    torch.testing.assert_close(env.physics.last_target[:2], old[:2])
    torch.testing.assert_close(env.physics.last_target[2:], env._filtered[2:])
    torch.testing.assert_close(env._targets[0], env._targets[2])
    assert not torch.equal(env._filtered[0], old[0])
    # Reset delayed lane must use the primed stance rather than the old
    # policy's last command. All other lanes continue their own filters.
    assert torch.equal(env._filtered[1], env._stance)
    previous = env._filtered.clone()
    env._action_delay.fill_(True)
    env.step(torch.full((4, 12), -.25))
    torch.testing.assert_close(env.physics.last_target, previous)


@pytest.mark.parametrize("preset,edge", [("deploy-low", 0), ("deploy-high", 1)])
def test_deployment_stress_edges_are_not_training_presets(preset, edge):
    with pytest.raises(ValueError):
        request(preset)
    plan = resolve(True, request(preset, evaluation=True))
    assert {"delay", "action_delay", "bias"} <= set(plan["enabled"])
    assert plan["edge"] == edge
    body = make_body(request(preset, evaluation=True))
    assert body._mu.eq((.5,4.5)[edge]).all()


def test_wide_feedback_preserves_issued_targets_and_does_not_stack_transport():
    old = _transport("deploy")
    wide = _transport("deploy-wide")
    bias_only = _transport("deploy-wide", ["noise"])
    unperturbed = _transport("deploy-wide", ["noise", "bias", "delay", "action_delay"])
    assert not wide._action_delay_enabled and not wide._action_delay.any()
    assert wide._sensor_std == .0075
    assert not unperturbed._delay.any()
    assert torch.equal(wide._start, old._start) and torch.equal(wide._points, old._points)
    assert torch.equal(wide._delay, old._delay)
    torch.testing.assert_close(wide._sensor_bias, 2 * old._sensor_bias)
    assert not wide._sensor_bias[:, -1].any()
    assert torch.equal(bias_only._sensor_bias, wide._sensor_bias)
    torch.testing.assert_close(bias_only._sensors[:, -1], unperturbed._sensors[:, -1] + wide._sensor_bias)
    for env in (unperturbed, wide):
        output = env.begin_control(torch.full((4, 12), .25))
        torch.testing.assert_close(output.filtered, env._filtered)
    torch.testing.assert_close(wide._filtered, unperturbed._filtered)


def test_wide_plan_explains_clock_and_locked_contact_edges():
    from shoumen.sim.tracker_dr import describe

    versions = dict(leg_kp_nm_per_rad=50., leg_kd_nm_s_per_rad=1.)
    plan = resolve(True, request("deploy-wide"))
    fields = describe(plan, versions, "per-world robot and ground")
    assert set(plan["enabled"]) == {key for key, cfg in fields.items() if cfg["enabled"]}
    assert fields["action_delay"]["units"] == "physics ticks"
    assert fields["action_delay"]["baseline"] == (0, 4, 5, 6, 7, 8, 10)
    assert fields["friction"]["lower_interval_probability"] == .75
    assert fields["friction"]["split"] == 1.5
    assert fields["pulse"]["ticks"] == 25
    assert fields["noise"]["baseline"]["std"] == .0075
    for edge, values in (("low", [.1, 0., .005]), ("high", [4.5, .5, .03])):
        name = "deploy-wide-" + edge
        with pytest.raises(ValueError):
            request(name)
        with pytest.raises(ValueError):
            request(name, ["rolling_friction"], evaluation=True)
        stress = describe(resolve(True, request(name, evaluation=True)), versions, "ground")
        assert [stress[k]["value"] for k in ("friction", "restitution", "rolling_friction")] == values
    for domain in ("rolling_friction", "payload", "motor_strength", "pd_bias"):
        with pytest.raises(ValueError):
            request("deploy", [domain])
