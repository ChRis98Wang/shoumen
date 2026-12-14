"""CPU coverage of selected Newton material, reset, sensor and timing paths."""
from types import SimpleNamespace
from unittest.mock import Mock, patch
import numpy as np
import pytest
import torch
from test_gpu_task import _TestPhysics, simulate_window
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
    body._episode_ticks=10000
    body._pulse_duration=50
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
    for tick in (33,33,34):
        simulate_window(a, torch.zeros(4,12))
        assert a.physics.last_substeps==tick
        assert torch.equal(a._sensors[0,-1],old[0])
        assert torch.equal(a._sensors[3,-1],a._previous_sample[3])
        assert torch.equal(a._sensors[1],a._previous_sample[1].expand(16,-1))
        old=a._previous_sample.clone()
        simulate_window(b, torch.zeros(4,12))
        assert torch.equal(a._points,b._points)
        assert torch.equal(a._rng.get_state(),b._rng.get_state())


def test_legacy_sampling_order():
    rng = torch.Generator().manual_seed(123)
    body = make_body()

    def uniform(n, lo, hi):
        return torch.rand(n, generator=rng) * (hi - lo) + lo

    assert torch.equal(body._gain, uniform((2, 2, 12), .8, 1.2))
    assert torch.equal(body._pulse_start, torch.randint(9951, (2,), generator=rng))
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
