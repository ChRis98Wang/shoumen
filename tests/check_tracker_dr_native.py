"""Opt-in six-world native reset probe. No optimizer, checkpoint or deployment."""
from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shoumen.assets.asset import DEFAULT_URDF
from shoumen.kit_process import open_native_kit


def probe(env):
    import torch
    from shoumen.sim.tracker_dr import readback
    body, core = env.body, env.core

    def snapshot():
        return {**readback(env), "primer": core._previous_sample[:3].tolist(),
                "points": core._points[:3].tolist()}

    def check():
        assert body._material_scope == "per-world ground"
        assert body._pulse_duration == 25 and body._episode_ticks == 5000
        idx, lanes = body._material_rows, body._material_lanes
        assert torch.equal(body._material_mu[idx], body._mu[lanes])
        assert torch.equal(body._material_restitution[idx], body._restitution[lanes])
        data = body.robot.data
        mass = data.body_mass.torch / body._nominal_mass
        inertia = data.body_inertia.torch
        scale = inertia.norm(dim=2) / body._nominal_inertia.norm(dim=2)
        torch.testing.assert_close(inertia, body._nominal_inertia * scale[..., None], atol=1e-7, rtol=1e-5)
        assert torch.all((mass >= .89999) & (mass <= 1.10001)) and not torch.equal(mass, scale)
        assert torch.all((scale >= .89999) & (scale <= 1.10001))
        offset = (data.body_com_pos_b.torch - body._nominal_com).abs()
        assert 0 < offset.max() <= .003001
        assert torch.all((body._gain >= .8) & (body._gain <= 1.2))
        return {"mass": [mass.min().item(), mass.max().item()], "inertia": [scale.min().item(), scale.max().item()],
                "com_max": offset.max().item()}

    seed = 482901
    env.reset(seed=seed)
    a = snapshot()
    bounds = check()
    env.reset(seed=seed)
    assert a == snapshot(), "same-seed reset"
    assert len(set(a["friction"])) == 3
    # Exercise a real indexed reset without advancing the other lanes.
    env._reset_idx(torch.tensor([1], device=env.device))
    b = snapshot()
    check()
    for key in ("friction", "restitution", "mass_kg", "inertia", "com_m", "pulse", "gain", "primer", "points"):
        assert a[key][0]==b[key][0] and a[key][2]==b[key][2] and a[key][1]!=b[key][1], key
    assert a["delay"][0]==b["delay"][0] and a["delay"][2]==b["delay"][2]
    assert torch.all(core._sensors[1] == core._previous_sample[1])
    assert torch.allclose(core._initial.q, body.initial.q)
    # Check both edges of the exact half-open force staging interval without stepping the solver.
    for delta, active in ((-1,False),(0,True),(24,True),(25,False)):
        body._tick.copy_(body._pulse_start + delta)
        tau = body.control(body.stance.expand(env.num_envs,-1))
        assert torch.all(tau.abs() <= body._max_effort)
        assert torch.equal(body._staged_pulse, body._pulse if active else torch.zeros_like(body._pulse))
    env.reset(seed=seed)
    assert snapshot()==a
    env.step(torch.zeros((env.num_envs,12), device=env.device))
    assert body._tick.eq(10).all()
    assert torch.equal(core._delay[:3],torch.tensor(a["delay"],device=env.device))
    print("RESET_OK", json.dumps(dict(bounds=bounds,first=a,partial=b,staged_ticks=[0,24],excluded_ticks=[-1,25])))


if __name__ == "__main__":
    with open_native_kit("cuda:0", True, num_envs=6, physics="newton"):
        from shoumen.tasks.goalkeeper_direct.config.t1.native_train_env import open_native_newton_task
        with open_native_newton_task(6, skills=(1,2,3), seed=482901, randomize=True,
                                     urdf=DEFAULT_URDF, device="cuda:0") as env:
            assert env.cfg.imitation_mode == "keeper_v1" and env.cfg.reward_profile == "50hz"
            assert env.cfg.observation_space == 438
            probe(env)
