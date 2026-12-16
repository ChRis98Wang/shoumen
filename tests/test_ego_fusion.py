from types import SimpleNamespace

import torch
import pytest

from shoumen.perception.ego_fusion import (
    FUSED_DIM, FUSED_PROTOCOL, FORECAST_STEPS, ProprioGRU, exposure, fused_history, fusion_layout,
)


def test_missing_and_undelivered():
    raw = torch.ones(1, 4, 33)
    raw[0, 2, :3] = torch.nan
    ages = torch.tensor([[-1., .3, .2, .1]])
    x = fused_history(raw, ages, torch.tensor([[False, True, False, True]]))
    assert x.shape == (1, 4, FUSED_DIM) and torch.isfinite(x).all()
    assert not x[:, 0].any() and not x[:, 2, :3].any()
    assert x[0, :, 7].tolist() == [0, 1, 0, 1]
    assert x[0, :, -1].tolist() == [0, 1, 1, 1]
    assert x[:, 2, 8:].all()
    assert not fused_history(raw, torch.tensor([[.8, .3, .3, -.01]]), torch.ones_like(ages).bool())[:, [0, 2, 3]].any()
    with pytest.raises(ValueError):
        fused_history(raw[..., :-1], ages, ages > 0)


def test_encoder_gyro_order_and_gradients():
    mount = SimpleNamespace(optical_to_base_xyzw=(0., 0., 0., 1.), translation_m=(0., 0., 0.))
    q = torch.randn(4, 12)
    dq = torch.randn_like(q)
    gyro = torch.randn(4, 3)
    sample = exposure(torch.ones(4, 3), q, torch.ones(4, 2), mount, torch.zeros(12), dq, gyro)
    torch.testing.assert_close(sample[:, 6:18], q)
    torch.testing.assert_close(sample[:, 18:30], dq/10)
    torch.testing.assert_close(sample[:, 30:33], gyro/5)
    model = ProprioGRU()
    x = fused_history(sample[None], torch.tensor([[.4, .3, .2, .1]]), torch.ones(1, 4, dtype=torch.bool))
    with torch.no_grad():
        model.head.weight.normal_(std=.02)
    x.requires_grad_(True)
    model.residual(x).sum().backward()
    for chunk in (x.grad[..., 8:20], x.grad[..., 20:32], x.grad[..., 32:35]):
        assert chunk.isfinite().all() and chunk.norm() > 0
    missed = x.detach().clone()
    missed[..., 7] = 0
    y, ok = model(missed)
    assert not ok.any() and not y.any()
    assert sum(fusion_layout()["dims"]) == FUSED_DIM


def test_gyro_does_not_depend_on_global_translation_or_heading():
    from shoumen.sim.newton_feedback import T1NewtonBody

    # The same angular motion in two worlds with headings differing by 90 degrees.
    q = 2**-.5
    fb = SimpleNamespace(
        base_pose=torch.tensor([[2., 3., .4, 0., 0., 0., 1.], [-8., 1., .4, 0., 0., q, q]]),
        base_velocity=torch.tensor([[3., 0., 1., 2., 3., 4.], [0., 3., 1., -3., 2., 4.]]))
    body = SimpleNamespace(_joint_values=lambda: (None, torch.arange(16).repeat(2, 1)),
                           _backend_legs=list(range(1, 13)))
    dq, gyro = T1NewtonBody.proprioceptive_rates(body, fb)
    torch.testing.assert_close(gyro[0], gyro[1])
    assert torch.equal(dq[0], torch.arange(1, 13))
    part = T1NewtonBody.proprioceptive_rates(body, fb, torch.tensor([1]))
    torch.testing.assert_close(part[1], gyro[1:])


def test_synchronized_delivery_reset_and_protocol(tmp_path):
    from shoumen.perception.relative_track import RelativeTrack

    pt = dict(protocol=FUSED_PROTOCOL, forecast_steps=FORECAST_STEPS,
              calibration_sha256="a"*64, model=ProprioGRU().state_dict(), layout=fusion_layout(), variant="gru")
    file = tmp_path / "predictor.pt"
    torch.save(pt, file)
    track = RelativeTrack(2, "cpu", file)
    assert track.input_dim == 36 and not any(p.requires_grad for p in track.predictor.parameters())
    delay = torch.tensor([.080, .105], dtype=torch.float64)
    for i in range(3):
        samples = torch.full((2, 33), float(i + 1))
        samples[:, 0] = 1.6 - .2 * i
        samples[:, 1:3] = 0.1
        track.capture(samples, torch.tensor([i != 1, True]), i / 10, delay)
        track.capture(samples+50, torch.ones(2).bool(), i / 10, delay)
    x = track.slots(.2)
    assert x[:, :, 8].tolist() == [[0., 0., 1., 2.], [0., 0., 0., 1.]]
    assert x[0, -1, 7] == 0 and x[0, -1, -1] == 1
    assert not track.features(.2)[1][:, -1].any()
    assert track.features(.3)[1][:, -1].all()
    keep = track.slots(.3)[1]
    track.reset(torch.tensor([0]))
    assert not track.slots(.3)[0].any()
    assert not track.features(.3)[1][0].any()
    torch.testing.assert_close(keep, track.slots(.3)[1])
    pt["layout"]["dims"] = [36]
    torch.save(pt, file)
    with pytest.raises(ValueError, match="feature layout"):
        RelativeTrack(2, "cpu", file)


def test_depth_labels_align_with_prepared_50hz_skill_keys(tmp_path, monkeypatch):
    """A 1 m/s synthetic target records simulation time as displacement."""
    from scripts.collect_ego_fusion import collect
    from shoumen.perception.relative_memory import front_toes

    calibration = tmp_path / "mount.json"
    calibration.write_text('{"translation_m":[0,0,0],"rotation_xyz_deg":[0,0,0]}')
    output = tmp_path / "labels.pt"
    args = SimpleNamespace(calibration=calibration, output=output, images=False, seed=200)
    q = torch.zeros(1, 12)
    toes = front_toes(q)
    base = torch.tensor([[0., 0., 0., 0., 0., 0., 1.]])
    fb = SimpleNamespace(q=q, rpy=torch.zeros(1, 3), toe_positions=toes, base_pose=base)
    body = SimpleNamespace(model=None, stance=q[0], manager=SimpleNamespace(get_state_0=lambda: None),
                           feedback=lambda: fb, proprioceptive_rates=lambda _: (q, torch.zeros(1, 3)))
    env = SimpleNamespace(num_envs=1, device="cpu", body=body, front_foot_positions=toes,
                          reset_ball=lambda *args: None, ball_position=toes.mean(1), robot_touch_tick=torch.tensor([330]))
    elapsed, exposures = [], []

    def advance(target, ticks):
        assert ticks == 10
        env.ball_position[:, 0] += ticks / 500
        elapsed.append(ticks)

    def capture(*args):
        exposures.append(sum(elapsed))
        return torch.zeros(1, 3), torch.ones(1, dtype=torch.bool)

    env.step_physics = advance
    camera = SimpleNamespace(buffer=SimpleNamespace(sampled_delay_s=torch.full((1,), .08)),
                             reset=lambda *args: None, optical_detection=capture, generator=torch.Generator())
    monkeypatch.setattr("shoumen.perception.ego_camera.EgoDepthCamera", lambda *args, **kwargs: camera)
    collect(env, args)
    data = torch.load(output, weights_only=True)
    assert exposures == list(range(0, 601, 50))
    assert sum(elapsed) == 850
    assert data["forecast_steps"] == (22, 23, 25)
    torch.testing.assert_close(data["y"][0, 0, :, 0], torch.tensor([.64, .66, .70]))
    torch.testing.assert_close(data["y"][0, -1, :, 0], torch.tensor([1.64, 1.66, 1.70]))
    assert data["use"][0, 0].tolist() == [True, False, False]  # Touch at 660 ms invalidates later labels.
