"""Exposure timing, front FK, and independence of the short memory window."""
import torch

from shoumen.perception.head_camera import CameraMount
from shoumen.perception.relative_memory import (
    RelativePredictor, front_toes, history, latest_pair, level, physical_forecast, relative_measurement,
)


def test_delivered_unique_and_fresh():
    rows = torch.ones(3, 4, 6)
    rows[..., 0] = torch.tensor([1.3, 1.1, .9, .7])
    ages = torch.tensor([[.4, .3, .4, .1], [.5, .4, .3, -.1], [.4, .3, .2, .1]])
    visible = torch.tensor([[True, False, True, True], [True]*4, [False]*4])
    x = history(rows, ages, visible)
    torch.testing.assert_close(x[0, :, 7], torch.tensor([1., 0., 0., 1.]))
    torch.testing.assert_close(latest_pair(x)[0, :, 6], torch.tensor([.4, .1]))
    assert not x[1, -1].any() and not x[2].any()
    predicted, valid = physical_forecast(x)
    assert valid.tolist() == [True, False, False]
    assert not predicted[1:].any()


def test_rotation_and_midpoint_are_local():
    q = torch.zeros(2, 12)
    toes = front_toes(q)
    torch.testing.assert_close(toes[0, 0], torch.tensor([.151845, .16615, -.43128]))
    mount = CameraMount(translation_m=(0., 0., 0.), optical_to_base_xyzw=(0., 0., 0., 1.))
    tilt = torch.tensor([[0., 0.], [0., torch.pi/2]])
    optical = toes.mean(-2) + torch.tensor([1., 0., 0.])
    features = relative_measurement(optical, q, tilt, mount)
    torch.testing.assert_close(features[:, :3], torch.tensor([[1., 0., 0.], [0., 0., -1.]]))
    torch.testing.assert_close(features[:, 5], torch.full((2,), .3323))
    torch.testing.assert_close(level(torch.zeros_like(optical), tilt), torch.zeros_like(optical))


def test_residual_shape_limits_gradients_and_reset():
    torch.manual_seed(127)
    x = torch.randn(3, 4, 8)
    x[..., :3] = torch.tensor([[1.3, 0., .06], [1.1, 0., .06], [.9, 0., .06], [.7, 0., .06]])
    x[..., 6] = torch.tensor([.4, .3, .2, .1])
    x[..., 7] = 1.
    x[0].zero_()
    prior, ok = physical_forecast(x)
    assert prior.shape == (3, 3, 3) and ok.tolist() == [False, True, True]
    for kind in ("mlp2", "mlp4", "gru"):
        model = RelativePredictor(kind)
        torch.testing.assert_close(model(x)[0], prior)
        opt = torch.optim.Adam(model.parameters())
        for _ in range(2):
            opt.zero_grad()
            model(x)[0].square().sum().backward()
            opt.step()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        assert any(torch.count_nonzero(p.grad) for p in model.encoder.parameters())
        predicted, _ = model(x)
        assert not predicted[0].any()
        assert (predicted - prior).abs().max() <= .25
        model(x.flip(1))
        torch.testing.assert_close(model(x[[1]])[0], predicted[[1]])
