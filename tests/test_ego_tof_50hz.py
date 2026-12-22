"""CPU checks of raw ToF corruption and the 50 Hz Keeper curriculum."""

from unittest.mock import patch

import torch

from shoumen.perception.ego_camera import EgoDepthCamera
from shoumen.perception.ego_depth import EGO
from shoumen.perception.ego_tof import FmnCamera, RAMP_CONTROLS
from shoumen.perception.head_camera import HeadCameraBuffer


def _camera(n=4):
    def without_renderer(cam):
        cam.device, cam.randomize, cam.record_depth = "cpu", True, None
        cam.buffer = HeadCameraBuffer(n, capture_hz=EGO.hz, delay_s=EGO.delay_s, noise_std_m=0.,
                                      generator=torch.Generator().manual_seed(7))
        cam.nominal = torch.zeros(n, 3)
        cam.nominal_q = torch.tensor([0., 0., 0., 1.]).repeat(n, 1)
        cam.translation, cam.q = cam.nominal.clone(), cam.nominal_q.clone()
        cam.scale, cam.holes, cam.miss = torch.ones(n), torch.zeros(n), torch.zeros(n)
        cam.detector = lambda depth: (depth, torch.ones(len(depth), dtype=torch.bool), depth[:, 0, :1])

    with patch.object(EgoDepthCamera, "__init__", without_renderer):
        return FmnCamera()


def test_training_clock_excludes_reset_exposures_and_chunking():
    cam = _camera()
    assert cam.training_chunk == 256
    cam.training_chunk = 2
    raw = torch.arange(1., 5.)[:, None, None].expand(-1, EGO.height, EGO.width)
    sizes = []
    cam.record_depth = lambda depth, received: sizes.append(len(depth))
    cam.miss[2] = 1.
    cam._measure_chunks(raw, torch.arange(4))
    assert cam.steps.tolist() == [0.] * 4
    cam._measure_chunks(raw, None)
    depth, seen, features = cam._measure_chunks(raw, torch.tensor([3, 2, 0]))
    assert sizes == [2, 2, 2, 2, 2, 1]
    assert seen.tolist() == [True, False, True]
    assert features[:, 0].tolist() == depth[:, 0, 0].tolist() == [4., 3., 1.]
    assert cam.steps.tolist() == [5.] * 4


def test_heavy_ramp_preserves_light_lanes_and_partial_reset(monkeypatch):
    cam = _camera()
    cam.steps[:] = torch.tensor([0, RAMP_CONTROLS / 2, RAMP_CONTROLS, RAMP_CONTROLS])
    draw = torch.ones(4, 15)
    draw[:3, 0] = .69
    monkeypatch.setattr(cam, "rand", lambda shape: draw[:shape[0]])
    cam.reset(0., torch.arange(4))
    torch.testing.assert_close(cam.scale, torch.tensor([1.01, 1.015, 1.02, 1.01]))
    torch.testing.assert_close(cam.sigma, torch.tensor([.03, .04, .05, .03]))
    torch.testing.assert_close(cam.holes, torch.tensor([.015, .0225, .03, .015]))
    torch.testing.assert_close(cam.rect[:, 2].square(), torch.tensor([.02, .03, .04, .02]))
    torch.testing.assert_close(cam.translation, torch.full((4, 3), .003))
    torch.testing.assert_close(cam.q.norm(dim=-1), torch.ones(4))
    delay = cam.buffer.sampled_delay_s
    assert ((delay >= .08) & (delay <= .105)).all()
    draw.zero_()
    cam.reset(.5, torch.tensor([1]))
    torch.testing.assert_close(cam.scale, torch.tensor([1.01, .985, 1.02, 1.01]))
    assert cam.buffer.sampled_delay_s[0] == delay[0]


def test_raw_depth_before_detector_and_profile_replay():
    cam = _camera()
    raw = torch.full((4, EGO.height, EGO.width), 2.)
    raw[:, 0, :4] = torch.tensor([float("nan"), float("inf"), .249, 6.001])
    initial = cam.profile_rng.get_state()
    cam.reset(0., torch.arange(4))
    first = cam._measure_chunks(raw, torch.arange(4))
    cam.profile_rng.set_state(initial)
    cam.reset(0., torch.arange(4))
    second = cam._measure_chunks(raw, torch.arange(4))
    torch.testing.assert_close(first, second)
    depth = first[0]
    assert torch.isfinite(depth).all() and (depth[:, 0, :4] == 0).all()
    assert not torch.equal(depth[:, 1:], raw[:, 1:])
    cam.randomize = False
    nominal, seen, _ = cam._measure_chunks(raw, None)
    torch.testing.assert_close(nominal[:, 1:], raw[:, 1:])
    assert seen.all() and (nominal[:, 0, :4] == 0).all()
