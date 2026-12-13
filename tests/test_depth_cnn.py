import torch
import pytest

from shoumen.perception.depth_cnn import DepthCNN, NeuralBallDetector
from shoumen.perception.ego_depth import DepthBallDetector
from test_ego_depth import render_sphere


def test_encoder_reads_depth_and_has_gradients():
    model = DepthCNN(pooled=False)
    z = torch.rand(3, 1, 190, 288) * 4
    logits, f = model(z)
    assert logits.shape == (3, 48, 72) and f.shape == (3, 16, 48, 72)
    assert not torch.equal(f[1], f[2])
    logits.square().mean().backward()
    assert all(p.grad.isfinite().all() and p.grad.norm() > 0 for p in model.parameters())
    with pytest.raises(ValueError):
        model(z.expand(-1, 3, -1, -1))
    with pytest.raises(ValueError):
        NeuralBallDetector(model, .2)


def test_geometry_cannot_bypass_the_cnn():
    truth = torch.tensor([[0., 0., 2.], [.3, -.1, 1.2]])
    z = render_sphere(truth)
    assert DepthBallDetector("cpu")(z)[1].all()
    model = DepthCNN().eval().requires_grad_(False)
    detector = NeuralBallDetector(model, .2)
    model.heatmap.weight.zero_()
    model.heatmap.bias.fill_(-30.)
    xyz, ok, f = detector(z)
    assert not xyz.any() and not ok.any() and not f.any()
    model.heatmap.bias.fill_(30.)
    xyz, ok, f = detector(z)
    assert ok.all() and f.shape == (2,16) and f.abs().sum() > 0
    torch.testing.assert_close(xyz, truth, rtol=0, atol=.01)
    xyz, ok, f = detector(torch.zeros_like(z))
    assert not ok.any() and not f.any() and not xyz.any()


def test_cnn_history_and_frozen_loading(tmp_path):
    from shoumen.perception.depth_cnn import CNN_PROTOCOL, ENCODER_PROTOCOL
    from shoumen.perception.ego_fusion import FORECAST_STEPS, ProprioGRU, fusion_layout
    from shoumen.perception.relative_track import RelativeTrack

    model = ProprioGRU(cnn=True)
    with torch.no_grad():
        model.head.weight.normal_(std=.01)
    pt = dict(protocol=CNN_PROTOCOL, forecast_steps=FORECAST_STEPS, calibration_sha256="a"*64,
              variant="gru", layout=fusion_layout(cnn=True), model=model.state_dict())
    path = tmp_path/"predictor.pt"
    torch.save(pt, path)
    with pytest.raises(ValueError, match="CNN"):
        RelativeTrack(2, "cpu", path)
    pt["detector"] = dict(protocol=ENCODER_PROTOCOL, model=DepthCNN(pooled=False).state_dict(),
                          calibration_sha256="a"*64, threshold=.5)
    torch.save(pt, path)
    track = RelativeTrack(2, "cpu", path)
    assert track.detector.model is track.predictor.image_encoder
    assert not any(p.requires_grad for p in track.predictor.parameters())
    assert not track.detector.model.training
    for i in range(4):
        data = torch.ones(2, 49)
        data[:, 0] = 1.4 - .1*i
        data[:, -16:] = float(i+1)
        track.capture(data, torch.tensor([i != 2, True]), .1*i, torch.full((2,), .08))
    x = track.slots(.3)
    assert x.shape == (2, 4, 52)
    assert x[0, :, -1].tolist() == [0., 1., 2., 0.]
    assert x[0, -1, 35] == 1 and x[0, -1, 7] == 0
    assert x[1, :, -1].tolist() == [0., 1., 2., 3.]
    x.requires_grad_(True)
    model.residual(x).sum().backward()
    assert x.grad[..., 36:].norm() > 0
    track.reset(torch.tensor([0]))
    assert not track.slots(.4)[0].any()
    assert track.slots(.4)[1, -1, -1] == 4.


def test_cnn_required_cli(tmp_path):
    from scripts.planner import _parse_args
    f = tmp_path / "predictor.pt"
    f.touch()
    opts = ["train", "--require-depth-cnn", "--predictor", str(f), "--out-dir", str(tmp_path)]
    args = _parse_args(opts)[1]
    assert args.require_depth_cnn and args.vision_mode == "relative-depth"
    for other in ("oracle", "ego-depth", "depth"):
        with pytest.raises(SystemExit):
            _parse_args(opts + ["--vision-mode", other])
    with pytest.raises(SystemExit):
        _parse_args(["train", "--require-depth-cnn", "--out-dir", str(tmp_path)])


def test_prepool_before_first_convolution():
    from shoumen.perception.depth_cnn import prepool_depth, map_pixel
    raw = torch.full((2, 1, 190, 288), 5.)
    raw[0, :, 33, 81] = 1.5
    raw[0, :, 32, 81] = 0
    raw[1] = torch.nan
    small = prepool_depth(raw)
    assert small.shape == (2, 1, 32, 32) and small.isfinite().all()
    assert not small[1].any() and small[0].min()==1.5
    col, row = map_pixel(torch.tensor([81, 287]), torch.tensor([33,189]), True)
    assert small[0,0,row[0],col[0]]==1.5 and (col[1].item(), row[1].item())==(31,31)
    model = DepthCNN()
    with pytest.raises(ValueError):
        model(raw)
    seen = []
    hook = model.features[0][0].register_forward_pre_hook(lambda _, x: seen.append(tuple(x[0].shape)))
    f, enc = model(small)
    assert f.shape == (2,32,32) and enc.shape == (2,16,32,32)
    f.square().mean().backward()
    assert all(p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in model.parameters())
    model.eval().requires_grad_(False)
    NeuralBallDetector(model,.5)(raw[:,0])
    hook.remove()
    assert seen == [(2,1,32,32)]*2


def test_small_cli_and_weight_compatibility(tmp_path):
    from scripts.planner import _parse_args
    from shoumen.perception.depth_cnn import POOL32_PROTOCOL, load_detector

    file = tmp_path/"predictor.pt"
    file.touch()
    args = _parse_args(["train", "--require-depth-32", "--predictor", str(file), "--out-dir", str(tmp_path)])[1]
    assert args.require_depth_32 and args.require_depth_cnn and args.vision_mode=="relative-depth"
    payload = dict(protocol=POOL32_PROTOCOL, threshold=.5, calibration_sha256="test",
                   model=DepthCNN().state_dict())
    det = load_detector(payload, "cpu", "test")
    assert det.model.input_hw == det.model.output_hw == (32,32)
    payload["model"] = DepthCNN(pooled=False).state_dict()
    with pytest.raises(RuntimeError):
        load_detector(payload, "cpu", "test")
