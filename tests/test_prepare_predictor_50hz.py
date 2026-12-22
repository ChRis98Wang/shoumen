"""Exercise the Planner asset workflow on CPU, without launching Isaac Sim."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from scripts import prepare_ego_predictor_50hz as prepare
from scripts.encode_depth_cnn import encode
from scripts.fit_ego_fusion import fit, windows
from shoumen.perception.depth_cnn import DepthCNN
from shoumen.perception.relative_track import RelativeTrack
from test_ego_depth import render_sphere


def test_command_sequence_does_not_need_pretrained_assets(tmp_path):
    root = Path(prepare.__file__).resolve().parents[1]
    cmd = ["bash", "scripts/prepare_ego_predictor_50hz.sh", "--dry-run", "--output-dir", str(tmp_path / "assets"),
           "--work-dir", str(tmp_path / "work")]
    import os
    r = subprocess.run(cmd, check=True, cwd=root, capture_output=True, text=True,
                       env={**os.environ, "SHOUMEN_ISAACSIM_PYTHON": sys.executable, "CUDA_VISIBLE_DEVICES": ""})
    assert not list(tmp_path.iterdir())
    assert r.stdout.count("collect_ego_fusion.py --images") == 4
    assert "22/23/25" in r.stdout and "train_depth_cnn.py" in r.stdout
    assert all("--seed " + str(seed) in r.stdout for seed in (1811, 1812, 9311, 9312))
    assert "encode_depth_cnn.py" in r.stdout and "fit_ego_fusion.py" in r.stdout
    assert "1812" not in r.stdout.split("fit_ego_fusion.py")[-1]


def test_existing_assets_are_not_replaced(tmp_path):
    mount = tmp_path / "head_camera.json"
    mount.write_bytes(b'{"translation_m":[0,0,0],"rotation_xyz_deg":[0,0,0]}')
    other = tmp_path / "other.json"
    other.write_text(json.dumps(prepare.SIM_MOUNT))
    with pytest.raises(SystemExit):
        prepare.main(["--output-dir", str(tmp_path), "--calibration", str(other)])
    pt = tmp_path / "predictor.pt"
    pt.write_bytes(b"keep me")
    with pytest.raises(SystemExit):
        prepare.main(["--output-dir", str(tmp_path)])
    assert pt.read_bytes() == b"keep me"
    assert mount.read_bytes() != other.read_bytes()


def test_cnn_frames_fit_and_publish_paired_50hz_predictor(tmp_path):
    work = tmp_path / "work"
    fit_dir = work / "fit"
    fit_dir.mkdir(parents=True)
    mount = work / "head_camera.json"
    mount.write_text(json.dumps(prepare.SIM_MOUNT) + "\n")
    digest = sha256(mount.read_bytes()).hexdigest()
    source = work / "depth.pt"
    detector = work / "detector.pt"
    destination = tmp_path / "assets"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        cnn = DepthCNN(pooled=True)
        # Always propose candidates. Real depth geometry must verify the sphere.
        with torch.no_grad():
            cnn.heatmap.weight.zero_()
            cnn.heatmap.bias.fill_(30.)
        torch.save(dict(model=cnn.state_dict(), threshold=.5, protocol=cnn.protocol,
                        calibration_sha256=digest), detector)
        pts = torch.tensor([[.0, .0, 2.8 - .2 * i] for i in range(7)])
        data = dict(seed=1811, calibration_sha256=digest, nod=torch.tensor([True]), rolling=torch.tensor([False]),
                    depth=render_sphere(pts).unsqueeze(1).half(), received=torch.ones(7, 1, dtype=torch.bool),
                    body=torch.randn(7, 1, 30) * .001, stance=torch.zeros(12), delay=torch.tensor([.08]),
                    pitch=torch.zeros(1, 5), y=torch.zeros(1, 5, 3, 3), key=torch.ones(1, 5, 3, dtype=torch.bool),
                    use=torch.ones(1, 5, 3, dtype=torch.bool))
        torch.save(dict(data, forecast_steps=(13, 14, 15)), source)
        with pytest.raises(ValueError, match="50 Hz"):
            encode(source, detector, mount, work / "encoded/depth.pt", device="cpu")
        torch.save(dict(data, forecast_steps=(22, 23, 25)), source)
        encoded = work / "encoded/depth.pt"
        encode(source, detector, mount, encoded, device="cpu")
        d = torch.load(encoded, weights_only=True)
        x, prior, y, use = windows(d, False)
        assert x.shape == (5, 4, 52) and use.any()
        _, checks = fit("fused", (x, y - prior, use), torch.arange(5).repeat(4, 1), 41, fit_dir,
                        digest, d["detector"])
    near = {"valid": 1, "total": 1, "fused": {"median_cm": 1., "p90_cm": 2.}}
    report = dict(checks={"fused": checks}, heldout={seed: {"normal": {"near": near}} for seed in (9311, 9312)})
    (fit_dir / "result.json").write_text(json.dumps(report))
    prepare.publish(work, destination)
    assert (destination / "head_camera.json").read_bytes() == mount.read_bytes()
    restored = RelativeTrack(1, "cpu", destination / "predictor.pt")
    assert restored.pooled and restored.calibration_sha256 == digest and restored.input_dim == 52
    with pytest.raises(FileExistsError):
        prepare.publish(work, destination)
