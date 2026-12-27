"""CPU-only replay of a synthetic fast-clock collection, encoding, GRU fit and publish."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("timing", ["fast10", "fast"])
def test_fast_data_in_fresh_process(tmp_path, timing):
    # The clock is selected once before anything registers the simulation tasks.
    root = Path(__file__).resolve().parents[1]
    paths = [str(root), str(root / "src"), os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), SHOUMEN_EGO_TIMING=timing, OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", __file__, str(tmp_path)], env=env, cwd=root, check=True)


def exercise(work):
    import torch

    from scripts.collect_ego_fusion import collect
    from scripts.encode_depth_cnn import delivered_windows, encode
    from scripts.fit_ego_fusion import fit, windows
    from scripts.prepare_ego_predictor_50hz import publish
    from scripts.train_depth_cnn import load
    from shoumen.ego_clock import EGO_TIMING, PLANNER_HZ
    from shoumen.perception.depth_cnn import DepthCNN
    from shoumen.perception.relative_memory import front_toes
    from shoumen.perception.relative_track import RelativeTrack
    from test_ego_depth import render_sphere

    torch.manual_seed(41)
    mount = work / "head_camera.json"
    mount.write_text('{"translation_m":[0,0,0],"rotation_xyz_deg":[0,0,0]}')
    args = SimpleNamespace(calibration=mount, output=work / "raw.pt", seed=1811, people=True, images=True)
    q, tilt = torch.zeros(2, 12), torch.zeros(2, 3)
    fb = SimpleNamespace(q=q, rpy=tilt, toe_positions=front_toes(q),
                         base_pose=torch.tensor([[0., 0., 0., 0., 0., 0., 1.]]).expand(2, -1))
    body = SimpleNamespace(model=None, stance=q[0], manager=SimpleNamespace(get_state_0=lambda: None),
                           feedback=lambda: fb, proprioceptive_rates=lambda _: (q, tilt))
    ball = torch.tensor([[-10., 2., .1], [2.8, 0., 0.]])
    env = SimpleNamespace(num_envs=2, device="cpu", body=body, front_foot_positions=fb.toe_positions,
                          step_physics=lambda _, ticks: ball[:, 0].sub_(ticks / 500),
                          reset_ball=lambda *a: None, scene=SimpleNamespace(env_origins=tilt),
                          ball_position=ball, robot_touch_tick=torch.zeros(2, dtype=torch.long))
    delay = torch.tensor([.08, .105], dtype=torch.float64)
    people = SimpleNamespace(active=torch.ones(2, dtype=torch.bool), occluded=torch.zeros(2, 190, 288, dtype=torch.bool))
    camera = SimpleNamespace(buffer=SimpleNamespace(sampled_delay_s=delay), people=people,
                             enable_people=lambda *a: None, reset=lambda *a: None, generator=torch.Generator(),
                             translation=tilt, q=torch.tensor([[-.5, .5, -.5, .5]]).expand(2, -1))

    def capture(*_):
        optical = ball[:, [1, 2, 0]]
        received = torch.ones(2, dtype=torch.bool)
        camera.record_depth(render_sphere(optical), received)
        return optical, received

    camera.optical_detection = capture
    with patch("shoumen.perception.ego_camera.EgoDepthCamera", return_value=camera):
        collect(env, args)
    data = torch.load(args.output, weights_only=True)
    t = 31 if EGO_TIMING == "fast" else 13
    assert data["depth"].shape[:2] == (t, 2) and data["no_ball"].tolist() == [True, False]
    assert data["forecast_steps"] == (17, 18, 20)
    end_x = 2.8 - 1.2 - torch.tensor([.34, .36, .4]) - fb.toe_positions[1, :, 0].mean()
    torch.testing.assert_close(data["y"][1, -1, :, 0], end_x)
    assert load(args.output, device="cpu", require_people=True)[5].no_ball.sum() == t

    # Force the detector to propose every geometric candidate for this synthetic sequence.
    cnn = DepthCNN().requires_grad_(False)
    cnn.heatmap.weight.zero_()
    cnn.heatmap.bias.fill_(30.)
    detector, encoded = work / "cnn.pt", work / "encoded.pt"
    digest = data["calibration_sha256"]
    payload = dict(protocol=cnn.protocol, model=cnn.state_dict(), calibration_sha256=digest,
                   threshold=.5, people=True, ego_timing=EGO_TIMING)
    # Both fast profiles share forecast offsets but have different capture intervals.
    other = "fast" if EGO_TIMING == "fast10" else "fast10"
    for wrong in (dict(payload, people=False), dict(payload, ego_timing=other)):
        torch.save(wrong, detector)
        with pytest.raises(ValueError, match="timing and people"):
            encode(args.output, detector, mount, encoded, device="cpu")
    torch.save(payload, detector)
    encode(args.output, detector, mount, encoded, device="cpu")
    ds = torch.load(encoded, weights_only=True)
    x, prior, y, valid = windows(ds, False)
    assert not valid[:t-2].any() and valid[t-2:].any()
    fit_dir = work / "fit"
    fit_dir.mkdir()
    checks = {}
    for name in ("base", "fused"):
        _, checks[name] = fit(name, (x, y - prior, valid), torch.arange(len(x)).repeat(4, 1),
                              41, fit_dir, digest, ds["detector"])

    near = dict(valid=1, total=1, fused=dict(median_cm=1., p90_cm=2.))
    groups = dict(people_no_ball=dict(absent=1, false_alarm=0), people_shot=dict(visible=1, localized5=1))
    metadata = dict(people=True, ego_timing=EGO_TIMING, detector_sha256=sha256(detector.read_bytes()).hexdigest())
    (work / "network").mkdir()
    seeds = (9311, 9312)
    (work / "network/report.json").write_text(json.dumps(dict(
        **metadata, threshold=.5, tests={s: [{"0.5": dict(by_scene=groups)}] for s in seeds})))
    (fit_dir / "result.json").write_text(json.dumps(dict(
        **metadata, checks=checks, heldout={s: dict(normal=dict(near=near)) for s in seeds})))
    with pytest.raises(ValueError, match="people"):
        publish(work, work / "assets")
    publish(work, work / "assets", people=True)
    track = RelativeTrack(2, "cpu", work / "assets/predictor.pt")
    assert track.people_trained
    # Include an exact deadline, one pending frame longer, and a dropped exposure.
    raw = torch.randn(t, 2, 49)
    seen = torch.ones(t, 2, dtype=torch.bool)
    seen[3, 1] = False
    offline = delivered_windows(raw, seen, delay)
    for frame in range(t):
        now = frame / PLANNER_HZ
        track.capture(raw[frame], seen[frame], now, delay)
        if frame >= 2:
            torch.testing.assert_close(offline[:, frame - 2], track.slots(now))


if __name__ == "__main__":
    exercise(Path(sys.argv[1]))
