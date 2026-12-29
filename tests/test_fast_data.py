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


@pytest.mark.parametrize("timing", ["fast10", "fast", "reactive"])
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
    from scripts.fit_ego_fusion import fit, load as load_gru, windows
    from scripts.prepare_ego_predictor_50hz import publish, stages
    from scripts.train_depth_cnn import fit as fit_cnn, load
    from shoumen.ego_clock import EGO_TIMING, PREDICTOR_TIMING, CAMERA_HZ
    from shoumen.perception.depth_cnn import DepthCNN, walker_metadata
    from shoumen.perception.ego_tof import PROFILE_SEED, RAMP_CONTROLS
    from shoumen.perception.relative_memory import front_toes
    from shoumen.perception.relative_track import RelativeTrack
    from test_ego_depth import render_sphere

    torch.manual_seed(41)
    mount = work / "head_camera.json"
    mount.write_text('{"translation_m":[0,0,0],"rotation_xyz_deg":[0,0,0]}')
    walking = EGO_TIMING == "reactive"
    args = SimpleNamespace(calibration=mount, output=work / "raw.pt", seed=1811, people=not walking,
                           walking_people=walking, images=True)
    if walking:
        commands = list(stages(work, mount, walking_people=True))
        assert all("--walking-people" in cmd for cmd in commands)
        assert all("--people" in cmd for cmd in commands[:5])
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

    def reset(*_):
        if walking:
            assert people.walking and people.mix_with_clear
            assert camera.steps.eq(RAMP_CONTROLS).all()
            assert camera.profile_rng.initial_seed() == PROFILE_SEED ^ args.seed

    camera = SimpleNamespace(buffer=SimpleNamespace(sampled_delay_s=delay), people=people,
                             enable_people=lambda *a: None, reset=reset, generator=torch.Generator(),
                             translation=tilt, q=torch.tensor([[-.5, .5, -.5, .5]]).expand(2, -1))

    def capture(*_):
        optical = ball[:, [1, 2, 0]]
        received = torch.ones(2, dtype=torch.bool)
        camera.record_depth(render_sphere(optical), received)
        return optical, received

    camera.optical_detection = capture
    if walking:
        camera.steps, camera.profile_rng = torch.zeros(2), torch.Generator()
        people.layout = torch.ones(2, 2, 6)
        people.head_centers = lambda: torch.tensor([2., 0., 0., .1]).expand(2, 2, 4)
        people.occluded[0] = True
        people.occluded[1, 94, 144] = True
    camera_class = "ego_tof.FmnCamera" if walking else "ego_camera.EgoDepthCamera"
    with patch("shoumen.perception." + camera_class, return_value=camera):
        collect(env, args)
    data = torch.load(args.output, weights_only=True)
    if walking:
        assert data["head_optical"][:, 0, :, 2].eq(2.).all() and not data["head_optical"][:, 1].any()
        assert data["goal_width_m"] == 1.8 and data["goal_height_m"] == 1.2
    t = 31 if PREDICTOR_TIMING == "fast" else 13
    assert data["depth"].shape[:2] == (t, 2) and data["no_ball"].tolist() == [True, False]
    assert data["forecast_steps"] == (17, 18, 20)
    end_x = 2.8 - 1.2 - torch.tensor([.34, .36, .4]) - fb.toe_positions[1, :, 0].mean()
    torch.testing.assert_close(data["y"][1, -1, :, 0], end_x)
    assert data["walking_people"] is walking and data["people"]
    cnn_data = load(args.output, device="cpu", require_people=not walking, walking_people=walking)
    assert cnn_data[5].no_ball.sum() == t
    with pytest.raises(ValueError, match="walking-people"):
        load(args.output, device="cpu", walking_people=not walking)

    # Force the detector to propose every geometric candidate for this synthetic sequence.
    if walking:
        cnn, losses = fit_cnn(cnn_data, SimpleNamespace(seed=41, native_resolution=False, batch=16, steps=2))
        assert len(losses) == 2
    else:
        cnn = DepthCNN().requires_grad_(False)
    cnn.heatmap.weight.zero_()
    cnn.heatmap.bias.fill_(30.)
    detector, encoded = work / "cnn.pt", work / "encoded.pt"
    digest = data["calibration_sha256"]
    payload = dict(protocol=cnn.protocol, model=cnn.state_dict(), calibration_sha256=digest,
                   threshold=.5, people=True, walking_people=walking, ego_timing=PREDICTOR_TIMING)
    if walking:
        payload.update(walker_metadata(data))
        torch.save(dict(payload, goal_height_m=.90), detector)
        with pytest.raises(ValueError, match="current goal"):
            encode(args.output, detector, mount, encoded, device="cpu", walking_people=True)
    # Both fast profiles share forecast offsets but have different capture intervals.
    other = "fast" if PREDICTOR_TIMING == "fast10" else "fast10"
    for wrong in (dict(payload, people=False), dict(payload, ego_timing=other),
                  dict(payload, walking_people=not walking)):
        torch.save(wrong, detector)
        with pytest.raises(ValueError, match="timing and people"):
            encode(args.output, detector, mount, encoded, device="cpu", walking_people=walking)
    torch.save(payload, detector)
    encode(args.output, detector, mount, encoded, device="cpu", walking_people=walking)
    ds = load_gru(encoded, device="cpu", walking_people=walking)
    assert ds["walking_people"] is walking
    with pytest.raises(ValueError, match="walking-people"):
        load_gru(encoded, device="cpu", walking_people=not walking)
    x, prior, y, valid = windows(ds, False)
    assert not valid[:t-2].any() and valid[t-2:].any()
    fit_dir = work / "fit"
    fit_dir.mkdir()
    checks = {}
    occluded = ds["walker_occluded"].flatten() if walking else None
    if walking:
        assert not occluded[:t-2].any() and occluded[t-2:].any()
        assert "head_optical" not in ds and "cap_occluded" not in ds
    for name in ("base", "fused"):
        _, checks[name] = fit(name, (x, y - prior, valid), torch.arange(len(x)).repeat(4, 1),
                              41, fit_dir, digest, ds["detector"], walking_people=walking, occluded=occluded)

    near = dict(valid=1, total=1, fused=dict(median_cm=1., p90_cm=2.))
    groups = dict(people_no_ball=dict(absent=1, false_alarm=0), people_shot=dict(visible=1, localized5=1))
    normal = dict(near=near)
    if walking:
        groups["people_no_ball"].update(near_head=0, head_visible=1)
        groups["people_partial_shot"] = dict(visible=1, localized5=1)
        normal["near_occluded"] = dict(valid=1, total=1)
    metadata = dict(people=True, walking_people=walking, ego_timing=PREDICTOR_TIMING,
                    detector_sha256=sha256(detector.read_bytes()).hexdigest())
    if walking:
        metadata.update(walker_metadata(ds))
    (work / "network").mkdir()
    seeds = (9311, 9312)
    (work / "network/report.json").write_text(json.dumps(dict(
        **metadata, threshold=.5, tests={s: [{"0.5": dict(by_scene=groups)}] for s in seeds})))
    (fit_dir / "result.json").write_text(json.dumps(dict(
        **metadata, checks=checks, heldout={s: dict(normal=normal) for s in seeds})))
    with pytest.raises(ValueError, match="people"):
        publish(work, work / "assets")
    with pytest.raises(ValueError, match="people"):
        publish(work, work / "assets", people=True, walking_people=not walking)
    publish(work, work / "assets", people=not walking, walking_people=walking)
    track = RelativeTrack(2, "cpu", work / "assets/predictor.pt")
    assert track.people_trained and track.walking_people_trained is walking
    if walking:
        assert track.walker_metadata == walker_metadata()
    # Include an exact deadline, one pending frame longer, and a dropped exposure.
    raw = torch.randn(t, 2, 49)
    seen = torch.ones(t, 2, dtype=torch.bool)
    seen[3, 1] = False
    offline = delivered_windows(raw, seen, delay)
    for frame in range(t):
        now = frame / CAMERA_HZ
        track.capture(raw[frame], seen[frame], now, delay)
        if frame >= 2:
            torch.testing.assert_close(offline[:, frame - 2], track.slots(now))


if __name__ == "__main__":
    exercise(Path(sys.argv[1]))
