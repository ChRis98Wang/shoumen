"""Exercise real 10 Hz exposure delivery and 50 Hz control in a fresh process."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile


def test_reactive_track_and_export(tmp_path):
    root = Path(__file__).resolve().parents[1]
    paths = [str(root), str(root / "src"), os.environ.get("PYTHONPATH", "")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), SHOUMEN_EGO_TIMING="reactive", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", __file__, str(tmp_path)], env=env, cwd=root, check=True)


def check(work):
    import torch

    from scripts.pack_onboard import pack
    from scripts.probe_people import _decisions
    from shoumen.learning.front_pair import GAP_DEFAULT_M
    from shoumen.perception.ego_fusion import FORECAST_STEPS
    from shoumen.perception.relative_memory import physical_forecast
    from shoumen.perception.relative_track import RelativeTrack
    from test_onboard import STANDING, RelativePlannerEnv, image, make_bundle, onboard

    checkpoint, policy = make_bundle(work)
    payload = torch.load(checkpoint.with_name("predictor.pt"), weights_only=True)
    assert payload["ego_timing"] == payload["detector"]["ego_timing"] == "fast10"
    assert payload["layout"]["camera_hz"] == 10
    # Make the residual measurable, so the test rejects silently dropping it.
    payload["model"]["head.bias"].fill_(.25)
    torch.save(payload, work / "test.pt")
    track = RelativeTrack(2, "cpu", work / "test.pt")
    calls = []
    track.predictor.encoder.register_forward_hook(lambda _, args, out: calls.append(len(args[0])))
    delay = torch.tensor([.08, .105], dtype=torch.float64)
    visible = torch.ones(2, dtype=torch.bool)
    frame = torch.zeros(2, 49)
    frame[:, 2] = torch.tensor([.6, .1])  # airborne and rolling
    for tick in range(1, 18):
        now = tick / 50
        if tick in (1, 5):
            stamp = 0. if tick == 1 else .1
            frame[:, 0] = 4. - 5. * stamp
            track.capture(frame, visible, stamp, delay)
            track.capture(frame + 2., visible, stamp, delay)  # duplicate
        track.read(now)  # diagnostic delivery must not consume an actor update
        state, flags = track.features(now)
        assert flags[:, -1].tolist() == [9 <= tick < 12, 11 <= tick <= 15]
        prior, _ = physical_forecast(track.slots(now)[..., :8], FORECAST_STEPS)
        keep = flags[:, -1]
        torch.testing.assert_close(state[keep, -3:], prior[keep] + .25 * torch.tensor(.25).tanh())
        assert not state[~keep, -3:].any()
        if tick == 11:
            track.reset(torch.tensor([0]))
            assert track.features(now)[1][:, -1].tolist() == [False, True]
            track.capture(frame[:1], visible[:1], now, delay, torch.tensor([0]))
    assert calls == [1, 1]

    # The no-ball control uses the same clock. Two spurious detections may
    # first authorize a command at 180 / 220 ms, never after one exposure.
    fake = frame.repeat(4, 1, 1)
    fake[..., 0] = 4. - torch.arange(4)[:, None] * .5
    standing = dict(encoders_imu=torch.zeros(2, 6, 14), targets=torch.zeros(2, 6, 12),
                    skill=torch.zeros(2, dtype=torch.long), coefficients=torch.zeros(2, 12),
                    phase=torch.zeros(2), command_gap=torch.full((2,), GAP_DEFAULT_M))
    trace = _decisions(fake[..., :6], visible.repeat(4, 1), delay, planner=(track, onboard(checkpoint)._actor),
                       samples=fake, standing=standing)
    assert trace["first_tick"].tolist() == [9, 11]
    assert trace["first"].tolist() == [3, 3]
    assert len(trace["forecasts"]) == 22  # last exposure at 300 ms plus 105 ms delay
    pack(checkpoint, work / "release.zip")
    with ZipFile(work / "release.zip") as release:
        release.extractall(work / "unpacked")
    # Onboard and simulation obtain the same observation from the same sensor
    # history. A second exposure at 100 ms with 105 ms latency arrives late
    # for the 200 ms tick, so the first possible request is at 220 ms.
    planner = onboard(work / "unpacked/latest.pt")
    planner.reset(0., q=STANDING, tilt=[0., 0.])
    cnn_calls = []
    planner._track.detector.model.register_forward_hook(lambda _, args, out: cnn_calls.append(len(args[0])))
    assert image(planner, 0., .105, 1.8)
    assert not image(planner, 0., .11, 1.7)
    assert image(planner, .1, .205, 1.6)
    for tick in range(1, 18):
        action = planner.control(tick / 50, q=STANDING, tilt=[.001 * tick, 0.], target=STANDING)
        assert action.shape == (14,)
        assert int(action[0]) == (3 if tick == 11 else 0)
        if tick == 11:
            core = SimpleNamespace(_sensors=planner._sensors, _targets=planner._targets, skill_ids=torch.tensor([0]),
                                   _frame=torch.tensor([tick]), _start=torch.tensor([151]))
            env = SimpleNamespace(core=core, _ticks=tick * 10, _track=planner._track, _coefficients=torch.zeros(1, 12),
                                  _command_gap=torch.tensor([GAP_DEFAULT_M]))
            obs = RelativePlannerEnv._get_observations(env)["policy"]
            assert obs.shape == (1, 205)
            torch.testing.assert_close(obs[0], planner.last_observation, atol=0., rtol=0.)
            torch.testing.assert_close(policy.act(obs, deterministic=True)[0][0], action)
    assert cnn_calls == [1, 1]


if __name__ == "__main__":
    check(Path(sys.argv[1]))
