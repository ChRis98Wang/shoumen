"""Validate the acquisition, frozen skill and PPO clocks in clean processes."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("profile", ["standard", "fast10", "fast"])
def test_profile(profile, tmp_path):
    env = dict(os.environ, SHOUMEN_EGO_TIMING=profile, OMP_NUM_THREADS="1")
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")))
    subprocess.run([sys.executable, "-B", __file__, str(tmp_path)], cwd=ROOT, check=True, env=env)


def check(root):
    import torch

    from scripts.ego_planner import parse_args
    from shoumen.ego_clock import EGO_TIMING, PLANNER_HZ, CONTROLS_PER_STEP
    from shoumen.ego_budget import speed_budget
    from shoumen.ego_training import PROFILE
    from shoumen.learning.keeper_timing import KeeperTiming, timing_identity
    from shoumen.learning.shot_reward import CATCH, catch_identity
    from shoumen.perception.ego_fusion import FORECAST_STEPS
    from shoumen.perception.ego_tof import FmnCamera
    from shoumen.perception.relative_track import RelativeTrack
    from shoumen.planner_run import _compatible_identity, _load_checkpoint, train
    from shoumen.sim.lab31_backend import rollout_clock
    from shoumen.timing import PREPARATION_STEPS, WAIT_MIN_STEPS
    from test_planner_ppo import FakePlannerEnv

    torch.set_num_threads(1)
    fast25 = EGO_TIMING == "fast"
    standard = EGO_TIMING == "standard"
    assert PLANNER_HZ == (25 if fast25 else 10)
    assert CONTROLS_PER_STEP * PLANNER_HZ == 50
    assert PREPARATION_STEPS == WAIT_MIN_STEPS == 10
    assert CATCH.exposures == 2 and CATCH.preparation_steps == (10 if standard else 5)
    assert FORECAST_STEPS == ((22, 23, 25) if standard else (17, 18, 20))
    assert KeeperTiming("cpu").slot.tolist() == [0, 1, 2, 0]
    assert rollout_clock(PLANNER_HZ, 500, 2, 1.)["physics_ticks"] == 500
    assert parse_args(["train"]).rollout_steps == (40 if fast25 else 16)
    old = dict(planner_hz=10, catch_sha256="9e4e31909fb521f182225b058c6f81bd29b9aefc216c64867e579e662939b311",
               interception_reward=dict(timing=dict(
                   sha256="7e92457169e783e7884702edaf6e8ac4fbc0f1dcde060e1962cd15d0170545cd")))
    mapped = _compatible_identity(old)
    if standard:
        assert mapped["catch_sha256"] == catch_identity()["catch_sha256"]
        assert mapped["interception_reward"]["timing"]["sha256"] == timing_identity()["sha256"]
        assert _compatible_identity(dict(old, catch_sha256="bad"))["catch_sha256"] == "bad"
    else:
        assert mapped == old

    env = FakePlannerEnv(root, training=dict(ego_timing=EGO_TIMING, people=True))
    track = env._track
    assert track.people_trained and track.samples.size(1) == (7 if fast25 else 6)
    incompatible = torch.load(env.cfg.predictor_path, map_location="cpu", weights_only=True)
    incompatible["detector"]["ego_timing"] = "fast10" if fast25 else "fast"
    torch.save(incompatible, root / "mixed.pt")
    with pytest.raises(ValueError, match="SHOUMEN_EGO_TIMING"):
        RelativeTrack(1, "cpu", root / "mixed.pt")

    # Feed both ends of the supported latency range. Repeated captures cannot
    # authorize a shot, and the second exposure must actually have arrived.
    delay = torch.tensor([.080, .105], dtype=torch.float64)
    samples = torch.zeros(2, 49)
    visible = torch.ones(2, dtype=torch.bool)
    first = [None, None]
    for tick in range(7):
        now = tick / PLANNER_HZ
        samples[:, 0] = 4 - 5 * now
        track.capture(samples, visible, now, delay)
        track.capture(samples, visible, now, delay)
        _, masks = track.features(now)
        for lane in range(2):
            if masks[lane, -1] and first[lane] is None:
                first[lane] = round(now * 1000)
    assert first == ([120, 160] if fast25 else [200, 300])
    limits = speed_budget()["delay_endpoints"]
    assert [row["decision_ms"] for row in limits] == first
    assert [row["skills"]["jump"]["key_ms"] for row in limits] == [t + 20 * FORECAST_STEPS[0] for t in first]
    assert limits[1]["skills"]["jump"]["axial_m_s"] == pytest.approx(
        {"standard": 4.636, "fast10": 5.361, "fast": 6.862}[EGO_TIMING], abs=.002)
    track.reset(torch.tensor([0]))
    assert track.features(now)[1][:, -1].tolist() == [False, True]

    # Real PPO, optimizer, checkpoint and camera RNG on two stubbed CPU lanes.
    env.cfg.tracker_dr = {"preset": "deploy", "disable": []}
    cam = env._camera
    cam.dot_profile = FmnCamera.dot_profile
    cam.steps = torch.zeros(2)
    cam.profile_rng = torch.Generator().manual_seed(54672)
    cam.people = SimpleNamespace(rng=torch.Generator().manual_seed(818))
    app = SimpleNamespace(is_running=lambda: True)
    for update in (1, 2):
        out = root / f"run{update}"
        cli = ["train", "--people", "--num-envs", "2", "--rollout-steps", "4",
               "--updates", "1", "--out-dir", str(out)]
        if update == 2:
            cli.extend(["--resume", str(root / "run1/latest.pt")])
            cam.people.rng.manual_seed(876)
        args = parse_args(cli)
        train(env, app, args, cli)
        ck = _load_checkpoint(out / "latest.pt")
        identity = ck["identity"]
        assert identity["ego_profile"] == PROFILE and identity["people"] is True
        assert identity["ppo"]["gamma"] ** PLANNER_HZ == pytest.approx(.99 ** 10)
        assert identity["ppo"]["gae_lambda"] ** PLANNER_HZ == pytest.approx(.95 ** 10)
        assert ck["control_transitions"] == 8 * CONTROLS_PER_STEP * update
        assert torch.equal(ck["people_rng_state"], torch.Generator().manual_seed(818).get_state())
        checks = ck["last_metric"]["first_update_verification"]
        assert checks["finite_high_level_gradients"] and checks["low_level_frozen_and_unchanged"]
        assert checks["cnn_frozen_and_unchanged"] and checks["predictor_frozen_and_unchanged"]


if __name__ == "__main__":
    check(Path(sys.argv[1]))
