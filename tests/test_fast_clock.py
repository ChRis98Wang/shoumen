"""Validate the acquisition, frozen skill and PPO clocks in clean processes."""
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("profile", ["standard", "fast10", "fast", "reactive", "reactive200"])
def test_profile(profile, tmp_path):
    env = dict(os.environ, SHOUMEN_EGO_TIMING=profile, OMP_NUM_THREADS="1")
    if profile in ("reactive", "reactive200"):
        env["SHOUMEN_KEEPER_CURVE"] = "goal180"
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "src"), env.get("PYTHONPATH", "")))
    subprocess.run([sys.executable, "-B", __file__, str(tmp_path)], cwd=ROOT, check=True, env=env)


def check(root):
    import torch

    from scripts.ego_planner import parse_args
    from shoumen.ego_clock import CAMERA_HZ, EGO_TIMING, PLANNER_HZ, CONTROLS_PER_STEP, PREDICTOR_TIMING
    from shoumen.ego_budget import speed_budget
    from shoumen.ego_training import PROFILE, _pitch_dr
    from shoumen.sim import tracker_dr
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
    reactive = EGO_TIMING in ("reactive", "reactive200")
    full_preview = standard or EGO_TIMING == "reactive200"
    assert CAMERA_HZ == (25 if fast25 else 10)
    assert PLANNER_HZ == (50 if reactive else CAMERA_HZ)
    assert CONTROLS_PER_STEP * PLANNER_HZ == 50
    assert PREPARATION_STEPS == WAIT_MIN_STEPS == 10
    assert CATCH.exposures == 2 and CATCH.preparation_steps == (10 if full_preview else 5)
    assert FORECAST_STEPS == ((22, 23, 25) if full_preview else (17, 18, 20))
    assert KeeperTiming("cpu").slot.tolist() == [0, 1, 2, 0]
    assert rollout_clock(PLANNER_HZ, 500, 2, 1.)["physics_ticks"] == 500
    assert parse_args(["train"]).rollout_steps == round(PLANNER_HZ * 1.6)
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

    env = FakePlannerEnv(root, training=dict(ego_timing=PREDICTOR_TIMING, people=True))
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
    for tick in range(16 if reactive else 7):
        now = tick / PLANNER_HZ
        samples[:, 0] = 4 - 5 * now
        if tick % (PLANNER_HZ // CAMERA_HZ) == 0:
            track.capture(samples, visible, now, delay)
            track.capture(samples, visible, now, delay)
        _, masks = track.features(now)
        for lane in range(2):
            if masks[lane, -1] and first[lane] is None:
                first[lane] = round(now * 1000)
    assert first == ([180, 220] if reactive else [120, 160] if fast25 else [200, 300])
    limits = speed_budget()["delay_endpoints"]
    assert [row["decision_ms"] for row in limits] == first
    assert [row["skills"]["jump"]["key_ms"] for row in limits] == [t + 20 * FORECAST_STEPS[0] for t in first]
    assert limits[1]["skills"]["jump"]["axial_m_s"] == pytest.approx(
        {"standard": 4.636, "fast10": 5.361, "fast": 6.862, "reactive": 6.127, "reactive200": 5.198}[EGO_TIMING], abs=.002)
    track.reset(torch.tensor([0]))
    assert track.features(now)[1][:, -1].tolist() == [False, True]

    if reactive:
        check_staggered()
        check_jump_deadline(RelativeTrack(2, "cpu", env.cfg.predictor_path), delay)

    # Real PPO, optimizer, checkpoint and camera RNG on two stubbed CPU lanes.
    env.cfg.tracker_dr = _pitch_dr()
    assert tracker_dr.DEFAULT_PRESET == ("deploy-wide-3kg" if reactive else "deploy-wide")
    assert env.cfg.tracker_dr == tracker_dr.request("deploy-3kg" if reactive else "deploy")
    assert _pitch_dr({"tracker_dr": tracker_dr.request("deploy")}) == tracker_dr.request("deploy")
    cam = env._camera
    cam.dot_profile = FmnCamera.dot_profile
    cam.steps = torch.zeros(2)
    cam.profile_rng = torch.Generator().manual_seed(54672)
    cam.people = SimpleNamespace(rng=torch.Generator().manual_seed(818))
    app = SimpleNamespace(is_running=lambda: True)
    if reactive:
        from unittest.mock import Mock
        env.enable_save_reward = Mock()
        env.enable_execution_reward = Mock()
        env.set_save_progress = Mock()
    for update in (1, 2):
        out = root / f"run{update}"
        cli = ["train", "--people", "--num-envs", "2", "--rollout-steps", "4",
               "--updates", "1", "--out-dir", str(out)]
        if reactive and update == 1:
            cli.extend(["--save-reward", "combined", "--jump-timing", "--steady-roll"])
        if update == 2:
            cli.extend(["--resume", str(root / "run1/latest.pt")])
            cam.people.rng.manual_seed(876)
        args = parse_args(cli)
        train(env, app, args, cli)
        ck = _load_checkpoint(out / "latest.pt")
        identity = ck["identity"]
        assert _pitch_dr(identity) == identity["tracker_dr"] == env.cfg.tracker_dr
        if reactive:
            assert identity["save_reward"]["mode"] == "combined"
            assert identity["goal_aim"]["name"] == "goal180-aim-v1" and "goal_aim" in ck["last_metric"]
            assert identity["curve_profile"] == "goal180"
            assert identity["keeper_execution"]["jump_timing"] and identity["keeper_execution"]["steady_roll"]
            assert "jump_timing" in ck["last_metric"]
            env.enable_execution_reward.assert_called_with(identity["keeper_execution"])
            env.enable_save_reward.assert_called_with("combined")
            env.set_save_progress.assert_called_with(4 * (update-1))
            assert "save_timing" in ck["last_metric"]
        assert identity["ego_profile"] == PROFILE and identity["people"] is True
        assert identity["ppo"]["gamma"] ** PLANNER_HZ == pytest.approx(.99 ** 10)
        assert identity["ppo"]["gae_lambda"] ** PLANNER_HZ == pytest.approx(.95 ** 10)
        assert ck["control_transitions"] == 8 * CONTROLS_PER_STEP * update
        assert torch.equal(ck["people_rng_state"], torch.Generator().manual_seed(818).get_state())
        checks = ck["last_metric"]["first_update_verification"]
        assert checks["finite_high_level_gradients"] and checks["low_level_frozen_and_unchanged"]
        assert checks["cnn_frozen_and_unchanged"] and checks["predictor_frozen_and_unchanged"]


def check_jump_deadline(track, delay):
    """A 687 ms crossing falls off the decision grid. Use real frame ages and zero GRU residual."""
    import torch

    from shoumen.learning.jump_timing import JumpTimingObjective
    from shoumen.soccer.shooting import GRAVITY

    objective = JumpTimingObjective("cpu")
    track.predictor.residual = lambda x: x.new_zeros(len(x), 3, 3)
    samples = torch.zeros(2, 49)
    obs = torch.zeros(2, 205)
    obs[:, 186] = 1
    rows = obs[:, :186].reshape(2, 6, 31)
    first_due = [None, None]
    plane = (objective.low[2, 0] + objective.high[2, 0]) / 2
    for ms in range(0, 401, 20):
        t = ms / 1000
        if ms % 100 == 0:
            samples[:, 0] = plane + 5 * (.687 - t)
            samples[:, 1] = .4
            samples[:, 2] = .25 + ((1.02 - .25) / .687 + .5 * GRAVITY * (.687 - t)) * t
            track.capture(samples, torch.ones(2).bool(), t, delay)
        features, masks = track.features(t)
        rows[:, :, :3], rows[:, :, 3] = features, masks
        use, due, _, _ = objective._window(obs, torch.zeros(2, 13))
        for lane in range(2):
            if use[lane] and due[lane] and first_due[lane] is None:
                first_due[lane] = ms
    key_ms = round(1000 * float(objective.timing.horizons[0]))
    assert first_due == [660 - key_ms] * 2


def check_staggered():
    import torch

    from shoumen.perception.ego_tof import FmnCamera
    from shoumen.perception.head_camera import CameraMount
    from shoumen.tasks.goalkeeper_direct.config.t1.relative_planner_env import RelativePlannerEnv

    # Launch lane 0 at control 0, lane 1 at 2. An indexed reset must not
    # consume a control tick or advance an unrelated camera's schedule.
    events = []
    camera = object.__new__(FmnCamera)
    camera.randomize, camera.steps = True, torch.zeros(2)
    camera.buffer = SimpleNamespace(sampled_delay_s=torch.zeros(2))
    camera.optical_detection = lambda state, pose, ids: (torch.ones(len(ids), 3), torch.ones(len(ids)).bool())
    fb = SimpleNamespace(base_pose=None, q=torch.zeros(2, 12), rpy=torch.zeros(2, 3))
    track = SimpleNamespace(fused=False, cnn=False,
                            capture=lambda x, ok, t, delay, ids: events.append((round(1000*t), ids.tolist())))
    env = SimpleNamespace(_camera=camera, _track=track, cfg=SimpleNamespace(randomize=False),
                          _mount=CameraMount(), _ticks=0, episode_length_buf=torch.zeros(2).long(),
                          body=SimpleNamespace(feedback=lambda: fb, manager=SimpleNamespace(get_state_0=lambda: None)))
    RelativePlannerEnv._capture(env, torch.arange(2))
    for i in range(1, 11):
        env._ticks += 10
        RelativePlannerEnv._capture(env)
        env.episode_length_buf.add_(1)
        if i == 2:
            env.episode_length_buf[1] = 0
            RelativePlannerEnv._capture(env, torch.tensor([1]))
    assert events == [(0, [0, 1]), (40, [1]), (100, [0]), (140, [1]), (200, [0])]
    assert camera.steps.tolist() == [10., 10.]


if __name__ == "__main__":
    check(Path(sys.argv[1]))
