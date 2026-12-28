"""Egocentric policy boundary and deterministic deployment equivalence."""
from hashlib import sha256
from types import SimpleNamespace

import pytest
import torch

from shoumen.assets.t1_joints import STANDING
from shoumen.ego_clock import PREDICTOR_TIMING, PLANNER_HZ, PLANNER_PREPARATION_STEPS
from shoumen.learning.front_pair import GAP_DEFAULT_M, append_gap_observation, decode_gap
from shoumen.learning.observations import planner_observation
from shoumen.learning.planner import INTERCEPT_VALID, LAST_SKILL, make_policy
from shoumen.onboard import EgocentricPlanner
from shoumen.perception.depth_cnn import CNN_PROTOCOL, DepthCNN
from shoumen.perception.ego_depth import EGO
from shoumen.perception.ego_fusion import FORECAST_STEPS, ProprioGRU, fusion_layout
from shoumen.perception.head_camera import CameraMount
from shoumen.perception.relative_memory import front_toes
from shoumen.tasks.goalkeeper_direct.config.t1.relative_planner_env import RelativePlannerEnv
from test_ego_depth import render_sphere


@pytest.fixture
def bundle(tmp_path):
    return make_bundle(tmp_path)


def make_bundle(tmp_path, *, calibration_sha256="c"*64):
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(1044)
        net = DepthCNN()
        net.heatmap.weight.zero_()
        net.heatmap.bias.fill_(30.)
        detector = dict(protocol=net.protocol, model=net.state_dict(), calibration_sha256=calibration_sha256, threshold=.5)
        layout = fusion_layout(cnn=True, pooled=True)
        predictor = dict(model=ProprioGRU(cnn=True).state_dict(), detector=detector, variant="gru",
                         layout=layout, protocol=CNN_PROTOCOL, forecast_steps=FORECAST_STEPS, calibration_sha256=calibration_sha256)
        if PREDICTOR_TIMING != "standard":
            for stage in (predictor, detector):
                stage.update(ego_timing=PREDICTOR_TIMING, people=True)
        path = tmp_path / "predictor.pt"
        torch.save(predictor, path)
        policy = make_policy((0, 1, 3), ego_depth=True)
        # The largest logit is forbidden. The best allowed nonzero skill is jump.
        policy.skill_head.weight.zero_()
        policy.skill_head.bias.copy_(torch.tensor([0., 1., 4., 2.]))
        identity = dict(vision_mode="relative-depth", legacy_baseline=False, planner_reward="catch_v2",
                        observation_protocol="relative-depth-pool32-proprio-gru-v4",
                        action_protocol="wait-for-relative-forecast-conditional-command-v1",
                        skills=[0, 1, 3], obs_dim=205, action_dim=14, continuous_action_dim=13, activation="ELU",
                        planner_hz=PLANNER_HZ, control_hz=50, physics_hz=500, predictor_shape=[4, 52], forecast_steps=list(FORECAST_STEPS),
                        predictor_sha256=sha256(path.read_bytes()).hexdigest(), predictor_protocol=CNN_PROTOCOL,
                        fused_sensors=layout, calibration_sha256=calibration_sha256, gap_command_m=[.2, .3],
                        catch=dict(preparation_steps=PLANNER_PREPARATION_STEPS))
        checkpoint = tmp_path / "latest.pt"
        torch.save(dict(format="shoumen-planner-ppo-v1", updates=1, identity=identity, policy=policy.state_dict()), checkpoint)
        return checkpoint, policy.eval()


def onboard(checkpoint):
    return EgocentricPlanner(checkpoint, mount=CameraMount(), intrinsics=EGO.intrinsics, radial=False)


def image(p, stamp, ready, z):
    return p.push_depth(stamp, ready, depth_m=render_sphere(torch.tensor([[0., 0., z]]))[0],
                        q=STANDING, tilt=[0., 0.], dq=[0.]*12, gyro=[0.]*3)


def cycle(p, t):
    for i in range(5):
        action = p.control(t + (i + 1)/50, q=STANDING, tilt=[.01, .02], target=STANDING)
        assert (action is None) == (i < 4)
    return action


@torch.no_grad()
def test_sim_and_onboard_use_identical_local_observations(bundle):
    p = onboard(bundle[0])
    p.reset(0., q=STANDING, tilt=[0., 0.])
    image(p, 0., .08, 1.8)
    image(p, .1, .18, 1.6)
    cycle(p, 0.)
    action = cycle(p, .1)
    sensors = torch.cat((p._sensors, torch.full((1, 6, 1), torch.nan)), -1)
    core = SimpleNamespace(_sensors=sensors, _targets=p._targets, skill_ids=torch.tensor([0]),
                           _frame=torch.tensor([10]), _start=torch.tensor([151]))
    # No world pose, true feet, ball state, goal, contact or clock-of-launch provided.
    env = SimpleNamespace(core=core, _ticks=100, _track=p._track, _coefficients=torch.zeros(1, 12),
                          _command_gap=torch.tensor([GAP_DEFAULT_M]))
    obs = RelativePlannerEnv._get_observations(env)["policy"]
    torch.testing.assert_close(obs[0], p.last_observation, atol=0., rtol=0.)
    visual, valid = p._track.features(.2)
    q = sensors[..., :12]
    angles = torch.cat((sensors[..., 12:14], torch.zeros(1, 6, 1)), 2)
    toes = front_toes(q[:, -1])
    expected = planner_observation(visual, valid, q, angles, core._targets,
                                   torch.tensor([[1., 0., 0., 0.]]), env._coefficients, torch.zeros(1))
    expected = append_gap_observation(expected, GAP_DEFAULT_M, (toes[:, 0] - toes[:, 1]).norm(dim=1))
    torch.testing.assert_close(obs, expected, atol=0., rtol=0.)
    before = bundle[1].act(obs, deterministic=True)
    core._sensors[..., 14] = 2.
    env.ball_position = env.front_foot_distance = env.scored = torch.full((1,), torch.nan)
    changed = RelativePlannerEnv._get_observations(env)["policy"]
    torch.testing.assert_close(changed, obs, atol=0., rtol=0.)
    after = bundle[1].act(changed, deterministic=True)
    torch.testing.assert_close(after, before, atol=0., rtol=0.)
    torch.testing.assert_close(action, before[0][0])
    varied = torch.randn(32, 205)
    varied[:, LAST_SKILL] = torch.arange(32) % 2
    varied[:, INTERCEPT_VALID] = torch.arange(32) // 2 % 2
    torch.testing.assert_close(p._actor(varied), bundle[1].act(varied, deterministic=True)[0])


def test_delayed_frames_lock_expiry_and_reset(bundle):
    p = onboard(bundle[0])
    t = 1780000000.
    p.reset(t, q=STANDING, tilt=[0., 0.])
    assert image(p, t, t+.08, 2.)
    assert not image(p, t, t+.09, 1.8)
    assert image(p, t+.1, t+.205, 1.8)
    assert not cycle(p, t).any()
    assert not cycle(p, t+.1).any()
    assert not p.last_observation[INTERCEPT_VALID]
    action = cycle(p, t+.2)
    assert action[0] == 3
    assert image(p, t+.3, t+.38, 1.4)
    assert not cycle(p, t+.3).any()
    obs = p.last_observation
    assert obs[INTERCEPT_VALID] and obs[LAST_SKILL+3]
    torch.testing.assert_close(obs[190:202], action[1:13])
    assert obs[202] == 0 and obs[203] == decode_gap(action[13])
    assert not cycle(p, t+.4).any()
    assert not cycle(p, t+.5).any()
    assert not p.last_observation[INTERCEPT_VALID]
    assert p.last_observation[202].item() == pytest.approx(5/25)
    assert image(p, t+.6, t+.7, 1.2)
    p.reset(t+.65, q=STANDING, tilt=[0., 0.])
    assert not image(p, t+.6, t+.7, 1.2)
    assert not cycle(p, t+.65).any()
    assert not p.last_observation[:186].reshape(6, 31)[:, :4].any()
    assert not p.last_observation[187:203].any()


def test_malformed_inputs_do_not_enter_history(bundle):
    p = onboard(bundle[0])
    with pytest.raises(RuntimeError):
        cycle(p, 0.)
    p.reset(0., q=STANDING, tilt=[0., 0.])
    with pytest.raises(ValueError):
        image(p, .2, .1, 1.2)
    for bad_tilt in ([0., 0., 1.], [float("nan"), 0.]):
        with pytest.raises(ValueError):
            p.control(1/50, q=STANDING, tilt=bad_tilt, target=STANDING)
    assert not cycle(p, 0.).any()
    with pytest.raises(ValueError):
        cycle(p, 0.)
    with pytest.raises(TypeError):
        p.control(.133, q=STANDING, tilt=[0., 0.], target=STANDING, ball_position=[1, 2, 3])


@pytest.mark.parametrize("field,value", [
    ("vision_mode", "oracle"), ("vision_mode", "ego-depth"), ("vision_mode", "depth"),
    ("observation_protocol", "ego-depth-ground-frame-intercept-v1"), ("predictor_sha256", "a"*64),
    ("skills", [1, 2, 3]), ("legacy_baseline", True), ("forecast_steps", [13, 14, 15]),
    ("control_hz", 30), ("physics_hz", 1000), ("catch", {"preparation_steps": 6}),
])
def test_reject_incompatible_planners(bundle, field, value):
    path, _ = bundle
    state = torch.load(path, weights_only=True)
    state["identity"][field] = value
    torch.save(state, path)
    with pytest.raises(ValueError):
        onboard(path)


def test_known_missing_exposure_keeps_body_and_removes_all_visual_channels(bundle):
    p = onboard(bundle[0])
    p.reset(0., q=STANDING, tilt=[0., 0.])
    image(p, 0., .08, 2.)
    reading = dict(q=STANDING, tilt=[.01, .02], dq=[.8]*12, gyro=[.3, .4, .5])
    with pytest.raises(ValueError, match="metres"):
        p.push_depth(.1, .18, depth_m=torch.full((190, 288), 2000), **reading)
    assert p.push_depth(.1, .18, depth_m=None, **reading)
    image(p, .2, .28, 1.6)
    image(p, .3, .38, 1.4)
    assert not cycle(p, 0.).any()
    assert not cycle(p, .1).any()
    slots = p._track.slots(.4)[0]
    torch.testing.assert_close(slots[:, 6], torch.tensor([.4, .3, .2, .1]))
    assert slots[:, 7].tolist() == [1., 0., 1., 1.]
    assert not slots[1, :3].any() and not slots[1, 36:].any()
    assert slots[1, 35] == 1.
    torch.testing.assert_close(slots[1, 3:5], torch.tensor(reading["tilt"]))
    torch.testing.assert_close(slots[1, 20:32], torch.tensor(reading["dq"])/10)
    torch.testing.assert_close(slots[1, 32:35], torch.tensor(reading["gyro"])/5)


def test_no_submission_after_interruption_or_wrong_tick_rate(bundle):
    p = onboard(bundle[0])
    p.reset(0., q=STANDING, tilt=[0., 0.])
    assert not cycle(p, 0.).any()
    image(p, .3, .38, 2.)
    image(p, .4, .48, 1.8)
    with pytest.raises(ValueError, match="50 Hz"):
        cycle(p, .5)
    assert p.last_observation is None
    with pytest.raises(RuntimeError, match="reset"):
        cycle(p, .6)
    p.reset(.8, q=STANDING, tilt=[0., 0.])
    assert not cycle(p, .8).any()
    with pytest.raises(ValueError, match="50 Hz"):
        p.control(.905, q=STANDING, tilt=[0., 0.], target=STANDING)


def test_standalone_export_keeps_only_the_actor_and_matched_predictor(bundle, tmp_path):
    from zipfile import ZipFile
    from scripts.pack_onboard import pack

    path, _ = bundle
    source = path.with_name("predictor.pt")
    predictor = torch.load(source, weights_only=True)
    predictor.update(optimizer={"state": torch.ones(8192)}, seed=17)
    predictor["detector"]["optimizer"] = {"state": torch.ones(128)}
    torch.save(predictor, source)
    source_hash = sha256(source.read_bytes()).hexdigest()
    snapshot = torch.load(path, weights_only=True)
    snapshot["identity"].update(predictor_sha256=source_hash, ppo={"epochs": 4}, low_level_sha256={"jump": "f"*64})
    torch.save(dict(snapshot, updates=1), path)
    out = tmp_path / "inference.zip"
    pack(path, out)
    with ZipFile(out) as archive:
        assert all("/tasks/" not in name and "/sim/" not in name for name in archive.namelist())
        assert "shoumen/timing.py" in archive.namelist()
        archive.extractall(tmp_path / "unpacked")
    checkpoint = tmp_path / "unpacked/latest.pt"
    exported = torch.load(checkpoint, weights_only=True)
    deployed_path = checkpoint.with_name("predictor.pt")
    deployed = torch.load(deployed_path, weights_only=True)
    assert not {"optimizer", "seed"} & deployed.keys() and "optimizer" not in deployed["detector"]
    assert "ppo" not in exported["identity"]
    assert deployed_path.stat().st_size < source.stat().st_size
    assert sha256(source.read_bytes()).hexdigest() == source_hash == exported["identity"]["source_predictor_sha256"]
    assert exported["identity"]["predictor_sha256"] == sha256(deployed_path.read_bytes()).hexdigest()
    assert exported["identity"]["low_level_sha256"] == snapshot["identity"]["low_level_sha256"]
    assert all(k.startswith(("actor.", "skill_head.", "mean.")) for k in exported["policy"])
    before, after = onboard(path), onboard(checkpoint)
    for p in (before, after):
        p.reset(0., q=STANDING, tilt=[0., 0.])
        image(p, 0., .08, 1.8)
        image(p, .1, .18, 1.6)
        assert not cycle(p, 0.).any()
    expected = cycle(before, .1)
    assert expected[0] == 3
    torch.testing.assert_close(cycle(after, .1), expected, atol=0., rtol=0.)
    torch.testing.assert_close(after.last_observation, before.last_observation, atol=0., rtol=0.)


def test_export_rejects_unmatched_source_before_rehashing(bundle, tmp_path):
    from scripts.pack_onboard import pack

    path, _ = bundle
    source = path.with_name("predictor.pt")
    torch.save(dict(torch.load(source, weights_only=True), seed=99), source)
    out = tmp_path / "mismatch.zip"
    with pytest.raises(ValueError, match="predictor_sha256"):
        pack(path, out)
    assert not out.exists()
