"""CPU checks for the planner's mixed action, rollout and checkpoint contract."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.distributions import TanhTransform

from shoumen.learning.front_pair import GAP_DEFAULT_M, decode_gap
from shoumen.learning.planner import (
    ACTION_DIM, INTERCEPT_VALID, LAST_SKILL, OBS_DIM, SKILLS, collect_rollout, demo_action, make_policy,
)
from shoumen.perception.depth_cnn import CNN_PROTOCOL, POOL32_PROTOCOL, DepthCNN
from shoumen.perception.ego_fusion import FORECAST_STEPS, ProprioGRU, fusion_layout
from shoumen.perception.relative_track import RelativeTrack
from shoumen.planner_run import (
    CHECKPOINT_FORMAT, _environment_identity, _load_checkpoint, launch_reward, make_env_policy,
    planner_task, play, train,
)
from shoumen.train import _save_checkpoint


class PlannerPpoTest(unittest.TestCase):
    def make_env(self):
        fixture = TemporaryDirectory()
        self.addCleanup(fixture.cleanup)
        return FakePlannerEnv(Path(fixture.name))

    def test_planner_cli_requires_egocentric_inputs_for_train_resume_and_play(self):
        from scripts.planner import _parse_args

        with TemporaryDirectory() as directory, redirect_stderr(StringIO()):
            root = Path(directory)
            checkpoint = root / "latest.pt"
            checkpoint.touch()
            predictor = root / "predictor.pt"
            train_cmd = ["train", "--out-dir", str(root)]
            resume_cmd = [*train_cmd, "--resume", str(checkpoint)]
            play_cmd = ["play", "--checkpoint", str(checkpoint)]
            for cmd in (train_cmd, resume_cmd, play_cmd, ["play", "--demo"]):
                with self.subTest(missing=cmd), self.assertRaises(SystemExit):
                    _parse_args(cmd)
            predictor.touch()
            for cmd in ([*train_cmd, "--predictor", str(predictor)], resume_cmd, play_cmd):
                with self.subTest(mode=cmd):
                    options = _parse_args(cmd)[1]
                    self.assertEqual(options.vision_mode, "relative-depth")
                    self.assertEqual(options.planner_reward, "catch_v2")
                    self.assertEqual(options.predictor, predictor)
                    self.assertEqual(options.num_envs, 2048 if cmd[0] == "train" else 1)
                    self.assertEqual(_parse_args([*cmd, "--num-envs", "3"])[1].num_envs, 3)
                    for flags in (["--vision-mode", "depth"], ["--vision-mode", "ego-depth"],
                                  ["--vision-mode", "oracle"], ["--planner-reward", "shot_v1"],
                                  ["--legacy-baseline"], ["--demo"]):
                        with self.subTest(flags=flags), self.assertRaises(SystemExit):
                            _parse_args([*cmd, *flags])

    def test_both_task_ids_use_relative_config_and_class(self):
        import gymnasium as gym
        from shoumen.tasks.goalkeeper_direct.config.t1 import PLANNER_TASK_ID, RELATIVE_PLANNER_TASK_ID

        for task_id in (PLANNER_TASK_ID, RELATIVE_PLANNER_TASK_ID):
            spec = gym.spec(task_id)
            self.assertTrue(spec.entry_point.endswith(":RelativePlannerEnv"))
            self.assertTrue(spec.kwargs["env_cfg_entry_point"].endswith(":RelativePlannerEnvCfg"))
        for mode in ("depth", "ego-depth", "oracle", None):
            with self.assertRaisesRegex(ValueError, "vision_mode"):
                planner_task(mode)

    def test_no_direct_demo_or_legacy_training_and_no_missing_predictor(self):
        env = self.make_env()
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            play(env, None, SimpleNamespace(demo=True, checkpoint="fake"))
        for attr, value in (("vision_mode", "ego-depth"), ("planner_reward", "shot_v1"),
                            ("allow_legacy_skills", True), ("predictor_path", None)):
            with self.subTest(attr=attr), patch.object(env.cfg, attr, value):
                with self.assertRaises(ValueError):
                    _environment_identity(env)
                with self.assertRaises(ValueError):
                    make_env_policy(env, SKILLS["all"])
                with self.assertRaises(ValueError):
                    train(env, None, SimpleNamespace(), [])
        env._track = None
        with self.assertRaisesRegex(ValueError, "predictor"):
            make_env_policy(env, SKILLS["all"])

    def test_checkpoint_cannot_reenable_other_modes(self):
        env = self.make_env()
        identity = _environment_identity(env)
        path = env.cfg.predictor_path.with_name("latest.pt")
        self.assertEqual(launch_reward(None, None), "catch_v2")
        with self.assertRaisesRegex(ValueError, "planner_reward"):
            launch_reward("shot_v1", None)
        for key, value in (("vision_mode", "depth"), ("vision_mode", "oracle"), ("vision_mode", "ego-depth"),
                           ("planner_reward", "shot_v1"), ("legacy_baseline", True), ("predictor_sha256", None)):
            torch.save(dict(format=CHECKPOINT_FORMAT, identity={**identity, key: value}), path)
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                _load_checkpoint(path)

    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def test_masked_joint_likelihood_including_gap(self):
        policy = make_policy(SKILLS["jump"])
        obs = torch.zeros(32, OBS_DIM)
        action, old_log_prob, value, latent = policy.act_with_latent(obs, generator=torch.Generator().manual_seed(10))
        self.assertEqual(action.shape, (32, ACTION_DIM))
        self.assertEqual(value.shape, (32,))
        self.assertEqual(latent.shape, (32, 13))
        torch.testing.assert_close(action[:, 1:], latent.tanh())
        self.assertEqual(set(action[:, 0].tolist()), {0.0, 3.0})
        log_prob, entropy, _ = policy.evaluate_actions(obs, action, latent)
        torch.testing.assert_close(log_prob, old_log_prob)
        self.assertTrue(entropy.isfinite().all())

        latent[:, -1] = 30
        action[:, -1] = latent[:, -1].tanh()
        normal, categorical = policy._distributions(obs)
        expected = (normal.log_prob(latent) - TanhTransform().log_abs_det_jacobian(latent, latent.tanh())).sum(-1)
        expected += categorical.log_prob(action[:, 0])
        torch.testing.assert_close(policy.evaluate_actions(obs, action, latent)[0], expected)

    def test_rollout_uses_terminal_timeout_and_copies_observation(self):
        env = self.make_env()
        obs = env.reset(seed=0)[0]["policy"]
        policy = make_policy(SKILLS["all"])
        policy.value = lambda observation: observation[:, 0]
        _, rollout, diagnostics = collect_rollout(env, policy, obs, 2, torch.Generator().manual_seed(1))
        observations, _, _, values, _, next_values, _, terminated, truncated, valid = rollout
        self.assertTrue(valid.all())
        torch.testing.assert_close(observations[:, :, 0], torch.tensor([[0.0, 0.0], [1.0, 1.0]]))
        torch.testing.assert_close(values, torch.tensor([[0.0, 0.0], [1.0, 1.0]]))
        torch.testing.assert_close(next_values, torch.tensor([[1.0, 81.0], [2.0, 82.0]]))
        self.assertTrue(terminated[:, 0].all() and truncated.all())
        self.assertEqual((diagnostics["terminated_episodes"], diagnostics["truncated_episodes"]), (2, 2))

    def test_invalid_lane_is_excluded_from_ppo_counts(self):
        env = self.make_env()
        step = env.step

        def inject_invalid(action):
            observation, reward, terminated, truncated, info = step(action)
            info["invalid_transition"] = torch.tensor([env.steps == 2, False])
            return observation, reward, terminated, truncated, info

        env.step = inject_invalid
        obs = env.reset(seed=0)[0]["policy"]
        _, rollout, diagnostics = collect_rollout(env, make_policy(SKILLS["all"]), obs, 3,
                                                 torch.Generator().manual_seed(12))
        self.assertEqual(rollout[-1].tolist(), [[True, True], [False, True], [True, True]])
        self.assertEqual([diagnostics[k] for k in ("valid_ppo_samples", "invalid_transitions",
                                                  "terminated_episodes", "truncated_episodes")], [5, 1, 2, 3])

    def test_save_interval_and_absolute_sample_budget_on_resume(self):
        env = self.make_env()
        app = SimpleNamespace(is_running=lambda: True)
        args = SimpleNamespace(skills="all", resume=None, seed=13, rollout_steps=2, updates=5, save_every=3)
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            args.out_dir = Path(directory)
            with patch("shoumen.planner_run._save_checkpoint", wraps=_save_checkpoint) as save:
                train(env, app, args, ["planner.py", "train"])
            self.assertEqual([call.args[1]["updates"] for call in save.call_args_list], [0, 3, 5])
            metrics = args.out_dir / "metrics.jsonl"
            rows = [json.loads(line) for line in metrics.read_text().splitlines()]
            self.assertEqual([row["updates"] for row in rows], [1, 2, 3, 4, 5])
            uncommitted = dict(rows[-1], updates=6, ppo_samples=24)
            with metrics.open("a") as stream:
                stream.write(json.dumps(uncommitted) + "\n")

            args.resume = args.out_dir / "latest.pt"
            args.ppo_samples = 22
            train(env, app, args, ["planner.py", "train", "--ppo-samples", "22"])
            checkpoint = torch.load(args.resume, weights_only=True)
            self.assertEqual([checkpoint[key] for key in ("updates", "ppo_samples", "control_transitions")], [6, 22, 110])
            self.assertEqual(json.loads(metrics.read_text().splitlines()[-1])["batch_samples"], 2)
            archives = list(args.out_dir.glob("metrics-uncommitted-*.jsonl"))
            self.assertEqual(len(archives), 1)
            self.assertEqual(json.loads(archives[0].read_text()), uncommitted)

    def test_demo_waits_for_an_approaching_ball_and_respects_mask(self):
        obs = torch.zeros(3, OBS_DIM)
        frames = obs[:, :186].reshape(-1, 6, 31)
        frames[1:, -2:, 3] = 1
        frames[1, -2:, 0] = torch.tensor([1.1, 1.0])
        frames[1, -2:, 1] = -0.7
        frames[2, -2:, 0] = torch.tensor([1.0, 1.1])
        actions = demo_action(obs, SKILLS["all"])
        self.assertEqual(actions[:, 0].tolist(), [0.0, 2.0, 0.0])
        self.assertLess(actions[1, 5], 0)
        torch.testing.assert_close(decode_gap(actions[:, -1]), torch.full((3,), GAP_DEFAULT_M))
        self.assertEqual(demo_action(obs, SKILLS["jump"])[:, 0].tolist(), [0.0, 3.0, 0.0])

    def test_ego_demo_uses_predicted_position_and_time(self):
        obs = torch.zeros(4, OBS_DIM)
        obs[:, LAST_SKILL] = 1
        frames = obs[:, :186].reshape(-1, 6, 31)
        frames[:, -1, :4] = torch.tensor([[0.7, .2, .3, 1], [-.4, .1, .3, 1],
                                            [0., .8, .8, 1], [.4, .3, .3, 0]])
        actions = demo_action(obs, SKILLS["all"], ego_depth=True)
        self.assertEqual(actions[:, 0].tolist(), [2., 1., 0., 0.])
        self.assertLess(actions[1, 5], 0.)

    def test_no_blind_commit_and_conditional_log_prob(self):
        policy = make_policy(SKILLS["all"], ego_depth=True)
        obs = torch.zeros(64, OBS_DIM)
        obs[:48, LAST_SKILL] = 1
        obs[16:, INTERCEPT_VALID] = 1
        action, saved, _, latent = policy.act_with_latent(obs, generator=torch.Generator().manual_seed(3))
        ready = (obs[:, LAST_SKILL] * obs[:, INTERCEPT_VALID]).bool()
        self.assertTrue((action[~ready] == 0).all())
        self.assertTrue((action[ready, 0] != 0).any())
        prob, entropy, _ = policy.evaluate_actions(obs, action, latent)
        torch.testing.assert_close(saved, prob)
        self.assertTrue((prob[~ready] == 0).all() and (entropy[~ready] == 0).all())
        wait = action[:, 0] == 0
        latent[wait] = 40
        torch.testing.assert_close(policy.evaluate_actions(obs, action, latent)[0], saved)
        (prob[~ready] + entropy[~ready]).sum().backward()
        self.assertTrue(all(p.grad is None or (p.grad == 0).all() for p in policy.parameters()))

    def test_ego_resize_needs_a_new_directory_and_matching_calibration(self):
        env = self.make_env()
        app = SimpleNamespace(is_running=lambda: True)
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            args = SimpleNamespace(skills="all", resume=None, seed=31, rollout_steps=2, updates=1,
                                   out_dir=root / "first", steps=3, demo=False, headless=True)
            train(env, app, args, ["planner.py", "train"])
            args.resume = args.out_dir / "latest.pt"
            env.num_envs = 3
            env.obs = torch.zeros(3, OBS_DIM)
            with self.assertRaisesRegex(ValueError, "num_envs"):
                train(env, app, args, ["planner.py", "train"])
            args.out_dir = root / "second"
            train(env, app, args, ["planner.py", "train"])
            args.checkpoint = args.out_dir / "latest.pt"
            loaded = torch.load(args.checkpoint, weights_only=True)
            self.assertEqual((loaded["updates"], loaded["ppo_samples"]), (2, 10))
            self.assertEqual(loaded["identity"]["ego_depth"]["width"], 288)
            play(env, app, args)
            env.cfg.calibration.write_text("changed")
            with self.assertRaisesRegex(ValueError, "calibration_sha256"):
                play(env, app, args)
            env.cfg.vision_mode = "depth"
            with self.assertRaisesRegex(ValueError, "vision_mode"):
                play(env, app, args)

    def test_checkpoint_resume_and_play_preserve_identity_and_frozen_weights(self):
        env = self.make_env()
        app = SimpleNamespace(is_running=lambda: True)
        args = SimpleNamespace(skills="all", resume=None, seed=31, rollout_steps=2, updates=1,
                               steps=3, demo=False, headless=True)
        frozen = {name: value.clone() for name, value in env.low_level_actors.state_dict().items()}
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            args.out_dir = Path(directory)
            train(env, app, args, ["planner.py", "train"])
            checkpoint_path = args.out_dir / "latest.pt"
            first = torch.load(checkpoint_path, weights_only=True)
            first_verification = first["last_metric"]["first_update_verification"]
            self.assertTrue(first_verification["low_level_frozen_and_unchanged"])
            self.assertTrue(first_verification["predictor_frozen_and_unchanged"])
            self.assertTrue(first_verification["cnn_frozen_and_unchanged"])
            self.assertEqual(first["identity"]["observation_protocol"], "relative-depth-pool32-proprio-gru-v4")
            self.assertEqual((args.out_dir / "predictor.pt").read_bytes(), env.cfg.predictor_path.read_bytes())
            self.assertTrue(first_verification["finite_high_level_gradients"])
            self.assertTrue(first_verification["gap_mean_head_updated"])
            self.assertTrue(first_verification["gap_log_std_updated"])
            self.assertEqual([first[key] for key in ("updates", "ppo_samples", "control_transitions")], [1, 4, 20])

            self.assertEqual([first["identity"][k] for k in ("planner_hz", "control_hz", "physics_hz")],
                             [10, 50, 500])
            incompatible = args.out_dir / "old_clock.pt"
            torch.save({**first, "identity": {**first["identity"], "control_hz": 30}}, incompatible)
            with self.assertRaisesRegex(ValueError, "clock mismatch"):
                _load_checkpoint(incompatible)
            args.resume = checkpoint_path
            metrics_path = args.out_dir / "metrics.jsonl"
            metrics_path.write_bytes(b'{"partial":')
            train(env, app, args, ["planner.py", "train", "--resume", str(checkpoint_path)])
            second = torch.load(checkpoint_path, weights_only=True)
            self.assertEqual(env.seed, 32)
            self.assertEqual([second[key] for key in ("updates", "ppo_samples", "control_transitions")], [2, 8, 40])
            self.assertTrue(all(state["step"].item() == 32 for state in second["optimizer"]["state"].values()))
            self.assertFalse(torch.equal(first["generator_state"], second["generator_state"]))
            self.assertEqual([json.loads(line)["updates"] for line in metrics_path.read_text().splitlines()], [1, 2])
            launches = json.loads((args.out_dir / "run.json").read_text())["launches"]
            self.assertEqual([launch["environment_reset_seed"] for launch in launches], [31, 32])
            self.assertTrue(all((args.out_dir / launch["source_snapshot"]).is_file() for launch in launches))

            args.checkpoint = checkpoint_path
            play(env, app, args)
            self.assertEqual(env.steps, 3)
            env.cfg.vision_mode = "oracle"
            with self.assertRaisesRegex(ValueError, "vision_mode"):
                train(env, app, args, ["planner.py", "train"])
            with self.assertRaisesRegex(ValueError, "vision_mode"):
                play(env, app, args)
            env.cfg.vision_mode = "relative-depth"
            env.low_level_metadata["jump"]["sha256"] = "different"
            with self.assertRaisesRegex(ValueError, "low_level_sha256"):
                train(env, app, args, ["planner.py", "train"])
            with self.assertRaisesRegex(ValueError, "low_level_sha256"):
                play(env, app, args)
        for name, value in env.low_level_actors.state_dict().items():
            torch.testing.assert_close(value, frozen[name], rtol=0, atol=0)


@dataclass
class FakeConfig:
    predictor_path: Path
    calibration: Path
    vision_mode: str = "relative-depth"
    planner_reward: str = "catch_v2"
    allow_legacy_skills: bool = False
    randomize: bool = False

    def to_dict(self):
        return asdict(self)


class FakePlannerEnv:
    """Two CPU lanes sharing a mutable observation buffer, as a native env can."""

    num_envs = 2
    device = "cpu"
    low_level_directory = Path("frozen")

    def __init__(self, root, *, training=None):
        training = training or {}
        self.cfg = FakeConfig(root / "predictor.pt", root / "camera.json")
        self.cfg.calibration.write_text("{}")
        calibration = sha256(self.cfg.calibration.read_bytes()).hexdigest()
        torch.save(dict(
            **training, protocol=CNN_PROTOCOL, variant="gru", forecast_steps=FORECAST_STEPS,
            calibration_sha256=calibration, layout=fusion_layout(cnn=True, pooled=True),
            model=ProprioGRU(cnn=True).state_dict(),
            detector=dict(**training, protocol=POOL32_PROTOCOL, model=DepthCNN().state_dict(),
                          calibration_sha256=calibration, threshold=.5),
        ), self.cfg.predictor_path)
        self._track = RelativeTrack(self.num_envs, self.device, self.cfg.predictor_path)
        self._camera = SimpleNamespace(detector=self._track.detector)
        self.low_level_actors = nn.ModuleList(nn.Linear(2, 1) for _ in range(3)).eval().requires_grad_(False)
        self.low_level_metadata = {name: {"sha256": name * 10} for name in ("sidestep", "dive", "jump")}
        self.obs = torch.zeros(self.num_envs, OBS_DIM)

    def reset(self, seed):
        self.seed = seed
        self.steps = 0
        self.obs.zero_()
        self.obs[:, [INTERCEPT_VALID, LAST_SKILL]] = 1.
        return {"policy": self.obs}, {}

    def step(self, action):
        assert action.shape == (self.num_envs, ACTION_DIM)
        self.steps += 1
        self.obs[:, 0] = self.steps
        terminal = self.obs.clone()
        terminal[:, 0] += 80
        return ({"policy": self.obs}, 1 + action[:, -1], torch.arange(self.num_envs) == 0,
                torch.ones(self.num_envs, dtype=torch.bool),
                {"terminal_observation": terminal, "metrics": {"some_metric": terminal[0, 0]}})


if __name__ == "__main__":
    unittest.main()
