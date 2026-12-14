"""Exercise checkpoint selection and playback wiring without starting Kit."""

from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from shoumen.evaluate_skills import SKILL_IDS
from shoumen.learning.imitation import LEGACY, imitation_identity
from shoumen.learning.motion import DIVE, JUMP, SKILL_NAMES
from shoumen.learning.policy import Policy
from shoumen.learning.reward_profiles import PAPER_V1, policy_observation_dim, reward_identity
from shoumen.play import _default_checkpoint, main
from shoumen.play_skills import _loop, checkpoint_group
from shoumen.tasks.manager_based.goalkeeper import NEWTON_PLAY_TASK_ID, NEWTON_TASK_IDS
from shoumen.tasks.manager_based.goalkeeper.play_env import GoalkeeperNewtonPlayEnv, open_skill_play_task


def test_cli_routes_both_layouts_to_native_playback():
    with (
        patch("shoumen.play_skills.native_play_runtime") as runtime,
        patch("shoumen.play_skills.play_skills") as play,
        patch("shoumen.play._default_checkpoint", return_value=Path("jump.pt")) as default_checkpoint,
    ):
        main([])
        args, = play.call_args.args
        assert args.skills == SKILL_IDS
        assert args.traces
        assert not args.full_episode
        assert (args.camera, args.head_skill, args.side, args.cycles) == ("overview", "sidestep", "alternate", None)
        main(["--checkpoint", "dive.pt", "--no-traces"])
        args, = play.call_args.args
        assert not args.traces and args.full_episode
        assert args.skills == (DIVE,) and args.head_skill == "dive"
        assert args.task == NEWTON_TASK_IDS["Dive"]
        default_checkpoint.assert_not_called()
        main(["--task", NEWTON_TASK_IDS["Jump"], "--camera", "head", "--headless-smoke", "--cycles", "1"])
        args, = play.call_args.args
        assert args.skills == (JUMP,) and args.head_skill == "jump"
        assert args.checkpoint == Path("jump.pt") and args.headless_smoke
        assert (args.camera, args.cycles) == ("head", 1)
        default_checkpoint.assert_called_once_with("jump")
        main(["--full-episode", "--cycles", "1"])
        args, = play.call_args.args
        assert args.full_episode and args.cycles == 1
        assert args.skills == SKILL_IDS
        assert play.call_count == runtime.call_count == 4


def test_play_pins_the_generation_published_in_progress():
    with TemporaryDirectory() as root:
        run = Path(root)
        milestone = run / "milestones" / "update_0000250"
        milestone.mkdir(parents=True)
        manifest = {"updates": 250, "all_skills_at_update": True}
        (milestone / "manifest.json").write_text(json.dumps(manifest))
        (run / "progress.json").write_text(json.dumps(manifest))
        # The writer can finish a newer milestone before it updates progress.json.
        unpublished = run / "milestones" / "update_0000500"
        unpublished.mkdir()
        (unpublished / "manifest.json").write_text(json.dumps({**manifest, "updates": 500}))
        assert checkpoint_group(run) == (milestone, manifest)
        assert checkpoint_group(milestone) == (milestone, manifest)


def test_single_skill_follows_the_same_prepared_run_as_the_group():
    with TemporaryDirectory() as root:
        old, new = Path(root) / "v1", Path(root) / "v2"
        with (
            patch("shoumen.play_skills.GRIP_RUN", old),
            patch("shoumen.play_skills.PREPARED_RUN", new),
        ):
            for run, update in ((old, 13156), (new, 13250)):
                milestone = run / "milestones" / f"update_{update:07d}"
                milestone.mkdir(parents=True)
                info = json.dumps({"updates": update, "all_skills_at_update": True})
                (milestone / "manifest.json").write_text(info)
                (run / "progress.json").write_text(info)
                assert checkpoint_group(None)[0] == milestone
                for skill in ("sidestep", "dive", "jump"):
                    assert _default_checkpoint(skill) == milestone / f"{skill}.pt"


class _PlaybackFeedback:
    """End each lane after a different number of control frames."""

    def __init__(self, skills, obs_dim):
        self.cfg = SimpleNamespace(skills=skills)
        self.num_envs = len(skills)
        self.device = "cpu"
        self.core = SimpleNamespace(skill_slices={skill: slice(i, i + 1) for i, skill in enumerate(skills)})
        self.episode_sides = torch.ones(self.num_envs, dtype=torch.long)
        self.episode_counts = torch.ones_like(self.episode_sides)
        self.observations = {"policy": torch.arange(self.num_envs, dtype=torch.float32)[:, None].expand(-1, obs_dim)}
        self.period = torch.arange(2, self.num_envs + 2)
        self.clock = torch.zeros_like(self.period)

    def reset(self):
        return self.observations, {}

    def step(self, actions):
        assert actions.shape == (self.num_envs, 12)
        self.last_actions = actions.clone()
        self.clock += 1
        done = self.clock == self.period
        self.episode_counts += done
        self.episode_sides[done] *= -1
        self.clock[done] = 0
        return self.observations, None, torch.zeros_like(done), done, {
            "stage": torch.ones_like(self.clock), "simulation_invalid": torch.zeros_like(done),
        }


def test_loop_uses_the_correct_actor_and_trace_for_each_world():
    class _Actor(torch.nn.Module):
        def __init__(self, lane):
            super().__init__()
            self.lane = lane

        def forward(self, obs):
            assert obs.tolist() == [[self.lane]]
            return obs.expand(-1, 12)

    class _Guide:
        max_samples = 1

        def update(self, frame):
            return frame

    for skills in ((DIVE,), SKILL_IDS):
        env = _PlaybackFeedback(skills, obs_dim=1)
        app = SimpleNamespace(is_running=lambda: True)
        guides = [_Guide() for _ in skills]
        actors = [_Actor(lane) for lane in range(len(skills))]
        with patch("shoumen.play_traces.native_frames", return_value=["active"] * len(skills)) as frames:
            report = _loop(app, env, actors, None, cycles=1, smoke=True, guides=guides)
        assert report["control_frames"] == len(skills) + 1
        assert report["last_episode_steps"] == env.period.tolist()
        assert report["trace_samples"] == [1] * len(skills)
        frames.assert_called_with(env, len(skills))


def test_single_checkpoint_smoke_opens_native_play_task_and_writes_summary():
    app = SimpleNamespace(is_running=lambda: True)
    obs_dim = policy_observation_dim({"reward_profile": PAPER_V1})
    env = _PlaybackFeedback((DIVE,), obs_dim)
    policy = Policy(obs_dim).eval()
    with TemporaryDirectory() as root:
        path = Path(root) / "dive.pt"
        torch.save(
            dict(skill_id=DIVE, sample_steps=123, updates=4, seed=5, obs_dim=obs_dim, policy=policy.state_dict(),
                 **imitation_identity(LEGACY), **reward_identity(PAPER_V1)),
            path,
        )
        with (
            patch("shoumen.play_skills.native_play_runtime"),
            patch("shoumen.play_skills.torch.set_num_threads"),
            patch("shoumen.play_skills.open_native_kit", return_value=nullcontext(app)) as kit,
            patch("shoumen.tasks.manager_based.goalkeeper.play_env.open_skill_play_task",
                  return_value=nullcontext(env)) as task,
            redirect_stdout(StringIO()),
        ):
            main(["--checkpoint", str(path), "--headless-smoke", "--no-traces", "--work-dir", root])
        kit.assert_called_once_with("cuda:0", True, num_envs=1, physics="newton", kit_args="")
        assert task.call_args.kwargs["skills"] == (DIVE,)
        assert task.call_args.kwargs["full_episode"]
        report_path, = Path(root).glob("session-*/playback.json")
        report = json.loads(report_path.read_text())
        assert report["task"] == NEWTON_TASK_IDS["Dive"]
        assert report["checkpoint"] == str(path) and report["policies"][SKILL_NAMES[DIVE]]["updates"] == 4
        assert report["completed_episodes"] == [2] and report["control_frames"] == 4
        with torch.inference_mode():
            expected, _, _ = policy.act(env.observations["policy"], deterministic=True)
        torch.testing.assert_close(env.last_actions, expected)


def test_native_single_world_uses_the_same_episode_side_logic():
    env = object.__new__(GoalkeeperNewtonPlayEnv)
    task = SimpleNamespace(unwrapped=env, close=Mock())
    with patch("shoumen.tasks.manager_based.goalkeeper.play_env.gym.make", return_value=task) as make:
        with open_skill_play_task(skills=(JUMP,), seed=22, randomize=False, urdf=Path("t1.urdf"),
                                  device="cuda:0", side="alternate", full_episode=True) as opened:
            assert opened is env
        make.assert_called_once()
        assert make.call_args.args == (NEWTON_PLAY_TASK_ID,)
        env.cfg = make.call_args.kwargs["cfg"]
    task.close.assert_called_once()
    assert env.cfg.scene.num_envs == 1 and env.cfg.skills == (JUMP,)
    assert env.cfg.seed == 22 and env.cfg.full_episode
    assert not env.cfg.randomize and not env.cfg.sample_gap_commands
    env._configure_backend(env.cfg)
    env.episode_counts = torch.zeros(1, dtype=torch.long)
    ids = torch.tensor([0])
    env._full_reset = True
    assert env._episode_reset_side(ids).tolist() == [1]
    env._full_reset = False
    assert env._episode_reset_side(ids).tolist() == [-1]
    assert env._episode_reset_side(ids).tolist() == [1]


def test_three_skill_recording_waits_for_ready_and_finished_acknowledgements():
    omni = ModuleType("omni")
    omni.timeline = ModuleType("omni.timeline")
    timeline = SimpleNamespace(play=Mock(), is_playing=lambda: True)
    omni.timeline.get_timeline_interface = lambda: timeline
    env = _PlaybackFeedback(SKILL_IDS, obs_dim=12)
    env.sim = SimpleNamespace(render=Mock())
    view = Mock()
    with TemporaryDirectory() as root:
        recording = Path(root)
        boundaries = []

        def acknowledge():
            if (recording / "finished").exists():
                (recording / "captured").touch()
                boundaries.append(env.episode_counts.tolist())
            else:
                assert (recording / "ready").exists()
                (recording / "capturing").touch()
                boundaries.append(env.episode_counts.tolist())

        app = SimpleNamespace(is_running=lambda: True, update=acknowledge)
        with (
            patch.dict(sys.modules, {"omni": omni, "omni.timeline": omni.timeline}),
            patch("shoumen.play_skills.sleep"),
            redirect_stdout(StringIO()),
        ):
            report = _loop(app, env, [torch.nn.Identity() for _ in SKILL_IDS], view, cycles=1,
                           smoke=False, recording=recording)
        assert report["completed_episodes"] == [2, 1, 1]
        assert boundaries == [[1, 1, 1], [3, 2, 2]]
        assert (recording / "captured").exists()
        assert view.update.call_args_list[0].args == (["wait"] * 3, [1] * 3, [1] * 3)


if __name__ == "__main__":
    test_cli_routes_both_layouts_to_native_playback()
    test_play_pins_the_generation_published_in_progress()
    test_single_skill_follows_the_same_prepared_run_as_the_group()
    test_loop_uses_the_correct_actor_and_trace_for_each_world()
    test_single_checkpoint_smoke_opens_native_play_task_and_writes_summary()
    test_native_single_world_uses_the_same_episode_side_logic()
    test_three_skill_recording_waits_for_ready_and_finished_acknowledgements()
