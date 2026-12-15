"""First-shot evidence for the paired Newton evaluator."""

from types import SimpleNamespace

import pytest
import torch

from shoumen.intercept_eval import _launch, _summarize


def _trace(n, steps=21):
    data = {k: torch.zeros(steps, n, dtype=torch.long) for k in ("skill", "age", "goal", "touch")}
    data.update({k: torch.zeros(steps, n, dtype=torch.bool) for k in ("end", "fell", "held", "invalid", "front")})
    data.update({k: torch.zeros(steps, n) for k in ("speed", "gap", "target", "error")})
    data["xyz"] = torch.ones(steps, n, 3)
    data["end"][-1] = True
    return data


def test_key_and_terminal_are_measured_before_autoreset():
    data = _trace(2)
    # Dive submitted on decision 1, with two extra control windows.
    data["skill"][3:] = 2
    data["age"][3:] = torch.arange(1, 19)[:, None] - 8
    data["target"][3:] = 0.23
    data["gap"][19] = 0.25
    data["error"][19] = 0.04
    data["goal"][16, 1] = 550
    data["end"][17, 1] = True
    data["invalid"][17, 1] = True
    data["touch"][18:, 1] = 3
    data["held"][19:, 1] = True
    rows, report = _summarize(data, torch.tensor([True, True]))
    assert rows[0]["skill"] == "dive" and rows[0]["decision"] == 1 and rows[0]["delay"] == 2
    assert report["key_gap_samples"] == 1
    assert report["key_gap_mae_m"] == pytest.approx(0.02)
    assert report["key_midpoint_error_m"] == pytest.approx(0.04)
    assert rows[1]["control_steps"] == 17 and rows[1]["key_gap_m"] is None
    assert rows[1]["outcome"] == "goal" and not rows[1]["touched"]
    assert report["invalid"] == report["held_at_end"] == 0


def test_clearance_requires_contact_and_keeps_unresolved_and_falls_in_denominator():
    data = _trace(7)
    data["touch"][:, :6] = 411
    data["speed"][:, 0] = 0.9
    data["goal"][-1, 1] = 1300
    data["fell"][-1, 2] = True
    data["xyz"][-1, 3, 0] = -0.20  # outside the posts and behind the end line
    data["speed"][:, 3] = 0.8
    data["goal"][-1, 4] = 1111
    data["held"][-1, 5] = True
    data["speed"][:, 5] = 0.12
    rows, report = _summarize(data, torch.tensor([True, True, True, True, False, True, True]))
    assert [r["outcome"] for r in rows] == [
        "unresolved", "goal", "fall", "save", "own_goal", "save", "unresolved",
    ]
    assert report["shots"] == 7 and report["on_target"] == 6 and report["saves"] == 2
    assert report["save_rate"] == pytest.approx(2 / 6)


def test_invalid_and_zero_denominator_withhold_rate():
    data = _trace(2)
    data["invalid"][5, 0] = True
    rows, report = _summarize(data, torch.ones(2, dtype=torch.bool))
    assert rows[0]["outcome"] == "invalid"
    assert report["invalid"] == 1 and report["save_rate"] is None
    data["invalid"].zero_()
    _, report = _summarize(data, torch.zeros(2, dtype=torch.bool))
    assert report["on_target"] == 0 and report["save_rate"] is None
    data["end"][:, 0] = False
    with pytest.raises(ValueError, match="terminal"):
        _summarize(data, torch.ones(2, dtype=torch.bool))


def test_fixture_loaded_before_first_observation_and_launch_hook_restored():
    class Scene:
        device = "cpu"
        scene = SimpleNamespace(env_origins=torch.tensor([[100., 100., 0.]]))

        def reset_ball(self, mask, position=None, velocity=None, angular_velocity=None):
            if position is not None:
                self.ball_position = position + self.scene.env_origins - self.scene.env_origins
                self.ball_velocity = velocity
                self.ball_angular_velocity = angular_velocity

        def reset(self, seed):
            self.reset_ball([0])
            self.reset_ball([0], torch.zeros(1, 3), torch.zeros(1, 3), torch.zeros(1, 3))
            return {"policy": self.ball_position}, None

    env = Scene()
    shots = SimpleNamespace(position=torch.tensor([[4.1, 0.3, 0.4]]), velocity=torch.tensor([[-6., 1., 3.]]),
                            angular_velocity=torch.tensor([[0., 2., 0.]]))
    original = env.reset_ball
    obs = _launch(env, shots, 12)
    torch.testing.assert_close(obs["policy"], shots.position, atol=1e-5, rtol=0)
    assert env.reset_ball == original


def test_contact_after_goal_in_same_control_is_ignored():
    from shoumen.intercept_eval import _record

    class OneDecision:
        num_envs = max_episode_length = 1
        device = "cpu"
        ball_velocity = ball_position = torch.zeros((1, 3))
        goal_tick = torch.tensor([18])
        robot_touch_tick = torch.tensor([29])
        front_ball_touch_tick = torch.tensor([[29, 0]])
        core = SimpleNamespace(
            _frame=torch.tensor([0]), _start=torch.tensor([91]), skill_ids=torch.tensor([0]),
            _weights=torch.zeros(16, 1, 5), _points=torch.zeros(1, 5, 3),
            _actual_feet=torch.zeros(1, 2, 3), _gap_command=torch.tensor([0.25]),
        )

        def _run_control(self, acquire):
            self.core._frame += 1
            return (torch.tensor([False]),) * 4

        def step(self, action):
            for _ in range(3):
                self._run_control(False)
            return {}, None, torch.tensor([True]), torch.tensor([False]), {}

    policy = SimpleNamespace(act_with_latent=lambda obs, deterministic: (None,))
    data = _record(OneDecision(), policy, {"policy": None})
    rows, report = _summarize(data, torch.tensor([True]))
    assert rows[0]["goal_tick"] == 18 and rows[0]["first_touch_tick"] is None
    assert report["touched"] == report["front_touched"] == 0
