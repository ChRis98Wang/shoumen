"""Check replay fixture round trips without the simulator."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from shoumen.soccer.replay import load_empty_goal_fixture, make_empty_goal_fixture
from shoumen.soccer.shooting import sample_shots


class EmptyGoalFixtureTests(unittest.TestCase):
    def test_frozen_launches_and_denominator_round_trip(self):
        seed = 1044
        ticks = torch.tensor([0, 570, 810, 0])
        with patch("shoumen.soccer.replay.empty_goal_crossings", return_value=ticks), \
             patch("shoumen.soccer.replay.version", return_value="test"):
            fixture = make_empty_goal_fixture(seed, len(ticks))

        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.json"
            path.write_text(json.dumps(fixture), encoding="utf-8")
            shots, would_score = load_empty_goal_fixture(path)
            expected = sample_shots(len(ticks), generator=torch.Generator().manual_seed(seed))
            torch.testing.assert_close(shots.position, expected.position, rtol=0, atol=0)
            torch.testing.assert_close(shots.velocity, expected.velocity, rtol=0, atol=0)
            torch.testing.assert_close(shots.angular_velocity, expected.angular_velocity, rtol=0, atol=0)
            torch.testing.assert_close(shots.target_yz, expected.target_yz, rtol=0, atol=0)
            torch.testing.assert_close(shots.rolling, expected.rolling)
            torch.testing.assert_close(would_score, ticks > 0)
            self.assertEqual([shot["goal_tick"] for shot in fixture["shots"]], [None, 570, 810, None])

            self.assertEqual(fixture["protocol"]["physics_dt_s"], .002)
            self.assertEqual(fixture["protocol"]["physics_steps"], 1500)
            fixture["protocol"]["physics_dt_s"] = .001
            path.write_text(json.dumps(fixture), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "500 Hz"):
                load_empty_goal_fixture(path)
            fixture["protocol"]["physics_dt_s"] = .002
            fixture["on_target_count"] = 4
            path.write_text(json.dumps(fixture), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "denominator"):
                load_empty_goal_fixture(path)


if __name__ == "__main__":
    unittest.main()
