"""Exercise native rollout reward wiring without opening a simulator."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from shoumen.learning.reward_profiles import BEZIER_V2
from shoumen.rsl_runner import _SharedRollout
from shoumen.train import ACTION_DIM, OBS_DIM


class RewardProfileRolloutTests(unittest.TestCase):
    def test_rewarder_receives_prereset_extras_and_ppo_rejection_mask(self):
        count = 7
        observations = torch.zeros(count, OBS_DIM)
        observations[0, 0] = torch.nan
        successors, final = torch.zeros_like(observations), torch.zeros_like(observations)
        successors[2, 0] = torch.nan
        final[4, 0] = -5
        done = torch.tensor([False, False, False, True, True, True, False])
        terminated = torch.tensor([False, False, False, True, False, False, False])
        info = {
            "stage": torch.tensor([1, 1, 1, 1, 2, 2, 0]),
            "tracking_error_m": torch.full((count,), 0.1), "imitation": torch.ones(count),
            "smoothing": torch.ones(count), "tracking": torch.ones(count), "recovered": done,
            "simulation_invalid": terminated, "invalid_fields": terminated.long(), "final_observation": final,
        }
        paper_reward = torch.arange(count, dtype=torch.float32)
        env = SimpleNamespace(skill_ids=torch.ones(count, dtype=torch.long),
                              step=Mock(return_value=(successors, paper_reward, terminated, done & ~terminated, info)))
        transition = SimpleNamespace(values=torch.zeros(count, 1), actions_log_prob=torch.zeros(count),
                                     distribution_params=(torch.ones(count, 1),))
        actions = torch.ones(count, ACTION_DIM)
        actions[1, 0] = torch.nan
        algorithm = SimpleNamespace(transition=transition, act=Mock(return_value=actions),
                                    critic=lambda inputs: inputs["policy"][:, :1].masked_fill(
                                        inputs["policy"][:, :1] == -5, torch.inf
                                    ))
        lane = SimpleNamespace(skill=1, rows=slice(None), algorithm=algorithm, policy_rng=nullcontext,
                               runner=SimpleNamespace(env=SimpleNamespace(num_envs=count)))
        with patch("torch.cuda.Event", return_value=Mock(**{"elapsed_time.return_value": 0})), \
                patch("torch.cuda.synchronize"):
            sampler = _SharedRollout(env, [lane], observations, 1, reward_profile=BEZIER_V2)
            sampler.rewarder = Mock(**{"step.return_value": paper_reward + 10})
            sampler._process_step = Mock()
            sampler.collect([lane])

        inputs = sampler.rewarder.step.call_args.kwargs
        invalid = torch.tensor([True, True, True, True, True, False, False])
        torch.testing.assert_close(inputs["simulation_invalid"], invalid)
        torch.testing.assert_close(inputs["done"], done)
        self.assertIs(inputs["stage"], info["stage"])
        self.assertIs(inputs["recovered"], info["recovered"])
        _, _, _, scored, _, rejected, _, _ = sampler._process_step.call_args.args
        torch.testing.assert_close(scored, (paper_reward + 10).masked_fill(invalid, 0))
        torch.testing.assert_close(rejected, invalid)
        metrics = sampler.metrics[lane.skill].summarize()
        self.assertEqual(metrics["stage_steps"], {"wait": 1, "skill": 0, "recover": 1})
        self.assertEqual(metrics["mean_step_reward"], 15.5)
        self.assertEqual(metrics["paper_v1_reward_mean"], 5.5)
        self.assertEqual(metrics["bezier_v2_reward_delta_mean"], 10.0)
        self.assertEqual(metrics["reward_by_stage"]["recover"]["paper_v1_total"], 5.0)
        self.assertEqual(metrics["reward_by_stage"]["recover"]["total"], 15.0)
        self.assertIsNone(metrics["reward_by_stage"]["skill"]["total"])


if __name__ == "__main__":
    unittest.main()
