"""Exercise the paper stopping and fixed-checkpoint protocol without CUDA."""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch

from shoumen.evaluate_skills import load_policy
from shoumen.learning.imitation import VIDEO_V1, imitation_identity
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, SKILL_NAMES
from shoumen.learning.policy import Policy
from shoumen.learning.reward_profiles import BEZIER_V2, PAPER_V1, reward_file_digest
from shoumen.learning.rsl_models import _ACTOR_KEYS, _CRITIC_KEYS
from shoumen.rsl_budget import active_lanes, resolve_target
from shoumen.rsl_runner import _read_source, _train_locked
from shoumen.train import OBS_DIM
from shoumen.rollout_metrics import _publish_round


@dataclass
class _Lane:
    skill: int
    updates: int
    sample_steps: int

    @property
    def name(self):
        return SKILL_NAMES[self.skill]

    def metadata(self):
        return {
            "checkpoint": f"{self.name}.pt", "seed": 42, "updates": self.updates,
            "sample_steps": self.sample_steps, "rsl_updates": self.updates, "rsl_sample_steps": self.sample_steps,
        }


def _write_native(output, lane, weights, **metadata):
    infos = {
        **lane.metadata(), "format_version": 1, "trainer": "rsl_rl", "skill_id": lane.skill,
        "obs_dim": OBS_DIM, "completed_episodes": 0, "simulator": {"solver": "XPBD"},
        **metadata,
    }
    checkpoint = output / infos["checkpoint"]
    pending = checkpoint.with_suffix(".pending")
    torch.save({**weights, "infos": infos, "iter": lane.updates - 1}, pending)
    pending.replace(checkpoint)


class TrainingBudgetTests(unittest.TestCase):
    def test_target_selection_and_legacy_catchup(self):
        self.assertEqual(resolve_target(None, None), (None, 1_000_000_000))
        self.assertEqual(resolve_target(8000, None), (8000, None))
        self.assertEqual(resolve_target(None, 15), (None, 15))
        for updates, steps in [(8000, 1_000_000_000), (0, None), (None, -1)]:
            with self.assertRaises(ValueError):
                resolve_target(updates, steps)
        early, late = _Lane(SIDESTEP, 2, 70), _Lane(DIVE, 1, 64)
        self.assertEqual(active_lanes([early, late], total_updates=2, steps_per_skill=None), [late])
        late.updates = 2
        self.assertEqual(active_lanes([early, late], total_updates=2, steps_per_skill=None), [])

    def test_uneven_sample_budget_freezes_evaluable_and_resumable_group(self):
        lanes = [_Lane(SIDESTEP, 7, 68), _Lane(DIVE, 7, 64), _Lane(JUMP, 7, 66)]
        collected = {SIDESTEP: 64, DIVE: 60, JUMP: 56}
        budget = dict(total_updates=None, steps_per_skill=130)
        policy = Policy(OBS_DIM).state_dict()
        weights = {
            "actor_state_dict": {key: policy[legacy] for key, legacy in _ACTOR_KEYS.items()},
            "critic_state_dict": {key: policy[legacy] for key, legacy in _CRITIC_KEYS.items()},
        }
        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            options = dict(milestone_base=7, milestone_every=1)
            active = active_lanes(lanes, **budget)
            self.assertEqual(active, lanes)
            for lane in active:
                lane.updates += 1
                lane.sample_steps += collected[lane.skill]
                _write_native(output, lane, weights)
            partial = _publish_round(output, lanes, options, None, steps_per_skill=130)
            self.assertFalse(partial["complete"])
            self.assertEqual(partial["skills"]["dive"]["sample_steps_remaining"], 6)
            common = output / "milestones" / "update_0000008"
            self.assertNotIn("complete", json.loads((common / "manifest.json").read_text()))

            # Simulate a restart from durable counters with the three skills now
            # split between complete and incomplete budgets.
            resumed = []
            for lane in lanes:
                _, info, native = _read_source(common, lane.skill, resume_physics="newton")
                self.assertTrue(native)
                resumed.append(_Lane(lane.skill, info["updates"], info["sample_steps"]))
            active = active_lanes(resumed, **budget)
            self.assertEqual([lane.skill for lane in active], [DIVE, JUMP])
            for lane in active:
                lane.updates += 1
                lane.sample_steps += collected[lane.skill]
                _write_native(output, lane, weights)
            self.assertEqual(active_lanes(resumed, **budget), [])

            final = _publish_round(output, resumed, options, None, steps_per_skill=130)
            self.assertTrue(final["complete"])
            self.assertFalse(final["all_skills_at_update"])
            self.assertEqual(final["updates"], 8)
            self.assertEqual([info["sample_steps_overshoot"] for info in final["skills"].values()], [2, 54, 48])
            snapshot = output / final["final_milestone"]
            self.assertEqual(json.loads((snapshot / "manifest.json").read_text()), final)
            self.assertEqual(_publish_round(output, resumed, options, None, steps_per_skill=130), final)
            for lane in resumed:
                checkpoint, metadata, native = _read_source(snapshot, lane.skill, resume_physics="newton")
                self.assertTrue(native)
                self.assertEqual(metadata["updates"], lane.updates)
                _, evaluation_metadata = load_policy(checkpoint, lane.skill)
                self.assertEqual(evaluation_metadata["sample_steps"], lane.sample_steps)
            self.assertEqual([lane.skill for lane in active_lanes(resumed, total_updates=None, steps_per_skill=180)],
                             [SIDESTEP, JUMP])
            self.assertFalse(_read_source(snapshot, SIDESTEP)[2])
            with self.assertRaisesRegex(ValueError, "requires a native RSL-RL checkpoint for physx"):
                _read_source(snapshot, SIDESTEP, resume_physics="physx")

    def test_reward_migration_pins_parent_and_infers_profile_on_retry(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            old, new = root / "video_v1", root / "bezier_v2"
            old.mkdir()
            new.mkdir()
            (new / "terminal.log").touch()
            urdf = root / "asset.urdf"
            urdf.write_text("<robot />")
            video = imitation_identity(VIDEO_V1)
            lanes = [_Lane(skill, 5, 80) for skill in (SIDESTEP, DIVE, JUMP)]
            optimizer = {"optimizer_state_dict": {"state": {0: {"step": torch.tensor(5.0)}}}}
            rng = {key: torch.ones(1, dtype=torch.uint8) for key in ("torch_rng_state", "cuda_rng_state")}
            for lane in lanes:
                _write_native(old, lane, optimizer, **video, **rng, urdf=str(urdf), urdf_sha256=reward_file_digest(urdf),
                              randomize=True, agent_cfg={"num_steps_per_env": 24}, last_metric=None)
            _publish_round(old, lanes, dict(**video, milestone_base=0, milestone_every=5), 10)
            parent = old / "milestones" / "update_0000005"
            factory = Mock(side_effect=RuntimeError("stop before simulation"))
            options = dict(total_updates=10, steps_per_skill=None, num_envs=48, horizon=24, device="cpu",
                           seed=None, skill_seeds=None, nominal=None, urdf=None, milestone_base=None,
                           milestone_every=None, env_factory=factory, view_skill=None, agent_cfg=None,
                           physics="newton", imitation_mode=None)
            with self.assertRaisesRegex(RuntimeError, "stop before simulation"):
                _train_locked(tuple(lane.skill for lane in lanes), new, None, resume_from=parent,
                              reward_profile=BEZIER_V2, **options)
            saved = json.loads((new / "run.json").read_text())
            migration = saved["reward_migration"]
            self.assertEqual(saved["reward_profile"], BEZIER_V2)
            self.assertEqual(migration["reward_profile"], PAPER_V1)
            self.assertEqual(migration["reward_profile_sha256"], video["imitation_reward_sha256"])
            self.assertEqual(migration["checkpoint_sha256"], {
                f"{lane.name}.pt": reward_file_digest(parent / f"{lane.name}.pt") for lane in lanes
            })
            skills = tuple(lane.skill for lane in lanes)
            with self.assertRaisesRegex(RuntimeError, "stop before simulation"):
                _train_locked(skills, new, None, resume_from=None, **options)
            self.assertEqual(factory.call_count, 2)

            jump = parent / "jump.pt"
            original = jump.read_bytes()
            partial = torch.load(jump, map_location="cpu", weights_only=True)
            del partial["optimizer_state_dict"]
            torch.save(partial, jump)
            with self.assertRaisesRegex(ValueError, "optimizer and policy RNG states"):
                _train_locked(skills, new, None, resume_from=None, **options)
            jump.write_bytes(original)
            with (parent / "manifest.json").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "Reward profile, fingerprint or migration differs"):
                _train_locked(skills, new, None, resume_from=None, **options)
            with self.assertRaisesRegex(ValueError, "Reward profile differs"):
                _train_locked(skills, new, None, resume_from=None, reward_profile=PAPER_V1, **options)
            self.assertEqual(factory.call_count, 2)

            reward = {key: saved[key] for key in ("reward_profile", "reward_profile_sha256", "reward_migration")}
            for lane in lanes:
                payload = torch.load(parent / f"{lane.name}.pt", map_location="cpu", weights_only=True)
                payload["infos"].update(reward)
                torch.save(payload, new / f"{lane.name}.pt")
            parent.rename(parent.with_name("unavailable"))
            with self.assertRaisesRegex(RuntimeError, "stop before simulation"):
                _train_locked(skills, new, None, resume_from=None, **options)
            self.assertEqual(factory.call_count, 3)


if __name__ == "__main__":
    unittest.main()
