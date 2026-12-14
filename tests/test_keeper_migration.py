"""Check the frozen Grip V1 to Keeper transition before launching the simulator."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from shoumen.evaluate_skills import _PRE_TRACKER
from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1, imitation_identity, saved_imitation_identity
from shoumen.learning.motion import DIVE, JUMP, SIDESTEP, SKILL_NAMES
from shoumen.learning.reward_profiles import (
    GRIP_V1, GRIP_V2, reward_file_digest, reward_identity, saved_reward_identity,
)
from shoumen.rsl_runner import _train_locked


SKILLS = SIDESTEP, DIVE, JUMP


class KeeperMigrationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.parent = Path(tmp.name) / "parent"
        self.output = Path(tmp.name) / "output"
        self.parent.mkdir()
        self.output.mkdir()
        self.factory = Mock(side_effect=RuntimeError("stop before simulation"))
        # Exercise identity selection without requiring the real motions in CI.
        self.reference = self.enterContext(patch("shoumen.learning.keeper_motion.keeper_reference"))
        self.reference.return_value.fingerprint = "a" * 64

    def write_parent(self, **overrides):
        urdf = self.output / "robot.urdf"
        urdf.write_text("<robot />")
        identity = {**imitation_identity(VIDEO_V1), **reward_identity(GRIP_V1), **overrides}
        manifest = dict(identity, updates=5, all_skills_at_update=True, skills={})
        for skill in SKILLS:
            name = SKILL_NAMES[skill]
            entry = dict(checkpoint=f"{name}.pt", seed=40 + skill, updates=5, sample_steps=80)
            manifest["skills"][name] = entry
            infos = dict(
                **identity, **entry, trainer="rsl_rl", format_version=1, skill_id=skill, obs_dim=438,
                rsl_updates=5, rsl_sample_steps=80, completed_episodes=1, simulator={"backend": "newton"},
                urdf=str(urdf), urdf_sha256=reward_file_digest(urdf), randomize=True, last_metric=None,
                agent_cfg={"num_steps_per_env": 24}, torch_rng_state=torch.ones(1, dtype=torch.uint8),
                cuda_rng_state=torch.ones(1, dtype=torch.uint8),
            )
            torch.save({"infos": infos, "iter": 4, "optimizer_state_dict": {"state": {0: {"step": 5}}}},
                       self.parent / entry["checkpoint"])
        (self.parent / "manifest.json").write_text(json.dumps(manifest))

    def start(self, *, mode=None, resume=False, profile=GRIP_V2):
        with self.assertRaisesRegex(RuntimeError, "stop before simulation"):
            _train_locked(
                SKILLS, self.output, None, resume_from=None if resume else self.parent, total_updates=6,
                steps_per_skill=None, num_envs=48, horizon=24, device="cpu", seed=None, skill_seeds=None,
                nominal=None, urdf=None, milestone_base=None, milestone_every=None, env_factory=self.factory,
                view_skill=None, agent_cfg=None, physics="newton", imitation_mode=mode, reward_profile=profile,
            )
        return json.loads((self.output / "run.json").read_text())

    def test_defaults_to_keeper_and_resumes_strictly(self):
        self.write_parent(imitation_controller_sha256=_PRE_TRACKER)
        run = self.start()
        self.assertEqual(saved_imitation_identity(run), imitation_identity(KEEPER_V1))
        self.assertEqual(self.factory.call_args.kwargs["imitation_mode"], KEEPER_V1)
        self.assertEqual(run["reward_migration"]["manifest_sha256"], reward_file_digest(self.parent / "manifest.json"))
        self.assertEqual(self.start(resume=True), run)
        for skill in SKILLS:
            filename = f"{SKILL_NAMES[skill]}.pt"
            payload = torch.load(self.parent / filename, map_location="cpu", weights_only=True)
            payload["infos"].update(saved_imitation_identity(run), **saved_reward_identity(run))
            torch.save(payload, self.output / filename)
        self.parent.rename(self.parent.with_name("unavailable"))
        self.assertEqual(self.start(resume=True, profile=None), run)
        with self.assertRaisesRegex(ValueError, "Imitation mode or fingerprints differ"):
            self.start(mode=VIDEO_V1, resume=True)
        payload["infos"]["imitation_controller_sha256"] = _PRE_TRACKER
        torch.save(payload, self.output / filename)
        with self.assertRaisesRegex(ValueError, "Imitation mode or fingerprints differ"):
            self.start(resume=True)

    def test_keeper_never_falls_back_when_reference_is_missing(self):
        self.write_parent()
        self.reference.side_effect = FileNotFoundError("archive missing")
        for mode in (None, KEEPER_V1):
            with self.subTest(mode=mode), self.assertRaisesRegex(FileNotFoundError, "archive missing"):
                self.start(mode=mode)
        self.factory.assert_not_called()
        self.assertFalse((self.output / "run.json").exists())

    def test_resume_rechecks_the_reference_in_the_same_process(self):
        self.write_parent()
        run = self.start()
        self.factory.reset_mock()
        self.reference.return_value.fingerprint = "b" * 64
        with self.assertRaisesRegex(ValueError, "Imitation mode or fingerprints differ"):
            self.start(resume=True, profile=None)
        self.factory.assert_not_called()
        self.assertEqual(json.loads((self.output / "run.json").read_text()), run)

    def test_explicit_video_run_keeps_video_on_resume(self):
        self.write_parent()
        run = self.start(mode=VIDEO_V1)
        self.assertEqual(saved_imitation_identity(run), imitation_identity(VIDEO_V1))
        self.assertEqual(self.start(resume=True), run)
        self.assertEqual(self.factory.call_args.kwargs["imitation_mode"], VIDEO_V1)
        self.reference.assert_not_called()

    def test_rejects_changed_parent_and_mixed_generation(self):
        for field in ("imitation_controller_sha256", "imitation_reference_sha256", "imitation_reward_sha256"):
            with self.subTest(field=field):
                self.write_parent(**{field: "0" * 64})
                with self.assertRaisesRegex(ValueError, "Imitation mode or fingerprints differ"):
                    self.start()
        self.write_parent()
        path = self.parent / "jump.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        payload["infos"]["imitation_controller_sha256"] = _PRE_TRACKER
        torch.save(payload, path)
        with self.assertRaisesRegex(ValueError, "Imitation mode or fingerprints differ"):
            self.start()
        self.factory.assert_not_called()
        self.assertFalse((self.output / "run.json").exists())

    def test_keeper_requires_grip_v2(self):
        with self.assertRaisesRegex(ValueError, "requires the grip_v2"):
            self.start(mode=KEEPER_V1, resume=True, profile=GRIP_V1)


if __name__ == "__main__":
    unittest.main()
