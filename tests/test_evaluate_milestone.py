"""Exercise paired report validation and publication without running physics."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_milestone as cli
from shoumen import evaluate_skills
from shoumen.learning.bezier_metrics import summarize_bezier_attainment
from shoumen.learning.imitation import VIDEO_ACTION_SCALE_RAD
from shoumen.learning.reward_profiles import reward_identity, FIFTY_HZ


class EvaluateMilestoneTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "foot.stl").write_bytes(b"mesh")
        self.urdf = self.root / "T1.urdf"
        self.urdf.write_text('<robot><mesh filename="foot.stl"/></robot>')
        self.output = self.root / "result.json"
        self.entries = {}
        self.identity = {}
        for name, skill in cli.SKILLS.items():
            entry = dict(checkpoint=f"{name}.pt", seed=40 + skill, updates=20, sample_steps=100,
                         rsl_updates=10, rsl_sample_steps=80)
            self.entries[name] = entry
            infos = dict(entry, skill_id=skill, obs_dim=436, trainer="rsl_rl",
                         urdf_sha256=cli.digest(self.urdf))
            torch.save({"infos": infos}, self.root / entry["checkpoint"])
        self.save_manifest()

    def save_manifest(self):
        manifest = {"updates": 20, "all_skills_at_update": True, "skills": self.entries, **self.identity}
        (self.root / "manifest.json").write_text(json.dumps(manifest))

    def set_identity(self, identity):
        self.identity = identity
        self.save_manifest()
        for entry in self.entries.values():
            path = self.root / entry["checkpoint"]
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["infos"].update(identity)
            torch.save(payload, path)

    def fake_evaluate_skill(self, job, *, urdf, seed, trials, randomize, criteria):
        self.assertEqual(urdf, self.urdf)
        self.assertEqual(seed, 2718)
        self.assertEqual(trials, 8)
        self.assertIs(randomize, True)
        skill, checkpoint = job
        name = checkpoint.stem
        episodes = []
        rows = []
        for side_index, (side, sign) in enumerate(cli.SIDES.items()):
            side_episodes = []
            for index in range(trials):
                episode_seed = int(np.random.SeedSequence([2718, skill, index, side_index]).generate_state(1)[0])
                side_episodes.append(dict(
                    side=side, side_sign=sign, trial_per_side=index + 1, episode_seed=episode_seed,
                    skill_completed=True, episode_pass=True, measured_skill_steps=25, tracking_error_sum_m=2.5,
                    expected_skill_steps=25, tracking_error_max_m=0.10, tracking_errors_m=[0.10] * 25,
                    recovered_at_episode_end=True, skill_motion_pass=True, airborne_control_windows=0, failure=None,
                ))
            episodes.extend(side_episodes)
            summary = cli.summarize_side(skill, sign, side_episodes, criteria)
            rows.append(summary | {"metrics_pass": summary["accepted"]})
        entry = self.entries[name]
        metadata = {key: entry[key] for key in ("updates", "sample_steps", "seed")}
        metadata.update(skill_id=skill, obs_dim=cli.policy_observation_dim(self.identity))
        metadata.update(self.identity)
        return dict(status="evaluated", checkpoint=str(checkpoint), checkpoint_metadata=metadata,
                    episodes=episodes, accepted=True, has_training_updates=True), rows

    def run_mocked(self, *references):
        with patch.object(evaluate_skills, "_evaluate_skill", side_effect=self.fake_evaluate_skill):
            return cli.run(self.root, self.output, references=references, urdf=self.urdf, workers=1)

    def test_keeper_uses_two_extra_inputs_for_both_checkpoint_and_report(self):
        self.set_identity(dict(**reward_identity(FIFTY_HZ), imitation_mode="keeper_v1",
                               imitation_reference_sha256="a" * 64, imitation_reward_sha256="b" * 64,
                               imitation_controller_sha256="c" * 64,
                               imitation_action_scale_rad=list(VIDEO_ACTION_SCALE_RAD)))
        with self.assertRaisesRegex(ValueError, "disagrees with sidestep.pt"):
            self.run_mocked()
        for entry in self.entries.values():
            path = self.root / entry["checkpoint"]
            saved = torch.load(path, map_location="cpu", weights_only=True)
            saved["infos"]["obs_dim"] = 438
            torch.save(saved, path)
        report = self.run_mocked()
        self.assertEqual(len(cli.validate_report(report)), 48)
        report["skills"]["jump"]["checkpoint_metadata"]["obs_dim"] = 436
        with self.assertRaisesRegex(ValueError, "Invalid evaluation for jump"):
            cli.validate_report(report)

    def test_report_and_paired_reference_are_portable(self):
        result = self.run_mocked()
        self.assertEqual(json.loads(self.output.read_text()), result)
        self.assertNotIn("comparisons", result)
        self.assertEqual(len(cli.validate_report(result)), 48)
        self.assertEqual(result["skills"]["jump"]["checkpoint"], "jump.pt")
        self.assertEqual(result["inputs"]["checkpoint_sha256"]["jump.pt"], cli.digest(self.root / "jump.pt"))
        self.assertEqual(result["inputs"]["asset"]["urdf_sha256"], cli.digest(self.urdf))
        self.assertTrue(all(row["tracking_step_denominator"] == 200 for row in result["table"]))
        self.assertEqual(result["bezier_attainment"]["overall"]["step_hits"],
                         {"hits": 1200, "denominator": 1200, "rate": 1.0, "status": "exact"})

        reference = self.root / "reference.json"
        self.output.rename(reference)
        legacy = self.root / "legacy.json"
        legacy_report = json.loads(reference.read_text())
        for key in ("inputs", "bezier_attainment"):
            del legacy_report[key]
        for skill in legacy_report["skills"].values():
            for episode in skill["episodes"]:
                del episode["tracking_errors_m"]
        legacy.write_text(json.dumps(legacy_report))
        paired = self.run_mocked(reference, legacy)
        self.assertEqual(paired["inputs"]["references"], [
            {"report_sha256": cli.digest(reference), "asset_verified": True},
            {"report_sha256": cli.digest(legacy), "asset_verified": False},
        ])

        result["skills"]["jump"]["episodes"][0]["episode_seed"] += 1
        reference.write_text(json.dumps(result))
        published = self.output.read_bytes()
        with self.assertRaisesRegex(ValueError, "Unexpected evaluation seed"):
            self.run_mocked(reference)
        self.assertEqual(self.output.read_bytes(), published)

    def test_cli_prints_attainment_after_existing_acceptance(self):
        report = self.run_mocked()
        with (patch.object(cli, "run", return_value=report), patch.dict(cli.os.environ),
              redirect_stdout(StringIO()) as capture):
            cli.main([str(self.root), "--output", str(self.output), "--urdf", str(self.urdf)])
        self.assertIn(
            "All three accepted: True\n"
            "Bézier attainment ≤0.10 m | steps 1200/1200 | interception n/a | P4 48/48 | all 25 steps 48/48\n",
            capture.getvalue(),
        )

    def test_paired_changes_include_tracking_denominators_and_missing_data(self):
        baseline = self.run_mocked()
        jump = baseline["skills"]["jump"]
        jump["checkpoint_metadata"].update(updates=10, sample_steps=50)
        left = [episode for episode in jump["episodes"] if episode["side"] == "left"]
        left[0].update(measured_skill_steps=24, skill_completed=False, recovered_at_episode_end=False,
                       skill_motion_pass=False, episode_pass=False)
        for episode in left:
            episode["tracking_error_sum_m"] = 0.15 * episode["measured_skill_steps"]
            episode["tracking_error_max_m"] = 0.15
            episode["tracking_errors_m"] = [0.15] * episode["measured_skill_steps"]
        right = [episode for episode in jump["episodes"] if episode["side"] == "right"]
        for episode in right:
            episode.update(measured_skill_steps=0, tracking_error_sum_m=0.0, skill_completed=False,
                           tracking_error_max_m=None, tracking_errors_m=[],
                           recovered_at_episode_end=False, skill_motion_pass=False, episode_pass=False)
        for row in baseline["table"]:
            if row["skill"] == "jump":
                sign, trials = (1, left) if row["side"] == "left" else (-1, right)
                row.update(cli.summarize_side(cli.SKILLS["jump"], sign, trials, cli.CRITERIA))
        jump["accepted"] = baseline["all_three_controllers_accepted"] = baseline["all_three_randomized_accepted"] = False
        baseline["bezier_attainment"] = summarize_bezier_attainment(baseline)
        reference = self.root / "baseline.json"
        reference.write_text(json.dumps(baseline))

        result = self.run_mocked(reference)
        comparisons = json.loads(self.output.read_text())["comparisons"]
        self.assertEqual(comparisons, result["comparisons"])
        comparison, = comparisons
        self.assertEqual(comparison["reference_report_sha256"], cli.digest(reference))
        self.assertEqual(len(comparison["table"]), 6)
        left, right = [row for row in comparison["table"] if row["skill"] == "jump"]
        self.assertEqual((left["reference"]["updates"], left["current"]["updates"]), (10, 20))
        self.assertAlmostEqual(left["delta"]["tracking_error_mean_m"], -0.05)
        self.assertEqual(left["delta"]["tracking_step_denominator"], 1)
        self.assertEqual(left["delta"]["accepted_episodes"], 1)
        self.assertEqual(right["reference"]["tracking_step_denominator"], 0)
        self.assertEqual(right["delta"]["tracking_step_denominator"], 200)
        self.assertIsNone(right["delta"]["tracking_error_mean_m"])
        with redirect_stdout(StringIO()) as capture:
            cli.print_comparisons(comparisons)
        output = capture.getvalue()
        self.assertIn("change -0.050 m | steps 199/200 -> 200/200", output)
        self.assertIn("tracking (m) missing -> 0.100, change unavailable | steps 0/200 -> 200/200", output)

    def test_manifest_mismatch_and_short_report_are_rejected(self):
        self.output.write_text("previous report")
        self.entries["jump"]["rsl_updates"] += 1
        self.save_manifest()
        with patch.object(cli, "evaluate") as evaluate:
            with self.assertRaisesRegex(ValueError, "disagrees with jump.pt"):
                cli.run(self.root, self.output, urdf=self.urdf, workers=1)
            evaluate.assert_not_called()
        self.assertEqual(self.output.read_text(), "previous report")

        self.entries["jump"]["rsl_updates"] -= 1
        self.save_manifest()
        report = self.run_mocked()
        report["skills"]["jump"]["episodes"].pop()
        with self.assertRaisesRegex(ValueError, "Expected 16 evaluated episodes for jump"):
            cli.validate_report(report)

    def test_video_checkpoint_cannot_be_evaluated_as_an_unlabeled_milestone(self):
        self.output.write_text("legacy report")
        path = self.root / "jump.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        payload["infos"].update(imitation_mode="video_v1", imitation_reference_sha256="a" * 64,
                                imitation_reward_sha256="b" * 64, imitation_controller_sha256="c" * 64,
                                imitation_action_scale_rad=list(VIDEO_ACTION_SCALE_RAD))
        torch.save(payload, path)
        with patch.object(cli, "evaluate") as evaluate:
            with self.assertRaisesRegex(ValueError, "saved video_v1, requested legacy"):
                cli.run(self.root, self.output, urdf=self.urdf, workers=1)
            evaluate.assert_not_called()
        self.assertEqual(self.output.read_text(), "legacy report")

    def test_reward_migrated_report_compares_with_parent_and_paper_control(self):
        imitation = {
            "imitation_mode": "video_v1", "imitation_reference_sha256": "a" * 64,
            "imitation_reward_sha256": "b" * 64, "imitation_controller_sha256": "c" * 64,
            "imitation_action_scale_rad": list(VIDEO_ACTION_SCALE_RAD),
        }
        self.set_identity(imitation)
        self.run_mocked()
        parent = self.root / "parent.json"
        self.output.rename(parent)
        self.run_mocked()
        paper_control = self.root / "paper_control.json"
        self.output.rename(paper_control)
        source_hashes = cli.milestone_hashes(self.root)
        source_manifest = source_hashes.pop("manifest.json")
        migration = dict(source=str(self.root), updates=20, reward_profile="paper_v1",
                         reward_profile_sha256="b" * 64, manifest_sha256=source_manifest,
                         checkpoint_sha256=source_hashes)
        self.set_identity(dict(**imitation, reward_profile="bezier_v2", reward_profile_sha256="d" * 64,
                               reward_migration=migration))
        report = self.run_mocked(parent, paper_control)
        self.assertEqual(report["reward_migration"], migration)
        for comparison in report["comparisons"]:
            self.assertEqual(comparison["reference_reward"]["reward_profile_sha256"], "b" * 64)
            self.assertEqual(comparison["current_reward"]["reward_profile_sha256"], "d" * 64)
            self.assertEqual(comparison["reference_imitation_mode"], comparison["current_imitation_mode"])
        self.assertEqual({item["reference_report_sha256"] for item in report["comparisons"]},
                         {cli.digest(parent), cli.digest(paper_control)})


if __name__ == "__main__":
    unittest.main()
