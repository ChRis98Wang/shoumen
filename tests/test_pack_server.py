"""Check the portable archive with `python -m unittest discover -s tests -p test_pack_server.py`."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/pack_server.py"
SPEC = spec_from_file_location("pack_server", SCRIPT)
pack_server = module_from_spec(SPEC)
SPEC.loader.exec_module(pack_server)
REPORT_JSON = json.dumps({"skills": {name: {"status": "evaluated"} for name in ("sidestep", "dive", "jump")}})
EMPTY_GOAL_JSON = json.dumps({
    "schema_version": 1, "count": 1, "on_target_count": 1,
    "shots": [{"id": 0, "rolling": True, "would_score": True, "goal_tick": 300, "position_m": [10, 0, 0.07],
               "linear_velocity_m_s": [-10, 0, 0], "angular_velocity_rad_s": [0, 0, 0], "target_yz_m": [0, 0.07]}],
})


class PackServerTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        self.project = self.workspace / "project"
        for name in pack_server.SOURCE_FILES:
            self.write(name)
        for name in pack_server.SOURCE_TREES:
            (self.project / name).mkdir(parents=True, exist_ok=True)
        project_root = patch.object(pack_server, "ROOT", self.project)
        project_root.start()
        self.addCleanup(project_root.stop)

    def write(self, name, contents="fixture\n"):
        path = self.project / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
        return path

    def extract(self, output, **options):
        checksum = pack_server.pack(output, **options)
        self.assertEqual(checksum.read_text(), f"{sha256(output.read_bytes()).hexdigest()}  {output.name}\n")
        destination = self.workspace / output.stem
        with tarfile.open(output, "r:gz") as archive:
            members = archive.getmembers()
            self.assertTrue(all(member.isfile() for member in members))
            self.assertEqual(len(members), len({member.name for member in members}))
            archive.extractall(destination, filter="data")
        return destination / "shoumen"

    def verify_group(self, root, checksum, files_from):
        files = set()
        for line in (root / checksum).read_text().splitlines():
            digest, name = line.split("  ", 1)
            file = files_from / name
            self.assertEqual(sha256(file.read_bytes()).hexdigest(), digest)
            files.add(file.relative_to(root).as_posix())
        return files

    def test_clean_clone_does_not_require_local_workstation_files(self):
        for name in (".agents", ".scratch"):
            (self.project / name).rename(self.workspace / name)
        root = self.extract(self.workspace / "clean.tar.gz")
        names = self.verify_group(root, "incoming/source.sha256", root)
        self.assertIn("AGENTS.md", names)
        self.assertFalse(any(name.startswith((".agents/", ".scratch/")) for name in names))
        (self.project / ".agents").symlink_to(self.workspace / ".agents", target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            pack_server.source_files(self.project)

    def test_extracted_sources_can_be_archived_by_planner(self):
        self.write("src/shoumen/planner_run.py")
        first = self.workspace / "first.tar.gz"
        root = self.extract(first)
        with ZipFile(self.workspace / "source.zip", "w") as bundle:
            for path in (root / "src").rglob("*.py"):
                bundle.write(path, path.relative_to(root))
            self.assertIn("src/shoumen/planner_run.py", bundle.namelist())
        second = self.workspace / "second.tar.gz"
        pack_server.pack(second)
        self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_source_only_preserves_dev_files_and_excludes_local_data(self):
        for name in (
            "src/shoumen/play_skills.py", "tests/test_play_skills.py", "scripts/train_server.sh",
            ".agents/skills/handoff/SKILL.md", ".agents/skills/handoff/agents/openai.yaml",
            ".scratch/workstation-handoff/issues/01-port.md", "docs/adr/0001.md",
        ):
            self.write(name)
        for name in (
            ".scratch/unrelated/map.md", ".scratch/workstation-handoff/notes.md", ".env",
            "src/shoumen/.env", "scripts/.runtime/tool.py", "tests/logs/run.md", "docs/results.log",
            "src/shoumen/weights.pt", "runs/calibration/head_camera.json", "incoming/checkpoint/manifest.json",
            "incoming/fixtures/empty-goal.json",
        ):
            self.write(name)
        (self.project / "docs/linked").symlink_to(self.project / ".scratch/unrelated", target_is_directory=True)
        (self.project / "docs/linked.md").symlink_to(self.project / ".scratch/unrelated/map.md")

        root = self.extract(self.workspace / "source.tar.gz")
        names = self.verify_group(root, "incoming/source.sha256", root)
        self.assertEqual(names, {
            *pack_server.SOURCE_FILES, "WORKSTATION_GUIDE.md", "AGENTS.md",
            ".scratch/workstation-handoff/map.md", ".scratch/workstation-handoff/spec.md",
            ".scratch/workstation-handoff/issues/01-port.md", ".agents/skills/LICENSE.mattpocock",
            ".agents/skills/handoff/SKILL.md", ".agents/skills/handoff/agents/openai.yaml",
            "src/shoumen/play_skills.py", "tests/test_play_skills.py", "scripts/train_server.sh", "docs/adr/0001.md",
        })
        self.assertEqual({file.relative_to(root).as_posix() for file in root.rglob("*") if file.is_file()},
                         {*names, "incoming/source.sha256"})

    def test_grip_parent_and_planner_trios_have_distinct_verified_paths(self):
        snapshots = []
        for update in (12750, 13156):
            entries = {}
            for name in ("sidestep", "dive", "jump"):
                entries[name] = {"checkpoint": f"{name}.pt", "updates": update}
                self.write(f"v1/{update}/{name}.pt", f"{name}-{update}")
            manifest = {"skills": entries, "reward_profile": "grip_v1", "updates": update,
                        "all_skills_at_update": True}
            snapshots.append(self.write(f"v1/{update}/manifest.json", json.dumps(manifest)).parent)
        root = self.extract(self.workspace / "two.tar.gz", grip_milestones=snapshots)
        files = self.verify_group(root, "incoming/grip-v1.sha256", root)
        self.assertEqual(len(files), 8)
        for update in (12750, 13156):
            folder = root / pack_server.GRIP_V1_MILESTONES / f"update_{update:07d}"
            self.assertEqual((folder / "jump.pt").read_text(), f"jump-{update}")
        self.assertFalse((root / "incoming/checkpoint").exists())
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            pack_server.grip_milestone_files(snapshots * 2)
        manifest["skills"]["dive"]["updates"] -= 1
        self.write("v1/13156/manifest.json", json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "committed grip_v1"):
            pack_server.grip_milestone_files(snapshots)

    def test_optional_payloads_have_separate_checksums(self):
        names = ("sidestep.pt", "dive.pt", "jump.pt")
        manifest = self.write("snapshot/manifest.json", json.dumps({
            "skills": {Path(name).stem: {"checkpoint": name} for name in names},
        }))
        for name in names:
            self.write(f"snapshot/{name}", name)
        self.write("snapshot/training.log")
        calibration = self.write("calibration.json", '{"translation_m":[0,0,0],"rotation_xyz_deg":[0,0,0]}')
        reports = [self.write(f"reports/u{update}.json", REPORT_JSON) for update in (2728, 3921)]
        empty_goal = self.write("evidence/empty-goal-1044.json", EMPTY_GOAL_JSON)
        root = self.extract(self.workspace / "full.tar.gz", checkpoint=manifest.parent, calibration=calibration,
                            reference_reports=reports, empty_goal=empty_goal)

        self.assertEqual(self.verify_group(root, "incoming/source.sha256", root), set(pack_server.SOURCE_FILES))
        self.assertEqual(self.verify_group(root, "incoming/checkpoints.sha256", root / "incoming/checkpoint"),
                         {f"incoming/checkpoint/{name}" for name in (*names, "manifest.json")})
        self.assertEqual(self.verify_group(root, "incoming/calibration.sha256", root),
                         {"runs/calibration/head_camera.json"})
        self.assertEqual(self.verify_group(root, "incoming/evaluations.sha256", root),
                         {"incoming/evaluations/u2728.json", "incoming/evaluations/u3921.json"})
        self.assertEqual(self.verify_group(root, "incoming/fixtures.sha256", root),
                         {"incoming/fixtures/empty-goal.json"})
        self.assertEqual((root / "incoming/fixtures/empty-goal.json").read_bytes(), empty_goal.read_bytes())
        self.assertFalse((root / "incoming/checkpoint/training.log").exists())
        manifest.write_text('{"skills":{"sidestep":null,"dive":{},"jump":{}}}')
        with self.assertRaisesRegex(ValueError, "three-skill checkpoint manifest"):
            pack_server.pack(self.workspace / "invalid.tar.gz", checkpoint=manifest.parent)

    def test_invalid_reference_reports_do_not_create_archive(self):
        output = self.workspace / "invalid.tar.gz"
        original = self.write("reports/u3921.json", REPORT_JSON)
        duplicate = self.write("other/U3921.json", REPORT_JSON)
        symlink = original.with_name("alias.json")
        symlink.symlink_to(original)
        incomplete = self.write("reports/incomplete.json", '{"skills":{"sidestep":{"status":"evaluated"}}}')
        malformed = self.write("reports/invalid.json", "{")
        for reports, message in (
            ((original, duplicate), "Duplicate reference report basename"),
            ((symlink,), "Expected a regular file"),
            ((incomplete,), "sidestep, dive and jump evaluated"),
            ((malformed,), "Invalid JSON reference report"),
        ):
            with self.subTest(reports=reports), self.assertRaisesRegex(ValueError, message):
                pack_server.pack(output, reference_reports=reports)
        self.assertFalse(output.exists())

    def test_empty_goal_fixture_rejects_mismatched_shot_count(self):
        output = self.workspace / "invalid.tar.gz"
        data = json.loads(EMPTY_GOAL_JSON)
        data["count"] = 2
        invalid = self.write("empty-goal.json", json.dumps(data))
        with self.assertRaisesRegex(ValueError, "matching shot counts"):
            pack_server.pack(output, empty_goal=invalid)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
