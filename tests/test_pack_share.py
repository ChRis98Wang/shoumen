"""Verify the public export boundary without a simulator or training data."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts import pack_share


class ShareTest(unittest.TestCase):
    def test_source_only_archive(self):
        with TemporaryDirectory() as root:
            out = Path(root) / "public.zip"
            pack_share.pack(out)
            with ZipFile(out) as z:
                names = z.namelist()
                self.assertEqual(len(names), len(set(names)))
                self.assertTrue(all(name.startswith("shoumen/") for name in names))
                self.assertIn("shoumen/docs/video_motion.schema.json", names)
                self.assertIn("shoumen/SHARE.md", names)
                self.assertIn("shoumen/LICENSE", names)
                self.assertIn("shoumen/scripts/restore_share.py", names)
                self.assertNotIn("shoumen/AGENTS.md", names)
                self.assertFalse(any(n.endswith(".pt") for n in names))
                for n in names:
                    self.assertFalse({".git", ".scratch", ".runtime", ".agents", "runs", ".cache", "deliveries"}
                                     .intersection(Path(n).parts))
                rows = z.read("shoumen/incoming/SHA256SUMS").decode().splitlines()
                self.assertEqual(len(rows) + 1, len(names))
                for row in rows:
                    expected, path = row.split("  ", 1)
                    self.assertEqual(sha256(z.read("shoumen/" + path)).hexdigest(), expected)
            self.assertEqual(sha256(out.read_bytes()).hexdigest(), Path(str(out)+".sha256").read_text().split()[0])

    def test_incomplete_snapshot_rejected(self):
        with TemporaryDirectory() as root:
            out = Path(root) / "public.zip"
            with self.assertRaises(ValueError):
                pack_share.pack(out, low=Path(root))
            self.assertFalse(out.exists())

    def test_unsafe_paths_rejected(self):
        with TemporaryDirectory() as root:
            for name in ("../secret", "/tmp/file", "bad\nname", "incoming/SHA256SUMS"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    pack_share.write_zip(Path(root) / "bad.zip", {name: b"skip"})


def test_snapshot_refuses_ground_frame_or_mismatched_predictor(tmp_path):
    import pytest
    import torch

    path = tmp_path / "latest.pt"
    predictor = tmp_path / "predictor.pt"
    predictor.write_bytes(b"wrong predictor")
    identity = dict(vision_mode="ego-depth", legacy_baseline=False, planner_reward="catch_v2")
    def check(message):
        torch.save(dict(format="shoumen-planner-ppo-v1", identity=identity), path)
        with pytest.raises(ValueError, match=message):
            pack_share.add_snapshot({}, None, None, None, path, None)

    check("relative-depth")
    identity.update(vision_mode="relative-depth", predictor_sha256="a"*64)
    check("predictor differs")
