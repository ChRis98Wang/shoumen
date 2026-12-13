"""The optional source variants must reproduce the original frozen protocols."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "learning/bezier_reward.py", "learning/front_pair.py",
    "sim/grip_task.py", "learning/grip_v2.py", "sim/grip_v2.py",
)


def digest(folder):
    combined = sha256()
    for name in FILES:
        combined.update(sha256((folder / "src/shoumen" / name).read_bytes()).digest())
    return combined.hexdigest()


@pytest.mark.skipif(shutil.which("git") is None, reason="Git is required to apply the source variants")
def test_variants_apply_in_order_outside_the_source_tree(tmp_path):
    # Source-only ZIP exports may omit the optional experiment patches.
    if not (ROOT / "experiments/recovery_b.patch").is_file():
        pytest.skip("Public source export without experimental variants")
    for name in [*("src/shoumen/" + name for name in FILES), "tests/test_grip_v2.py"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    steps = [
        ("recovery_b", "14623fd901cd02be4846eac4d5f730535a738583982a4fabbf41325e7f7a60d1"),
        ("canonical_c", "6cb7d2701cc0d6c983f125cd19e6e58c707b1ff3ab9f57a968f019512bffed6e"),
    ]
    # The test may also be run inside a correctly prepared B or C worktree.
    variants = ["3696baf166ebb372080a39852eea93ce0740558eaea457e7583e49de674939d2",
                *(value for _, value in steps)]
    start = variants.index(digest(tmp_path))
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for name, expected in steps[start:]:
        patch = ROOT / "experiments" / (name + ".patch")
        subprocess.run(["git", "apply", str(patch)], cwd=tmp_path, check=True)
        assert digest(tmp_path) == expected
