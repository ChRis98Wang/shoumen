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
    # The archived B/C patches were written for the last 30 Hz tree. Verify
    # them against that tree, not a copy of today's 50 Hz training source.
    base = "45215de3eba1857ee6be27381972c081bd1b8d35"
    if subprocess.run(["git", "cat-file", "-e", base], cwd=ROOT, capture_output=True).returncode:
        pytest.skip("30 Hz base absent from this shallow checkout")
    for name in [*("src/shoumen/" + name for name in FILES), "tests/test_grip_v2.py"]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(subprocess.check_output(["git", "show", f"{base}:{name}"], cwd=ROOT))
    steps = [
        ("recovery_b", "14623fd901cd02be4846eac4d5f730535a738583982a4fabbf41325e7f7a60d1"),
        ("canonical_c", "6cb7d2701cc0d6c983f125cd19e6e58c707b1ff3ab9f57a968f019512bffed6e"),
    ]
    variants = ["3696baf166ebb372080a39852eea93ce0740558eaea457e7583e49de674939d2",
                *(value for _, value in steps)]
    assert digest(tmp_path) == variants[0]
    assert digest(ROOT) not in variants
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for name, expected in steps:
        patch = ROOT / "experiments" / (name + ".patch")
        subprocess.run(["git", "apply", str(patch)], cwd=tmp_path, check=True)
        assert digest(tmp_path) == expected
