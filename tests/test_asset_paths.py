"""Check workstation asset discovery without importing simulation packages."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


class AssetPathTests(unittest.TestCase):
    def test_relocated_checkout_and_asset_overrides(self):
        with TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            checkout = workspace / "copied checkout"
            caller = workspace / "unrelated working directory"
            caller.mkdir()
            for name in ("pyproject.toml", "scripts/server_preflight.py", "src/shoumen/__init__.py",
                         "src/shoumen/assets/__init__.py", "src/shoumen/assets/asset.py"):
                destination = checkout / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, destination)

            env = dict(os.environ, PYTHONPATH=str(checkout / "src"))
            env.pop("SHOUMEN_T1_URDF", None)
            asset_module = "from shoumen.assets.asset import DEFAULT_URDF; print(DEFAULT_URDF)"
            preflight = [sys.executable, str(checkout / "scripts/server_preflight.py"), "--assets-only"]
            default = checkout / ".cache/assets/primebot-t1-urdf/urdf/T1-V2.urdf"
            custom = workspace / "supplied assets/urdf/T1-V2.urdf"
            for override, expected in ((None, default), ("", default), (str(custom), custom)):
                with self.subTest(override=override):
                    if override is not None:
                        env["SHOUMEN_T1_URDF"] = override
                    imported = subprocess.run([sys.executable, "-c", asset_module], cwd=caller, env=env,
                                              capture_output=True, text=True, check=True)
                    self.assertEqual(Path(imported.stdout.strip()), expected)
                    result = subprocess.run(preflight, cwd=caller, env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(f"T1 URDF missing or not a file at {expected}", result.stderr)

            explicit = workspace / "command line assets/urdf/T1-V2.urdf"
            result = subprocess.run([*preflight, "--urdf", str(explicit)], cwd=caller, env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn(f"T1 URDF missing or not a file at {explicit}", result.stderr)


if __name__ == "__main__":
    unittest.main()
