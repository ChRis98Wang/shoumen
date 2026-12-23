"""CPU preflight must exercise the lazy Lab 3.1 articulation import before launch."""

import os
import shlex
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from shoumen import lab_runtime as runtime


class Lab31Imports(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, SHOUMEN_EGO_LAB="3.1"))
        self.enterContext(patch.object(runtime, "current_lab", return_value="3.1"))
        versions = {"newton": "1.9.0", "warp-lang": "1.20.1", "physx-usd-schemas": "installed",
                    "mujoco": "4.1.0", "mujoco-core": "4.1.0"}
        self.enterContext(patch.object(runtime, "_installed", side_effect=versions.get))
        self.enterContext(patch.dict(sys.modules, {
            "isaaclab.utils.version": SimpleNamespace(standalone_importers_available=lambda: True)
        }))
        self.load = self.enterContext(patch.object(runtime, "import_module"))

    def test_missing_specs_despite_installed_metadata(self):
        def broken(name):
            self.assertEqual(name, "mujoco._specs")
            try:
                raise ModuleNotFoundError("No module named 'mujoco._specs'", name=name)
            except ModuleNotFoundError as exc:
                raise ImportError("MuJoCo core bindings missing") from exc

        self.load.side_effect = broken
        python = "/path to Lab/.venv/bin/python"
        with patch.object(sys, "executable", python), self.assertRaisesRegex(RuntimeError, "mujoco._specs") as caught:
            runtime.runtime_info()
        self.assertEqual(shlex.split(str(caught.exception).splitlines()[-1]), [
            "uv", "pip", "install", "--python", python, "--reinstall", "--no-deps",
            "mujoco==4.1.0", "mujoco-core==4.1.0", "mujoco-studio==4.1.0",
        ])

    def test_resolve_class_not_just_lazy_package(self):
        self.load.side_effect = [object(), SimpleNamespace()]
        with self.assertRaisesRegex(AttributeError, "Articulation"):
            runtime.runtime_info()
        self.load.side_effect = [object(), SimpleNamespace(Articulation=object)]
        info = runtime.runtime_info()
        self.assertEqual(info["mujoco_core"], "4.1.0")
        self.assertEqual(info["solver"], "xpbd")
        self.load.assert_called_with("isaaclab_newton.assets.articulation")

    def test_other_import_errors_are_not_misdiagnosed(self):
        self.load.side_effect = ModuleNotFoundError("No module named 'numpy'", name="numpy")
        with self.assertRaisesRegex(ModuleNotFoundError, "numpy"):
            runtime.runtime_info()

    def test_legacy_kit_never_imports_lab31_bridge(self):
        with patch.dict(os.environ, SHOUMEN_EGO_LAB="3.0"), patch.object(runtime, "current_lab", return_value="3.0"), \
                patch.object(runtime, "_installed", return_value="6.2.0.0"):
            self.assertEqual(runtime.runtime_info()["runtime"], "kit")
        self.load.assert_not_called()
