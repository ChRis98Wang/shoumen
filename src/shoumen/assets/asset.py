"""Location of the externally supplied Primebot T1 V2 model and meshes."""

import os
from pathlib import Path


def _default_asset_root():
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "scripts").is_dir():
            return parent
    return Path.cwd()


DEFAULT_URDF = Path(
    os.environ.get("SHOUMEN_T1_URDF")
    or _default_asset_root() / ".cache/assets/primebot-t1-urdf/urdf/T1-V2.urdf"
).expanduser()
