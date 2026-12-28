"""Load a frozen three-Actor T1 replay on CPU with PyTorch and NumPy alone."""

from hashlib import sha256
from pathlib import Path
import re

import torch
from torch import nn

from shoumen.assets.t1_joints import LEG_JOINTS
from shoumen.learning.goal_curve import CURVE_PROFILE
from shoumen.learning.front_pair import GAP_OBS_DIM
from shoumen.learning.motion import SKILL_NAMES
from shoumen.low_level_replay import KeeperReplay
from shoumen.timing import CONTROL_HZ, PHYSICS_HZ


SKILLS = SKILL_NAMES[1:]


def replay_identity():
    """Bind weights to the exact sensor layout, FK, command decoder and target logic."""
    digest = sha256()
    for file in ("keeper_export.py", "low_level_replay.py", "assets/t1_joints.py", "learning/observations.py",
                 "learning/front_pair.py", "learning/goal_curve.py", "learning/imitation.py", "learning/motion.py",
                 "perception/relative_memory.py", "soccer/shooting.py", "timing.py"):
        digest.update(sha256((Path(__file__).parent / file).read_bytes()).digest())
    return dict(format="T1-keeper-replay-v1", curve_profile=CURVE_PROFILE, control_hz=CONTROL_HZ, physics_hz=PHYSICS_HZ,
                observation_dim=GAP_OBS_DIM, joints=LEG_JOINTS, skills=SKILLS, io_sha256=digest.hexdigest())


def _actor():
    # Same state keys as play_skills.load_skill_actors, with no training imports.
    return nn.Sequential(
        nn.Sequential(nn.Linear(GAP_OBS_DIM, 512), nn.ELU(), nn.Linear(512, 256),
                      nn.ELU(), nn.Linear(256, 128), nn.ELU()),
        nn.Linear(128, len(LEG_JOINTS)), nn.Tanh(),
    ).eval().requires_grad_(False)


def restore_actors(payload, *, low_level_sha256=None):
    if not isinstance(payload, dict) or set(payload) != {"identity", "low_level_sha256", "actors"}:
        raise ValueError("Expected an inference-only Keeper package")
    if payload["identity"] != replay_identity():
        raise ValueError("Incompatible Keeper replay interface")
    hashes, states = payload["low_level_sha256"], payload["actors"]
    if (not isinstance(hashes, dict) or set(hashes) != set(SKILLS)
            or any(not isinstance(h, str) or not re.fullmatch("[a-f0-9]{64}", h) for h in hashes.values())
            or (low_level_sha256 is not None and hashes != low_level_sha256)):
        raise ValueError("Keeper checkpoint fingerprints do not match")
    if not isinstance(states, dict) or set(states) != set(SKILLS):
        raise ValueError("Expected all three Keeper Actors")
    actors = []
    for name in SKILLS:
        actor = _actor()
        expected, saved = actor.state_dict(), states[name]
        if not isinstance(saved, dict) or set(saved) != set(expected):
            raise ValueError(f"Invalid {name} Actor state")
        for key, value in saved.items():
            if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                    or value.shape != expected[key].shape or not value.isfinite().all()):
                raise ValueError(f"Invalid {name} Actor parameter {key}")
        actor.load_state_dict(saved, strict=True)
        actors.append(actor)
    return actors


def load_replay(path, *, low_level_sha256=None):
    """Optionally check the Planner's low_level_sha256 map before offline replay."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return KeeperReplay(restore_actors(payload, low_level_sha256=low_level_sha256))
