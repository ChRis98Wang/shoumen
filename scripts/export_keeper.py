"""Export three frozen 50 Hz Keeper Actors for CPU shadow replay."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __package__:
    from .evaluate_milestone import asset_identity, milestone_hashes, validate_milestone
else:
    from evaluate_milestone import asset_identity, milestone_hashes, validate_milestone

from shoumen.assets.asset import DEFAULT_URDF
from shoumen.assets.t1_joints import LEG_JOINTS
from shoumen.keeper_export import SKILLS, replay_identity, restore_actors
from shoumen.learning.front_pair import GAP_OBS_DIM
from shoumen.learning.goal_curve import CURVE_PROFILE
from shoumen.learning.motion import LEG_POSITION_LIMITS
from shoumen.play_skills import load_skill_actors


@torch.inference_mode()
def export(checkpoint_dir, output, urdf=DEFAULT_URDF):
    """Export only after validating the same snapshot and Actors as native evaluation."""
    hashes = milestone_hashes(checkpoint_dir)
    validate_milestone(checkpoint_dir, asset_identity(urdf))
    limits = {j.get("name"): j.find("limit") for j in ET.parse(urdf).findall("joint")}
    for name, (lower, upper) in zip(LEG_JOINTS, LEG_POSITION_LIMITS, strict=True):
        bound = limits.get(name)
        if bound is None or float(bound.get("lower")) != lower or float(bound.get("upper")) != upper:
            raise ValueError(f"Keeper replay and URDF joint limits differ for {name}")
    _, actors, meta = load_skill_actors(checkpoint_dir, fingerprint=True)
    if any(info.get("curve_profile", "legacy") != CURVE_PROFILE for info in meta.values()):
        raise ValueError("Export requires three skills trained on the selected Keeper curves")
    source = {name: hashes[f"{name}.pt"] for name in SKILLS}
    if milestone_hashes(checkpoint_dir) != hashes or any(meta[n]["sha256"] != source[n] for n in SKILLS):
        raise ValueError("Milestone changed during export")
    states = {name: actor.cpu().state_dict() for name, actor in zip(SKILLS, actors, strict=True)}
    stream = BytesIO()
    torch.save(dict(identity=replay_identity(), low_level_sha256=source, actors=states), stream)
    stream.seek(0)
    restored = restore_actors(torch.load(stream, map_location="cpu", weights_only=True))
    samples = torch.linspace(-1., 1., 3 * GAP_OBS_DIM).reshape(3, GAP_OBS_DIM)
    for src, dst in zip(actors, restored, strict=True):
        torch.testing.assert_close(src(samples), dst(samples), rtol=0, atol=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        handle.write(stream.getbuffer())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True, type=Path, help="Frozen directory containing manifest.json")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--output", required=True, type=Path, help="New CPU replay .pt file")
    args = parser.parse_args()
    torch.set_num_threads(1)
    export(args.checkpoint_dir, args.output, args.urdf)
    print(args.output)
