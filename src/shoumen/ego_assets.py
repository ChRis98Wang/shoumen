"""Validate the frozen inputs of the 32×32 egocentric Planner on CPU."""

from argparse import ArgumentParser
from hashlib import file_digest
import json
from pathlib import Path
from pickle import UnpicklingError
from xml.etree import ElementTree as ET
from zipfile import BadZipFile


DEFAULT_LOW_LEVEL = Path("runs/50-recovery-realign/milestones/update_0030000")
DEFAULT_PREDICTOR = Path("private/ego-50hz/predictor.pt")
DEFAULT_CALIBRATION = Path("private/ego-50hz/head_camera.json")
SKILLS = ("sidestep", "dive", "jump")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check_robot() -> dict:
    from shoumen.assets.asset import DEFAULT_URDF
    from shoumen.assets.t1_joints import LEG_JOINTS, LEGS

    try:
        path = DEFAULT_URDF.resolve(strict=True)
        tree = ET.parse(path).getroot()
        links = {link.get("name") for link in tree.findall("link")}
        joints = {joint.get("name") for joint in tree.findall("joint") if joint.get("type") != "fixed"}
        feet = {f"{leg}_FOOT_Link" for leg in LEGS}
        if tree.tag != "robot" or not {"BASELINK", *feet} <= links:
            raise ValueError("expected the T1-V2 BASELINK and four foot links")
        if joints != {*LEG_JOINTS, "RL_FOOT_Joint", "RR_FOOT_Joint"}:
            raise ValueError("expected the T1-V2 leg and wheel joints")
        meshes = {mesh.attrib["filename"] for mesh in tree.findall(".//mesh")}
        if not meshes:
            raise ValueError("expected the T1-V2 geometry meshes")
        for name in sorted(meshes):
            with (path.parent / name).open("rb") as stream:
                if not stream.read(1):
                    raise ValueError(f"empty mesh {name}")
        return {"urdf_sha256": _digest(path), "meshes": len(meshes)}
    except (OSError, ET.ParseError, KeyError, ValueError) as exc:
        raise ValueError(f"T1-V2 URDF or meshes at {DEFAULT_URDF}: {exc}. See docs/EGO_PLANNER.md") from exc


def check_skills(directory: Path) -> dict:
    import torch

    from shoumen.learning.imitation import KEEPER_V1
    from shoumen.learning.reward_profiles import FIFTY_HZ
    from shoumen.play_skills import load_skill_actors

    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("skills"), dict):
            raise ValueError("manifest.json must contain a skills object")
        if (manifest.get("reward_profile") != FIFTY_HZ or manifest.get("imitation_mode") != KEEPER_V1):
            raise ValueError("the Ego Planner runner requires 50hz with keeper_v1")
        if set(manifest["skills"]) != set(SKILLS):
            raise ValueError("manifest.json must list sidestep, dive and jump")
        for name, entry in manifest["skills"].items():
            if (not isinstance(entry, dict) or entry.get("checkpoint") != f"{name}.pt"
                    or any(type(entry.get(key)) is not int or entry[key] < 0
                           for key in ("updates", "sample_steps", "seed"))):
                raise ValueError(f"manifest.json has an invalid checkpoint or training counters for {name}")
        updates = {entry["updates"] for entry in manifest["skills"].values()}
        if (type(manifest.get("updates")) is not int or manifest["updates"] != min(updates)
                or len(updates) != 1 or manifest.get("all_skills_at_update") is not True):
            raise ValueError("manifest.json has an inconsistent milestone update")
        with torch.random.fork_rng(devices=[]):
            _, actors, metadata = load_skill_actors(directory, fingerprint=True)
        if any(info["obs_dim"] != 438 for info in metadata.values()):
            raise ValueError("expected three 438-input 50hz Keeper skills for catch_v2")
        if any(not torch.isfinite(parameter).all() for actor in actors for parameter in actor.parameters()):
            raise ValueError("low-level actor weights must be finite")
        fields = ("sha256", "updates", "sample_steps", "seed", "obs_dim", "reward_profile", "imitation_mode")
        return {name: {key: info[key] for key in (*fields, "curve_profile", "curve_parent_sha256") if key in info}
                for name, info in metadata.items()}
    except (OSError, AttributeError, KeyError, TypeError, RuntimeError, UnpicklingError, EOFError, BadZipFile,
            ValueError) as exc:
        raise ValueError(f"Frozen low-level milestone at {directory}: {exc}. Supply its manifest and all three checkpoints") from exc


def _check_predictor(predictor: Path, calibration: Path) -> dict:
    from shoumen.perception.ego_fusion import FORECAST_STEPS
    from shoumen.perception.head_camera import CameraMount
    from shoumen.perception.relative_track import RelativeTrack

    try:
        CameraMount.from_json(calibration)
        calibration_sha256 = _digest(calibration)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Head-camera JSON at {calibration}: {exc}") from exc
    try:
        track = RelativeTrack(1, "cpu", predictor)
        if not track.pooled:
            raise ValueError("expected a relative-grip-cnn-v4 GRU with the 32×32 depth CNN")
        if track.calibration_sha256 != calibration_sha256:
            raise ValueError("SHA-256 differs from the head-camera JSON; use the original paired calibration bytes")
        return {**track.walker_metadata, "sha256": track.sha256, "protocol": track.protocol, "input_dim": track.input_dim,
                "people_trained": track.people_trained, "walking_people_trained": track.walking_people_trained,
                "forecast_steps": list(FORECAST_STEPS), "calibration_sha256": calibration_sha256}
    except (OSError, AttributeError, KeyError, TypeError, RuntimeError, UnpicklingError, EOFError, BadZipFile,
            ValueError) as exc:
        raise ValueError(f"Frozen predictor at {predictor}: {exc}") from exc


def check_training_sensor(predictor, *, walking, curve_profile):
    """Keep archived sensors for replay, require matched training in the people presets."""
    if not predictor["people_trained"]:
        raise ValueError("Run prepare --people for the selected clock before using this training profile")
    if walking:
        if not predictor["walking_people_trained"]:
            raise ValueError("Run prepare --walking-people for both the CNN and the GRU")
        if curve_profile == "goal180":
            from shoumen.perception.depth_cnn import walker_metadata

            walker_metadata(predictor)


def check_assets(low_level_dir: Path, predictor: Path, calibration: Path) -> dict:
    """Return a JSON-serializable asset report or raise ValueError on invalid assets."""
    return {
        "low_level": check_skills(low_level_dir),
        "predictor": _check_predictor(predictor, calibration),
        "robot": check_robot(),
    }


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--low-level-dir", type=Path, default=DEFAULT_LOW_LEVEL)
    parser.add_argument("--predictor", type=Path, default=DEFAULT_PREDICTOR)
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    args = parser.parse_args()
    try:
        report = check_assets(args.low_level_dir, args.predictor, args.calibration)
    except (ValueError, ImportError) as exc:
        parser.exit(1, f"Ego Planner asset preflight failed: {exc}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
