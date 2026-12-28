"""Make a local, inference-only T1 release without Kit, low-level actors or motor drivers."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shoumen.ego_clock import EGO_TIMING, PREDICTOR_TIMING
from shoumen.learning.goal_curve import CURVE_PROFILE
from shoumen.onboard import ACTOR_FORMAT, _load_actor
from shoumen.perception.relative_track import RelativeTrack


def _serialize(payload):
    stream = BytesIO()
    torch.save(payload, stream)
    return stream.getvalue()


def _inference_pair(saved, track, actor):
    """Export the validated modules; no training buffers or optimizer state."""
    original = saved["identity"]
    identity = {key: original[key] for key in (
        "vision_mode", "planner_reward", "legacy_baseline", "observation_protocol", "action_protocol",
        "obs_dim", "action_dim", "continuous_action_dim", "planner_hz", "control_hz", "physics_hz", "activation",
        "predictor_shape", "forecast_steps", "predictor_protocol", "calibration_sha256", "fused_sensors",
        "gap_command_m", "skills",
    )}
    if "curve_profile" in original:
        identity["curve_profile"] = original["curve_profile"]
    if "low_level_sha256" in original:
        identity["low_level_sha256"] = original["low_level_sha256"]
    identity["catch"] = {"preparation_steps": original["catch"]["preparation_steps"]}
    # RelativeTrack registers the CNN as a child of the GRU for freeze checks.
    # At load time it expects the two models in separate state dictionaries.
    gru = {k: v for k, v in track.predictor.state_dict().items() if not k.startswith("image_encoder.")}
    cnn = track.detector.model
    metadata = dict(ego_timing=PREDICTOR_TIMING, people=track.people_trained,
                    walking_people=track.walking_people_trained)
    predictor = _serialize(dict(
        **metadata,
        model=gru, variant="gru", forecast_steps=identity["forecast_steps"],
        calibration_sha256=track.calibration_sha256, protocol=track.protocol, layout=identity["fused_sensors"],
        detector=dict(**metadata, protocol=cnn.protocol, model=cnn.state_dict(), threshold=track.detector.threshold,
                      calibration_sha256=track.calibration_sha256),
    ))
    source = original.get("source_predictor_sha256") if saved["format"] == ACTOR_FORMAT else None
    identity["source_predictor_sha256"] = source or track.sha256
    identity["predictor_sha256"] = sha256(predictor).hexdigest()
    planner = _serialize(dict(format=ACTOR_FORMAT, identity=identity, updates=saved["updates"],
                              policy=actor.state_dict()))
    return {"predictor.pt": predictor, "latest.pt": planner}


def pack(checkpoint, output):
    predictor = checkpoint.with_name("predictor.pt")
    track = RelativeTrack(1, "cpu", predictor)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor = _load_actor(saved, track, "cpu")
    if sha256(predictor.read_bytes()).hexdigest() != track.sha256:
        raise ValueError("Predictor changed during export")
    # Only ship modules imported by the standalone inference path.
    files = {"README.md": (ROOT / "docs/ONBOARD.md").read_bytes(),
             "LICENSE": (ROOT / "LICENSE").read_bytes(),
             **_inference_pair(saved, track, actor)}
    if EGO_TIMING != "standard":
        files["README.md"] = (f"本包在导入 shoumen 前需设置 `export SHOUMEN_EGO_TIMING={EGO_TIMING}`。\n\n".encode()
                              + files["README.md"])
    if CURVE_PROFILE != "legacy":
        files["README.md"] = (f"导入前请设置 `export SHOUMEN_KEEPER_CURVE={CURVE_PROFILE}`。\n\n".encode()
                              + files["README.md"])
    modules = {
        "": ("onboard", "ego_clock", "timing", "keeper_export", "low_level_replay"),
        "assets": ("t1_joints",),
        "learning": ("bezier", "front_pair", "goal_curve", "imitation", "motion", "observations"),
        "soccer": ("shooting",),
        "perception": ("d435i", "depth_cnn", "ego_depth", "ego_fusion", "head_camera", "relative_memory",
                       "relative_track", "tof"),
    }
    for folder, names in modules.items():
        for name in ("__init__", *names):
            path = Path("shoumen") / folder / f"{name}.py"
            files[path.as_posix()] = (ROOT / "src" / path).read_bytes()
    files["SHA256SUMS"] = "".join(f"{sha256(data).hexdigest()}  {name}\n"
                                  for name, data in sorted(files.items())).encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            archive.writestr(name, data)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    pack(args.checkpoint, args.output)
