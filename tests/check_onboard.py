"""CPU replay of archived ToF and body samples without loading any simulation library."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shoumen.assets.t1_joints import STANDING
from shoumen.onboard import EgocentricPlanner
from shoumen.perception.ego_depth import EGO
from shoumen.perception.head_camera import CameraMount
from shoumen.ego_clock import CONTROLS_PER_CAPTURE, CONTROLS_PER_STEP, PREDICTOR_TIMING
from shoumen.timing import CONTROL_HZ


@torch.inference_mode()
def replay(checkpoint, calibration, recording, encoded=None):
    planner = EgocentricPlanner(checkpoint, mount=CameraMount.from_json(calibration),
                               intrinsics=EGO.intrinsics, radial=False)
    raw = torch.load(recording, map_location="cpu", weights_only=True)
    if raw.get("ego_timing", "standard") != PREDICTOR_TIMING:
        raise ValueError("The recording and predictor need the same timing profile")
    # Only the camera frames and synchronized body samples are retained.
    depth, body, arrived, delays = (raw[k] for k in ("depth", "body", "received", "delay"))
    del raw
    stance = torch.tensor(STANDING)
    q, tilt = body[..., 3:15] + stance, body[..., :2]
    dq, gyro = body[..., 15:27] * 10, body[..., 27:30] * 5
    frames, lanes = depth.shape[:2]
    valid = commits = decisions = 0
    # The optional archived GRU windows are used solely to verify timing and features.
    reference = None
    if encoded is not None:
        archive = torch.load(encoded, map_location="cpu", weights_only=True)
        if archive.get("ego_timing", "standard") != PREDICTOR_TIMING:
            raise ValueError("The encoded archive and predictor need the same timing profile")
        reference = archive["x"]
    windows = []
    for lane in range(lanes):
        planner.reset(0., q=q[0, lane], tilt=tilt[0, lane])
        next_image = 0
        locked = False
        for tick in range(1, frames * CONTROLS_PER_CAPTURE + 1):
            now = tick / CONTROL_HZ
            while next_image < frames and next_image / EGO.hz + float(delays[lane]) <= now + 1e-8:
                i = next_image
                next_image += 1
                image = depth[i, lane].float() if arrived[i, lane] else None
                planner.push_depth(i/EGO.hz, i/EGO.hz + float(delays[lane]), depth_m=image,
                                   q=q[i, lane], tilt=tilt[i, lane], dq=dq[i, lane], gyro=gyro[i, lane])
            # No 50 Hz controller trace was archived. Hold the latest body reading
            # and use a stance command to exercise the interface, never score skills.
            j = min(tick // CONTROLS_PER_CAPTURE, frames - 1)
            action = planner.control(now, q=q[j, lane], tilt=tilt[j, lane], target=stance)
            if action is None:
                continue
            decisions += 1
            # Archived inputs follow the exposure clock, even for 50 Hz decisions.
            if (reference is not None and tick % CONTROLS_PER_CAPTURE == 0
                    and 2 <= tick // CONTROLS_PER_CAPTURE < frames):
                windows.append(planner._track.slots(now)[0])
            obs = planner.last_observation
            assert obs.shape == (205,) and action.shape == (14,)
            assert not obs[:186].reshape(6, 31)[:, 18].any()
            ready = bool(obs[158])
            valid += int(ready)
            if action[0] != 0:
                assert ready and not locked
                locked = True
                commits += 1
            else:
                assert not action[1:].any()
    assert decisions == frames * lanes * CONTROLS_PER_CAPTURE // CONTROLS_PER_STEP and valid > 0
    assert not set(sys.modules).intersection({"isaaclab", "isaaclab_tasks", "newton", "gymnasium", "warp"})
    comparison = None
    if reference is not None:
        actual = torch.stack(windows).reshape(lanes, frames-2, 4, 52)
        # GPU archive vs CPU replay may choose a neighbouring CNN cell.
        torch.testing.assert_close(actual[..., 3:36], reference[..., 3:36], rtol=0., atol=1e-6)
        observed, ready = planner._track.predictor(actual.flatten(0, 1))
        expected, allowed = planner._track.predictor(reference.flatten(0, 1))
        assert torch.equal(ready, allowed)
        delta_mm = (observed - expected).norm(dim=-1)[ready] * 1000
        comparison = dict(windows=len(ready), valid=int(ready.sum()), gate_differences=int((ready != allowed).sum()),
                          max_body_delta=float((actual[..., 3:36] - reference[..., 3:36]).abs().max()),
                          descriptor_mismatch_windows=int(((actual[..., 36:] - reference[..., 36:]).abs()
                                                           .amax((-1, -2)) > .01).sum()),
                          prediction_p99_mm=float(delta_mm.quantile(.99)), prediction_max_mm=float(delta_mm.max()))
    return dict(shots=lanes, recorded_frames=frames * lanes, received=int(arrived.sum()),
                decisions=decisions, valid_forecasts=valid, commits=commits, archived_input_check=comparison,
                controller_history="held sensor samples and stance targets", device="cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--calibration", type=Path, default=Path("runs/calibration/head_camera.json"))
    parser.add_argument("--recording", required=True, type=Path)
    parser.add_argument("--encoded", type=Path, help="Optional archived 4x52 training inputs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(replay(args.checkpoint, args.calibration, args.recording, args.encoded)))
