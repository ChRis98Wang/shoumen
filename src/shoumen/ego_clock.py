"""Process-wide egocentric camera/decision clock, selected before task registration.

The frozen 50 Hz skills retain their original training clock and fingerprints.
A short preview starts them closer to phase zero, without retiming the motion.
"""

import os

from shoumen.timing import CONTROL_HZ, PLANNER_HZ as BASE_HZ, PREPARATION_STEPS

EGO_TIMING = os.environ.get("SHOUMEN_EGO_TIMING", "standard")
_PROFILES = {
    # Camera Hz, decision Hz, preparation in 50 Hz controls.
    "standard": (BASE_HZ, BASE_HZ, PREPARATION_STEPS),
    "fast10": (BASE_HZ, BASE_HZ, CONTROL_HZ // 10),
    "fast": (25, 25, CONTROL_HZ // 10),
    "reactive": (BASE_HZ, CONTROL_HZ, CONTROL_HZ // 10),
    "reactive200": (BASE_HZ, CONTROL_HZ, PREPARATION_STEPS),
}
if EGO_TIMING not in _PROFILES:
    raise ValueError(f"Unknown SHOUMEN_EGO_TIMING={EGO_TIMING!r}. Choose from {tuple(_PROFILES)}.")
CAMERA_HZ, PLANNER_HZ, PLANNER_PREPARATION_STEPS = _PROFILES[EGO_TIMING]
# Match the 10 Hz training data by preparation length, independently of PPO cadence.
PREDICTOR_TIMING = {"reactive": "fast10", "reactive200": "standard"}.get(EGO_TIMING, EGO_TIMING)
CONTROLS_PER_CAPTURE = CONTROL_HZ // CAMERA_HZ
DECISIONS_PER_CAPTURE, _camera_remainder = divmod(PLANNER_HZ, CAMERA_HZ)
CONTROLS_PER_STEP, _remainder = divmod(CONTROL_HZ, PLANNER_HZ)
if _remainder or _camera_remainder or not 0 < PLANNER_PREPARATION_STEPS <= PREPARATION_STEPS:
    raise ValueError("Invalid Planner cadence or skill preview")
