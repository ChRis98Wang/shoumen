"""Process-wide egocentric camera/decision clock, selected before task registration.

The frozen 50 Hz skills retain their original training clock and fingerprints.
A short preview starts them closer to phase zero, without retiming the motion.
"""

import os

from shoumen.timing import CONTROL_HZ, PLANNER_HZ as BASE_HZ, PREPARATION_STEPS

EGO_TIMING = os.environ.get("SHOUMEN_EGO_TIMING", "standard")
_PROFILES = {
    "standard": (BASE_HZ, PREPARATION_STEPS),
    "fast10": (BASE_HZ, CONTROL_HZ // 10),
    "fast": (25, CONTROL_HZ // 10),
}
if EGO_TIMING not in _PROFILES:
    raise ValueError(f"Unknown SHOUMEN_EGO_TIMING={EGO_TIMING!r}. Choose from {tuple(_PROFILES)}.")
PLANNER_HZ, PLANNER_PREPARATION_STEPS = _PROFILES[EGO_TIMING]
CONTROLS_PER_STEP, _remainder = divmod(CONTROL_HZ, PLANNER_HZ)
if _remainder or not 0 < PLANNER_PREPARATION_STEPS <= PREPARATION_STEPS:
    raise ValueError("Invalid Planner cadence or skill preview")
