"""Shared T1 simulation and low-level skill clock. Steps count policy actions."""

PHYSICS_HZ = 500
CONTROL_HZ = 50
PLANNER_HZ = 10
CONTROLS_PER_STEP, _planner_remainder = divmod(CONTROL_HZ, PLANNER_HZ)
if _planner_remainder:
    raise ValueError("T1 planning must span an integer number of controls")
PHYSICS_STEPS_PER_CONTROL, _remainder = divmod(PHYSICS_HZ, CONTROL_HZ)
if _remainder:
    raise ValueError("T1 control must span an integer number of physics steps")

SETTLING_TICKS = PHYSICS_HZ // 2
PREPARATION_STEPS = CONTROL_HZ // 5
WAIT_MIN_STEPS = PREPARATION_STEPS
WAIT_MAX_STEPS = CONTROL_HZ
ACTION_STEPS = CONTROL_HZ // 2
ACTIVE_STEPS = ACTION_STEPS
EPISODE_STEPS = 10 * CONTROL_HZ

# One-based interception windows for stand, sidestep, dive and jump.
KEY_STEPS = (0, 13, 15, 12)
