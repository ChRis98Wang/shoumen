"""T1-V2 encoder order and nominal radians, shared without a physics backend."""

LEGS = ("FL", "FR", "RL", "RR")
LEG_JOINTS = tuple(f"{leg}_{joint}_Joint" for leg in LEGS for joint in ("HIP_ROLL", "HIP_PITCH", "KNEE"))
STANDING = (0.0, 0.58, -1.25) * 2 + (0.0, 0.84, -1.66) * 2
