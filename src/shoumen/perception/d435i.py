"""RealSense D435i simulation profile with color aligned to rectified depth.

The nominal pinhole uses the depth field of view in the D400 datasheet
(337029-017, Table 3-49). Table 4-2 lists the 848 × 480 at 30 FPS depth mode.
https://www.realsenseai.com/wp-content/uploads/2025/09/Intel-RealSense-D400-Series-Datasheet-October-2025.pdf

Pixels use the RealSense SDK convention, with (0, 0) at the center of the
top-left pixel. The optical frame has X right, Y down, and Z forward.
https://dev.realsenseai.com/docs/projection-in-realsense-sdk-2-0/
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math
from numbers import Real
from typing import ClassVar


@dataclass(frozen=True, slots=True)
class D435iProfile:
    """Rectified depth intrinsics and the nominal native color field of view."""

    width: ClassVar[int] = 848
    height: ClassVar[int] = 480
    fps: ClassVar[int] = 30
    color_hfov_deg: ClassVar[float] = 69.0
    color_vfov_deg: ClassVar[float] = 42.0

    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self) -> None:
        for name in ("fx", "fy", "cx", "cy"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite number")
            try:
                value = float(value)
            except OverflowError as exc:
                raise ValueError(f"{name} must be a finite number") from exc
            if not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
            object.__setattr__(self, name, value)

        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("fx and fy must be positive")
        if not (-0.5 <= self.cx < self.width - 0.5 and -0.5 <= self.cy < self.height - 0.5):
            raise ValueError("cx and cy must lie within the depth image")

    @property
    def intrinsics(self) -> tuple[tuple[float, float, float], ...]:
        """The rectified pinhole matrix K in RealSense pixel coordinates."""
        return ((self.fx, 0.0, self.cx), (0.0, self.fy, self.cy), (0.0, 0.0, 1.0))


D435I_PROFILE = D435iProfile(
    fx=D435iProfile.width / (2 * math.tan(math.radians(87.0 / 2))),
    fy=D435iProfile.height / (2 * math.tan(math.radians(58.0 / 2))),
    cx=(D435iProfile.width - 1) / 2,
    cy=(D435iProfile.height - 1) / 2,
)


def d435i_profile(*, intrinsics: Sequence[float] | None = None) -> D435iProfile:
    """Use the nominal simulation estimate or supply per-device depth calibration.

    Supply (fx, fy, cx, cy) from the device's 848 × 480 rectified depth stream
    (for example, fx, fy, ppx and ppy from the SDK's get_intrinsics()).
    """
    if intrinsics is None:
        return D435I_PROFILE
    try:
        fx, fy, cx, cy = intrinsics
    except (TypeError, ValueError) as exc:
        raise ValueError("intrinsics must contain fx, fy, cx and cy") from exc
    return D435iProfile(fx, fy, cx, cy)
