"""Fourth-order Cartesian Bézier geometry for the goalkeeper."""

import numpy as np

from shoumen.timing import ACTION_STEPS, CONTROL_HZ


MOTION_DURATION = ACTION_STEPS / CONTROL_HZ


def bezier(points, phase) -> tuple[np.ndarray, np.ndarray]:
    """Return position in meters and time derivative in m/s for phase in [0, 1]."""
    control = np.asarray(points, dtype=float)
    if control.shape != (5, 3) or not np.isfinite(control).all():
        raise ValueError("points must be finite with shape (5, 3)")
    raw_phase = np.asarray(phase, dtype=float)
    if not np.isfinite(raw_phase).all():
        raise ValueError("phase must be finite")
    t = np.clip(raw_phase, 0, 1)
    u = 1 - t
    quartic = np.stack((u**4, 4 * t * u**3, 6 * t**2 * u**2, 4 * t**3 * u, t**4), axis=-1)
    cubic = np.stack((u**3, 3 * t * u**2, 3 * t**2 * u, t**3), axis=-1)
    position = quartic @ control
    velocity = (4 / MOTION_DURATION) * (cubic @ np.diff(control, axis=0))
    return position, np.where(((0 <= raw_phase) & (raw_phase <= 1))[..., None], velocity, 0.0)
