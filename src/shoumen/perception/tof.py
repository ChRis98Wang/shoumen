"""Map rectified T1 ToF frames to the depth detector's virtual pinhole camera."""

import math
from numbers import Real

import torch

from shoumen.perception.ego_depth import EGO


class RectifiedToF:
    """Use measured (fx, fy, cx, cy) in pixel-centre coordinates, with no lens distortion."""

    def __init__(self, intrinsics, *, device="cpu", radial=False):
        if not isinstance(radial, bool):
            raise ValueError("radial must specify a boolean range convention")
        try:
            fx, fy, cx, cy = intrinsics
            if any(isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v)
                   for v in (fx, fy, cx, cy)):
                raise ValueError
            if not (fx > 0 and fy > 0 and -.5 <= cx < EGO.width - .5 and -.5 <= cy < EGO.height - .5):
                raise ValueError
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Expected finite positive fx, fy and an in-frame principal point cx, cy") from exc

        def lookup(size, focal, centre, nominal_focal, nominal_centre):
            pixel = torch.arange(size, device=device, dtype=torch.float64)
            source = ((pixel - nominal_centre) * (focal / nominal_focal) + centre + .5).floor()
            return source.clamp(0, size - 1).long(), (source >= 0) & (source < size)

        fx0, fy0, cx0, cy0 = EGO.intrinsics
        u, inside_x = lookup(EGO.width, fx, cx, fx0, cx0)
        v, inside_y = lookup(EGO.height, fy, cy, fy0, cy0)
        self.index = (v[:, None] * EGO.width + u).flatten()
        self.inside = inside_y[:, None] & inside_x
        self.cosine = None
        if radial:
            # A range sample belongs to the nearest physical ray, before resampling.
            x = (u.double() - cx) / fx
            y = (v.double() - cy) / fy
            self.cosine = (1 + x.square() + y[:, None].square()).rsqrt().float()

    @torch.no_grad()
    def __call__(self, depth_m):
        """Return axial metres [B,190,288]. Missing and out-of-view samples are zero."""
        if (not isinstance(depth_m, torch.Tensor) or depth_m.dtype != torch.float32
                or depth_m.ndim != 3 or depth_m.shape[1:] != (EGO.height, EGO.width)
                or depth_m.device != self.index.device):
            raise ValueError("Expected [B,190,288] float32 depth in metres on the configured device")
        z = depth_m.flatten(1).index_select(1, self.index).reshape_as(depth_m)
        if self.cosine is not None:
            z = z * self.cosine
        return torch.where(self.inside & (z >= .25) & (z <= 6.), z, 0.)
