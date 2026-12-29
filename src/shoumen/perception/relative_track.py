"""Causal camera slots and a frozen relative forecast for catch_v2."""

from hashlib import sha256
from io import BytesIO
from math import ceil
from pathlib import Path

import torch
from torch.nn.functional import one_hot

from shoumen.ego_clock import CAMERA_HZ, PLANNER_HZ, PREDICTOR_TIMING
from shoumen.perception.ego_depth import EGO
from shoumen.learning.front_pair import append_gap_observation
from shoumen.learning.observations import planner_observation
from shoumen.perception.depth_cnn import CHANNELS, CNN_PROTOCOL, POOL32_PROTOCOL, load_detector, walker_metadata
from shoumen.perception.ego_fusion import (
    FORECAST_STEPS, FUSED_DIM, FUSED_PROTOCOL, RAW_DIM, ProprioGRU, fused_history, fusion_layout,
)
from shoumen.perception.relative_memory import (
    RelativePredictor, front_toes, history, latest_pair, physical_forecast,
)


PROTOCOL = "relative-grip-preview-v2"


class RelativeTrack:
    """Keep four delivered exposures plus all captures in flight."""

    def __init__(self, count, device, predictor_path):
        raw = Path(predictor_path).read_bytes()
        self.sha256 = sha256(raw).hexdigest()
        pt = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
        self.protocol = pt.get("protocol")
        self.cnn = self.protocol == CNN_PROTOCOL
        self.fused = self.cnn or self.protocol == FUSED_PROTOCOL
        if (pt.get("variant") != "gru" or tuple(pt.get("forecast_steps", ())) != FORECAST_STEPS
                or self.protocol not in (PROTOCOL, FUSED_PROTOCOL, CNN_PROTOCOL)):
            raise ValueError(f"Use a versioned relative GRU trained for {FORECAST_STEPS} controls at 50 Hz")
        detector = pt.get("detector") or {}
        self.people_trained = pt.get("people") is True and detector.get("people") is True
        self.walking_people_trained = (self.people_trained and pt.get("walking_people") is True
                                       and detector.get("walking_people") is True)
        # Historical predictors remain replayable, but a new training recipe
        # must agree across the CNN and GRU, including the actual shot opening.
        self.walker_metadata = {}
        if "walker_supervision" in pt or "walker_supervision" in detector:
            if not self.walking_people_trained:
                raise ValueError("Walker supervision requires walking people in both CNN and GRU")
            self.walker_metadata = walker_metadata(pt, detector)
        if (pt.get("ego_timing", "standard") != PREDICTOR_TIMING
                or (self.cnn and detector.get("ego_timing", "standard") != PREDICTOR_TIMING)):
            raise ValueError(f"Expected CNN and GRU trained with SHOUMEN_EGO_TIMING={PREDICTOR_TIMING}")
        self.pooled = self.cnn and (pt.get("detector") or {}).get("protocol") == POOL32_PROTOCOL
        if self.fused and pt.get("layout") != fusion_layout(cnn=self.cnn, pooled=self.pooled):
            raise ValueError("Unexpected synchronized GRU feature layout")
        self.input_dim = (FUSED_DIM if self.fused else 8) + (CHANNELS if self.cnn else 0)
        self.calibration_sha256 = pt.get("calibration_sha256") if self.fused else None
        if self.fused and not self.calibration_sha256:
            raise ValueError("A fused GRU must identify its training calibration")
        with torch.random.fork_rng(devices=[]):
            model = ProprioGRU(cnn=self.cnn) if self.fused else RelativePredictor("gru", forecast_steps=FORECAST_STEPS)
        model.load_state_dict(pt["model"], strict=True)
        if not all(torch.isfinite(v).all() for v in model.parameters()):
            raise ValueError("Nonfinite relative GRU weights")
        self.predictor = model.eval().requires_grad_(False).to(device)
        if self.cnn:
            self.detector = load_detector(pt.get("detector", {}), device, self.calibration_sha256)
            # Include the actual image encoder in the frozen-parameter and buffer checks.
            self.predictor.add_module("image_encoder", self.detector.model)
        raw_dim = (RAW_DIM if self.fused else 6) + (CHANNELS if self.cnn else 0)
        capacity = 4 + ceil(max(EGO.delay_s) * EGO.hz)
        self.samples = torch.zeros(count, capacity, raw_dim, device=device)
        self.visible = torch.zeros(count, capacity, device=device, dtype=torch.bool)
        self.stamp = torch.full((count, capacity), -torch.inf, dtype=torch.float64, device=device)
        self.ready = torch.full_like(self.stamp, torch.inf)
        self.last_read = self.stamp[:, 0].clone()
        # Diagnostic read() calls must never consume a GRU update before the
        # actor builds its observation. Keep the two timestamps independent.
        if PLANNER_HZ > CAMERA_HZ:
            self._encoded_stamp = self.last_read.clone()
            self._residual = self.samples.new_zeros(count, len(FORECAST_STEPS), 3)
        self._slots = torch.arange(-3, 1, device=device)
        self._cache = None

    def reset(self, ids):
        self.samples[ids] = 0
        self.visible[ids] = False
        self.stamp[ids] = -torch.inf
        self.ready[ids] = torch.inf
        self.last_read[ids] = -torch.inf
        if PLANNER_HZ > CAMERA_HZ:
            self._encoded_stamp[ids] = -torch.inf
            self._residual[ids] = 0.
        self._cache = None

    @torch.no_grad()
    def capture(self, samples, valid, now, delay_s, ids=None):
        rows = slice(None) if ids is None else ids
        stamp = self.stamp[rows]
        newer = now > stamp[:, -1] + 1e-7
        for buffer, value in (
            (self.stamp, torch.full_like(stamp[:, -1], now)),
            (self.ready, delay_s[rows] + now),
            (self.visible, valid & samples.isfinite().all(-1)),
            (self.samples, samples),
        ):
            block = buffer[rows]
            shifted = torch.cat((block[:, 1:], value[:, None]), 1)
            mask = newer.reshape((-1,) + (1,) * (block.ndim - 1))
            buffer[rows] = torch.where(mask, shifted, block)
        self._cache = None

    @torch.no_grad()
    def read(self, now, ids=None):
        rows = slice(None) if ids is None else ids
        stamp, index = self.stamp[rows].masked_fill(self.ready[rows] > now + 1e-8, -torch.inf).max(1)
        fresh = (stamp > self.last_read[rows]) & self.visible[rows].gather(1, index[:, None]).squeeze(1)
        self.last_read[rows] = torch.maximum(self.last_read[rows], stamp)
        point = self.samples[rows, :, :3].gather(1, index[:, None, None].expand(-1, 1, 3)).squeeze(1)
        return torch.where(fresh[:, None], point, 0.), fresh

    def slots(self, now):
        return self._window(now)[0]

    def _window(self, now):
        stamp, index = self.stamp.masked_fill(self.ready > now + 1e-8, -torch.inf).max(1)
        ids = (index[:, None] + self._slots).clamp_min(0)
        stamps = self.stamp.gather(1, ids)
        samples = self.samples.gather(1, ids[..., None].expand(-1, -1, self.samples.shape[-1]))
        delivered = self.ready.gather(1, ids) <= now + 1e-8
        valid = self.visible.gather(1, ids) & delivered
        ages = (now - stamps).float()
        if self.fused:
            return fused_history(samples, ages.masked_fill(~delivered, -1.), valid), stamp
        return history(samples, ages, valid), stamp

    def _forecast(self, x, stamp):
        if PLANNER_HZ == CAMERA_HZ:
            return self.predictor(x)

        # Recompute drag / gravity at the current decision time from the real
        # exposure ages. Only the learned correction is constant between frames.
        # The physical gate rechecks both hits and expiry even with no arrivals.
        prior, valid = physical_forecast(x[..., :8], FORECAST_STEPS)
        ids = ((stamp > self._encoded_stamp) & valid).nonzero(as_tuple=True)[0]
        if ids.numel():
            self._residual[ids] = self.predictor.residual(x[ids])
            self._encoded_stamp[ids] = stamp[ids]
        # A diagnostic query about an older frame must not see newer corrections.
        return prior + self._residual, valid & (stamp == self._encoded_stamp)

    @torch.no_grad()
    def features(self, now):
        if self._cache is not None and self._cache[0] == now:
            return self._cache[1:]
        x, stamp = self._window(now)
        prior, last = latest_pair(x[..., :8]).unbind(1)
        forecast, ok = self._forecast(x, stamp)
        timing = torch.stack((prior[:, 6], last[:, 6], last[:, 5]), -1)
        observed = torch.stack((prior[:, :3], last[:, :3], timing), 1)
        seen = (last[:, 7] > 0) & (last[:, 6] <= EGO.max_age_s + 1e-6)
        masks = torch.stack(((prior[:, 7] > 0) & seen, seen, seen, ok, ok, ok), 1)
        features = torch.cat((observed, forecast), 1)
        features = torch.where(masks[..., None], features, 0.)
        self._cache = (now, features, masks)
        return features, masks


def proprioception(sensors):
    """Remove absolute yaw and use encoders for the current toe gap."""
    q = sensors[:, -6:, :12]
    tilt = sensors[:, -6:, 12:14]
    attitude = torch.cat((tilt, torch.zeros_like(tilt[..., :1])), -1)
    toes = front_toes(q[:, -1])
    return q, attitude, (toes[:, 0] - toes[:, 1]).norm(dim=-1)


def forecast_ready(obs):
    """Last of six 31D rows has a forecast and the following one-hot skill is stand."""
    return (obs[..., 5 * 31 + 3] > .5) & (obs[..., 6 * 31] > .5)


def egocentric_observation(track, now, *, encoders_imu, targets, skill, coefficients, phase, command_gap):
    """Shared actor/critic input. Only six 50 Hz q/tilt rows and local commands cross this boundary."""
    n = encoders_imu.shape[0]
    if encoders_imu.shape != (n, 6, 14) or targets.shape != (n, 6, 12):
        raise ValueError("Expected six rows of q[12], tilt[2] and target[12]")
    visual, valid = track.features(now)
    q, attitude, gap = proprioception(encoders_imu)
    history = planner_observation(visual, valid, q, attitude, targets, one_hot(skill, 4).float(),
                                  coefficients, phase)
    return append_gap_observation(history, command_gap, gap)
