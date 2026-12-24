"""Optional post-intercept Keeper shaping. No policy inputs or actuator changes."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path

from shoumen.learning.motion import DIVE, JUMP
from shoumen.timing import ACTION_STEPS, CONTROL_HZ, KEY_STEPS


@dataclass(frozen=True)
class LandingSettings:
    # Provisional shaping scales in simulation, not robot safety limits.
    end_step: int = ACTION_STEPS + CONTROL_HZ // 2
    braking_start_mps: float = 0.03
    braking_scale_mps: float = 0.12
    force_start_bw: float = 1.0
    force_scale_bw: float = 2.0
    descent_start_mps: float = 0.45
    descent_scale_mps: float = 0.80
    peak_cost: float = 0.85
    load_cost: float = 0.60 / CONTROL_HZ
    descent_cost: float = 0.90 / CONTROL_HZ


CFG = LandingSettings()


def landing_identity():
    root = Path(__file__).resolve()
    return dict(version=1, settings=asdict(CFG),
                reward_sha256=sha256(root.read_bytes()).hexdigest(),
                contact_sha256=sha256((root.parents[1] / "sim/landing_contact.py").read_bytes()).hexdigest())


def resolve_landing(requested, prior, payloads, *, importing):
    """Allow a baseline -> soft transition only at a new run boundary."""
    saved = [p.get("soft_landing") for p in payloads if p is not None]
    parent = saved[0] if saved else None
    if any(item != parent for item in saved):
        raise ValueError("Mixed soft-landing objectives in one checkpoint generation")
    enabled = requested if requested is not None else ("soft_landing" in prior or parent is not None)
    current = landing_identity() if enabled else None
    if prior and prior.get("soft_landing") != current:
        raise ValueError("Soft-landing settings changed. Use a separate --output for a new objective.")
    if saved and parent != current and not (importing and parent is None and enabled):
        raise ValueError("Soft-landing checkpoint differs from the selected objective")
    return current


def _excess(value, start, scale):
    # Retain sensitivity even to isolated spikes.
    excess = (value - start).clip(0.0, 1.0e6)
    return excess / (scale + excess)


def landing_terms(skill, age, force_bw, down_mps, braking_dv_mps, previous_peak, valid, done):
    """One 20 ms window. Charge only the increase in the episode peak plus small dense costs."""
    dive = (skill == DIVE) & (age > KEY_STEPS[DIVE])
    jump = (skill == JUMP) & (age > KEY_STEPS[JUMP])
    active = (dive | jump) & (age <= CFG.end_step) & valid
    load = _excess(force_bw, CFG.force_start_bw, CFG.force_scale_bw) * active
    descent = _excess(down_mps, CFG.descent_start_mps, CFG.descent_scale_mps) * active
    braking = _excess(braking_dv_mps, CFG.braking_start_mps, CFG.braking_scale_mps) * active
    increase = (braking - previous_peak).clip(0.0, 1.0)
    # Compute terminal costs from pre-reset samples, then clear just the finished lanes.
    peak = (previous_peak + increase) * (~done & (age > 0) & (age < CFG.end_step))
    return {
        "grip_touchdown_braking_penalty": -CFG.peak_cost * increase,
        "grip_touchdown_load_penalty": -CFG.load_cost * load,
        "grip_touchdown_descent_penalty": -CFG.descent_cost * descent,
    }, peak
