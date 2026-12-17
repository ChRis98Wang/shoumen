"""Native Newton Tracker DR. No ball, vision, planner or hardware settings."""
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile

from shoumen.sim import randomization as limits
from shoumen.timing import (
    CONTROL_HZ, EPISODE_STEPS, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL, SETTLING_TICKS, WAIT_MIN_STEPS, WAIT_MAX_STEPS,
)

GROUPS = {
    "contact": ("friction", "restitution"),
    "body": ("mass_inertia", "com"),
    "actuator": ("pd",),
    "feedback": ("noise", "delay"),
    "disturbance": ("pulse",),
}
DOMAINS = tuple(name for group in GROUPS.values() for name in group)
DEPLOY_DOMAINS = DOMAINS + ("action_delay", "bias")
EDGES = ("contact-low", "contact-high", "deploy-low", "deploy-high")


def _domains(name):
    if name in ("deploy", "deploy-low", "deploy-high"):
        return DEPLOY_DOMAINS
    return GROUPS.get(name, DOMAINS)


def add_arguments(parser, *, evaluation=False):
    presets = ("baseline", "deploy", *GROUPS, *(EDGES if evaluation else ()))
    parser.add_argument("--dr-preset", choices=presets,
                        help="Native Newton Tracker only. Single groups leave the other domains nominal. "
                             "Eval contact edges pin both material coefficients with the remaining domains randomized.")
    parser.add_argument("--dr-disable", choices=DEPLOY_DOMAINS, action="append",
                        help="Disable one domain, repeatable. Disabled draws keep the baseline RNG order.")


def request(preset=None, disabled=None, *, nominal=False, evaluation=False, no_pulse=False):
    if not preset and not disabled:
        return None
    if nominal or no_pulse:
        raise ValueError("Use --nominal or --no-pulse alone. Use --dr-disable pulse for custom presets.")
    preset = preset or "baseline"
    if preset not in ("baseline", "deploy", *GROUPS, *(EDGES if evaluation else ())):
        raise ValueError(f"Unsupported Tracker preset {preset}")
    enabled = _domains(preset)
    omit = set(disabled or ())
    if omit.difference(enabled) or (preset in EDGES and omit.intersection(GROUPS["contact"])):
        raise ValueError("Cannot disable an inactive or pinned domain")
    if not set(enabled).difference(omit):
        raise ValueError("Use --nominal to disable all domains")
    return {"preset": preset, "disable": sorted(omit)}


def resolve(randomize, spec=None, *, no_pulse=False):
    if not randomize and (spec or no_pulse):
        raise ValueError("Tracker DR requires randomization")
    if spec is not None and request(spec["preset"], spec["disable"], evaluation=True) != spec:
        raise ValueError("Invalid Tracker DR configuration")
    spec = spec or {}
    name = spec.get("preset", "baseline") if randomize else "nominal"
    enabled = set(_domains(name)) if randomize else set()
    enabled.difference_update(spec.get("disable", ()))
    if no_pulse:
        enabled.remove("pulse")
    return dict(preset=name, enabled=sorted(enabled), edge=int(name.endswith("-high")) if name in EDGES else None)


def training_spec(requested, prior, payloads, randomize, physics):
    saved = [p.get("tracker_dr") for p in payloads if p]
    if prior:
        if requested is not None and requested != prior.get("tracker_dr"):
            raise ValueError("Tracker DR changed. Choose a new --output.")
        if any(v != prior.get("tracker_dr") for v in saved):
            raise ValueError("Checkpoint and run disagree on Tracker DR")
        requested = prior.get("tracker_dr")
    elif requested is None and saved and randomize:
        if any(v != saved[0] for v in saved):
            raise ValueError("Imported Tracker DR settings disagree")
        requested = saved[0]
    if requested is not None:
        if physics != "newton" or not randomize:
            raise ValueError("Tracker DR requires native Newton and --randomize")
        if request(requested["preset"], requested["disable"]) != requested:
            raise ValueError("Invalid saved Tracker DR settings")
    return requested


def source_hash():
    root = Path(__file__).resolve().parents[3]
    digest = sha256()
    for path in sorted((root / "src/shoumen").rglob("*.py")) + [root / "scripts/train_native.py", root / "scripts/eval.py"]:
        if not path.is_file():
            continue
        digest.update(str(path.relative_to(root)).encode() + b"\0" + sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def describe(plan, versions, scope):
    domains = {}

    def field(name, target, unit, nominal, distribution, bounds, *, clock="per environment per episode"):
        domains[name] = dict(enabled=name in plan["enabled"], target=target, units=unit, nominal=nominal,
                             distribution=distribution if name in plan["enabled"] else "fixed",
                             baseline=bounds, sampling=clock)

    for name, bounds in (("friction", limits.GROUND_FRICTION), ("restitution", limits.GROUND_RESTITUTION)):
        field(name, scope, "coefficient", "USD material", "uniform", bounds)
        if plan["edge"] is not None:
            domains[name].update(distribution="fixed endpoint", value=bounds[plan["edge"]])
    field("mass_inertia", "robot links, independent mass and whole-tensor inertia factors", "scale", 1.,
          "independent uniform per link and quantity", limits.INERTIAL_SCALE)
    field("com", "link-local XYZ", "m", 0., "independent uniform per link and axis",
          [-limits.COM_BOUND_M, limits.COM_BOUND_M])
    field("pd", "12 leg joints before effort clamp, wheel damping excluded", "Kp Nm/rad, Kd Nm s/rad",
          [versions["leg_kp_nm_per_rad"], versions["leg_kd_nm_s_per_rad"]],
          "independent uniform multipliers per joint and gain", limits.GAIN_SCALE)
    field("noise", "12 leg angles and base RPY only", "rad", 0., "independent Gaussian",
          dict(mean=0., std=limits.SENSOR_STD_RAD), clock="reset primer and each Tracker sample")
    field("delay", "same noisy angle sample, primed on reset", "Tracker frames", 0, "discrete uniform",
          [0, limits.SENSOR_DELAY_MAX_FRAMES])
    domains["delay"]["seconds"] = [0, limits.SENSOR_DELAY_MAX_FRAMES / CONTROL_HZ] if domains["delay"]["enabled"] else [0]
    field("action_delay", "delivery of the filtered joint position target to PD", "Tracker frames",
          0, "discrete uniform", [0, 1])
    field("bias", "encoder zero and IMU roll/pitch offset", "rad", 0.,
          "independent uniform, fixed over episode", dict(encoder=[-limits.ENCODER_BIAS_RAD, limits.ENCODER_BIAS_RAD],
          tilt=[-limits.TILT_BIAS_RAD, limits.TILT_BIAS_RAD]))
    field("pulse", "BASELINK body XYZ force and torque rotated to world", "N, Nm", [0]*6,
          "independent uniform +/- bounds, uniformly placed once, may end early",
          [*limits.FORCE_BOUND_N, *limits.TORQUE_BOUND_NM])
    ticks = round(limits.PULSE_DURATION_S * PHYSICS_HZ) if domains["pulse"]["enabled"] else 0
    domains["pulse"].update(duration_s=ticks / PHYSICS_HZ, ticks=ticks)
    field("initial_state", "root and joint pose and velocity", "sim state", f"captured after {SETTLING_TICKS} settling ticks",
          "fixed", None)
    return domains


def readback(env):
    """Small, read-only snapshot after reset, before the first action. Never an actor input."""
    body, core = env.body, env.core
    n = min(3, body.num_envs)
    result = dict(lanes=list(range(n)), gain=body._gain[:n].tolist(), delay=core._delay[:n].tolist(),
                  action_delay=core._action_delay[:n].tolist(), sensor_bias=core._sensor_bias[:n].tolist(),
                  start=core._start[:n].tolist(), pulse_tick=body._pulse_start[:n].tolist(),
                  pulse=body._pulse[:n].tolist())
    if body.randomize:
        lanes = body._material_lanes < n
        idx = body._material_rows[lanes]
        data = body.robot.data
        m = body._nominal_mass[:n]
        inertia = body._nominal_inertia[:n].norm(dim=-1)
        result.update(material_rows=idx.tolist(), material_lanes=body._material_lanes[lanes].tolist(),
                      mass_scale=(data.body_mass.torch[:n] / m.clamp_min(1e-12)).tolist(),
                      inertia_scale=(data.body_inertia.torch[:n].norm(dim=-1) / inertia.clamp_min(1e-12)).tolist(),
                      com_offset_m=(data.body_com_pos_b.torch[:n] - body._nominal_com[:n]).tolist(),
                      friction=body._material_mu[idx].tolist(), restitution=body._material_restitution[idx].tolist(),
                      ground_parameter_mu=body._mu[:n].tolist(), ground_parameter_restitution=body._restitution[:n].tolist(),
                      mass_kg=data.body_mass.torch[:n].tolist(),
                      inertia=data.body_inertia.torch[:n].tolist(), com_m=data.body_com_pos_b.torch[:n].tolist())
    return result


def record(out, env, *, role, spec, seeds, checkpoint, asset, no_pulse=False, generation=None):
    from shoumen.sim.low_level import FILTER_HZ
    body = env.body
    plan = resolve(body.randomize, spec, no_pulse=no_pulse)
    versions = body.versions
    if role == "train" and plan["edge"] is not None:
        raise ValueError("Contact edge presets are evaluation-only")
    scope = getattr(body, "_material_scope", "unchanged native scene")
    doc = dict(
        schema=1, role=role, plan=plan,
        identity=dict(task=env.spec.id, robot="T1 V2 quadruped", asset=asset, runtime=versions,
                      solver_restitution=env.cfg.sim.physics.solver_cfg.enable_restitution,
                      source_sha256=source_hash(), checkpoint=checkpoint),
        clock=dict(physics_dt_s=body._dt, physics_hz=PHYSICS_HZ, pd_hz=PHYSICS_HZ, tracker_hz=CONTROL_HZ,
                   sensor_hz=CONTROL_HZ, control_ticks=[PHYSICS_STEPS_PER_CONTROL],
                   action_delay_s=[0., 1 / CONTROL_HZ] if "action_delay" in plan["enabled"] else 0,
                   action_delay_frames=[0, 1] if "action_delay" in plan["enabled"] else 0,
                   target_lowpass_hz=FILTER_HZ),
        domains=describe(plan, versions, scope),
        seeds_and_reset=dict(seeds=seeds, rng="physics=seed, commands/noise/delay=seed XOR 0x6A09E667, transport/bias=seed XOR 0x3F84D5B5, "
                             "grip gap=seed XOR 0x3C6EF372, eval reseeds feedback per tick via SeedSequence(seed,0xE711)",
                             reset="settled pose and velocities, only completed lanes, reset histories primed",
                             rsi=False, curriculum=None, episode_frames=EPISODE_STEPS,
                             command=f"Bezier and start {WAIT_MIN_STEPS}..{WAIT_MAX_STEPS}, "
                                     "plus gap for grip, independent of DR switches",
                             termination=["fall","self_contact","tracking_error","simulation_invalid","timeout"]),
        evidence=dict(reset_readback=readback(env), status="buffers only, no effective contact law or measured rebound inferred",
                      outcome="episodes.csv" if role=="eval" else "per-skill jsonl"),
        contact=dict(scope=scope, combination="Newton 1.6.1 XPBD uses arithmetic mean across valid rigid shapes"
                     if versions["newton"] == "1.6.1" else "unverified",
                     shared_ground="robot shapes plus material offsets, friction >=0, restitution clipped to [0,1]"),
        extensions=dict(ball="not configured", vision="not configured"))
    # JSON syntax is a YAML 1.2 subset. Keep a per-start record when a run resumes.
    path = Path(out) / "dr_resolved.yaml"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=out, delete=False) as tmp:
        json.dump(doc, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, path)
    if generation is not None:
        snapshot = Path(out) / f"dr_start_{generation}.yaml"
        if not snapshot.exists():
            os.link(path, snapshot)
