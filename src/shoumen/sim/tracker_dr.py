"""Native Newton Tracker DR. Does not sample ball or vision parameters."""
from hashlib import sha256
from pathlib import Path
import json
import os
import tempfile

from shoumen.learning.goal_curve import CURVE_PROFILE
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
WIDE_3KG = "deploy-wide-3kg"
DEPLOY_3KG = "deploy-3kg"
DEFAULT_PRESET = WIDE_3KG if CURVE_PROFILE == "goal180" else "deploy-wide"
WIDE_DOMAINS = DEPLOY_DOMAINS + ("rolling_friction", "payload", "motor_strength", "pd_bias")
PRESETS = ("baseline", "deploy", "deploy-wide", WIDE_3KG, DEPLOY_3KG, *GROUPS)
FRICTION_PROBES = {"deploy-wide-slick": 0.2, "deploy-wide-grip": 1.0}
EDGES = ("contact-low", "contact-high", "deploy-low", "deploy-high", "deploy-wide-low", "deploy-wide-high")
EVAL_PRESETS = PRESETS + EDGES + tuple(FRICTION_PROBES)


def _domains(name):
    if name.startswith("deploy-wide"):
        return WIDE_DOMAINS
    if name == DEPLOY_3KG:
        return DEPLOY_DOMAINS + ("payload",)
    if name in ("deploy", "deploy-low", "deploy-high"):
        return DEPLOY_DOMAINS
    return GROUPS.get(name, DOMAINS)


def add_arguments(parser, *, evaluation=False):
    presets = (EVAL_PRESETS if evaluation else PRESETS)
    parser.add_argument("--dr-preset", choices=presets,
                        help="Native Newton Tracker only. Single groups leave the other domains nominal. "
                             "Eval contact edges pin the material coefficients with the remaining domains randomized.")
    parser.add_argument("--dr-disable", choices=WIDE_DOMAINS, action="append",
                        help="Disable one domain, repeatable. Disabled draws keep the baseline RNG order.")


def request(preset=None, disabled=None, *, nominal=False, evaluation=False, no_pulse=False):
    if not preset and not disabled:
        return None
    if nominal or no_pulse:
        raise ValueError("Use --nominal or --no-pulse alone. Use --dr-disable pulse for custom presets.")
    preset = preset or "baseline"
    if preset not in (EVAL_PRESETS if evaluation else PRESETS):
        raise ValueError(f"Unsupported Tracker preset {preset}")
    enabled = _domains(preset)
    omit = set(disabled or ())
    pinned = (*GROUPS["contact"], "rolling_friction") if preset in EDGES else ()
    if preset in FRICTION_PROBES:
        pinned = ("friction",)
    if omit.difference(enabled) or omit.intersection(pinned):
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
    domains = _domains(name) if randomize else ()
    enabled = set(domains)
    enabled.difference_update(spec.get("disable", ()))
    if no_pulse:
        enabled.remove("pulse")
    plan = dict(preset=name, enabled=sorted(enabled), edge=int(name.endswith("-high")) if name in EDGES else None)
    # Draw even when disabled to keep all other domains paired with the control.
    if "payload" in domains:
        plan["payload_kg"] = list(limits.PAYLOAD_3KG if name in (WIDE_3KG, DEPLOY_3KG) else limits.WIDE_PAYLOAD_KG)
    if name in FRICTION_PROBES:
        plan["fixed_friction"] = FRICTION_PROBES[name]
    return plan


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


def action_delay_ticks(core, body):
    """Per-lane simulated transport delay. Never pass this to the actor."""
    if body.dr["preset"].startswith("deploy-wide"):
        return body._action_delay_ticks
    return core._action_delay.long() * PHYSICS_STEPS_PER_CONTROL


def describe(plan, versions, scope):
    domains = {}
    wide = plan["preset"].startswith("deploy-wide")
    mu = limits.WIDE_GROUND_FRICTION if wide else limits.GROUND_FRICTION
    bounce = limits.WIDE_RESTITUTION if wide else limits.GROUND_RESTITUTION
    com = limits.WIDE_COM if wide else limits.COM_BOUND_M
    encoder = limits.WIDE_ENCODER_BIAS_RAD if wide else limits.ENCODER_BIAS_RAD
    tilt = limits.WIDE_TILT_BIAS_RAD if wide else limits.TILT_BIAS_RAD
    force = limits.WIDE_FORCE if wide else limits.FORCE_BOUND_N
    noise = limits.WIDE_SENSOR_STD_RAD if wide else limits.SENSOR_STD_RAD

    def field(name, target, unit, nominal, distribution, bounds, *, clock="per environment per episode"):
        domains[name] = dict(enabled=name in plan["enabled"], target=target, units=unit, nominal=nominal,
                             distribution=distribution if name in plan["enabled"] else "fixed",
                             baseline=bounds, sampling=clock)

    contact = {"friction": mu, "restitution": bounce}
    if "payload_kg" in plan:
        field("payload", "BASELINK additive mass after link scaling", "kg", 0., "uniform", plan["payload_kg"])
    if wide:
        contact["rolling_friction"] = limits.WIDE_ROLLING_FRICTION
        scope = f"XPBD rigid robot–ground pair ({scope})"
        field("motor_strength", "12 leg PD efforts before URDF clamp", "scale", 1.,
              "independent uniform per joint", limits.WIDE_MOTOR_STRENGTH)
        field("pd_bias", "12 leg PD position offsets after command delay", "rad", 0.,
              "independent uniform per joint", [-limits.WIDE_PD_BIAS, limits.WIDE_PD_BIAS])
    for name, bounds in contact.items():
        field(name, scope, "coefficient", "USD material", "uniform", bounds)
        if plan["edge"] is not None:
            domains[name].update(distribution="fixed endpoint", value=bounds[plan["edge"]])
        elif name == "friction" and "fixed_friction" in plan:
            domains[name].update(distribution="fixed friction probe", value=plan["fixed_friction"])
        elif wide and name == "friction" and domains[name]["enabled"]:
            domains[name].update(distribution="two uniform intervals", split=limits.WIDE_FRICTION_SPLIT,
                                 lower_interval_probability=limits.WIDE_LOW_PROBABILITY)
    field("mass_inertia", "robot links, independent mass and whole-tensor inertia factors", "scale", 1.,
          "independent uniform per link and quantity", limits.WIDE_MASS_INERTIA if wide else limits.INERTIAL_SCALE)
    field("com", "link-local XYZ", "m", 0., "independent uniform per link and axis", [-com, com])
    field("pd", "12 leg joints before effort clamp, wheel damping excluded", "Kp Nm/rad, Kd Nm s/rad",
          [versions["leg_kp_nm_per_rad"], versions["leg_kd_nm_s_per_rad"]],
          "independent uniform multipliers per joint and gain", limits.GAIN_SCALE)
    field("noise", "12 leg angles and base RPY only", "rad", 0., "independent Gaussian",
          dict(mean=0., std=noise), clock="reset primer and each Tracker sample")
    field("delay", "same noisy angle sample, primed on reset", "Tracker frames", 0, "discrete uniform",
          [0, limits.SENSOR_DELAY_MAX_FRAMES])
    domains["delay"]["seconds"] = [0, limits.SENSOR_DELAY_MAX_FRAMES / CONTROL_HZ] if domains["delay"]["enabled"] else [0]
    field("action_delay", "delivery of the filtered joint position target to PD",
          "physics ticks" if wide else "Tracker frames", 0, "discrete uniform",
          limits.WIDE_ACTION_DELAY_TICKS if wide else [0, 1])
    field("bias", "encoder zero and IMU roll/pitch offset", "rad", 0.,
          "independent uniform, fixed over episode", dict(encoder=[-encoder, encoder], tilt=[-tilt, tilt]))
    field("pulse", "BASELINK body XYZ force and torque rotated to world", "N, Nm", [0]*6,
          "independent uniform +/- bounds, uniformly placed once, may end early",
          [*force, *limits.TORQUE_BOUND_NM])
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
        if "payload_kg" in body.dr:
            result["payload_kg"] = body._payload_kg[:n].tolist()
        if body.dr["preset"].startswith("deploy-wide"):
            result.pop("action_delay")  # legacy boolean would incorrectly imply zero delay
            result.update(action_delay_ticks=action_delay_ticks(core, body)[:n].tolist(),
                          motor_strength=body._motor_strength[:n].tolist(), pd_bias_rad=body._pd_bias[:n].tolist(),
                          rolling_friction=body._material_rolling[idx].tolist(),
                          ground_parameter_rolling=body._rolling[:n].tolist())
            shared = body._shared_ground_rows
            if shared.numel():
                result.update(shared_ground_mu=body._material_mu[shared].tolist(),
                              shared_ground_restitution=body._material_restitution[shared].tolist(),
                              shared_ground_rolling=body._material_rolling[shared].tolist())
    return result


def record(out, env, *, role, spec, seeds, checkpoint, asset, no_pulse=False, generation=None):
    from shoumen.sim.low_level import FILTER_HZ
    body = env.body
    plan = resolve(body.randomize, spec, no_pulse=no_pulse)
    versions = body.versions
    if role == "train" and (plan["edge"] is not None or "fixed_friction" in plan):
        raise ValueError("Fixed contact presets are evaluation-only")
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
    if "payload_kg" in plan:
        doc["seeds_and_reset"]["rng"] += ", payload and wide physics=seed XOR 0xA54FF53A"
    if plan["preset"].startswith("deploy-wide"):
        ticks = limits.WIDE_ACTION_DELAY_TICKS if "action_delay" in plan["enabled"] else (0,)
        doc["clock"].update(action_delay_ticks=ticks, action_delay_s=[t / PHYSICS_HZ for t in ticks],
                            action_delay_frames=[t / PHYSICS_STEPS_PER_CONTROL for t in ticks])
        doc["contact"]["shared_ground"] = (
            "enabled ground coefficients fixed to minima, robot = 2 * target - ground"
            if body._shared_ground_rows.numel() else "not used"
        )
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
