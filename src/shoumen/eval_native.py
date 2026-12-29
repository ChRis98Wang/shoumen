"""Evaluation of three frozen Keeper policies on the native Newton backend."""

from hashlib import sha256
import math
import time

import numpy as np
import torch

from shoumen.evaluate_skills import CONTROL_HZ, EPISODE_STEPS, SKILL_IDS, SKILL_STEPS
from shoumen.learning.bezier_reward import ACTIVE, RECOVER, WAIT
from shoumen.learning.grip_v2 import GripRewardV2, score_window
from shoumen.learning.reward_profiles import FIFTY_HZ
from shoumen.timing import PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL, PREPARATION_STEPS, WAIT_MAX_STEPS

# All fields here are sampled BEFORE Isaac Lab's automatic reset.
FIELDS = (
    "stage", "failure", "simulation_invalid", "invalid_fields", "tracking_error_m",
    "base_y_m", "base_z_m", "rpy_rad", "toe_xyz_m", "foot_load", "single_step_airborne",
    "recovered", "joint_error_rad", "base_velocity", "tracking", "imitation", "smoothing",
    "pair_gap_target_m", "pair_gap_actual_m", "pair_gap_error_m", "pair_gap_signed_lateral_m",
    "pair_gap_misalignment_m", "pair_gap_total",
)
# Optional for earlier saved traces. These are pre-reset diagnostics, never observations.
DRIVE_FRACTIONS = ("grip_drive_saturation", "grip_drive_overspeed", "grip_support_duty")
DRIVE_STREAKS = ("grip_torque_streak_ms", "grip_speed_streak_ms")
DRIVE_FIELDS = (*DRIVE_FRACTIONS, "grip_base_speed_xy", "grip_base_speed_z", "grip_front_slip_mps", *DRIVE_STREAKS)


def trial_plan(num_envs, trials_per_side, seed):
    """Each batch has the same shape. Only matched left/right pairs are scored."""
    if num_envs < 6 or trials_per_side < 1 or not 0 <= seed < 2**31:
        raise ValueError("Expected at least 6 environments, positive trials and a 31-bit seed")
    capacity = num_envs // 6
    batches = math.ceil(trials_per_side / capacity)
    seeds = np.random.SeedSequence(seed).generate_state(batches, dtype=np.uint32)
    result = [dict(index=i, seed=int(s) % (2**31), offset=i * capacity,
                   count=min(capacity, trials_per_side - i * capacity)) for i, s in enumerate(seeds)]
    if len({b["seed"] for b in result}) != batches:
        raise ValueError("Batch seed collision. Choose another seed.")
    return result


def lane_map(slices, count, num_envs):
    """Alternate signed commands within each skill's contiguous actor slice."""
    sides = np.ones(num_envs, dtype=np.int64)
    keep = np.zeros(num_envs, dtype=bool)
    skills = np.zeros(num_envs, dtype=np.int64)
    for skill in SKILL_IDS:
        lane = slices[skill]
        if lane.stop - lane.start < 2 * count:
            raise ValueError("Need enough rows for both sides of each skill")
        skills[lane] = skill
        sides[lane.start+1:lane.stop:2] = -1
        keep[lane.start:lane.start+2*count] = True
    if not skills.all() or keep.sum() != 6 * count:
        raise ValueError("Invalid native skill routing")
    return skills, sides, keep


def _numpy(tensor):
    return tensor.detach().cpu().numpy().copy()


def set_evaluation_curves(core, baseline_curves):
    """Select command geometry before the first reset, leaving the Keeper prior and scores intact."""
    from shoumen.learning.front_pair import midpoint_curve_tables
    from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1

    if core.imitation_mode != KEEPER_V1:
        raise ValueError("The 50 Hz protocol expects Keeper controllers")
    core._midpoint_tables = midpoint_curve_tables(core._initial_feet, VIDEO_V1 if baseline_curves else KEEPER_V1)


def _initial(env, spec):
    core, body = env.core, env.body
    skills, sides, keep = lane_map(core.skill_slices, spec["count"], env.num_envs)
    side = torch.as_tensor(sides, device=env.device)
    observations, _ = env.reset(seed=spec["seed"], options={"side": side})
    if not torch.equal(side, core._side) or not np.array_equal(skills, _numpy(core.skill_ids)):
        raise ValueError("Native task changed the requested skill or side")
    config = dict(lane=np.flatnonzero(keep), skill=skills[keep], side=sides[keep],
                  start=_numpy(core._start)[keep], points=_numpy(core._points)[keep],
                  gap=_numpy(core._gap_command)[keep], delay=_numpy(core._delay)[keep],
                  initial_yaw_rad=_numpy(core._initial.rpy[:, 2])[keep],
                  height=_numpy(core._initial_height)[keep], gain=_numpy(body._gain)[keep])
    if getattr(body, "_action_delay_ticks", None) is not None:
        # This preset delays the target at the PD clock. The legacy 50 Hz
        # transport bit on core stays false, even for a full 20 ms delay.
        config.update(action_delay_ticks=_numpy(body._action_delay_ticks)[keep],
                      motor_strength=_numpy(body._motor_strength)[keep], pd_bias_rad=_numpy(body._pd_bias)[keep],
                      rolling_friction=_numpy(body._rolling)[keep])
    elif getattr(core, "_action_delay", None) is not None:
        config["action_delay"] = _numpy(core._action_delay)[keep]
    if getattr(body, "_payload_kg", None) is not None:
        config["payload_kg"] = _numpy(body._payload_kg)[keep]
    if getattr(core, "_sensor_bias", None) is not None:
        config["sensor_bias"] = _numpy(core._sensor_bias)[keep]
    if core.randomize:
        config.update(friction=_numpy(body._mu)[keep], restitution=_numpy(body._restitution)[keep],
                      pulse_tick=_numpy(body._pulse_start)[keep], pulse=_numpy(body._pulse)[keep])
    if np.any(config["start"] < PREPARATION_STEPS) or np.any(config["start"] > WAIT_MAX_STEPS):
        raise ValueError("Invalid preparation or waiting duration for a 50 Hz trial")
    return observations["policy"], config


def inputs_hash(config):
    digest = sha256()
    for name, values in sorted(config.items()):
        digest.update(f"{name}:{values.dtype}:{values.shape}".encode())
        digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def trim_after_done(trace):
    """Keep only the first episode of each row, including its terminal control."""
    done = trace["terminated"] | trace["truncated"]
    if not done.any(1).all():
        raise ValueError(f"Some rows never reached a terminal event or the {EPISODE_STEPS}-step timeout")
    end = done.argmax(1) + 1
    mask = np.arange(done.shape[1])[None, :] >= end[:, None]
    for data in trace.values():
        data[mask] = 0
    trace["length"] = end
    return trace


@torch.no_grad()
def collect(env, actors, spec, *, progress=None, no_pulse=False, on_reset=None, landing_monitor=None):
    """Accumulate observations on the simulator device, then transfer the trace once."""
    if (not math.isclose(env.physics_dt, 1 / PHYSICS_HZ, rel_tol=1e-6)
            or env.cfg.decimation != PHYSICS_STEPS_PER_CONTROL or env.cfg.reward_profile != FIFTY_HZ):
        raise ValueError("Expected the native 50 Hz Keeper task and 500 Hz physics")
    env.record_evaluation = True
    obs, config = _initial(env, spec)
    if no_pulse:
        # Keep the sampled timing/wrench for matched comparisons. Only the
        # applied disturbance in the counted episode is suppressed.
        if not env.core.randomize:
            raise ValueError("Pulse ablation requires randomized environments")
        env.body._pulse.zero_()
    if on_reset is not None:
        on_reset()
    if obs.shape != (env.num_envs, 438) or obs.device != env.core.skill_ids.device:
        raise ValueError("Expected Keeper observations [N,438] on the environment device")
    lanes = torch.as_tensor(config["lane"], device=obs.device)
    skills = env.core.skill_ids
    active = torch.ones(env.num_envs, device=obs.device, dtype=torch.bool)
    rewarder = GripRewardV2(env.num_envs, obs.device)
    # Auto-reset consumes random numbers on some ticks only. Use a separate
    # per-tick measurement seed so a failure cannot change another trial's noise.
    noise = np.random.SeedSequence([spec["seed"], 0xE711]).generate_state(EPISODE_STEPS)
    log = {}
    start = time.monotonic()
    for step, sample_seed in enumerate(noise):
        actions = torch.cat([actor(obs[env.core.skill_slices[skill]])
                             for skill, actor in zip(SKILL_IDS, actors, strict=True)])
        actions.masked_fill_(~active[:, None], 0.)
        env.core._rng.manual_seed(int(sample_seed))
        nxt, _, terminated, truncated, info = env.step(actions)
        done = terminated | truncated
        reward, terms = score_window(rewarder, info, skills, terminated, truncated, info["simulation_invalid"])
        fields = {name: info[name] for name in FIELDS}
        if "base_xy_m" in info:
            fields["base_xy_m"] = info["base_xy_m"]
        # Minimal kinematic test adapters have no instrumented PD ticks.
        if hasattr(env.body, "drive_window"):
            fields.update({name: info[name] for name in DRIVE_FIELDS if name in info})
        if landing_monitor is not None:
            landing_monitor.check_complete()
            # Capture before the next control overwrites the per-tick maxima.
            # The core may have reset already, so use the completed window's age.
            fields.update(grip_age=info["grip_age"], landing_peak_force_n=landing_monitor.peak_force_n,
                          landing_peak_braking_dv_mps=landing_monitor.braking_dv_mps,
                          landing_peak_down_speed_mps=landing_monitor.down_speed_mps)
        fields.update(terms)
        fields.update(terminated=terminated, truncated=truncated, reward=reward)
        if step and log.keys() != fields.keys():
            raise ValueError("Evaluation telemetry changed within a batch")
        for name, value in fields.items():
            if not step:
                log[name] = value.new_empty((EPISODE_STEPS, *value.shape))
            log[name][step].copy_(value)
        active &= ~done
        obs = nxt["policy"]
        if progress and (step + 1) % CONTROL_HZ == 0:
            progress(step + 1, int(active[lanes].sum()), time.monotonic() - start)
    trace = {name: _numpy(data.index_select(1, lanes).transpose(0, 1)) for name, data in log.items()}
    trim_after_done(trace)
    return config, trace


def validate_trace(config, trace):
    """Detect reset leakage and verify the controller's actual geometric tests."""
    if trace["stage"].shape != (len(config["start"]), EPISODE_STEPS):
        raise ValueError("Recorded trace does not cover the 50 Hz episode clock")
    t = np.arange(EPISODE_STEPS)[None, :]
    age = t - config["start"][:, None]
    valid = t < trace["length"][:, None]
    expected = np.where(age < 0, WAIT, np.where(age < SKILL_STEPS, ACTIVE, RECOVER))
    if (trace["stage"][valid] != expected[valid]).any():
        raise ValueError("Unexpected phase or auto-reset inside a trial")
    if (trace["terminated"] != (trace["failure"] != 0)).any():
        raise ValueError("Failure reason and true termination disagree")
    if np.any(trace["truncated"] & (t != EPISODE_STEPS - 1)):
        raise ValueError("Unexpected early timeout")
    valid &= ~trace["simulation_invalid"]
    if "base_xy_m" in trace and trace["base_xy_m"].shape != (*valid.shape, 2):
        raise ValueError("Expected one horizontal base position per control window")
    for name in DRIVE_FIELDS:
        if name not in trace:
            continue
        if trace[name].shape != valid.shape:
            raise ValueError(f"Expected one {name} value per control window")
        data = trace[name][valid]
        if name in DRIVE_FRACTIONS and ((data < 0) | (data > 1 + 1e-6)).any():
            raise ValueError(f"Out-of-range {name} fraction")
        if name in ("grip_base_speed_xy", "grip_front_slip_mps", *DRIVE_STREAKS) and (data < 0).any():
            raise ValueError(f"Negative {name}")
        if name in DRIVE_STREAKS and (valid & (trace[name] > (t + 1) * (1000 / CONTROL_HZ))).any():
            raise ValueError(f"{name} exceeds elapsed time since reset")
    for name, data in trace.items():
        if data.dtype.kind == "f" and not np.isfinite(data[valid]).all():
            raise FloatingPointError(f"Nonfinite {name} in a valid control window")
    # Independently reconstruct all moving targets from the recorded control points.
    from shoumen.learning.bezier import bezier

    phases = np.arange(1, SKILL_STEPS + 1) / SKILL_STEPS
    target = np.stack([bezier(points, phases)[0] for points in config["points"]])
    idx = np.arange(len(target))[:, None], config["start"][:, None] + np.arange(SKILL_STEPS)
    feet = trace["toe_xyz_m"][idx]
    err = np.linalg.norm(feet.mean(axis=2) - target, axis=-1)
    ok = valid[idx]
    np.testing.assert_allclose(err[ok], trace["tracking_error_m"][idx][ok], atol=2e-5, rtol=0)
    gap = np.linalg.norm(feet[:, :, 0] - feet[:, :, 1], axis=-1)
    np.testing.assert_allclose(gap[ok], trace["pair_gap_actual_m"][idx][ok], atol=2e-5, rtol=0)
    tilt = np.cos(trace["rpy_rad"][..., :2]).prod(-1)
    recovered = (trace["foot_load"].all(-1)
                 & (abs(trace["base_z_m"] - config["height"][:, None]) < 0.055)
                 & (tilt > math.cos(math.radians(12)))
                 & (np.abs(trace["joint_error_rad"]).max(-1) < 0.25))
    disagreement = (recovered != trace["recovered"]) & valid
    # The trigonometric comparison may land within one float32 ULP of the cutoff.
    if np.any(disagreement & (abs(tilt - math.cos(math.radians(12))) > 2e-7)):
        raise ValueError("Recovery test disagrees with native pre-reset feedback")
