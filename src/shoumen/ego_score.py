"""Score paired first shots. Archive ticks are native physics steps, reported times are ms."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from shoumen.ego_clock import (
    CAMERA_HZ, CONTROLS_PER_CAPTURE, CONTROLS_PER_STEP, EGO_TIMING, PLANNER_HZ, PLANNER_PREPARATION_STEPS,
)
from shoumen.ego_motion import MOTION_FIELDS, motion_summary, motion_trace, print_motion
from shoumen.soccer.goal_regions import BALL_RADIUS_M, LEGACY_GOAL, goal_region
from shoumen.timing import ACTIVE_STEPS, CONTROL_HZ, KEY_STEPS, PHYSICS_HZ, PHYSICS_STEPS_PER_CONTROL


ALL_SEEDS = tuple(range(202612220, 202612228))
SEEDS = ALL_SEEDS[:2]
N_ENVS = 256
STEPS = 6 * PLANNER_HZ
TICK_MS = 1000 // PHYSICS_HZ
CONTROL_MS = TICK_MS * PHYSICS_STEPS_PER_CONTROL
DECISION_MS = CONTROL_MS * CONTROLS_PER_STEP
CAPTURE_MS = CONTROL_MS * CONTROLS_PER_CAPTURE
HORIZON_MS = STEPS * DECISION_MS
TAIL_CONTROLS = CONTROL_HZ // 2
# RelativeTrack outputs jump, sidestep, dive. The two intervals have different lengths.
FORECAST_STEPS = tuple(PLANNER_PREPARATION_STEPS + KEY_STEPS[i] for i in (3, 1, 2))
FORECAST_MS = np.array(FORECAST_STEPS) * CONTROL_MS

SKILLS = ("stand", "sidestep", "dive", "jump")
HIGH_M = 0.40
SIDE_DEADBAND_M = 0.08
CAMERA_WIDTH, CAMERA_HEIGHT = 288, 190
# Same 87 x 58 degree D435i projection scaled to EGO depth resolution.
CAMERA_FX = CAMERA_WIDTH / (2 * math.tan(math.radians(87 / 2)))
CAMERA_FY = CAMERA_HEIGHT / (2 * math.tan(math.radians(58 / 2)))
CAMERA_CX, CAMERA_CY = (CAMERA_WIDTH - 1) / 2, (CAMERA_HEIGHT - 1) / 2
CAMERA_NEAR_M, CAMERA_FAR_M = 0.25, 6.0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def goal_dimensions(fixture):
    if not LEGACY_GOAL.keys() & fixture.keys():
        return LEGACY_GOAL.copy()
    require(LEGACY_GOAL.keys() <= fixture.keys(), "Incomplete goal dimensions")
    goal = {key: float(fixture[key]) for key in LEGACY_GOAL}
    require(all(math.isfinite(v) and v > 2 * BALL_RADIUS_M for v in goal.values()), "Invalid goal dimensions")
    return goal


def fixed_gap_action(gap_m):
    """Inverse of the frozen 20–30 cm Keeper gap decoder, also checked at playback."""
    require(.20 <= gap_m <= .30, "Expected a fixed front-toe gap in [0.20, 0.30] metres")
    return 2 * (gap_m - .20) / (.30 - .20) - 1


def equal(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return np.array_equal(a, b, equal_nan=np.issubdtype(a.dtype, np.inexact))


def same_fields(a, b, label):
    differing = sorted(key for key in a.keys() | b.keys() if key not in a or key not in b or not equal(a[key], b[key]))
    require(not differing, f"{label} differs in {', '.join(differing)}")
    return sorted(a)


def same_people_fixture(a, b, label):
    """Only the first image's detection and visual channels may differ across treatments."""
    def shared(fixture):
        result = dict(fixture)
        detection = result.pop("first_detection")
        frame = result.pop("first_image_features")
        absent = ~(result["people_layout"][..., 0] > 0).any(1)
        result.update(first_proprioception=frame[:, 3:33], no_people_image=frame[absent],
                      no_people_detection=detection[absent])
        return result

    return same_fields(shared(a), shared(b), label)


def first(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) if indices.size else None


def event_ms(tick):
    return int(tick) * TICK_MS if tick > 0 else None


def difference(a, b):
    return round(float(a - b), 3) if a is not None and b is not None else None


def stats(values):
    values = np.array([v for v in values if v is not None], dtype=float)
    p10, median, p90 = np.quantile(values, [.10, .50, .90]).round(3) if values.size else (None, None, None)
    return dict(n=len(values), p10=p10, median=median, p90=p90,
                negative=int((values < 0).sum()), positive=int((values > 0).sum()))


def quaternion_rotate(quat, vec):
    cross = 2 * np.cross(quat[..., :3], vec)
    return vec + quat[..., 3:] * cross + np.cross(quat[..., :3], cross)


def quaternion_unrotate(quat, vec):
    return quaternion_rotate(quat * (-1, -1, -1, 1), vec)


def direction(y):
    return "left" if y > 0 else "right" if y < 0 else "center"


def crossing(ball, plane):
    """First inward passage of the ball center across an X plane."""
    if plane is None:
        return None, None
    x = ball[:, 0]
    j = first((x[:-1] > plane) & (x[1:] <= plane))
    if j is None:
        return None, None
    fraction = float(x[j] - plane) / float(x[j] - x[j + 1])
    return round((j + fraction) * TICK_MS, 4), ball[j] + fraction * (ball[j + 1] - ball[j])


def eta(xs, submit_ms, plane):
    """Convert two successive local forecasts to arrival time at the command plane."""
    if xs is None or not np.isfinite(xs).all():
        return None, "invalid_forecast"
    if np.max(np.diff(xs) * 1000 / np.diff(FORECAST_MS)) >= -.2:
        return None, "nonmonotonic_or_slow"
    j = int(xs[1] > plane)
    fraction = (xs[j] - plane) / (xs[j] - xs[j + 1])
    estimate = FORECAST_MS[j] + fraction * (FORECAST_MS[j + 1] - FORECAST_MS[j])
    if estimate <= 0:
        return None, "nonpositive"
    return round(submit_ms + float(estimate), 3), "interpolated" if xs[0] >= plane >= xs[2] else "extrapolated"


def toe_centers(toes, offsets, world_origin):
    return toes[..., :3] + quaternion_rotate(toes[..., 3:], offsets) - world_origin


def toe_geometry(toes, ball, offsets, world_origin):
    """Convert Newton link poses to the two URDF cylinder centers and ball gaps."""
    quat = toes[..., 3:]
    feet = toe_centers(toes, offsets, world_origin)
    a = 1.5708  # Both cylinder collision frames use this pitch and yaw.
    local_axis = np.array([math.cos(a) * math.sin(a), math.sin(a) ** 2, math.cos(a)])
    axis = quaternion_rotate(quat, local_axis)
    delta = ball[:, None] - feet
    axial = np.abs((delta * axis).sum(-1))
    radial = np.sqrt(np.maximum(0, (delta * delta).sum(-1) - axial ** 2))
    gap = np.hypot(np.maximum(radial - .022, 0), np.maximum(axial - .0125, 0)) - BALL_RADIUS_M
    return feet, gap


class Archives:
    """Load each compressed field at most once, avoiding unused raw tensors."""

    def __init__(self):
        self.data = {}

    def read(self, directory, name, fields=None, *, optional=False):
        path = directory / f"{name}.npz"
        if path not in self.data:
            if optional and not path.is_file():
                return None
            with np.load(path, allow_pickle=False) as archive:
                keys = archive.files if fields is None else fields.split()
                if name == "A_controls" and fields is not None and set(MOTION_FIELDS).intersection(archive.files):
                    keys += list(MOTION_FIELDS)
                require(set(keys) <= set(archive.files), f"{path} missing fields {set(keys) - set(archive.files)}")
                self.data[path] = {key: archive[key] for key in keys}
        return self.data[path]


def check_rng(decisions, states, label):
    if states is None:
        return None
    trace = decisions["rng"]
    require(len(states["states"]) >= len(trace), f"{label} RNG archive ends before its decision trace")
    digest = np.array([sha256(np.ascontiguousarray(row).tobytes()).hexdigest() for row in states["states"][:len(trace)]])
    require(equal(trace, digest), f"{label} RNG archive does not reproduce all decision digests")
    return len(trace)


def verify_pair(files, capture, baseline, empty_dir, fixture, draw, a, empty, *, people_ab=False):
    compare = same_people_fixture if people_ab else same_fields
    audits = {
        "capture": str(capture), "empty_source": str(empty_dir), "baseline": str(baseline) if baseline else None,
        "empty_fixture_exact_fields": compare(fixture, files.read(empty_dir, "empty_initial"), "A vs empty fixture"),
    }
    engine_position = draw["position"] + fixture["world_origin"] - fixture["world_origin"]
    require(equal(engine_position, fixture["pos"]), "Launch position differs from sampled draw after engine FP32 origin conversion")
    require(equal(draw["velocity"], fixture["vel"]), "Launch velocity differs from sampled draw")
    require(equal(draw["angular_velocity"], fixture["spin"]), "Launch spin differs from sampled draw")
    audits["draw_position_max_error_m"] = float(np.max(np.abs(draw["position"] - fixture["pos"])))

    own_rng = files.read(capture, "rng", optional=True)
    empty_rng = files.read(empty_dir, "rng", optional=True)
    audits["A_rng_archive_checked_decisions"] = check_rng(a, own_rng, "A")
    audits["empty_rng_archive_checked_decisions"] = check_rng(empty, empty_rng, "empty")
    shared = min(len(a["rng"]), len(empty["rng"]))
    require(shared > 0 and equal(a["rng"][:shared], empty["rng"][:shared]), "A and empty RNG digest prefixes differ")
    audits["empty_rng_equal_decisions"] = shared

    if baseline is not None:
        base_a = files.read(baseline, "A_decisions", "rng ms")
        audits["baseline_fixture_exact_fields"] = compare(fixture, files.read(baseline, "A_initial"), "A vs baseline A fixture")
        audits["baseline_draw_exact_fields"] = same_fields(draw, files.read(baseline, "draw"), "A vs baseline draw")
        settled = files.read(capture, "settled", optional=True)
        base_settled = files.read(baseline, "settled", optional=True)
        if settled is not None or base_settled is not None:
            require(settled is not None and base_settled is not None, "One capture is missing settled.npz")
            audits["baseline_settled_exact_fields"] = same_fields(settled, base_settled, "A vs baseline reset inputs")
        base_rng = files.read(baseline, "rng", optional=True)
        audits["baseline_rng_archive_checked_decisions"] = check_rng(base_a, base_rng, "baseline A")
        require(base_rng is not None, "An external baseline needs rng.npz to verify the candidate replay")
        audits["candidate_against_baseline_rng_decisions"] = check_rng(a, base_rng, "A vs baseline")
        shared = min(len(a["rng"]), len(base_a["rng"]))
        require(equal(a["rng"][:shared], base_a["rng"][:shared]), "A and baseline A RNG digest prefixes differ")
        require(equal(a["ms"][:shared], base_a["ms"][:shared]), "A and baseline A RNG decision clocks differ")
        audits["baseline_A_rng_equal_decisions"] = shared
    else:
        # If the full sampled states are available, use them to validate the entire A trace.
        audits["candidate_against_baseline_rng_decisions"] = None
    return audits


def validate_timeline(label, controls, decisions, physics, count, *, fixed_gap_m=None):
    ticks, times = controls["tick"], decisions["ms"]
    require(len(ticks) > 0 and len(times) > 0, f"{label} is empty")
    require(len(ticks) == CONTROLS_PER_STEP * len(times), f"{label} controls per decision mismatch")
    require(np.array_equal(ticks, np.arange(1, len(ticks) + 1) * PHYSICS_STEPS_PER_CONTROL), f"{label} control clock mismatch")
    require(np.array_equal(times, np.arange(len(times)) * DECISION_MS), f"{label} decision clock mismatch")
    require(physics["ball"].shape == (ticks[-1], count, 3), f"{label} physics clock or lane count mismatch")
    require(equal(physics["ball"][ticks - 1], controls["ball"]), f"{label} control and physics ball samples disagree")
    live = decisions["live"]
    terminated = decisions["term"] | decisions["trunc"]
    live_expected = np.vstack((np.ones((1, count), dtype=bool), ~np.logical_or.accumulate(terminated[:-1], axis=0)))
    require(np.array_equal(live, live_expected), f"{label} first-shot live mask differs from reset clocks")
    if CAPTURE_MS > DECISION_MS:
        # No new image between scheduled camera ticks, even when the policy runs faster.
        expected = ticks * TICK_MS // CAPTURE_MS * CAPTURE_MS / 1000
        active = np.repeat(live, CONTROLS_PER_STEP, axis=0)
        require(np.allclose(controls["capture"][active], np.broadcast_to(expected[:, None], active.shape)[active],
                            rtol=0, atol=1e-7), f"{label} camera exposure cadence mismatch")
    valid = decisions["valid"][:, :, -1]
    require(np.array_equal(valid, decisions["obs"][:, :, 158].astype(bool)), f"{label} observation/forecast bit mismatch")
    eligible = decisions["eligible"]
    require(np.array_equal(eligible, valid & decisions["obs"][:, :, 186].astype(bool)), f"{label} observation/gate mismatch")
    accepted = decisions["accepted"]
    require(np.array_equal(accepted, eligible & (decisions["action"][:, :, 0] != 0)), f"{label} acceptance/gate mismatch")
    require(not np.any(accepted & ~live) and not np.any((accepted & live).sum(0) > 1), f"{label} commits after reset or commits twice")
    actual = decisions["action"]
    if label == "A":
        expected = decisions["proposed"]
        if fixed_gap_m is not None:
            expected = expected.copy()
            expected[..., 13][accepted] = fixed_gap_action(fixed_gap_m)
            require(np.allclose(decisions["gap"][accepted], fixed_gap_m, rtol=0, atol=1e-7),
                    "Recorded command does not match the fixed gap")
        require(equal(actual[live], expected[live]), "A executed an action other than its audited proposal")
    else:
        require(not np.any(actual), "Empty arm executed a nonzero action")


def camera_history(i, end_ms, initial, controls):
    exposure_ms = np.arange(0, end_ms + 1, CAPTURE_MS)
    control_rows = exposure_ms[1:] // CONTROL_MS - 1
    t0_pose = initial["root"][i].copy()
    t0_pose[:3] -= initial["world_origin"][i]
    pose = np.vstack((t0_pose, controls["pose"][control_rows, i]))
    ball = np.vstack((initial["pos"][i], controls["ball"][control_rows, i]))
    seen = np.r_[initial["first_detection"][i], controls["seen"][control_rows, i]]
    captures = controls["capture"][control_rows, i]
    require(np.allclose(captures, exposure_ms[1:] / 1000, rtol=0, atol=1e-7), f"A lane {i + 1} camera exposure mismatch")
    local = quaternion_unrotate(pose[:, 3:], ball - pose[:, :3]) - initial["translation"][i]
    optical = quaternion_unrotate(initial["q"][i], local)
    good = np.isfinite(optical).all(-1)
    z = optical[:, 2]
    x, y = optical[:, :2].T / np.where(z > 0, z, 1)
    u, v = x * CAMERA_FX + CAMERA_CX, y * CAMERA_FY + CAMERA_CY
    in_fov = (z > 0) & (u >= -.5) & (u < CAMERA_WIDTH - .5) & (v >= -.5) & (v < CAMERA_HEIGHT - .5)
    in_range = (z >= CAMERA_NEAR_M) & (z <= CAMERA_FAR_M)
    first_hit = first(seen)
    entries = [dict(ms=int(exposure_ms[j]), detected=bool(seen[j]), axial_depth_m=float(z[j]) if good[j] else None,
                    in_range=bool(in_range[j]) if good[j] else None, in_fov=bool(in_fov[j]) if good[j] else None,
                    pixel_uv=[float(u[j]), float(v[j])] if good[j] and z[j] > 0 else None)
               for j in range(len(seen))]
    return dict(exposures=entries, first_hit_ms=int(exposure_ms[first_hit]) if first_hit is not None else None,
                in_range_and_view_n=int((good & in_range & in_fov).sum()), out_of_range_n=int((good & ~in_range).sum()),
                out_of_view_n=int((good & ~in_fov).sum()), in_range_and_view_misses_n=int((good & in_range & in_fov & ~seen).sum()),
                geometry_unknown_n=int((~good).sum()))


def end_of_first_shot(i, c, d):
    term = first(d["term"][:, i] | d["trunc"][:, i])
    decision = len(d["ms"]) - 1 if term is None else term
    events = (c["goal"][:, i] > 0) | c["fell"][:, i] | c["invalid"][:, i]
    boundary = CONTROLS_PER_STEP * (decision + 1)
    event = first(events[:boundary])
    end = boundary - 1 if event is None else event
    require(end // CONTROLS_PER_STEP == decision, f"Lane {i + 1} first terminal control disagrees with decision")
    require(bool(d["term"][decision, i]) == (event is not None), f"Lane {i + 1} terminal event mismatch")
    goal, touch = (event_ms(c[key][end, i]) for key in ("goal", "touch"))
    expected_goal, expected_touch = (event_ms(d[key][decision, i]) for key in ("end_goal", "end_touch"))
    require((goal, touch) == (expected_goal, expected_touch), f"Lane {i + 1} terminal event tick mismatch")
    invalid = bool(c["invalid"][end, i])
    require(invalid == bool(d["invalid"][decision, i]), f"Lane {i + 1} terminal validity mismatch")
    end_ms = int(c["tick"][end]) * TICK_MS
    # A bad transition can poison the entire final control. Keep earlier samples only.
    valid_ms = end_ms - CONTROL_MS if invalid else end_ms
    stop = min(goal, valid_ms) if goal is not None else valid_ms
    return decision, end, end_ms, stop, goal, touch, invalid


def decode_commit(i, d, initial, commit, stop, c, packet):
    proposal = d["action"][commit, i]
    skill = int(proposal[0])
    require(1 <= skill < len(SKILLS), f"A lane {i + 1} reported invalid committed skill {skill}")
    frame = int(d["first_active"][commit, i])
    require(frame == CONTROLS_PER_STEP * commit + PLANNER_PREPARATION_STEPS, f"A lane {i + 1} active frame mismatch")
    active_ms = frame * CONTROL_MS
    key_ms = (frame + KEY_STEPS[skill]) * CONTROL_MS
    if active_ms < stop:
        require(c["frame"][frame, i] == c["start"][frame, i], f"A lane {i + 1} active control mismatch")
    points = d["points"][commit, i]
    gap = d["gap"][commit, i]
    if packet is not None:
        require(int(packet["fire"][i]) == commit and equal(packet["packet"][i], proposal)
                and equal(packet["points"][i], points) and packet["gap"][i] == gap,
                f"A lane {i + 1} recorded original packet mismatch")
    target_local = initial["weights"][KEY_STEPS[skill], 0] @ points
    target = target_local @ initial["axes"][i].T + initial["origin"][i]
    side = "right" if proposal[5] < 0 else "left"  # Coefficient [1, 1] of the decoded 4x3 packet.
    return skill, target, side, float(gap), frame, active_ms, key_ms


def bilateral_evidence(contact, goal_ms):
    """Count simultaneous FL and FR contact ticks, excluding the goal tick."""
    if goal_ms is not None:
        contact = contact[:max(0, goal_ms // TICK_MS - 1)]
    both = (contact & 24) == 24
    edges = np.flatnonzero(np.diff(np.r_[False, both, False]))
    durations = (edges[1::2] - edges[::2]) * TICK_MS
    longest = int(durations.max(initial=0))
    return dict(bilateral_before_goal=longest > 0, bilateral_100ms=longest >= 100,
                first_bilateral_ms=(int(edges[0]) + 1) * TICK_MS if longest else None,
                longest_bilateral_ms=longest, total_bilateral_ms=int(durations.sum()))


def trace_arm(label, fixture, draw, c, d, p, packet=None):
    count = len(fixture["pos"])
    fixed_gap_m = float(packet["fixed_gap_m"]) if packet is not None and "fixed_gap_m" in packet else None
    validate_timeline(label, c, d, p, count, fixed_gap_m=fixed_gap_m)
    if "support" in c:
        size = (len(c["tick"]), count)
        require(c["support"].shape == size and c["support"].dtype.kind in "iu"
                and np.all((c["support"] >= 0) & (c["support"] < 32)), "Invalid keeper ground support")
        require(all(c[k].shape == (*size, 6) for k in ("front_q", "front_target")), "Invalid front joint shape")
    rows, toe_error = [], 0.0
    for i in range(count):
        lane = f"{label} lane {i + 1}"
        j, end, end_ms, stop, goal, touch, invalid = end_of_first_shot(i, c, d)
        fall = bool(c["fell"][end, i])
        truncated = bool(d["trunc"][j, i])
        horizon = truncated and end_ms >= HORIZON_MS
        ball = np.vstack((fixture["pos"][i], p["ball"][:stop // TICK_MS, i]))
        require(np.isfinite(ball).all(), f"{lane} has nonfinite ball positions before terminal control")
        touch_before_goal = touch is not None and (goal is None or touch < goal)
        contact = p["contacts"][:stop // TICK_MS, i]
        total_contact = first((contact & 1) != 0)
        front_contact = first((contact & 24) != 0)
        if not invalid:
            observed_touch = (total_contact + 1) * TICK_MS if total_contact is not None else None
            require(observed_touch == (touch if touch is not None and touch <= stop else None), f"{lane} contact tick mismatch")
        if label == "empty":
            require(touch is None and front_contact is None, f"{lane} contacted the displaced keeper")
        goal_line_ms, goal_line_xyz = crossing(ball, 0.0)
        tail = slice(end + 1 - TAIL_CONTROLS, end + 1)
        stable = horizon and end + 1 >= TAIL_CONTROLS and not (goal or fall or invalid)
        stationary = stable and c["ball"][tail, i, 0].min() > BALL_RADIUS_M and np.linalg.norm(c["velocity"][tail, i], axis=1).max() < .02
        away = stable and c["ball"][tail, i, 0].min() > 1 and c["velocity"][tail, i, 0].min() > 0
        held = stable and bool(c["held"][end, i])
        safe_evidence = "stationary" if stationary else "moving_away" if away else "stable_hold" if held else None
        target_yz = draw["target_yz"][i]
        front = [event_ms(t) for t in c["front"][end, i]]
        row = dict(lane=i + 1, arm=label, target_yz_m=target_yz, shot_side=direction(target_yz[0]),
                   high=bool(target_yz[1] >= HIGH_M), rolling=bool(draw["rolling"][i]),
                   launch_axial_m_s=-float(draw["velocity"][i, 0]),
                   launch_speed_m_s=float(np.linalg.norm(draw["velocity"][i])),
                   goal_ms=goal, goal=goal is not None, goal_line_cross_ms=goal_line_ms, goal_line_cross_xyz_m=goal_line_xyz,
                   fall=fall, invalid=invalid, end_ms=end_ms, observation_stop_ms=stop, end_decision_ms=int(d["ms"][j]),
                   end_ball_m=ball[-1] if stop or not invalid else None,
                   end_velocity_m_s=c["velocity"][end, i] if not invalid else None,
                   truncated=truncated, horizon_reached=horizon, capture_censored=not (d["term"][j, i] or horizon),
                   touch_ms=touch, front_touch_ms=front, any_touch=touch is not None,
                   front_before_end=front_contact is not None, touch_before_goal=touch_before_goal,
                   then_goal=bool(goal is not None and touch_before_goal),
                   touch_at_or_after_goal=bool(goal is not None and touch is not None and touch >= goal),
                   ground_ms=event_ms(c["ground"][end, i]), post_ms=event_ms(c["post"][end, i]),
                   held_at_end=bool(c["held"][end, i]) if not invalid else None, non_goal_evidence=safe_evidence)
        row.update(bilateral_evidence(contact, goal))
        if stable:
            row.update(tail_min_x_m=float(c["ball"][tail, i, 0].min()),
                       tail_min_vx_m_s=float(c["velocity"][tail, i, 0].min()),
                       tail_max_speed_m_s=float(np.linalg.norm(c["velocity"][tail, i], axis=1).max()))
        if label == "A":
            diagnostics, error = diagnose_action(i, fixture, c, d, p, j, end, stop, ball, packet, invalid)
            row.update(diagnostics)
            row.update(motion_trace(c, i, row))
            toe_error = max(toe_error, error)
        rows.append(row)
    return rows, toe_error


def diagnose_action(i, initial, c, d, p, j, end, stop, ball, packet, invalid):
    commit = first(d["accepted"][:j + 1, i])
    first_valid = first(d["valid"][:j + 1, i, -1])
    first_ready = first(d["eligible"][:j + 1, i])
    denied = (~d["eligible"][:j + 1, i]) & (d["action"][:j + 1, i, 0] != 0)
    if commit is not None:
        denied[commit:] = False  # The skill is already latched on later decisions.
    gate = "accepted" if commit is not None else "policy_wait" if first_ready is not None else "no_valid_forecast"
    submit_ms = int(d["ms"][commit]) if commit is not None else None
    if commit is None and packet is not None:
        require(int(packet["fire"][i]) < 0, f"A lane {i + 1} packet reports a nonexistent commit")
    skill = target = side = command_gap = frame = active_ms = key_ms = None
    if commit is not None:
        skill, target, side, command_gap, frame, active_ms, key_ms = decode_commit(i, d, initial, commit, stop, c, packet)
    cross, ball_at_cross = crossing(ball, target[0] if target is not None else None)
    eta_ms = eta_method = exposure_used = None
    if commit is not None:
        yaw = d["yaw"][commit, i]
        forecast = d["features"][commit, i, 3:]
        forecast_x = d["mid"][commit, i, 0] + np.cos(yaw) * forecast[:, 0] - np.sin(yaw) * forecast[:, 1]
        eta_ms, eta_method = eta(forecast_x if d["valid"][commit, i, -1] else None, submit_ms, target[0])
        slots = d["slots"][commit, i]
        exposure_used = [int(round(submit_ms - 1000 * float(slot[6]))) for slot in slots if slot[7] > .5]
        require(all(submit_ms - exposure + 1e-4 >= initial["cam_delay"][i] * 1000 for exposure in exposure_used),
                f"A lane {i + 1} forecast read a frame before delivery")
        if CAPTURE_MS > DECISION_MS:
            require(len(set(exposure_used)) >= 2 and all(t % CAPTURE_MS == 0 for t in exposure_used),
                    f"A lane {i + 1} forecast requires two distinct camera exposures")

    feet, clearance = toe_geometry(p["toes"][:stop // TICK_MS, i], ball[1:], initial["toe_offsets"], initial["world_origin"][i])
    ticks = c["tick"][:end + 1]
    samples = ticks * TICK_MS <= stop
    err = float(np.abs(feet[ticks[samples] - 1] - c["feet"][:end + 1, i][samples]).max()) if samples.any() else 0.0
    # Offset addition in large Cartesian worlds is rounded before subtracting the origin.
    tolerance = max(1e-5, 4 * float(np.linalg.norm(np.spacing(np.abs(initial["world_origin"][i])))))
    require(err < tolerance, f"A lane {i + 1} toe center reconstruction differs by {err:g} m (limit {tolerance:g} m)")
    require(np.isfinite(clearance).all(), f"A lane {i + 1} has nonfinite toe geometry")
    nearest_toe_ms = minimum_clearance = nearest_toe_side = None
    if clearance.size:
        index, toe = np.unravel_index(clearance.argmin(), clearance.shape)
        nearest_toe_ms, minimum_clearance, nearest_toe_side = int(index + 1) * TICK_MS, float(clearance[index, toe]), ("left", "right")[toe]

    arrival_ms = nearest_ms = nearest_error = key_error = gap_error = active_clearance = active_end = None
    if frame is not None:
        active_end = (frame + ACTIVE_STEPS) * CONTROL_MS
        last = min(stop, active_end)
        if last > active_ms:
            active = slice(active_ms // TICK_MS, last // TICK_MS)
            midpoint = feet[active].mean(1)
            errors = np.linalg.norm(midpoint - target, axis=-1)
            entered = first(errors <= .1)
            if entered is not None:
                arrival_ms = active_ms + (entered + 1) * TICK_MS
            k = int(errors.argmin())
            nearest_ms, nearest_error = active_ms + (k + 1) * TICK_MS, float(errors[k])
            pair = feet[nearest_ms // TICK_MS - 1]
            gap_error = float(np.linalg.norm(pair[0] - pair[1]) - command_gap)
            active_clearance = float(clearance[active].min())
            if key_ms <= last:
                key_error = float(errors[(key_ms - active_ms) // TICK_MS - 1])
    camera = camera_history(i, min(stop, submit_ms if submit_ms is not None else 1000), initial, c)
    return dict(gate=gate, first_ready_ms=int(d["ms"][first_ready]) if first_ready is not None else None,
                eligible_wait_ms=int(d["eligible"][:commit, i].sum()) * DECISION_MS if commit is not None else None,
                first_valid_forecast_ms=int(d["ms"][first_valid]) if first_valid is not None else None,
                rejected_moving_proposals=int(denied.sum()), submit_ms=submit_ms, first_actor_control_ms=submit_ms,
                skill=skill, skill_name=SKILLS[skill] if skill is not None else None, command_direction=side,
                commit_yaw_rad=float(d["yaw"][commit, i]) if commit is not None else None,
                commit_mid_m=d["mid"][commit, i] if commit is not None else None,
                target_m=target, target_direction=direction(target[1]) if target is not None else None,
                command_gap_m=command_gap, first_active_ms=active_ms if active_ms is not None and active_ms < stop else None,
                key_ms=key_ms, key_observed=key_error is not None, key_error_m=key_error,
                cross_ms=cross, cross_status="observed" if cross is not None else "right_censored_no_crossing" if commit is not None else "no_commit",
                cross_xyz_m=ball_at_cross, plane_source="own_key" if commit is not None else None,
                cross_direction=direction(ball_at_cross[1]) if ball_at_cross is not None else None,
                target_minus_ball_yz_m=(target - ball_at_cross)[1:] if ball_at_cross is not None else None,
                target_to_ball_at_plane_m=float(np.linalg.norm(target - ball_at_cross)) if ball_at_cross is not None else None,
                target_side_mismatch=bool(target[1] * ball_at_cross[1] < 0) if ball_at_cross is not None else None,
                first_within_10cm_ms=arrival_ms, arrival_minus_ball_ms=difference(arrival_ms, cross),
                nearest_mid_ms=nearest_ms, nearest_error_m=nearest_error,
                within_10cm=nearest_error <= .1 if nearest_error is not None else None,
                gap_error_m=gap_error, active_window_censored=active_end > stop if active_end is not None else None,
                key_minus_ball_ms=difference(key_ms, cross), nearest_minus_ball_ms=difference(nearest_ms, cross),
                decision_exposures_ms=exposure_used, submission_eta_method=eta_method, submission_estimate_ms=eta_ms,
                eta_uncertainty_ms=None,
                estimate_minus_ball_ms=difference(eta_ms, cross) if submit_ms is not None and cross is not None and submit_ms < cross else None,
                min_active_toe_ball_clearance_m=active_clearance, minimum_toe_ball_clearance_m=minimum_clearance,
                nearest_toe_ball_ms=nearest_toe_ms, nearest_toe_side=nearest_toe_side,
                clearance_censored=invalid or (active_end > stop if active_end is not None else False),
                camera_delay_ms=float(initial["cam_delay"][i] * 1000), camera=camera), err


def _unresolved_reason(row, on_target):
    """Name the missing evidence without changing the official outcome."""
    if row["invalid"]:
        return "invalid"
    if on_target is None:
        return "empty_reference_unknown"
    if row.get("capture_censored"):
        return "capture_censored"
    if not row["touch_before_goal"]:
        return "no_pre_goal_touch"
    if "tail_min_x_m" not in row:
        return "tail_unavailable"
    if row["tail_min_x_m"] <= BALL_RADIUS_M:
        return "near_or_behind_goal_line"
    if row["tail_min_x_m"] <= 1:
        return "inside_one_metre"
    return "not_continuously_outbound"


def _feet_at_empty(i, fixture, physics, at_ms, stop_ms):
    """Linearly interpolate actual toe centers on the physics clock. Never read past a first shot."""
    if physics is None or at_ms is None or at_ms < TICK_MS or at_ms > stop_ms:
        return None
    index = at_ms / TICK_MS - 1
    left, right = math.floor(index), math.ceil(index)
    toes = physics["toes"][[left, right], i]
    centers = toe_centers(toes, fixture["toe_offsets"], fixture["world_origin"][i])
    return centers[0] + (index - left) * (centers[1] - centers[0])


def pair_shots(rows, empty, fixture, empty_physics, physics=None):
    goal = dict(**goal_dimensions(fixture), curve_profile=str(fixture.get("curve_profile", "legacy")))
    for i, (row, ref) in enumerate(zip(rows, empty, strict=True)):
        target = row["target_m"]
        empty_stop = ref["observation_stop_ms"]
        empty_ball = np.vstack((fixture["pos"][i], empty_physics["ball"][:empty_stop // TICK_MS, i]))
        empty_cross, empty_at_cross = crossing(empty_ball, target[0] if target is not None else None)
        # An empty run stopped by fall, invalidity, or recording cutoff is unknown.
        on_target = True if ref["goal"] else False if ref["horizon_reached"] else None
        region = goal_region(ref["goal_line_cross_xyz_m"]) if on_target else None
        row.update(**goal, empty_goal_region=region)
        ref.update(**goal, empty_goal_region=region)
        conservative_save = bool(on_target and row["touch_before_goal"] and row["non_goal_evidence"]
                                 and not any(row[k] for k in ("goal", "fall", "invalid")))
        if row["goal"]:
            outcome = "goal" if on_target is not False else "own_goal"
        elif row["invalid"]:
            outcome = "invalid"
        elif row["fall"]:
            outcome = "fall"
        elif conservative_save:
            outcome = "save"
        elif on_target is False:
            outcome = "off_target"
        else:
            outcome = "unresolved"
        # Only the offline scorer sees this counterfactual trajectory. Omit
        # central shots and already-passed planes from the side comparison.
        empty_side = None
        if empty_cross is not None and row["submit_ms"] is not None and row["submit_ms"] < empty_cross:
            dx, dy, _ = empty_at_cross - row["commit_mid_m"]
            yaw = row["commit_yaw_rad"]
            lateral = math.cos(yaw) * dy - math.sin(yaw) * dx
            if abs(lateral) > SIDE_DEADBAND_M:
                empty_side = direction(lateral)
        target_delta = (np.asarray(target) - empty_at_cross)[1:] if empty_cross is not None else None
        feet = _feet_at_empty(i, fixture, physics, empty_cross, row.get("observation_stop_ms", 0))
        wait = difference(row["submit_ms"], row.get("first_ready_ms"))
        key_error = difference(row["key_ms"], empty_cross)
        eta_error = (difference(row["submission_estimate_ms"], empty_cross)
                     if row["submit_ms"] is not None and empty_cross is not None and row["submit_ms"] < empty_cross
                     else None)
        unresolved = outcome in ("unresolved", "invalid")
        row.update(empty_on_target=on_target, empty_goal_ms=ref["goal_ms"], empty_plane_ms=empty_cross,
                   empty_plane_xyz_m=empty_at_cross, empty_goal_line_xyz_m=ref["goal_line_cross_xyz_m"],
                   empty_intercept_side=empty_side,
                   direction_correct=row["command_direction"] == empty_side if empty_side is not None else None,
                   submit_wait_ms=wait, key_minus_empty_ms=key_error,
                   first_air_minus_submit_ms=difference(row.get("first_air_ms"), row["submit_ms"]),
                   first_air_minus_empty_ms=difference(row.get("first_air_ms"), empty_cross),
                   front_z_minus_target_at_key_m=difference(row.get("front_z_at_key_m"),
                                                           target[2] if target is not None else None),
                   earliest_key_minus_empty_ms=difference(key_error, wait),
                   arrival_minus_empty_ms=difference(row["first_within_10cm_ms"], empty_cross),
                   nearest_minus_empty_ms=difference(row.get("nearest_mid_ms"), empty_cross),
                   estimate_minus_empty_ms=eta_error, abs_estimate_minus_empty_ms=abs(eta_error) if eta_error is not None else None,
                   target_minus_empty_yz_m=target_delta,
                   target_to_empty_yz_m=float(np.linalg.norm(target_delta)) if target_delta is not None else None,
                   actual_gap_at_empty_m=float(np.linalg.norm(feet[0] - feet[1])) if feet is not None else None,
                   mid_to_empty_at_cross_m=float(np.linalg.norm(feet.mean(0) - empty_at_cross)) if feet is not None else None,
                   conservative_save=conservative_save, unresolved=unresolved, outcome=outcome,
                   unresolved_reason=_unresolved_reason(row, on_target) if unresolved else None)
        ref.update(empty_on_target=on_target, conservative_save=False,
                   unresolved=on_target is None,
                   outcome="goal" if on_target else "off_target" if on_target is False else "unresolved")


COUNT_FIELDS = ("goal", "fall", "invalid", "conservative_save", "unresolved", "capture_censored", "horizon_reached",
                "truncated", "any_touch", "touch_before_goal", "front_before_end", "then_goal", "touch_at_or_after_goal",
                "bilateral_before_goal", "bilateral_100ms",
                "held_at_end", "key_observed", "within_10cm", "active_window_censored", "target_side_mismatch")
TIMING_FIELDS = ("first_ready_ms", "submit_ms", "submit_wait_ms", "eligible_wait_ms",
                 "key_minus_empty_ms", "earliest_key_minus_empty_ms", "arrival_minus_empty_ms",
                 "nearest_minus_empty_ms", "estimate_minus_empty_ms", "abs_estimate_minus_empty_ms",
                 "key_minus_ball_ms", "arrival_minus_ball_ms", "estimate_minus_ball_ms")
GEOMETRY_FIELDS = ("command_gap_m", "actual_gap_at_empty_m", "target_to_empty_yz_m", "mid_to_empty_at_cross_m")


def counts(rows):
    result = {field: sum(bool(x.get(field)) for x in rows) for field in COUNT_FIELDS}
    result["n"] = len(rows)
    result["empty_on_target_n"] = sum(x["empty_on_target"] is True for x in rows)
    result["empty_off_target_n"] = sum(x["empty_on_target"] is False for x in rows)
    result["empty_unknown_n"] = sum(x["empty_on_target"] is None for x in rows)
    result["save_rate_on_target"] = result["conservative_save"] / result["empty_on_target_n"] if result["empty_on_target_n"] else None
    result["outcomes"] = dict(Counter(x["outcome"] for x in rows))
    result["unresolved_reasons"] = dict(Counter(x["unresolved_reason"] for x in rows if x.get("unresolved_reason")))
    result["cross_observed"] = sum(x.get("cross_ms") is not None for x in rows)
    result["nearest_observed"] = sum(x.get("nearest_mid_ms") is not None for x in rows)
    result["committed"] = sum(x.get("submit_ms") is not None for x in rows)
    result["longest_bilateral_ms_when_present"] = stats(
        x["longest_bilateral_ms"] for x in rows if x.get("bilateral_before_goal"))
    result["timing"] = {field: stats(x.get(field) for x in rows) for field in TIMING_FIELDS}
    result["geometry"] = {field: stats(x.get(field) for x in rows) for field in GEOMETRY_FIELDS}
    result["directions"] = {}
    for side in ("left", "right"):
        sided = [x for x in rows if x.get("empty_intercept_side") == side]
        result["directions"][side] = dict(n=len(sided), correct=sum(x["direction_correct"] for x in sided))
    return result


def axial_speed_groups(rows):
    """Group by initial approach speed towards the goal, independent of lateral and vertical motion."""
    groups = {}
    for row in rows:
        if "launch_axial_m_s" in row:
            lower = math.floor(row["launch_axial_m_s"])
            groups.setdefault(lower, []).append(row)
    return {f"[{lo},{lo + 1})": groups[lo] for lo in sorted(groups)}


def summarize(rows, empty, toe_error):
    def cohorts(values):
        on_target = [x for x in values if x["empty_on_target"] is True]
        return dict(all=counts(values), empty_on_target=counts(on_target))

    def selected(predicate):
        return cohorts([x for x in rows if predicate(x)])

    camera = [x["camera"] for x in rows]
    camera_counts = {field: sum(x[field] for x in camera) for field in (
        "in_range_and_view_n", "out_of_range_n", "out_of_view_n", "in_range_and_view_misses_n", "geometry_unknown_n")}
    camera_counts.update(exposures_n=sum(len(x["exposures"]) for x in camera),
                         shots_with_no_detection=sum(x["first_hit_ms"] is None for x in camera),
                         shots_with_no_in_range_and_view=sum(x["in_range_and_view_n"] == 0 for x in camera),
                         shots_with_out_of_range=sum(x["out_of_range_n"] > 0 for x in camera),
                         shots_with_out_of_view=sum(x["out_of_view_n"] > 0 for x in camera),
                         first_hit_ms=stats(x["first_hit_ms"] for x in camera))
    timing_fields = TIMING_FIELDS + (
                     "first_active_ms", "key_ms", "submission_estimate_ms", "cross_ms",
                     "first_within_10cm_ms", "nearest_mid_ms", "gap_error_m",
                     "nearest_minus_ball_ms", "target_to_ball_at_plane_m", "nearest_error_m", "camera_delay_ms",
                     "minimum_toe_ball_clearance_m", "min_active_toe_ball_clearance_m")
    timing = {field: stats(x[field] for x in rows) for field in timing_fields}
    timing["uncensored_nearest_minus_ball_ms"] = stats(x["nearest_minus_ball_ms"] for x in rows if x["active_window_censored"] is False)
    return dict(
        A=cohorts(rows), empty=cohorts(empty), toe_reconstruction_max_m=toe_error,
        motion=motion_summary(rows, stats),
        by_launch_axial_m_s={name: cohorts(group) for name, group in axial_speed_groups(rows).items()},
        by_shot=dict(left=selected(lambda x: x["shot_side"] == "left"), right=selected(lambda x: x["shot_side"] == "right"),
                     center=selected(lambda x: x["shot_side"] == "center"), high=selected(lambda x: x["high"]),
                     low_left=selected(lambda x: not x["high"] and x["shot_side"] == "left"),
                     low_right=selected(lambda x: not x["high"] and x["shot_side"] == "right"),
                     rolling=selected(lambda x: x["rolling"]), airborne=selected(lambda x: not x["rolling"])),
        gates=dict(Counter(x["gate"] for x in rows)), skills=dict(Counter(x["skill_name"] or "no_commit" for x in rows)),
        command_directions=dict(Counter(x["command_direction"] or "no_commit" for x in rows)),
        target_directions=dict(Counter(x["target_direction"] or "no_commit" for x in rows)),
        eta_methods=dict(Counter(x["submission_eta_method"] or "no_commit" for x in rows)),
        timing=timing, camera=camera_counts, geometry={field: stats(x[field] for x in rows) for field in GEOMETRY_FIELDS},
        unresolved_reasons=dict(Counter(x["unresolved_reason"] for x in rows if x["unresolved_reason"])),
        definitions=dict(
            ego_timing=EGO_TIMING, preparation_ms=PLANNER_PREPARATION_STEPS * CONTROL_MS,
            physics_hz=PHYSICS_HZ, control_hz=CONTROL_HZ, camera_hz=CAMERA_HZ, planner_hz=PLANNER_HZ,
            forecast_ms=FORECAST_MS.tolist(),
            high_min_sampled_target_z_m=HIGH_M, left_is_positive_y=True, horizon_ms=HORIZON_MS,
            launch_axial_m_s="Initial -vx in 1 m/s bins. launch_speed_m_s is the initial 3D speed.",
            on_target="Paired empty net recorded a whole-ball goal by its first terminal or 6 s follow-up.",
            save="On-target, robot touch, no goal/fall/invalidity, 6 s follow-up with stable hold, stopped in front, or moving away.",
            stopped="Final 0.5 s of controls had x > ball radius and speed < 0.02 m/s.",
            moving_away="Final 0.5 s of controls had x > 1 m and vx > 0.",
            flight_by_key="Two consecutive 50 Hz controls with no foot or body ground support by the key. Null if the key or support was not observed.",
            first_air_ms="First of two consecutive unsupported samples after submission through the observed active window.",
            rear_loaded_through_key="At least one rear foot supported at every 50 Hz sample from submission through key.",
            rolling_reversal_rad="Peak of three alternating 20 or 40 ms joint increments, using the smallest excursion. Excludes windows overlapping first impact and 20 ms of recoil.",
            contact_clock="Native 500 Hz. Contact at or after the exact goal tick is not pre-goal contact.",
            bilateral="Simultaneous FL and FR ball contact before goal. The 100 ms threshold requires consecutive ticks. Held at end is scored separately.",
            directions=f"Empty ball crossing after commit, relative to front midpoint and yaw at commit for |Y| > {SIDE_DEADBAND_M} m.",
            timing="Scheduled key or first front midpoint within 10 cm of target minus ball arrival at command X. Negative is early. Empty uses the unblocked trajectory.",
            submit_wait_ms="Time from first eligible decision to commit. eligible_wait_ms counts only eligible decision intervals.",
            earliest_key_minus_empty_ms="Scheduled offset minus submit_wait_ms, holding chosen skill and target fixed. No new rollout.",
            geometry="Empty crossing at the chosen X plane. YZ error uses the planned target. Actual gap and midpoint use interpolated toe centers through first-shot stop only.",
            unresolved_reasons="First missing condition for a confirmed save. Tail checks use the final 0.5 s. Outcomes unchanged.",
            camera="Center projection with sampled camera extrinsics and 0.25–6 m axial range. Exposure 0 through commit or first 1 s, clipped at first-shot observation stop. Range and FOV flags may overlap.",
            eta=f"Offline linear interpolation/extrapolation of the {'/'.join(map(str, FORECAST_STEPS))}-step frozen forecast. Uncertainty unavailable.",
        ),
    )


DECISION_FIELDS = "ms live proposed action features valid yaw mid slots rng obs eligible accepted points gap first_active term trunc end_goal end_touch invalid"
CONTROL_FIELDS = "tick pose feet ball velocity frame start goal touch front ground post fell held invalid capture seen"


def _check_people_exposures(log, clear, live, clear_live):
    """Check noise draws on every exposure and packet delivery through both first shots."""
    ms = np.arange(0, HORIZON_MS + 1, CAPTURE_MS)
    shape = (len(ms), live.shape[1])
    require(np.array_equal(log["ms"], ms) and log["pixels"].shape == log["received"].shape == shape,
            "Incomplete people A/B exposure clock")
    require(np.all(log["pixels"] >= 0), "Negative visible pixel count")
    if clear is None:
        require(str(log["arm"]) == "clear" and not log["pixels"].any(), "Expected a clear people A/B reference")
        return
    require(str(log["arm"]) == "people" and str(clear["arm"]) == "clear", "Unexpected people A/B arms")
    for field in ("checkpoint_sha256", "predictor_sha256", "ms", "sensor_rng"):
        require(equal(log[field], clear[field]), f"People A/B differs in {field}")
    # An exposure occurs before any autoreset on the same tick.
    common = (live & clear_live)[np.maximum(0, ms // DECISION_MS - 1)]
    require(equal(log["received"][common], clear["received"][common]), "Different first-shot ToF drops")


def _people_frames(log, i, row):
    """Count exposures surviving actual occlusion, holes, packet drops and sensor delay."""
    stop = row["submit_ms"] if row["submit_ms"] is not None else row["end_decision_ms"]
    arrival = np.ceil((log["ms"] + row["camera_delay_ms"] - 1.e-5) / DECISION_MS).astype(int) * DECISION_MS
    visible = (log["pixels"][:, i] > 0) & log["received"][:, i] & (arrival <= stop)
    return [dict(capture_ms=int(log["ms"][j]), available_ms=int(arrival[j]), pixels=int(log["pixels"][j, i]))
            for j in np.flatnonzero(visible)]


def score(capture, baseline, output):
    files = Archives()
    empty_dir = capture if (capture / "empty_initial.npz").is_file() else baseline
    require(empty_dir is not None, "This capture needs an empty arm or an external baseline directory")
    initial = files.read(capture, "A_initial")
    require(str(initial.get("ego_timing", "standard")) == EGO_TIMING,
            "Set SHOUMEN_EGO_TIMING to the profile used for this evaluation capture")
    draw = files.read(capture, "draw")
    a = files.read(capture, "A_decisions", DECISION_FIELDS)
    empty = files.read(empty_dir, "empty_decisions", DECISION_FIELDS)
    people_log = files.read(capture, "people_ab", optional=True)
    clear_log = files.read(baseline, "people_ab", optional=True) if baseline is not None else None
    if people_log is not None or clear_log is not None:
        require(people_log is not None and "people_layout" in initial and (baseline is None or clear_log is not None),
                "Incomplete people A/B pair")
        clear_live = files.read(baseline, "A_decisions", "rng ms live")["live"] if baseline is not None else None
        _check_people_exposures(people_log, clear_log, a["live"], clear_live)
    checks = verify_pair(files, capture, baseline, empty_dir, initial, draw, a, empty, people_ab=clear_log is not None)
    checks.update(goal_dimensions(initial), curve_profile=str(initial.get("curve_profile", "legacy")))
    checks["people_ab_arm"] = str(people_log["arm"]) if people_log is not None else None
    checks["walking_people"] = bool(initial.get("walking_people", False))
    packet = files.read(capture, "original_packet", optional=True)
    checks["fixed_gap_m"] = float(packet["fixed_gap_m"]) if packet is not None and "fixed_gap_m" in packet else None
    physics = files.read(capture, "A_physics", "ball toes contacts")
    rows, toe_error = trace_arm("A", initial, draw, files.read(capture, "A_controls", CONTROL_FIELDS), a, physics, packet)
    empty_physics = files.read(empty_dir, "empty_physics", "ball contacts")
    reference, _ = trace_arm("empty", initial, draw, files.read(empty_dir, "empty_controls", CONTROL_FIELDS), empty, empty_physics)
    pair_shots(rows, reference, initial, empty_physics, physics)
    if "people_layout" in initial:
        for i, (row, layout) in enumerate(zip(rows, initial["people_layout"], strict=True)):
            row["people_count"] = int((layout[:, 0] > 0).sum()) if checks["people_ab_arm"] != "clear" else 0
            row["people"] = row["people_count"] > 0
            if people_log is not None:
                row["people_frames"] = _people_frames(people_log, i, row)
                row["eligible_people_frames"] = len(row["people_frames"])
                require(row["people"] or not row["people_frames"], "Visible human pixels in a clear lane")
    summary = summarize(rows, reference, toe_error)
    summary["definitions"].update(goal_dimensions(initial), legacy_goal_m=LEGACY_GOAL, curve_profile=checks["curve_profile"],
                                  empty_goal_region="Whole-ball clearance at the first empty-net x=0 crossing, "
                                                    "relative to the legacy opening. Left is positive Y.")
    summary["definitions"]["fixed_gap_m"] = checks["fixed_gap_m"]
    summary["definitions"]["people_ab_arm"] = checks["people_ab_arm"]
    summary["definitions"]["walking_people"] = checks["walking_people"]
    output.mkdir(parents=True, exist_ok=False)
    for name, data in (("shots", dict(A=rows, empty=reference)), ("summary", summary), ("pair_checks", checks)):
        with (output / f"{name}.json").open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False, default=lambda value: value.tolist())
            f.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("baseline", type=Path, nargs="?")
    parser.add_argument("--output", type=Path, help="New output directory, defaults to CAPTURE/analysis")
    args = parser.parse_args()
    capture = args.capture.resolve()
    baseline = args.baseline.resolve() if args.baseline is not None else None
    output = args.output.resolve() if args.output is not None else capture / "analysis"
    summary = score(capture, baseline, output)
    results = summary["A"]["all"]
    print(f"{results['n']} balls, {results['empty_on_target_n']} empty on target, "
          f"{results['conservative_save']} conservative saves, {results['goal']} goals, "
          f"{results['fall']} falls, {results['unresolved']} unresolved")
    print_motion(summary["motion"])
    print(output)


if __name__ == "__main__":
    main()
