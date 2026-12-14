"""Summarize Bézier tracking attainment from an independent evaluation report."""

import math

from shoumen.learning.imitation import KEEPER_V1, VIDEO_V1, imitation_mode_from


TOLERANCE_M = 0.10
SKILL_STEPS = 15
# The selected events and normalized phases in the video_v1 reference.
_VIDEO_INTERCEPTION_EVENTS = {
    "sidestep": ("sweep_lead_toe", 0.51),
    "dive": ("block_low_with_both_front_toes", 0.63),
    "jump": ("intercept_high_with_both_front_toes", 0.49),
}


def _interception_windows(mode):
    windows = {}
    if mode == KEEPER_V1:
        from shoumen.learning.bezier_reward import KEY_STEPS
        from shoumen.learning.motion import SKILL_NAMES

        for skill, step in enumerate(KEY_STEPS[1:], start=1):
            windows[SKILL_NAMES[skill]] = {
                "event": "keeper_intercept", "event_phase": step / SKILL_STEPS,
                "step": step, "window_end_phase": step / SKILL_STEPS,
            }
    if mode == VIDEO_V1:
        for skill, (event, phase) in _VIDEO_INTERCEPTION_EVENTS.items():
            step = min(range(1, SKILL_STEPS + 1), key=lambda index: abs(index / SKILL_STEPS - phase))
            windows[skill] = {
                "event": event, "event_phase": phase, "step": step, "window_end_phase": step / SKILL_STEPS,
            }
    return windows


def _valid_error(error):
    return type(error) in (int, float) and math.isfinite(error) and error >= 0


def _episode_attainment(episode, interception_step):
    measured = episode["measured_skill_steps"]
    if (type(measured) is not int or not 0 <= measured <= SKILL_STEPS
            or episode.get("expected_skill_steps", SKILL_STEPS) != SKILL_STEPS):
        raise ValueError(f"Expected at most {SKILL_STEPS} measured Bézier skill steps per episode")

    errors = episode.get("tracking_errors_m")
    if errors is None:
        maximum = episode.get("tracking_error_max_m")
        # A full trace is required for observed step-level metrics. A valid
        # maximum can prove whether every action window met the tolerance.
        step_hits = 0 if measured == 0 else None
        all_steps_hits = None
        if measured < SKILL_STEPS:
            all_steps_hits = 0
        elif _valid_error(maximum):
            all_steps_hits = int(maximum <= TOLERANCE_M)
    else:
        if (not isinstance(errors, list) or len(errors) != measured
                or not all(_valid_error(error) for error in errors)):
            raise ValueError("tracking_errors_m must have one finite nonnegative error per measured skill step")
        step_hits = sum(error <= TOLERANCE_M for error in errors)
        all_steps_hits = int(step_hits == SKILL_STEPS)

    def at_step(step):
        if step is None:
            return None
        if measured < step:
            return 0
        return None if errors is None else int(errors[step - 1] <= TOLERANCE_M)

    return {
        "measured_skill_steps": measured,
        "traced_episodes": int(errors is not None),
        "step_hits": step_hits,
        "interception_step_hits": at_step(interception_step),
        "p4_step_hits": at_step(SKILL_STEPS),
        "all_steps_hits": all_steps_hits,
    }


def _summarize_group(scored, *, has_interception_window):
    count = len(scored)
    summary = {
        "episodes": count,
        "measured_skill_steps": sum(episode["measured_skill_steps"] for episode in scored),
        "traced_episodes": sum(episode["traced_episodes"] for episode in scored),
    }
    denominators = {
        "step_hits": SKILL_STEPS * count,
        "interception_step_hits": count if has_interception_window else 0,
        "p4_step_hits": count,
        "all_steps_hits": count,
    }
    for metric, denominator in denominators.items():
        values = [episode[metric] for episode in scored]
        hits = None
        if not denominator:
            status = "not_applicable"
        elif None in values:
            status = "needs_replay"
        else:
            status = "exact"
            hits = sum(values)
        summary[metric] = {
            "hits": hits, "denominator": denominator, "rate": None if hits is None else hits / denominator,
            "status": status,
        }
    return summary


def summarize_bezier_attainment(report):
    """Read a decoded evaluate_skills report and count hits at 0.10 m or less.

    Episode traces contain only action windows in order. Unexecuted windows
    count as misses. For reports without traces, use the maximum only to
    recover the full-action result, and mark unknown counts as needs_replay.
    """
    mode = imitation_mode_from(report)
    windows = _interception_windows(mode)
    all_episodes = []
    by_skill, by_skill_side = {}, {}
    for skill, result in report["skills"].items():
        if result["status"] != "evaluated":
            continue
        step = windows[skill]["step"] if skill in windows else None
        scored = {"left": [], "right": []}
        for episode in result["episodes"]:
            scored[episode["side"]].append(_episode_attainment(episode, step))
        skill_episodes = scored["left"] + scored["right"]
        all_episodes.extend(skill_episodes)
        by_skill[skill] = _summarize_group(skill_episodes, has_interception_window=step is not None)
        by_skill_side[skill] = {
            side: _summarize_group(episodes, has_interception_window=step is not None)
            for side, episodes in scored.items()
        }
    return {
        "tolerance_m": TOLERANCE_M,
        "skill_steps": SKILL_STEPS,
        "imitation_mode": mode,
        "interception_windows": windows,
        "overall": _summarize_group(all_episodes, has_interception_window=bool(windows)),
        "by_skill": by_skill,
        "by_skill_side": by_skill_side,
    }
