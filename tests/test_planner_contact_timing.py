"""Planner timing diagnostics must distinguish a command from real contact."""

import pytest

from scripts.inspect_planner_eval import command_readiness, contact_timing


def test_inactivity_distinguishes_seeing_the_ball_from_choosing_to_wait():
    rows = [
        dict(first_visible_decision=seen, first_ready_decision=ready, decision=cmd)
        for seen, ready, cmd in [
            (None, None, None), (1, None, None), (2, 4, None), (0, 0, 0), (1, 2, 3)
        ]
    ]
    assert command_readiness(rows) == {
        "ever_visible": 4,
        "ever_ready": 3,
        "first_visible_decision": {"0": 1, "1": 2, "2": 1},
        "first_ready_decision": {"0": 1, "2": 1, "4": 1},
        "never_visible": 1,
        "visible_never_ready": 1,
        "ready_but_waited": 1,
    }


def shot(skill="jump", decision=2, front=320, reached=True):
    return {
        "lane": 0,
        "skill": skill,
        "decision": decision,
        "first_touch_tick": front,
        "first_front_tick": front,
        "key_reached": reached,
    }


def test_different_clocks_and_diagnostic_boundaries():
    rows = [
        shot(front=295),
        shot(front=345),
        shot(front=294, reached=False),
        shot("dive", front=376),
        shot("sidestep", front=None),
        shot("stand", decision=None, front=50, reached=False),
    ]
    r = contact_timing(
        rows, preparation=10, planner_hz=10, control_hz=50, physics_hz=500
    )
    assert [row["key_tick"] for row in r["committed_offsets"]] == [
        320,
        320,
        320,
        350,
        330,
    ]
    assert r["committed"] == 5 and r["stand_front_contacts"] == 1
    assert r["front"] == {
        "trials": 5,
        "with_contact": 4,
        "contacts_without_reached_key": 1,
        "early": 1,
        "within": 2,
        "late": 1,
        "median_ms": 0.0,
    }
    assert r["front_key_reached"]["with_contact"] == 3
    assert r["front_by_skill"]["sidestep"]["median_ms"] is None


def test_no_implicit_prep_for_unprepared_shots():
    r = contact_timing(
        [shot(decision=0, front=120)],
        preparation=0,
        planner_hz=10,
        control_hz=50,
        physics_hz=500,
    )
    assert r["front"]["median_ms"] == 0
    with pytest.raises(ValueError, match="Invalid clock"):
        contact_timing([], preparation=0, planner_hz=12, control_hz=50, physics_hz=500)
    with pytest.raises(ValueError, match="decision time"):
        contact_timing(
            [shot(decision=None)],
            preparation=0,
            planner_hz=10,
            control_hz=50,
            physics_hz=500,
        )
