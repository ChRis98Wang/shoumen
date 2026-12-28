"""Keep hardware aperture, physics geometry, scoring and training shots aligned."""

import json
import math

import pytest
import torch

from shoumen.soccer.pitch import build_pitch_configs
from shoumen.soccer.replay import DT_S, PHYSICS_STEPS, load_empty_goal_fixture
from shoumen.soccer.shooting import BALL, GOAL_HEIGHT, GOAL_WIDTH, GoalLine, sample_shots


def test_goal_clear_opening_in_physics_scene():
    (_, right, left, bar), ball = build_pitch_configs()
    assert (GOAL_WIDTH, GOAL_HEIGHT) == (1.80, 1.20)
    assert right.spawn.radius == left.spawn.radius == bar.spawn.radius == .04
    assert bar.spawn.axis == "Y"
    assert ball.spawn.radius == BALL.radius == pytest.approx(.61 / (2 * math.pi))
    for post, sign in ((right, 1), (left, -1)):
        x, y, z = post.init_state.pos
        assert x == 0 and sign * y - post.spawn.radius == pytest.approx(.90)
        assert z == pytest.approx(post.spawn.height / 2)
        assert sign * y == pytest.approx(bar.spawn.height / 2)
    assert bar.init_state.pos[2] - bar.spawn.radius == pytest.approx(1.20)


def test_scoring_at_both_upper_corners_requires_whole_ball_past_line():
    r = BALL.radius
    y, z = .90 - r, 1.20 - r
    # On the inside tangent, 1 mm outside the post, 1 mm above the crossbar,
    # and a rolling ball in the newly opened side strip.
    yz = torch.tensor([(side * lateral, height) for side in (-1, 1)
                       for lateral, height in ((y, z), (y + .001, z), (y, z + .001), (.75, r))],
                      dtype=torch.float64)

    def position(x):
        return torch.cat((yz.new_full((len(yz), 1), x), yz), dim=1)

    line = GoalLine(len(yz))
    assert not line.step(position(.2), position(-r)).any()
    assert line.step(position(-r), position(-r - .001)).tolist() == [True, False, False, True] * 2


def test_sampler_reaches_new_upper_corners_and_rolling_edges():
    shots = sample_shots(8192, generator=torch.Generator().manual_seed(202612220))
    y, z = shots.target_yz.T
    assert (y.abs() <= .90 - BALL.radius).all()
    assert ((z >= BALL.radius) & (z <= 1.20 - BALL.radius)).all()
    for side in (-1, 1):
        edge = y * side > .75
        assert (edge & shots.rolling).any()
        assert (edge & (z > 1.05)).any()


@pytest.mark.parametrize("width,height", [(1.50, 1.20), (1.80, .90)])
def test_older_fixtures_cannot_supply_the_new_goal_denominator(tmp_path, width, height):
    path = tmp_path / "fixture.json"
    protocol = dict(physics_dt_s=DT_S, physics_steps=PHYSICS_STEPS, goal_width_m=width, goal_height_m=height)
    path.write_text(json.dumps(dict(schema_version=1, protocol=protocol)))
    with pytest.raises(ValueError, match="1.80 x 1.20 m goal"):
        load_empty_goal_fixture(path)
