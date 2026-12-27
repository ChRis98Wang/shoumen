"""Each timing profile is fixed at import. Check it in a clean process."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_shot_groups_use_initial_approach_component():
    from shoumen.ego_score import axial_speed_groups

    rows = [dict(launch_axial_m_s=v, launch_speed_m_s=9.) for v in (4., 4.99, 5., 7.99)]
    assert axial_speed_groups(rows) == {"[4,5)": rows[:2], "[5,6)": rows[2:3], "[7,8)": rows[3:]}


@pytest.mark.parametrize("profile", ["fast10", "fast"])
def test_fast_eval_and_export(profile, tmp_path):
    subprocess.run([sys.executable, "-B", __file__, str(tmp_path)], check=True,
                   env={**os.environ, "SHOUMEN_EGO_TIMING": profile})


def check(tmp_path):
    from zipfile import ZipFile

    import numpy as np
    import torch

    from scripts.pack_onboard import pack
    from shoumen.assets.t1_joints import STANDING
    from shoumen.ego_clock import EGO_TIMING
    from shoumen.ego_score import DECISION_MS, FORECAST_MS, HORIZON_MS, STEPS, eta
    from shoumen.keeper_export import SKILLS, _actor, replay_identity
    from shoumen.onboard import load_planner_replay
    from shoumen.perception.ego_depth import EGO
    from test_onboard import image, make_bundle, onboard

    torch.set_num_threads(1)
    hz, first_decision = (25, 8) if EGO_TIMING == "fast" else (10, 15)
    assert EGO.hz == hz
    assert STEPS == 6 * hz and DECISION_MS * STEPS == HORIZON_MS == 6000
    assert FORECAST_MS.tolist() == [340, 360, 400]
    assert eta(np.array([.8, .6, .2]), 100, .4) == (480, "interpolated")
    path, _ = make_bundle(tmp_path)
    pack(path, tmp_path / "inference.zip")
    with ZipFile(tmp_path / "inference.zip") as archive:
        assert "shoumen/ego_clock.py" in archive.namelist()
        archive.extractall(tmp_path / "unpacked")
    planner = onboard(tmp_path / "unpacked/latest.pt")
    assert planner._track.people_trained

    hashes = {name: "a" * 64 for name in SKILLS}
    actors = {name: _actor().state_dict() for name in SKILLS}
    torch.save(dict(identity=replay_identity(), actors=actors, low_level_sha256=hashes), tmp_path / "keeper.pt")
    keeper = load_planner_replay(tmp_path / "keeper.pt", low_level_sha256=hashes)
    keeper.reset(0., q=STANDING, rpy=[0.] * 3)
    planner.reset(0., q=STANDING, tilt=[0.] * 2)
    # With 105 ms latency two distinct exposures arrive by 160 ms (25 Hz)
    # or 300 ms (10 Hz). A single observation must never trigger submission.
    assert image(planner, 0., .105, 2.)
    assert image(planner, 1/hz, 1/hz + .105, 1.8)
    for tick in range(1, first_decision + 11):
        t = tick / 50
        action = planner.control(t, q=STANDING, tilt=[0.] * 2, target=STANDING)
        assert (action is None) == (tick % (50 // hz) != 0)
        if action is not None:
            assert int(action[0]) == (3 if tick == first_decision else 0)
        result = keeper.control(t, q=STANDING, rpy=[0.] * 3, request=action)
        if tick < first_decision:
            assert result.age is None
        else:
            assert result.age == tick - first_decision - 5
            if action is not None:
                assert planner.last_observation[202].item() == pytest.approx(max(0, result.age) / 25)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    check(Path(sys.argv[1]))
