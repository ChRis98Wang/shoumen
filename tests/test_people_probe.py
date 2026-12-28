"""Paired no-ball probe keeps camera DR and the policy gate fixed."""
from hashlib import sha256

import newton
import torch
import warp as wp

from scripts.probe_people import _joint, probe
from shoumen.onboard import _load_actor
from shoumen.perception.relative_track import RelativeTrack
from test_onboard import make_bundle


def test_paired_false_positives_count_disagreements():
    a = torch.tensor([False, False, True, True, False])
    b = torch.tensor([False, True, True, False, True])
    assert _joint(a, b) == dict(total=5, both=1, neither=1, only_clear=1, only_people=2, delta_count=1, delta_pp=20.)
    assert _joint(a[:0], b[:0])["delta_pp"] is None


def test_no_ball_probe_pairs_sensor_draws_and_counts_one_commit_per_lane(tmp_path):
    mount = tmp_path / "camera.json"
    mount.write_text('{"translation_m":[0,0,0],"rotation_xyz_deg":[0,0,0]}')
    ck, _ = make_bundle(tmp_path, calibration_sha256=sha256(mount.read_bytes()).hexdigest())
    n, frames = 6, 5
    track = RelativeTrack(n, "cpu", tmp_path / "predictor.pt")
    actor = _load_actor(torch.load(ck, weights_only=True), track, "cpu")
    images = []

    def spurious(depth):
        # Synthetic false hits only on upright objects well above the horizon.
        point = torch.zeros(len(depth), 3)
        point[:, 2] = 3. - .2 * (len(images) % frames)
        images.append(depth.clone())
        return point, (depth[:, :65] > 0).flatten(1).any(1), torch.zeros(len(depth), 16)

    track.detector = spurious
    with wp.ScopedDevice("cpu"):
        builder = newton.ModelBuilder()
        for _ in range(n):
            builder.begin_world()
            builder.add_shape_box(body=-1, xform=wp.transform(wp.vec3(0., 0., -.05), wp.quat_identity()),
                                  hx=8., hy=8., hz=.05)
            builder.end_world()
        report = probe(builder.finalize(device="cpu"), spurious, mount, 88, frames,
                       planner=(track, actor), paired=True, walking_people=True)
    pair = report["paired"]
    assert 0 < pair["exposed_scenes"] <= pair["assigned_scenes"] == n
    assert pair["false_detections"]["total"] == pair["clear"]["received"] == pair["people"]["received"]
    assert pair["false_detections"]["only_clear"] == 0
    assert pair["false_detections"]["only_people"] > 0
    assert pair["false_commit_scenes"]["only_people"] == pair["people"]["scenes_with_false_forecast"] > 0
    assert pair["false_commit_scenes"]["only_people"] == len(pair["first_false_commits"])
    assert all(e["clear"]["submit_ms"] is None and e["people"]["skill"] == "jump"
               for e in pair["first_false_commits"])
    assert len(images) == frames * 2
    # The same DR noise and dropouts must occur outside the person's silhouette.
    for people, clear in zip(images[:frames], images[frames:]):
        assert torch.equal(people[:, -10:], clear[:, -10:])
