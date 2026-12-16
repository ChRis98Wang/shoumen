"""Measure paired, native Newton head-depth tracks. The robot holds its stance."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

import torch

from shoumen.kit_process import open_native_kit
from shoumen.perception.ego_depth import EGO, EgoBallTrack
from shoumen.perception.ego_fusion import FORECAST_STEPS
from shoumen.soccer.shooting import sample_shots
from shoumen.timing import CONTROL_HZ, PHYSICS_HZ


def distribution(values):
    if not values.numel():
        return {"count": 0}
    return dict(count=values.numel(), median=values.quantile(.5).item(), p90=values.quantile(.9).item(),
                mean=values.mean().item())


@torch.no_grad()
def measure(env, args):
    import warp as wp
    from shoumen.perception.ego_camera import EgoDepthCamera

    n, device = env.num_envs, env.device
    ids = torch.arange(n, device=device)
    shots = sample_shots(n, generator=torch.Generator(device=device).manual_seed(args.seed))
    cameras = [EgoDepthCamera(env.body.model, args.calibration, randomize=dr,
                              generator=torch.Generator(device=device).manual_seed(args.seed ^ 0x3713))
               for dr in (False, True)]
    tracks = [EgoBallTrack(n, device) for _ in cameras]

    def capture(camera, now):
        camera.capture(now, env.body.manager.get_state_0(), env.body.feedback().base_pose,
                       env.body.origin, env.body.axes)
        return camera.buffer.read(now)

    def truth():
        xyz = env.ball_position + env.scene.env_origins - env.body.origin
        return (xyz[:, None] @ env.body.axes).squeeze(1)

    # Empty pitch, no actor ID information given to the detector.
    # The project's default parked ball at (4, 2, R) is in the wide depth FOV.
    env.reset_ball(ids, (-1.5, 0., 0.35))
    empty = []
    for camera in cameras:
        assert wp.to_torch(camera.depth).shape == (n, 1, 190, 288)
        camera.reset(0., ids)
        delay = camera.buffer.sampled_delay_s
        shift = camera.translation - camera.nominal
        if camera.randomize:
            assert ((EGO.delay_s[0] <= delay) & (delay <= EGO.delay_s[1])).all()
            assert 0. < shift.abs().amax() <= EGO.mount_offset_m + 1e-6
            assert 0. < (camera.scale - 1.).abs().amax() <= EGO.scale_error + 1e-6
            assert 0. < camera.holes.max() <= EGO.max_holes
            assert 0. < camera.miss.max() <= EGO.max_miss
            assert not torch.equal(camera.q, camera.nominal_q)
        else:
            assert not delay.any() and not shift.any() and torch.equal(camera.q, camera.nominal_q)
        capture(camera, 0.)
        empty.append(camera.buffer.read(0.2).valid.sum().item())
        camera.reset(0., ids)
    env.reset_ball(ids, shots.position, shots.velocity, shots.angular_velocity)
    history, results, crops = [], [[], []], []
    target = env.body.stance.expand(n, -1)
    for tick in range(161):
        if tick:
            env.step_physics(target, ticks=PHYSICS_HZ // 100)
        history.append(truth())
        if tick % 10:
            continue
        for camera, track, rows in zip(cameras, tracks, results):
            now = tick / 100
            obs = capture(camera, now)
            if args.traces and not camera.randomize and tick <= 40:
                crops.append(wp.to_torch(camera.depth)[shots.rolling, 0].clone())
            if not tick:
                assert obs.received.all() if not camera.randomize else not obs.received.any()
            track.push(obs.points_g, obs.captured_at, obs.valid)
            slots, flags = track.features(now)
            rows.append((obs, slots, flags))

    trajectory = torch.stack(history)
    a, b = trajectory[:-1], trajectory[1:]
    crosses = (a[:, :, 0] > EGO.plane_m) & (b[:, :, 0] <= EGO.plane_m)
    tick = crosses.int().argmax(0)
    prev, cur = a[tick, ids], b[tick, ids]
    weight = (prev[:, 0] - EGO.plane_m) / (prev[:, 0] - cur[:, 0]).clamp_min(1e-6)
    intersection = prev + (cur - prev) * weight[:, None]
    arrived = (tick + weight) / 100
    eligible = crosses.any(0) & ((env.robot_touch_tick == 0) | (env.robot_touch_tick > arrived * PHYSICS_HZ))
    report = dict(seed=args.seed, config=asdict(EGO), shots=n, rolling=shots.rolling.sum().item(),
                  crossed_before_contact=eligible.sum().item())
    for name, camera, rows, false_hits in zip(("nominal", "randomized"), cameras, results, empty):
        errors, first, first_eta, leads = [], [], [], []
        diagnostics = {"rolling": [0, 0], "flight": [0, 0]}
        found = torch.zeros_like(eligible)
        possible = 0
        for k, (obs, slots, flags) in enumerate(rows):
            # Compare each measurement at exposure time, each prediction at decision time.
            stamp = (obs.captured_at * 100).round().long()
            actual = trajectory[stamp, ids]
            early = obs.received & (stamp <= 30)  # first four distinct exposures, well before contact
            possible += early.sum().item()
            errors.append((obs.points_g - actual).norm(dim=1)[early & obs.valid])
            for key, group in (("rolling", shots.rolling), ("flight", ~shots.rolling)):
                diagnostics[key][0] += int((early & group & obs.valid).sum())
                diagnostics[key][1] += int((early & group).sum())
            hit = eligible & flags[:, -1] & ~found & (arrived > k / 10)
            first.append((slots[:, -1, :2] - intersection[:, 1:]).norm(dim=1)[hit])
            first_eta.append((slots[:, -1, 2] + k / 10 - arrived).abs()[hit])
            leads.append(arrived[hit] - k / 10)
            found |= hit
        error = torch.cat(errors)
        lead = torch.cat(leads)
        report[name] = dict(empty_false_hits=false_hits, exposures=possible, centre_error_m=distribution(error),
                            detections_and_exposures=diagnostics,
                            centre_within_5cm=(error <= 0.05).sum().item(),
                            first_lead_s=distribution(lead),
                            at_least_300ms=int((lead >= .300).sum()),
                            lead_for_first_intercept=int((lead >= min(FORECAST_STEPS) / CONTROL_HZ).sum()),
                            roll_predictions=int((found & shots.rolling).sum()),
                            flight_predictions=int((found & ~shots.rolling).sum()),
                            first_crossing_error_m=distribution(torch.cat(first)),
                            first_arrival_error_s=distribution(torch.cat(first_eta)))
        state = camera.buffer.read(1.8)
        mount = camera.translation.clone()
        delay = camera.buffer.sampled_delay_s
        camera.reset(1.8, ids[:1])
        remaining = camera.buffer.read(1.8)
        assert not remaining.received[0] and remaining.received[1:].all()
        torch.testing.assert_close(remaining.points_g[1:], state.points_g[1:], rtol=0., atol=0.)
        torch.testing.assert_close(camera.translation[1:], mount[1:], rtol=0., atol=0.)
        torch.testing.assert_close(camera.buffer.sampled_delay_s[1:], delay[1:], rtol=0., atol=0.)
    if args.traces:
        torch.save({"shots": asdict(shots), "truth": trajectory, "eligible": eligible, "arrived": arrived,
                    "rolling_depth": torch.stack(crops),
                    "tracks": [[(obs.points_g, obs.valid, obs.captured_at, slots, flags)
                                for obs, slots, flags in rows] for rows in results]}, args.traces)
    print(json.dumps(report), flush=True)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    assert report["nominal"]["empty_false_hits"] == 0
    assert report["randomized"]["empty_false_hits"] == 0
    assert all(report[mode]["exposures"] == 4 * n for mode in ("nominal", "randomized"))
    assert report["nominal"]["centre_within_5cm"] >= 0.90 * 4 * n
    assert report["randomized"]["first_crossing_error_m"]["count"] > 0
    if n >= 100:
        random = report["randomized"]
        assert random["centre_error_m"]["count"] >= 0.85 * n * 4
        assert random["first_crossing_error_m"]["count"] >= 0.85 * n
        assert random["first_crossing_error_m"]["median"] < 0.05
        assert random["first_arrival_error_s"]["p90"] < 0.050


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--calibration", type=Path, default=Path("runs/calibration/head_camera.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--traces", type=Path)
    args = parser.parse_args()
    with open_native_kit("cuda:0", True, num_envs=args.num_envs, physics="newton"):
        from shoumen.tasks.goalkeeper_direct.config.t1.planner_pitch import PlannerPitchEnv, PlannerPitchEnvCfg

        cfg = PlannerPitchEnvCfg()
        cfg.scene.num_envs = args.num_envs
        env = PlannerPitchEnv(cfg)
        try:
            env.reset(seed=args.seed)
            measure(env, args)
        finally:
            env.close()


if __name__ == "__main__":
    main()
