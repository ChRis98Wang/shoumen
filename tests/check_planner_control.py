"""Check the live GPU planner interface against the frozen grip skill actors."""

from argparse import ArgumentParser
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import torch

from shoumen.kit_process import open_native_kit
from shoumen.learning.front_pair import GAP_DEFAULT_M, GAP_MAX_M, GAP_MIN_M, GAP_OBS_DIM
from shoumen.learning.motion import DIVE, JUMP, STAND
from shoumen.learning.planner import CONTROLS_PER_STEP, INTERCEPT_VALID, OBS_DIM, TASK_ID
from shoumen.learning.shot_reward import CATCH
from shoumen.perception.head_camera import rotation_from_xyzw
from shoumen.perception.relative_memory import level
from shoumen.perception.relative_track import proprioception


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MILESTONE = ROOT / "runs/50-recovery-realign"
SEED = 1044


@torch.inference_mode()
def check_control(task):
    from shoumen.sim.low_level import ACTIVE_STEPS, PHYSICS_HZ

    env = task.unwrapped
    core = env.core
    lanes = torch.arange(2, device=env.device)
    observation, _ = task.reset(seed=SEED)
    assert observation["policy"].shape == env.observation_space.shape == (2, OBS_DIM)
    assert env.gap_conditioned
    assert all(metadata["obs_dim"] == GAP_OBS_DIM for metadata in env.low_level_metadata.values())
    assert all(not parameter.requires_grad for parameter in env.low_level_actors.parameters())

    def prime_approaching_ball(command):
        # Replace the random launch and its first exposure together. At t=0
        # there is one detection at most, so even a nonzero action must wait.
        env.reset_ball(lanes, [(2.20, 0.10, 0.44), (2.40, -0.21, 0.51)], velocity=(-1.0, 0., 0.))
        env._track.reset(lanes)
        env._capture(lanes)
        assert not env._get_observations()["policy"][:, INTERCEPT_VALID].any()
        obs, _, terminated, truncated, info = task.step(command)
        assert not (terminated | truncated | info["invalid_transition"]).any()
        assert info["play"]["skill_id"].tolist() == [STAND, STAND]
        assert obs["policy"][:, INTERCEPT_VALID].all(), "Two approaching detections required"
        frames = obs["policy"][:, :186].reshape(2, 6, 31)
        assert frames[:, :, 3].all()
        # Only the check uses the simulated ball and true toes. Slot 2 is
        # the latest centre relative to the feet in the gravity-aligned frame.
        fb = env.body.feedback()
        rotation = rotation_from_xyzw(fb.base_pose[:, 3:])
        delta = env.ball_position - env.front_foot_positions.mean(1)
        truth = level(torch.bmm(delta[:, None], rotation).squeeze(1), fb.rpy[:, :2])
        error = (frames[:, 1, :3] - truth).norm(dim=1)
        assert (error < .035).all(), error
        return error.tolist()

    def tensor(values):
        return torch.as_tensor(values, dtype=torch.float32, device=env.device)

    curve = tensor([(0.05, -0.08, 0.03), (-0.07, 0.12, -0.06),
                    (0.03, 0.08, 0.05), (-0.04, 0.05, -0.02)])
    command = torch.cat((tensor([[DIVE], [DIVE]]), curve.flatten().expand(2, -1), tensor([[-1], [1]])), 1)
    other_command = torch.cat((tensor([[JUMP], [JUMP]]), -curve.flatten().expand(2, -1), tensor([[1], [-1]])), 1)
    expected_gap = tensor([GAP_MIN_M, GAP_MAX_M])
    expected_anchor = core._initial_feet.mean(1)
    detection_error = prime_approaching_ball(command)
    start_ticks = env._ticks
    duration = CATCH.preparation_steps + ACTIVE_STEPS
    assert duration % CONTROLS_PER_STEP == 0
    steps = duration // CONTROLS_PER_STEP
    dive_inputs = []
    measured_gaps = []
    encoder_gaps = []
    exposure_times = []
    visible_slots = []

    def record_dive_input(_module, inputs):
        batch, = inputs
        if batch.shape == (2, GAP_OBS_DIM):
            encoder_gaps.append(proprioception(core._sensors)[2])
            feet = env.front_foot_positions
            measured_gaps.append(torch.linalg.vector_norm(feet[:, 0] - feet[:, 1], dim=1))
            dive_inputs.append(batch.detach().clone())

    def record_exposure(ids=None):
        exposure_times.append((env._ticks, None if ids is None else ids.tolist()))
        return capture(ids)

    capture = env._capture
    with env.low_level_actors[DIVE - 1].register_forward_pre_hook(record_dive_input), \
            patch.object(env, "_capture", side_effect=record_exposure):
        for step in range(steps):
            observation, reward, terminated, truncated, info = task.step(command if step == 0 else other_command)
            assert not (terminated | truncated | info["invalid_transition"]).any(), (
                f"Dive stopped during planner step {step + 1}. Terminated {terminated.tolist()}, "
                f"timed out {truncated.tolist()}, invalid {info['invalid_transition'].tolist()}, "
                f"falls {int(info['metrics']['falls'].item())}, goals {int(info['metrics']['goals'].item())}."
            )
            assert reward.isfinite().all() and observation["policy"].isfinite().all()
            assert info["play"]["skill_id"].tolist() == [DIVE, DIVE]
            torch.testing.assert_close(info["play"]["command_gap_m"], expected_gap)
            torch.testing.assert_close(observation["policy"][:, -2], expected_gap)
            torch.testing.assert_close(observation["policy"][:, -1], proprioception(core._sensors)[2])
            torch.testing.assert_close(env._coefficients, curve.flatten().expand(2, -1))

            frames = observation["policy"][:, :186].reshape(2, 6, 31)
            assert not frames[:, :, 18].any()  # absolute yaw is never passed to the planner
            visible = frames[:, :, 3].bool()
            assert torch.equal(visible[:, 3:], visible[:, -1:].expand(-1, 3))
            assert not frames[:, :, :3][~visible].any()
            visible_slots.append(visible.tolist())

        assert len(dive_inputs) == len(measured_gaps) == duration
        all_inputs = torch.stack(dive_inputs)
        low_input = all_inputs[CATCH.preparation_steps:]
        measured_active_gap = torch.stack(measured_gaps)[CATCH.preparation_steps:]
        assert low_input.shape == (ACTIVE_STEPS, 2, GAP_OBS_DIM)
        torch.testing.assert_close(all_inputs[:, :, -2], expected_gap.expand(duration, -1))
        torch.testing.assert_close(all_inputs[:, :, -1], torch.stack(encoder_gaps))
        phases = torch.arange(ACTIVE_STEPS, dtype=torch.float32, device=env.device) / ACTIVE_STEPS
        torch.testing.assert_close(low_input[:, :, 15], phases[:, None].expand(-1, 2))
        prep = all_inputs[:CATCH.preparation_steps]
        countdown = torch.arange(-CATCH.preparation_steps, 0, device=env.device) / ACTIVE_STEPS
        torch.testing.assert_close(prep[:, :, 15], countdown[:, None].expand(-1, 2))
        prep_curves = prep[:, :, :15].reshape(CATCH.preparation_steps, 2, 5, 3)
        relative = core._points - expected_anchor[:, None]
        torch.testing.assert_close(prep_curves, relative.expand_as(prep_curves))
        curves = low_input[:, :, :15].reshape(ACTIVE_STEPS, 2, 5, 3)
        torch.testing.assert_close(curves, relative.expand_as(curves))
        assert not curves[:, :, 0].any()
        torch.testing.assert_close(relative[0], relative[1], atol=2e-6, rtol=0)
        stride = round(env.step_dt * PHYSICS_HZ)
        assert env._ticks == start_ticks + steps * stride
        assert exposure_times == [(start_ticks + i * stride, None) for i in range(1, steps + 1)]

        # Trigger the real high-level time limit for lane 0 only. Lane 1
        # should finish its normal next three control windows without reset.
        env.episode_length_buf[0] = env.max_episode_length - 1
        lane1_points = core._points[1].clone()
        lane1_history = env._track.stamp[1, 1:].clone()
        lane1_launch_ticks = env._launch_ticks[1].item()
        observation, _, terminated, truncated, info = task.step(other_command)
        assert terminated.tolist() == [False, False]
        assert truncated.tolist() == [True, False]
        assert core.skill_ids.tolist() == [STAND, DIVE]
        assert env.episode_length_buf.tolist() == [0, steps + 2]
        assert core._frame.tolist() == [0, (steps + 2) * CONTROLS_PER_STEP]
        assert env._launch_ticks.tolist() == [0, lane1_launch_ticks + round(env.step_dt * PHYSICS_HZ)]
        torch.testing.assert_close(core._points[1], lane1_points, atol=0, rtol=0)
        torch.testing.assert_close(env._track.stamp[1, :-1], lane1_history, atol=0, rtol=0)
        assert not env._track.stamp[0, :-1].isfinite().any()
        assert not observation["policy"][0, INTERCEPT_VALID]
        torch.testing.assert_close(observation["policy"][1], info["terminal_observation"][1], atol=3e-6, rtol=0)
        torch.testing.assert_close(observation["policy"][:, -2], tensor([GAP_DEFAULT_M, GAP_MAX_M]))
        assert exposure_times[-2:] == [(env._ticks, None), (env._ticks, [0])]

    # Exercise the exact action representation returned by Gym with no
    # conversion by the test, in a fresh episode without a previous command.
    task.reset(seed=SEED)
    env.action_space.seed(186)
    sampled = env.action_space.sample()
    assert env.action_space.contains(sampled)
    assert set(sampled) == {"skill", "bezier", "gap"}
    assert sampled["skill"].shape == (2,) and sampled["bezier"].shape == (2, 4, 3)
    assert sampled["gap"].shape == (2, 1)
    assert (sampled["skill"] != STAND).any()
    prime_approaching_ball(sampled)
    observation, reward, terminated, truncated, info = task.step(sampled)
    assert not (terminated | truncated | info["invalid_transition"]).any()
    assert observation["policy"].shape == (2, OBS_DIM) and reward.isfinite().all()
    assert info["play"]["skill_id"].tolist() == sampled["skill"].tolist()
    sampled_gap = tensor(sampled["gap"]).flatten()
    sampled_gap = GAP_MIN_M + (sampled_gap + 1) * (GAP_MAX_M - GAP_MIN_M) / 2
    committed_gap = torch.where(tensor(sampled["skill"]) == STAND, GAP_DEFAULT_M, sampled_gap)
    torch.testing.assert_close(observation["policy"][:, -2], committed_gap)

    print(json.dumps({
        "status": "passed",
        "task": TASK_ID,
        "checkpoint": str(env.low_level_directory),
        "frozen_actors": {name: info["updates"] for name, info in env.low_level_metadata.items()},
        "planner_observation_shape": list(observation["policy"].shape),
        "dive_actor_active_input_shape": list(low_input.shape),
        "command_gap_m": low_input[0, :, -2].tolist(),
        "first_actual_gap_m": low_input[0, :, -1].tolist(),
        "last_actual_gap_m": low_input[-1, :, -1].tolist(),
        "max_measured_gap_error_m": (low_input[:, :, -1] - measured_active_gap).abs().max().item(),
        "midpoint_anchors_m": expected_anchor.tolist(),
        "max_relative_curve_difference_m": (relative[0] - relative[1]).abs().max().item(),
        "preparation_steps": CATCH.preparation_steps,
        "commitment_seconds": duration * env.step_dt / CONTROLS_PER_STEP,
        "exposures_seconds_and_rows": [(tick / PHYSICS_HZ, rows) for tick, rows in exposure_times],
        "visible_slots_by_planner_step": visible_slots,
        "first_ball_error_m": detection_error,
        "partial_timeout": [True, False],
        "command_after_partial_timeout_m": [GAP_DEFAULT_M, GAP_MAX_M],
        "gym_sampled_skills": sampled["skill"].tolist(),
        "gym_sampled_command_gap_m": committed_gap.tolist(),
    }, sort_keys=True, allow_nan=False), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_MILESTONE)
    parser.add_argument("--predictor", type=Path, required=True, help="Frozen relative-depth predictor.pt")
    parser.add_argument("--calibration", type=Path, default=ROOT / "runs/calibration/head_camera.json")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not args.predictor.is_file():
        parser.error(f"Missing --predictor file: {args.predictor}")
    with open_native_kit(args.device, True, num_envs=2, physics="newton"):
        import gymnasium as gym
        from isaaclab.cli import load_external_tasks
        from isaaclab_tasks.utils import parse_env_cfg

        load_external_tasks()
        cfg = parse_env_cfg(TASK_ID, device=args.device, num_envs=2)
        cfg.low_level_dir = str(args.checkpoint_dir.resolve())
        cfg.calibration = str(args.calibration.resolve())
        cfg.predictor_path = str(args.predictor.resolve())
        cfg.vision_mode = "relative-depth"
        cfg.planner_reward = "catch_v2"
        cfg.randomize = False
        with closing(gym.make(TASK_ID, cfg=cfg)) as task:
            check_control(task)


if __name__ == "__main__":
    main()
