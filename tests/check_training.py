"""Smoke native RSL-RL CUDA T1 training, checkpoint loading, and continuation."""

from argparse import ArgumentParser
from contextlib import redirect_stdout
import json
import math
from pathlib import Path
import sys
import subprocess
from tempfile import TemporaryDirectory


HORIZON = 64
NUM_ENVS = 4
SEED = 14


def run_smoke(urdf: Path, device: str = "cuda:0") -> dict:
    import torch

    from shoumen.evaluate_skills import load_policy
    from shoumen.learning.motion import SIDESTEP
    from shoumen.sim.low_level import CONTROL_HZ, PHYSICS_HZ
    from shoumen.train import OBS_DIM

    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The PPO training smoke requires a CUDA device")
    samples = HORIZON * NUM_ENVS
    physics_steps = NUM_ENVS * (HORIZON * PHYSICS_HZ // CONTROL_HZ)
    with TemporaryDirectory(prefix="shoumen-cuda-ppo-smoke-") as directory:
        output = Path(directory)
        weights = output / "sidestep.pt"
        def run(updates, *extra):
            # Each Kit lifetime owns its own USD stage and CUDA solver.
            command = [
                sys.executable, "-u", str(Path(__file__).resolve().parents[1] / "scripts/train_native.py"),
                "--physics", "newton", "--headless", "--skill", "sidestep", "--num-envs", str(NUM_ENVS),
                "--horizon", str(HORIZON), "--output", str(output), "--urdf", str(urdf),
                "--device", device, "--total-updates", str(updates), *extra,
            ]
            subprocess.run(command, check=True, stdout=sys.stderr)
            return json.loads((output / "progress.json").read_text())

        first = run(1, "--from-scratch", "--seed", str(SEED), "--nominal")
        first_checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        first_policy, first_meta = load_policy(weights, SIDESTEP)

        second = run(2)
        second_checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        second_policy, second_meta = load_policy(weights, SIDESTEP)
        rows = [json.loads(line) for line in (output / "sidestep.jsonl").read_text(encoding="utf-8").splitlines()]
        first_info, second_info = first_checkpoint["infos"], second_checkpoint["infos"]

        assert first["updates"] == 1 and second["updates"] == 2
        assert rows == [first_info["last_metric"], second_info["last_metric"]]
        assert first_meta == {"skill_id": SIDESTEP, "sample_steps": samples, "updates": 1, "seed": SEED,
                              "obs_dim": OBS_DIM}
        assert second_meta == {**first_meta, "sample_steps": 2 * samples, "updates": 2}
        assert not rows[0]["resumed_with_fresh_episode"] and rows[1]["resumed_with_fresh_episode"]
        assert rows[0]["environment_seed"] != rows[1]["environment_seed"]
        assert not second_info["randomize"] and second_info["urdf"] == str(urdf)
        assert [first_checkpoint["iter"], second_checkpoint["iter"]] == [0, 1]
        assert second_info["rsl_updates"] == 2 and second_info["rsl_sample_steps"] == 2 * samples

        simulator = second_info["simulator"]
        assert second_info["trainer"] == "rsl_rl" and second_info["rsl_rl_version"] == "5.5.1"
        assert {"actor_state_dict", "critic_state_dict", "optimizer_state_dict"} <= second_checkpoint.keys()
        assert simulator["solver"] == "XPBD" and simulator["iterations"] == 35 and simulator["backend"] == "newton"
        assert torch.device(simulator["device"]).type == "cuda"
        assert (simulator["control_hz"], simulator["physics_hz"]) == (CONTROL_HZ, PHYSICS_HZ)

        def optimizer_steps(payload):
            counts = {int(slot["step"].item()) for slot in payload["optimizer_state_dict"]["state"].values()}
            assert len(counts) == 1, "Expected Adam to have updated every parameter on every optimizer step"
            return counts.pop()

        algorithm = first_info["agent_cfg"]["algorithm"]
        expected = algorithm["num_learning_epochs"] * algorithm["num_mini_batches"]
        steps = [optimizer_steps(first_checkpoint), optimizer_steps(second_checkpoint)]
        assert steps == [expected, 2 * expected]
        actor_change = float((second_policy.mean.weight.detach() - first_policy.mean.weight.detach()).norm())
        critic_change = float((second_policy.critic[-1].weight.detach() - first_policy.critic[-1].weight.detach()).norm())
        assert all(math.isfinite(value) and value > 0 for value in (actor_change, critic_change))

        reports = []
        for row in rows:
            assert row["num_envs"] == NUM_ENVS and row["collected_transitions"] == samples
            assert row["rejected_transitions"] == 0
            assert row["physics_steps_this_update"] == physics_steps
            assert sum(row["stage_steps"].values()) == samples
            assert row["skill_tracking_step_denominator"] > 0
            assert all(math.isfinite(row[field]) for field in ("value_loss", "policy_loss", "entropy"))
            assert 0 <= row["mean_step_reward"] <= 1
            reports.append({
                "ppo_update": row["updates"], "cumulative_samples": row["sample_steps"],
                "stage_frames": row["stage_steps"], "physics_steps": row["physics_steps_this_update"],
                "failure_reasons": row["failure_reasons"], "mean_reward": row["mean_step_reward"],
                "value_loss": row["value_loss"], "policy_loss": row["policy_loss"],
                "mean_tracking_error_m": row["skill_tracking_error_mean_m"],
            })

    assert not output.exists(), "Temporary checkpoint directory was not removed"
    return {
        "status": "pass", "backend": simulator["solver"], "device": simulator["device"],
        "isaaclab": simulator["isaaclab"], "newton": simulator["newton"], "rsl_rl": second_info["rsl_rl_version"],
        "skill": "sidestep", "seed": SEED, "urdf": str(urdf), "num_envs": NUM_ENVS,
        "control_hz": CONTROL_HZ, "physics_hz": PHYSICS_HZ, "nominal_dynamics": True,
        "adam_steps": steps, "actor_weight_change_l2": actor_change, "critic_weight_change_l2": critic_change,
        "checkpoint_reloaded_for_evaluation": True, "training_resumed_from_checkpoint": True,
        "temporary_checkpoints_removed": True, "updates": reports,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, help="Primebot T1 V2 URDF; overrides SHOUMEN_T1_URDF.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    from shoumen.assets.asset import DEFAULT_URDF

    urdf = (args.urdf or DEFAULT_URDF).expanduser().resolve()
    if not urdf.is_file():
        parser.error(f"T1 URDF missing at {urdf}; set SHOUMEN_T1_URDF or supply --urdf")
    with redirect_stdout(sys.stderr):
        report = run_smoke(urdf, args.device)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
