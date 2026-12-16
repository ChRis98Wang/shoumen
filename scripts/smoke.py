"""Run the independent Shoumen smoke checks and write a JSON evidence report."""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
CHILD_TIMEOUT = 240


@dataclass(frozen=True)
class Check:
    name: str
    script: str
    args: tuple[str, ...] = ()
    evidence_format: str = "json"
    ovphysx: bool = False
    cuda: bool = False


def read_evidence(stdout: str, evidence_format: str) -> dict:
    if evidence_format == "policy":
        lines = stdout.splitlines()
        result = {"gae_passed": "GAE passed" in lines}
        for prefix, key in (("Low-level PPO ", "low_level_ppo"), ("Planner PPO ", "planner_ppo")):
            matches = [ast.literal_eval(line[len(prefix):]) for line in lines if line.startswith(prefix)]
            if len(matches) != 1 or not isinstance(matches[0], dict):
                raise ValueError(f"expected one result line beginning with {prefix!r}")
            result[key] = matches[0]
        if not result["gae_passed"]:
            raise ValueError("policy check did not report GAE coverage")
        return result
    if evidence_format in ("camera", "rewards"):
        prefix = "PASS " if evidence_format == "camera" else "cpu torch."
        lines = [line for line in stdout.splitlines() if line.startswith(prefix)]
        if not lines:
            raise ValueError(f"no evidence lines beginning with {prefix!r}")
        return {"reported_checks": lines}

    # Isaac Lab writes startup information around some reports. Each check's
    # JSON object starts at the left margin, whether compact or pretty-printed.
    lines = stdout.splitlines()
    for start in reversed([index for index, line in enumerate(lines) if line.startswith("{")]):
        try:
            data, _ = json.JSONDecoder().raw_decode("\n".join(lines[start:]))
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and data:
            return data
    raise ValueError("check did not emit a JSON evidence object")


def run_check(check: Check, env: dict[str, str]) -> dict:
    argv = [sys.executable, str(ROOT / "tests" / check.script), *check.args]
    started = perf_counter()
    try:
        child = subprocess.run(
            argv, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=CHILD_TIMEOUT, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        def tail(data):
            if isinstance(data, bytes):
                data = data.decode("utf-8", errors="replace")
            return (data or "")[-4000:]

        return dict(status="fail", argv=argv, returncode=None, duration_s=round(perf_counter() - started, 3),
                    error=f"timeout after {CHILD_TIMEOUT} seconds", stdout_tail=tail(exc.stdout), stderr_tail=tail(exc.stderr))

    result = dict(status="pass", argv=argv, returncode=child.returncode, duration_s=round(perf_counter() - started, 3))
    try:
        evidence = read_evidence(child.stdout, check.evidence_format)
        result["evidence"] = evidence
        if evidence.get("status") not in (None, "pass"):
            raise ValueError(f"child reported status {evidence['status']!r}")
    except (ValueError, SyntaxError) as exc:
        result.update(status="fail", error=str(exc))
    if child.returncode != 0:
        result.update(status="fail", error=f"child exited with code {child.returncode}")
    if result["status"] == "fail":
        result.update(stdout_tail=child.stdout[-4000:], stderr_tail=child.stderr[-4000:])
    return result


def ov_environment(base: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    env = base.copy()
    path = ROOT / ".runtime" / "ov"
    if path.is_dir():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(path), env.get("PYTHONPATH"))))
    probe = subprocess.run(
        [sys.executable, "-c", "from importlib.util import find_spec; import json; "
         "print(json.dumps([name for name in ('ovphysx', 'ovstage') if find_spec(name) is None]))"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=20, check=True,
    )
    return env, json.loads(probe.stdout)


def run_suite(urdf: Path | None) -> dict:
    urdf_args = ("--urdf", str(urdf.resolve())) if urdf is not None else ()
    artifacts = ROOT / "runs/smoke"
    artifacts.mkdir(parents=True, exist_ok=True)
    checks = [
        Check("policy", "check_policy.py", evidence_format="policy"),
        Check("rewards", "check_rewards.py", evidence_format="rewards"),
        Check("shooting", "check_shooting.py"),
        Check("motion", "check_motion.py"),
        Check("camera_geometry_and_delay", "check_camera.py", evidence_format="camera"),
        Check("gym_tasks", "check_gym_tasks.py", urdf_args),
        Check("t1_standing", "check_t1.py", urdf_args),
        Check("t1_head_rgbd", "check_render.py", (*urdf_args, "--image", str(artifacts / "smoke_head_rgbd.png"))),
        Check("d435i_episode_randomization", "check_render.py", (*urdf_args, "--mount-jitter")),
        Check("randomization", "check_randomization.py"),
        Check("native_training_and_resume", "check_training.py", urdf_args, cuda=True),
    ]
    for backend in ("newton_xpbd", "ovphysx"):
        for step, label in (("0.002", "2ms"), ("0.001", "1ms"), ("0.0005", "0.5ms")):
            args = ("--backend", backend, "--dt", step)
            checks.append(Check(f"ball_{backend}_{label}", "isaac_smoke.py", args, ovphysx=backend == "ovphysx"))

    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT / "src"), env.get("PYTHONPATH"))))
    if urdf is not None:
        env["SHOUMEN_T1_URDF"] = str(urdf.resolve())
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    ov_env, missing_ov = ov_environment(env)
    cpu_env = {**env, "CUDA_VISIBLE_DEVICES": ""}
    started = datetime.now(timezone.utc)
    results = {}
    for check in checks:
        if check.ovphysx and missing_ov:
            result = {"status": "skip", "reason": "optional packages unavailable", "missing_packages": missing_ov}
        else:
            check_env = ov_env if check.ovphysx else env if check.cuda else cpu_env
            result = run_check(check, check_env)
        results[check.name] = result
        print(f"{result['status'].upper():4} {check.name}", flush=True)
    summary = {status: sum(item["status"] == status for item in results.values()) for status in ("pass", "fail", "skip")}
    return {
        "status": "fail" if summary["fail"] else "pass", "python": sys.executable,
        "started_at_utc": started.isoformat(timespec="seconds"),
        "elapsed_s": round((datetime.now(timezone.utc) - started).total_seconds(), 3),
        "summary": summary, "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "runs/smoke/report.json", help="Report destination.")
    parser.add_argument("--urdf", type=Path, help="Override the T1 asset path for the stance and rendering checks.")
    args = parser.parse_args()
    report = run_suite(args.urdf)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report {args.report.resolve()}", flush=True)
    if report["status"] == "fail":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
