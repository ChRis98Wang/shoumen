"""Exercise the installer without downloading a package or touching an active environment."""

import os
from pathlib import Path
import subprocess

import pytest


SETUP = Path(__file__).resolve().parents[1] / "scripts/setup_ego_lab31.sh"
RELEASE = "ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278"


def _run(tmp_path, *args, **extra):
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", **extra}
    return subprocess.run(["bash", str(SETUP), *args], cwd=tmp_path, env=env, text=True, capture_output=True)


def test_dry_run_never_creates_the_target(tmp_path):
    result = _run(tmp_path, "--dry-run", "--venv", "test env")
    assert result.returncode == 0, result.stderr
    assert RELEASE in result.stdout and "cu130" in result.stdout
    assert "--frozen" in result.stdout and "--extra importers" in result.stdout
    assert "--extra isaacsim" not in result.stdout
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("destination", ["planner", "planner.src", "broken-link"])
def test_never_replace_existing_python_checkout_or_dangling_symlink(tmp_path, destination):
    if destination == "broken-link":
        (tmp_path / "planner").symlink_to(tmp_path / "missing")
    else:
        (tmp_path / destination).mkdir()
    result = _run(tmp_path, "--venv", "planner/", "--dry-run")
    assert result.returncode == 2 and "Refusing to overwrite" in result.stderr


def _fake_tools(root):
    def tool(name, body):
        path = root / name
        path.write_text("#!/bin/bash\nset -eu\n" + body)
        path.chmod(0o755)

    tool("git", """case "$1" in
    clone)
        test "${!#}" = "$LAB_TEST/clean env.src"
        mkdir -- "${!#}"
        echo 3.1.0 > "${!#}/VERSION"
        ;;
    rev-parse) echo "$MOCK_HEAD" ;;
    *) exit 1 ;;
esac
""")
    tool("uv", """test "$PWD" = "$LAB_TEST/clean env.src"
test "$UV_PROJECT_ENVIRONMENT" = "$LAB_TEST/clean env"
test -z "${VIRTUAL_ENV-}${UV_CLEAR-}${PYTHONPATH-}${UV_TARGET-}"
echo "$@" > "$LAB_TEST/sync"
mkdir -p -- "$UV_PROJECT_ENVIRONMENT/bin"
printf '%s\\n' '#!/bin/bash' 'test "$1" = -I || exit 1' 'cat > "$LAB_TEST/verify"' > "$UV_PROJECT_ENVIRONMENT/bin/python"
chmod +x "$UV_PROJECT_ENVIRONMENT/bin/python"
""")


@pytest.mark.parametrize("head", [RELEASE, "wrong-tag"])
def test_sync_is_isolated_and_requires_the_exact_release(tmp_path, head):
    _fake_tools(tmp_path)
    existing = tmp_path / "foreign"
    existing.mkdir()
    result = _run(tmp_path, "--venv", "clean env", "--source", str(existing), MOCK_HEAD=head, LAB_TEST=str(tmp_path),
                  VIRTUAL_ENV=str(existing), UV_CLEAR="1", PYTHONPATH=str(existing), UV_TARGET=str(existing))
    assert not list(existing.iterdir())
    if head != RELEASE:
        assert result.returncode and "does not match" in result.stderr
        assert not (tmp_path / "sync").exists()
        return
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "sync").read_text().strip() == "sync --frozen --no-dev --python 3.12 --extra importers"
    check = (tmp_path / "verify").read_text()
    assert "standalone_importers_available" in check and "XPBDSolverCfg" in check
    compile(check, "verify", "exec")


def test_probe_runs_two_updates_in_an_isolated_lab31_process(tmp_path):
    python = tmp_path / "test python"
    python.write_text("""#!/bin/bash
set -eu
test "$SHOUMEN_EGO_LAB" = 3.1
test "$PYTHONPATH" = "$PWD/src"
test -z "${ISAAC_PATH-}${PYTHONHOME-}${SHOUMEN_ISAACSIM_PYTHON-}"
if [[ "$2" = -c ]]; then
    echo preflight
else
    printf '%s\\n' "$@"
fi
""")
    python.chmod(0o755)
    result = subprocess.run(
        ["bash", str(SETUP.with_name("ego_lab31.sh")), "probe", "--assets-from", "old run",
         "--interception-reward", "--updates", "1000"],
        cwd=tmp_path, env={**os.environ, "SHOUMEN_LAB31_PYTHON": str(python), "ISAAC_PATH": "kit",
                           "SHOUMEN_ISAACSIM_PYTHON": "kit/python", "PYTHONPATH": "old"},
        text=True, capture_output=True, check=True,
    )
    args = result.stdout.splitlines()
    assert args[:5] == ["preflight", "-B", "-u", "scripts/ego_planner.py", "train"]
    assert args[5:11] == ["--num-envs", "128", "--tof-batch", "128", "--rollout-steps", "16"]
    assert args[12].startswith("runs/planner/ego31-probe-")
    assert "--smoke" not in args and "old run" in args
    assert args[-2:] == ["--updates", "2"]
