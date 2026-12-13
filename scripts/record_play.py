"""Record native three-skill Isaac Sim playback on a private X display."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime, timezone
from itertools import pairwise
import json
import os
from pathlib import Path
import re
from secrets import token_hex
from select import select
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep


ROOT = Path(__file__).resolve().parents[1]
SCREEN_WIDTH, SCREEN_HEIGHT = 1440, 900
SAMPLE_WIDTH, SAMPLE_HEIGHT = 96, 60
SAMPLE_FILTER = f"scale={SAMPLE_WIDTH}:{SAMPLE_HEIGHT},format=gray"
SKILLS = ("sidestep", "dive", "jump")

sys.path.insert(0, str(ROOT / "src"))
from shoumen.kit_process import _kit_environment, native_lab_python


def find_ffmpeg(option):
    """Use an explicit override, PATH, imageio-ffmpeg, or a cached uv wheel."""
    requested = option or os.environ.get("SHOUMEN_FFMPEG")
    if requested:
        candidates = [shutil.which(os.path.expanduser(requested))]
    else:
        candidates = [shutil.which("ffmpeg")]
        with suppress(ImportError, RuntimeError):
            from imageio_ffmpeg import get_ffmpeg_exe

            executable = get_ffmpeg_exe()
            candidates.append(shutil.which(executable))
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        uv_cache = Path(os.environ.get("UV_CACHE_DIR", cache / "uv"))
        candidates.extend(sorted(uv_cache.glob("archive-v*/*/imageio_ffmpeg/binaries/ffmpeg-*"),
                                 key=lambda path: (path.name, path), reverse=True))
    for executable in dict.fromkeys(candidates):
        if not executable or not os.access(executable, os.X_OK):
            continue
        try:
            listing = subprocess.run([executable, "-hide_banner", "-devices"], capture_output=True,
                                     text=True, timeout=5, check=True)
            encoders = subprocess.run([executable, "-hide_banner", "-encoders"], capture_output=True,
                                      text=True, timeout=5, check=True)
        except (OSError, subprocess.SubprocessError):
            continue
        if re.search(r"(?m)^\s*D\s+x11grab\s", listing.stdout) and re.search(r"\blibx264\b", encoders.stdout):
            return Path(executable).absolute()
    raise RuntimeError(f"FFmpeg with x11grab and libx264 is required. Set --ffmpeg or SHOUMEN_FFMPEG"
                       f"{f' (checked {requested})' if requested else ''}.")


@contextmanager
def own_process(command, **kwargs):
    process = subprocess.Popen(command, start_new_session=True, **kwargs)
    try:
        yield process
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if process.stdin is not None:
            with suppress(BrokenPipeError):
                process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()


def wait_for(predicate, processes, deadline, message):
    while not predicate():
        for name, process in processes:
            if process.poll() is not None:
                raise RuntimeError(f"{name} exited with status {process.returncode} while {message}")
        if monotonic() >= deadline:
            raise RuntimeError(f"Timed out while {message}")
        sleep(0.05)


@contextmanager
def private_display(work, errors):
    xvfb = shutil.which("Xvfb") or ROOT / ".cache/kit-xvfb/extracted/usr/bin/Xvfb"
    if not os.access(xvfb, os.X_OK) or not shutil.which("xauth") or not shutil.which("xwininfo"):
        raise RuntimeError("Recording requires Xvfb, xauth and xwininfo.")
    authority = work / "xauthority"
    authority.touch(mode=0o600)
    cookie = token_hex(16)
    env = _kit_environment()
    env.update(LC_ALL="C", XAUTHORITY=str(authority))
    for key in ("HEADLESS", "WAYLAND_DISPLAY"):
        env.pop(key, None)

    def authorize(display):
        subprocess.run(["xauth", "-f", authority, "add", display, ".", cookie], env=env, check=True, timeout=5)

    # Xvfb reads the cookie before choosing its display. X clients need a matching display entry.
    authorize(":0")
    command = [xvfb, "-displayfd", "1", "-auth", authority, "-nolisten", "tcp", "-noreset",
               "-screen", "0", f"{SCREEN_WIDTH}x{SCREEN_HEIGHT}x24"]
    with own_process(command, stdout=subprocess.PIPE, stderr=errors, env=env, text=True) as server:
        if not select([server.stdout], [], [], 10)[0]:
            raise RuntimeError("Private Xvfb did not start within 10 seconds")
        display_number = server.stdout.readline().strip()
        if not display_number.isdecimal():
            raise RuntimeError("Private Xvfb did not provide a display number")
        env["DISPLAY"] = f":{display_number}"
        authorize(env["DISPLAY"])
        yield env, server


def kit_window(env):
    children = subprocess.run(["xwininfo", "-root", "-children"], env=env, text=True,
                              capture_output=True, check=True, timeout=5).stdout
    window = re.compile(r'^\s*(0x[\da-f]+)\s+"[^"]*Isaac[^"]*".+?(\d+)x(\d+)[+-]\d+[+-]\d+',
                        re.IGNORECASE | re.MULTILINE)
    windows = window.findall(children)
    if not windows:
        return None
    identifier, width, height = max(windows, key=lambda row: int(row[1]) * int(row[2]))
    width = min(int(width), SCREEN_WIDTH) // 2 * 2
    height = min(int(height), SCREEN_HEIGHT) // 2 * 2
    if width < 1000 or height < 600:
        return None
    return identifier, width, height


def crop_sample(frame, left, right, top, bottom):
    return b"".join(frame[row * SAMPLE_WIDTH + left:row * SAMPLE_WIDTH + right] for row in range(top, bottom))


def overview_visible(sample):
    values = sorted(sample)
    low, high = values[len(values) // 10], values[len(values) * 9 // 10]
    return high >= 90 and high - low >= 16


def head_visible(frame):
    # The D435i preview floats in the upper right of the private, fixed-size Kit window.
    preview = crop_sample(frame, 74, 93, 13, 23)
    return sum(value >= 100 for value in preview) > len(preview) // 2


def capture(args, work, pending):
    ffmpeg = find_ffmpeg(args.ffmpeg)
    kit_python = args.kit_python or os.environ.get("SHOUMEN_ISAACSIM_PYTHON")
    if kit_python:
        kit_python = Path(kit_python).expanduser().absolute()
    else:
        kit_python = native_lab_python(ROOT)
    if not kit_python.is_file():
        raise RuntimeError(f"Isaac Sim Python not found at {kit_python}. Select it with --kit-python.")
    command = [kit_python, "-u", ROOT / "scripts/play.py", "--kit-python", kit_python,
               "--checkpoint-dir", args.checkpoint_dir,
               "--task", "all", "--num-envs", "3", "--cycles", str(args.cycles), "--seed", str(args.seed),
               "--device", args.device, "--work-dir", work, "--record-control", work]
    if args.urdf is not None:
        command.extend(["--urdf", args.urdf.expanduser().absolute()])

    with ExitStack() as stack:
        xvfb_log = stack.enter_context((work / "Xvfb.log").open("w"))
        env, server = stack.enter_context(private_display(work, xvfb_log))
        kit_log = stack.enter_context((work / "playback.log").open("w"))
        kit = stack.enter_context(own_process(command, env=env, cwd=ROOT, stdout=kit_log,
                                              stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
        checks = [("Isaac Sim playback", kit), ("Private Xvfb", server)]
        deadline = monotonic() + args.timeout
        wait_for((work / "ready").is_file, checks, deadline, "waiting for the playback scene")

        geometry = None

        def window_ready():
            nonlocal geometry
            geometry = kit_window(env)
            return geometry is not None

        wait_for(window_ready, checks, min(deadline, monotonic() + 10), "locating the visible Kit window")
        window, width, height = geometry
        source = ["-f", "x11grab", "-framerate", str(args.fps), "-draw_mouse", "0", "-window_id", window,
                  "-video_size", f"{width}x{height}", "-probesize", "32", "-analyzeduration", "0", "-i", env["DISPLAY"]]

        def views_rendered():
            pixels = subprocess.check_output([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", *source,
                                              "-frames:v", "1", "-filter_threads", "1", "-vf", SAMPLE_FILTER,
                                              "-f", "rawvideo", "-"], env=env, timeout=5)
            return len(pixels) == SAMPLE_WIDTH * SAMPLE_HEIGHT and head_visible(pixels) and overview_visible(
                crop_sample(pixels, 8, 57, 5, 36)
            )

        # The Kit ready event can precede the D435i viewport's first presented frame.
        wait_for(views_rendered, checks, min(deadline, monotonic() + 15), "waiting for both viewports to render")
        progress = work / "encoder.progress"
        recorded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        encoding = [ffmpeg, "-hide_banner", "-loglevel", "error", "-stats_period", "0.15", "-progress", progress,
                    *source, "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
                    "-tune", "zerolatency", "-crf", "20", "-pix_fmt", "yuv420p", "-fps_mode", "cfr",
                    "-movflags", "+faststart", pending]
        ffmpeg_log = stack.enter_context((work / "ffmpeg.log").open("w"))
        encoder = stack.enter_context(own_process(encoding, env=env, stdin=subprocess.PIPE,
                                                  stdout=ffmpeg_log, stderr=subprocess.STDOUT))
        checks.append(("FFmpeg capture", encoder))

        def encoder_ready():
            return progress.exists() and re.search(r"(?m)^frame=[1-9]\d*$", progress.read_text()) is not None

        wait_for(encoder_ready, checks, min(deadline, monotonic() + 15), "starting video capture")
        (work / "capturing").touch()
        wait_for((work / "finished").is_file, checks, deadline, "recording the requested cycles")
        encoder.communicate(b"q\n", timeout=15)
        if encoder.returncode != 0:
            raise RuntimeError(f"FFmpeg ended with status {encoder.returncode}")
        (work / "captured").touch()
        if kit.wait(timeout=45) != 0:
            raise RuntimeError(f"Isaac Sim playback ended with status {kit.returncode}")

    reports = list(work.glob("session-*/playback.json"))
    if len(reports) != 1:
        raise RuntimeError("Isaac Sim did not produce one playback summary")
    report = json.loads(reports[0].read_text())
    if (set(report["policies"]) != set(SKILLS) or report["seed"] != args.seed
        or len(report["completed_episodes"]) != 3 or min(report["completed_episodes"]) < args.cycles
        or len(report["active_control_steps"]) != 3 or min(report["active_control_steps"]) < 1):
        raise RuntimeError("Playback did not execute the requested three-skill cycles")
    report.update(verify_video(ffmpeg, pending, args.fps, width, height))
    report.update(recorded_at_utc=recorded_at, requested_cycles=args.cycles, skill_order=SKILLS,
                  simulated_seconds=report["control_frames"] / report["control_hz"], video_file=args.output.name)
    return report


def verify_video(ffmpeg, path, fps, width, height):
    decoded = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-xerror", "-threads", "2", "-i", path,
                              "-map", "0:v:0", "-an", "-filter_threads", "1", "-vf", SAMPLE_FILTER, "-f", "rawvideo", "-"],
                             capture_output=True, timeout=60, env={**os.environ, "LC_ALL": "C"})
    diagnostics = decoded.stderr.decode(errors="replace")
    stream = re.search(r"Video: h264[^\n]*\byuv420p\b[^\n]*\b(\d+)x(\d+)\b[^\n]*\b(\d+(?:\.\d+)?) fps\b",
                       diagnostics)
    duration = re.search(r"Duration: (\d+):(\d+):([\d.]+)", diagnostics)
    if (decoded.returncode or not stream or not duration
        or tuple(map(float, stream.groups())) != (width, height, fps)):
        raise RuntimeError(f"Encoded MP4 failed H.264 yuv420p validation\n{diagnostics}")
    frame_bytes = SAMPLE_WIDTH * SAMPLE_HEIGHT
    frames, leftover = divmod(len(decoded.stdout), frame_bytes)
    hours, minutes, seconds = map(float, duration.groups())
    duration_seconds = frames / fps
    if leftover or duration_seconds < 2 or abs(hours * 3600 + minutes * 60 + seconds - duration_seconds) > 0.06:
        raise RuntimeError("Decoded frame count does not match the MP4 duration")

    def sample(frame):
        offset = frame * frame_bytes
        return decoded.stdout[offset:offset + frame_bytes]

    # The overview crop excludes menus. The status crop covers the phase, side and episode text only.
    overview = (8, 57, 5, 36)
    skill_status = (79, 93, 28, 33)
    if not all(overview_visible(crop_sample(sample(frame), *overview)) for frame in (0, frames - 1)):
        raise RuntimeError("The recording starts or ends with a blank overview")
    if not head_visible(sample(0)):
        raise RuntimeError("The recording starts before the D435i preview is visible")

    sampled_frames = range(0, frames, max(1, fps // 4))

    def change_intervals(region, min_pixels):
        images = (crop_sample(sample(frame), *region) for frame in sampled_frames)
        return [frame for frame, (previous, current) in zip(sampled_frames[1:], pairwise(images), strict=True)
                if sum(abs(a - b) >= 8 for a, b in zip(previous, current)) >= min_pixels]

    def spans_playback(changes):
        return len(changes) >= 3 and len({3 * frame // frames for frame in changes}) >= 2

    overview_changes = change_intervals(overview, min_pixels=8)
    status_changes = change_intervals(skill_status, min_pixels=6)
    if spans_playback(overview_changes):
        basis = "decoded_overview_changes"
    elif spans_playback(status_changes):
        basis = "decoded_skill_status_panel_changes"
    else:
        raise RuntimeError("Decoded overview and skill status panel do not show playback advancing")
    return dict(duration_seconds=round(duration_seconds, 6), fps=fps, width=width, height=height, frames=frames,
                codec="h264", pixel_format="yuv420p", overview_change_intervals=len(overview_changes),
                skill_status_change_intervals=len(status_changes), timeline_validation_basis=basis)


def publish(video, metadata, output):
    """Expose the complete MP4 last so its appearance also signals a readable sidecar."""
    sidecar = output.with_suffix(".json")
    os.link(metadata, sidecar)
    try:
        os.link(video, output)
    except BaseException:
        sidecar.unlink()
        raise


def record(args):
    args.checkpoint_dir = args.checkpoint_dir.expanduser().resolve(strict=True)
    if not args.checkpoint_dir.is_dir():
        raise ValueError(f"Checkpoint directory is required, got {args.checkpoint_dir}")
    args.output = args.output.expanduser().absolute()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if any(path.exists() or path.is_symlink() for path in (args.output, args.output.with_suffix(".json"))):
        raise FileExistsError(f"Output video or sidecar already exists at {args.output}")
    with TemporaryDirectory(prefix=".shoumen-capture-", dir=args.output.parent) as directory:
        work = Path(directory)
        video, metadata = work / "capture.mp4", work / "capture.json"
        try:
            report = capture(args, work, video)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            tails = []
            for name in ("Xvfb.log", "playback.log", "ffmpeg.log"):
                log = work / name
                if log.is_file():
                    tail = "\n".join(log.read_text(errors="replace").splitlines()[-15:])
                    if tail:
                        tails.append(f"{name}\n{tail}")
            raise RuntimeError("\n\n".join([str(exc), *tails])) from exc
        metadata.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        publish(video, metadata, args.output)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True, help="Committed run or frozen milestone")
    parser.add_argument("--output", type=Path, required=True, help="New .mp4 file; a matching .json is written")
    parser.add_argument("--seed", type=int, default=2718)
    parser.add_argument("--cycles", type=int, default=6, help="Episodes per skill (default: 6, minimum: 2)")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--kit-python", type=Path)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--ffmpeg", help="Executable path; overrides SHOUMEN_FFMPEG and auto-discovery")
    parser.add_argument("--timeout", type=int, default=180, help="Seconds for Kit startup and playback")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".mp4" or args.seed < 0 or args.cycles < 2 or args.fps < 1 or args.timeout < 1:
        parser.error("Use an .mp4 output, a nonnegative seed, at least two cycles, and positive fps and timeout")

    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        record(args)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        print(f"record_play: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
