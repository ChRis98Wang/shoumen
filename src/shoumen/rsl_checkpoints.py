"""Checkpoint cadence and orderly exits for the shared RSL-RL training process."""

from contextlib import contextmanager
import json
import os
import signal
from threading import current_thread, main_thread


DEFAULT_SAVE_INTERVAL = 250


def scheduled_save(lanes, base, interval):
    return any(lane.updates > base and (lane.updates - base) % interval == 0 for lane in lanes)


def discard_uncheckpointed_metrics(path, checkpoint):
    """Roll back JSONL rows produced after the durable policy on a previous launch."""
    if not path.is_file():
        return
    with path.open("r+b") as stream:
        while True:
            start = stream.tell()
            line = stream.readline()
            if not line:
                return
            if line.endswith(b"\n"):
                row = json.loads(line)
                if (row["skill_id"], row["seed"]) != (checkpoint["skill_id"], checkpoint["seed"]):
                    raise ValueError(f"{path} belongs to a different training run")
                if row["updates"] <= checkpoint["updates"]:
                    continue
            stream.truncate(start)
            os.fsync(stream.fileno())
            return


@contextmanager
def stop_at_update_boundary():
    """A first interrupt finishes the in-flight PPO round and checkpoints all policies."""
    requested = False

    def request_stop(signum, frame):
        nonlocal requested
        if requested:
            raise KeyboardInterrupt
        requested = True
        os.write(2, b"\nStopping after the current PPO update and saving all skills.\n")

    previous = {}
    try:
        if current_thread() is main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, request_stop)
        yield lambda: requested
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
