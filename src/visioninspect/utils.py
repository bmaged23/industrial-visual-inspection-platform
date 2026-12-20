"""Small helpers shared by the command-line scripts."""

import time


def say(msg: str) -> None:
    """Timestamped progress line, flushed at once so Kaggle and CI logs stay in order."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
