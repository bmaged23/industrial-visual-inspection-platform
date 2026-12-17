"""Looped-replay soak test against a running API (spec M7.6).

Paces POST /predict at --fps for --minutes, looping the given ordered frames with explicit
boundary resets, and logs per-minute FPS, p95 latency, errors and dropped (late) frames.
Labelled as looped replay: it is not unique footage.

  python scripts/soak_test.py --url http://localhost:8000 --frames-dir frames/ --minutes 60
"""

import argparse
import json
import time
from pathlib import Path

import httpx
import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--out", default="reports/soak/soak.jsonl")
    a = ap.parse_args(argv)
    files = sorted(Path(a.frames_dir).glob("*.png")) + sorted(Path(a.frames_dir).glob("*.jpeg"))
    if not files:
        raise SystemExit("no frames found")
    blobs = [f.read_bytes() for f in files]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    period, total = 1 / a.fps, int(a.minutes * 60 * a.fps)
    client = httpx.Client(base_url=a.url, timeout=10)
    minute, lat, errors, late, loops = 0, [], 0, 0, 0
    start = next_due = time.perf_counter()
    with out.open("w") as log:
        for i in range(total):
            if i and i % len(blobs) == 0:
                loops += 1  # explicit boundary reset of the looped replay
            now = time.perf_counter()
            if now < next_due:
                time.sleep(next_due - now)
            elif now - next_due > period:
                late += 1
            next_due += period
            t0 = time.perf_counter()
            try:
                r = client.post(
                    "/predict",
                    files={
                        "file": (files[i % len(files)].name, blobs[i % len(blobs)], "image/png")
                    },
                )
                errors += r.status_code != 200
            except httpx.HTTPError:
                errors += 1
            lat.append(1e3 * (time.perf_counter() - t0))
            if time.perf_counter() - start >= 60 * (minute + 1):
                log.write(
                    json.dumps(
                        {
                            "minute": minute,
                            "requests": len(lat),
                            "fps": len(lat) / 60,
                            "p95_ms": float(np.percentile(lat, 95)),
                            "errors": errors,
                            "late_frames": late,
                            "loops": loops,
                            "mode": "looped_replay",
                        }
                    )
                    + "\n"
                )
                log.flush()
                minute, lat, errors, late = minute + 1, [], 0, 0


if __name__ == "__main__":
    main()
