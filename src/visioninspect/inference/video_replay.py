"""Ordered replay and live inspection (spec M6.3).

Sources: a manifest sequence in frame order (never stitched across runs), a video file, or a
camera index. With ``pace_fps`` the source is replayed in real time; frames that arrive
while the pipeline is busy are counted as dropped (never silently skipped). Output is an
MP4 with score, mask/boxes, severity, FPS, latency and persistent event IDs, plus a JSONL
event log.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from visioninspect.postprocessing.event_tracker import (
    AlertSink,
    Detection,
    EventTracker,
    TrackerConfig,
)
from visioninspect.postprocessing.localization import Region
from visioninspect.postprocessing.overlays import overlay


def sequence_frames(manifest, store, sequence_id: str) -> Iterator[tuple[str, np.ndarray]]:
    rows = manifest[manifest["sequence_id"] == sequence_id].sort_values("frame_index")
    idx = rows["frame_index"].to_numpy()
    if len(idx) > 1 and (np.diff(idx) != 1).any():
        raise ValueError(f"{sequence_id} has frame gaps; refusing to replay as continuous")
    for _, r in rows.iterrows():
        yield f"{sequence_id}/{int(r['frame_index']):06d}", store.image(r["image_path"])


def capture_frames(src: str | int) -> Iterator[tuple[str, np.ndarray]]:
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise OSError(f"cannot open video source {src!r}")
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            yield f"{src}/{i:06d}", g
            i += 1
    finally:
        cap.release()


@dataclass
class RunStats:
    frames_in: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    errors: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)

    def summary(self) -> dict:
        lat = np.array(self.latencies_ms) if self.latencies_ms else np.array([np.nan])
        wall = time.perf_counter() - self.started
        return {
            "frames_in": self.frames_in,
            "frames_processed": self.frames_processed,
            "frames_dropped": self.frames_dropped,
            "errors": self.errors,
            "drop_rate": self.frames_dropped / max(self.frames_in, 1),
            "p50_ms": float(np.nanpercentile(lat, 50)),
            "p95_ms": float(np.nanpercentile(lat, 95)),
            "p99_ms": float(np.nanpercentile(lat, 99)),
            "processed_fps": self.frames_processed / wall if wall else None,
            "wall_s": wall,
        }


def run(
    frames,
    predictor,
    sequence_id: str,
    out_mp4: str | Path | None = None,
    events_jsonl: str | Path | None = None,
    pace_fps: float | None = None,
    tracker_cfg: TrackerConfig | None = None,
    render: bool = True,
    score_range=(0, 1),
):
    """Run the full pipeline. Returns (stats summary, confirmed events)."""
    sink = AlertSink(jsonl=events_jsonl) if events_jsonl else None
    tracker = EventTracker(
        sequence_id, predictor.model_version, predictor.backend.name, tracker_cfg, sink
    )
    writer = None
    stats = RunStats()
    fps_window: deque[float] = deque(maxlen=30)
    next_due = time.perf_counter()
    period = 1.0 / pace_fps if pace_fps else 0.0
    for n, (fid, gray) in enumerate(frames):
        stats.frames_in += 1
        if pace_fps:
            now = time.perf_counter()
            if now > next_due + period:  # the frame arrived while we were still busy
                behind = int((now - next_due) / period)
                stats.frames_dropped += 1
                next_due += period * max(behind, 1)
                continue
            if now < next_due:
                time.sleep(next_due - now)
            next_due += period
        t0 = time.perf_counter()
        try:
            p = predictor.predict(gray, fid)
        except Exception:
            stats.errors += 1
            continue
        dets = [
            Detection(
                n,
                (b["x1"], b["y1"], b["x2"], b["y2"]),
                p.image_score,
                b["severity"],
                b.get("area_percent"),
            )
            for b in p.boxes
        ]
        if p.image_label == 0:
            dets = []
        tracker.update(n, dets, p.timing_ms.get("total"))
        lat = 1e3 * (time.perf_counter() - t0)
        stats.latencies_ms.append(lat)
        stats.frames_processed += 1
        fps_window.append(time.perf_counter())
        if render and out_mp4:
            fps = (
                (len(fps_window) - 1) / (fps_window[-1] - fps_window[0])
                if len(fps_window) > 1
                else 0.0
            )
            ids = [t.event.event_id for t in tracker.active if t.event.confirmed]
            regs = [
                Region(
                    (int(b["x1"]), int(b["y1"]), int(b["x2"] - b["x1"]), int(b["y2"] - b["y1"])),
                    (0, 0),
                    0,
                    b.get("area_percent") or 0.0,
                    b["severity"],
                )
                for b in p.boxes
            ]
            img = overlay(
                gray,
                p.pixel_map,
                p.binary_mask,
                regs,
                lo=score_range[0],
                hi=score_range[1],
                text=[
                    f"{fid}  score {p.image_score:.3f}",
                    f"fps {fps:.1f}  latency {lat:.1f} ms",
                    "events " + (", ".join(ids) if ids else "-"),
                ],
            )
            if writer is None:
                Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(
                    str(out_mp4),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    pace_fps or 30,
                    (img.shape[1], img.shape[0]),
                )
            writer.write(img)
    if writer is not None:
        writer.release()
    events = tracker.close()
    return stats.summary(), [e for e in events if e.confirmed]
