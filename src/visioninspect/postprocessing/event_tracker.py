"""Defect events, production tracking and the alert sink (spec M3.3-M3.4, M6.3).

A detection is one region in one frame. The tracker links detections across frames with a
constant-velocity prediction (fabric moves steadily), IoU/centroid cost and Hungarian
assignment. A track becomes a confirmed event after ``confirm_hits`` hits within
``confirm_window`` frames, or immediately for a critical single-frame detection when
``fast_critical`` is on. A track ends after ``max_gap`` frames without a hit. One alert is
emitted when an event is confirmed and an update when its severity escalates. Unconfirmed
tracks are kept as provisional records for the audit trail.

The tracker never infers a defect type: ``label`` is "defect" unless a verified class exists.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from visioninspect.metrics.overlap import box_iou

_SEV = {"unknown": -1, "none": 0, "low": 1, "medium": 2, "critical": 3}


def _sev(s: str) -> int:
    return _SEV.get(s.removesuffix("_estimate"), -1)


@dataclass(frozen=True)
class TrackerConfig:
    max_gap: int = 3
    confirm_hits: int = 2
    confirm_window: int = 3
    iou_min: float = 0.1
    centroid_max_px: float = 80.0
    fast_critical: bool = True
    fps: float = 30.0


@dataclass
class Detection:
    frame_index: int
    box: tuple[float, float, float, float]  # x1, y1, x2, y2, original pixels
    score: float
    severity: str
    area_percent: float | None = None


@dataclass
class DefectEvent:
    event_id: str
    sequence_id: str
    start_frame: int
    end_frame: int
    start_time_s: float
    end_time_s: float
    label: str
    score: float
    severity: str
    max_area_percent: float | None
    box: tuple[float, float, float, float]
    model_version: str
    backend: str
    latency_ms: float | None = None
    confirmed: bool = False
    hits: int = 0
    frames: list[int] = field(default_factory=list)
    frame_boxes: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Track:
    event: DefectEvent
    last_box: np.ndarray
    velocity: np.ndarray  # box delta per frame
    last_frame: int


class EventTracker:
    def __init__(
        self,
        sequence_id: str,
        model_version: str,
        backend: str,
        cfg: TrackerConfig | None = None,
        sink=None,
    ):
        self.cfg = cfg or TrackerConfig()
        self.sequence_id, self.model_version, self.backend = sequence_id, model_version, backend
        self.sink = sink
        self.active: list[_Track] = []
        self.finished: list[DefectEvent] = []

    def _predict(self, t: _Track, frame: int) -> np.ndarray:
        return t.last_box + t.velocity * (frame - t.last_frame)

    def _cost(self, preds: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        iou = box_iou(preds, boxes)
        pc = (preds[:, None, :2] + preds[:, None, 2:]) / 2
        bc = (boxes[None, :, :2] + boxes[None, :, 2:]) / 2
        dist = np.linalg.norm(pc - bc, axis=2)
        ok = (iou >= self.cfg.iou_min) | (dist <= self.cfg.centroid_max_px)
        cost = (1 - iou) + dist / max(self.cfg.centroid_max_px, 1e-6)
        return np.where(ok, cost, 1e6)

    def update(
        self, frame: int, detections: list[Detection], latency_ms: float | None = None
    ) -> list[dict]:
        """Feed one frame (in order). Returns the alerts emitted for this frame."""
        alerts = []
        boxes = np.array([d.box for d in detections], float).reshape(-1, 4)
        matched_t, matched_d = set(), set()
        if self.active and len(detections):
            preds = np.stack([self._predict(t, frame) for t in self.active])
            cost = self._cost(preds, boxes)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols, strict=True):
                if cost[r, c] >= 1e6:
                    continue
                matched_t.add(r)
                matched_d.add(c)
                alerts += self._hit(self.active[r], detections[c], frame, latency_ms)
        for c, d in enumerate(detections):
            if c in matched_d:
                continue
            ev = DefectEvent(
                event_id=uuid.uuid4().hex[:12],
                sequence_id=self.sequence_id,
                start_frame=frame,
                end_frame=frame,
                start_time_s=frame / self.cfg.fps,
                end_time_s=frame / self.cfg.fps,
                label="defect",
                score=d.score,
                severity=d.severity,
                max_area_percent=d.area_percent,
                box=d.box,
                model_version=self.model_version,
                backend=self.backend,
                latency_ms=latency_ms,
                hits=0,
            )
            t = _Track(ev, np.array(d.box, float), np.zeros(4), frame)
            self.active.append(t)
            alerts += self._hit(t, d, frame, latency_ms, new=True)
        # retire stale tracks
        keep = []
        for t in self.active:
            if frame - t.last_frame > self.cfg.max_gap:
                self._finish(t)
            else:
                keep.append(t)
        self.active = keep
        for a in alerts:
            if self.sink is not None:
                self.sink.write(a)
        return alerts

    def _hit(self, t: _Track, d: Detection, frame: int, latency, new=False) -> list[dict]:
        ev = t.event
        if not new:
            dt = max(frame - t.last_frame, 1)
            t.velocity = 0.5 * t.velocity + 0.5 * (np.array(d.box) - t.last_box) / dt
        t.last_box, t.last_frame = np.array(d.box, float), frame
        ev.end_frame, ev.end_time_s = frame, frame / self.cfg.fps
        ev.hits += 1
        ev.frames.append(frame)
        ev.frame_boxes[frame] = tuple(float(v) for v in d.box)
        ev.score = max(ev.score, d.score)
        ev.box = d.box
        if latency is not None:
            ev.latency_ms = latency
        if d.area_percent is not None:
            ev.max_area_percent = max(ev.max_area_percent or 0.0, d.area_percent)
        escalated = _sev(d.severity) > _sev(ev.severity)
        if escalated:
            ev.severity = d.severity
        out = []
        recent = [f for f in ev.frames if frame - f < self.cfg.confirm_window]
        if not ev.confirmed and (
            len(recent) >= self.cfg.confirm_hits
            or (self.cfg.fast_critical and _sev(d.severity) == _SEV["critical"])
        ):
            ev.confirmed = True
            out.append({"type": "event_confirmed", "frame": frame, **ev.to_dict()})
        elif ev.confirmed and escalated:
            out.append({"type": "severity_escalated", "frame": frame, **ev.to_dict()})
        return out

    def _finish(self, t: _Track) -> None:
        self.finished.append(t.event)
        if self.sink is not None:
            kind = "event_closed" if t.event.confirmed else "provisional_discarded"
            self.sink.write({"type": kind, **t.event.to_dict()})

    def close(self) -> list[DefectEvent]:
        for t in self.active:
            self._finish(t)
        self.active = []
        return self.finished

    @property
    def confirmed_events(self) -> list[DefectEvent]:
        return [e for e in self.finished if e.confirmed]


class AlertSink:
    """Append-only JSONL plus SQLite history of alerts and event records."""

    def __init__(self, jsonl: str | Path | None = None, sqlite: str | Path | None = None):
        self.jsonl = Path(jsonl) if jsonl else None
        self.db = None
        if sqlite:
            self.db = sqlite3.connect(str(sqlite), check_same_thread=False)
            self.db.execute(
                "CREATE TABLE IF NOT EXISTS alerts (id INTEGER PRIMARY KEY, type TEXT, "
                "event_id TEXT, sequence_id TEXT, frame INTEGER, severity TEXT, score REAL, "
                "model_version TEXT, payload TEXT)"
            )

    def write(self, rec: dict) -> None:
        line = json.dumps(rec, default=float)
        if self.jsonl:
            with self.jsonl.open("a") as f:
                f.write(line + "\n")
        if self.db:
            self.db.execute(
                "INSERT INTO alerts (type, event_id, sequence_id, frame, severity, score, "
                "model_version, payload) VALUES (?,?,?,?,?,?,?,?)",
                (
                    rec.get("type"),
                    rec.get("event_id"),
                    rec.get("sequence_id"),
                    rec.get("frame", rec.get("end_frame")),
                    rec.get("severity"),
                    rec.get("score"),
                    rec.get("model_version"),
                    line,
                ),
            )
            self.db.commit()

    def history(
        self, limit: int = 100, severity: str | None = None, sequence_id: str | None = None
    ) -> list[dict]:
        if not self.db:
            return []
        q, args = "SELECT payload FROM alerts WHERE 1=1", []
        if severity:
            q += " AND severity = ?"
            args.append(severity)
        if sequence_id:
            q += " AND sequence_id = ?"
            args.append(sequence_id)
        q += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        return [json.loads(r[0]) for r in self.db.execute(q, args)]


# ------------------------------------------------------------- ground-truth events


def candidate_gt_events(manifest, max_gap: int = 1) -> list[dict]:
    """Candidate physical events from consecutive true-defect frames per sequence.

    These are CANDIDATES for manual verification (spec page 5), built from labels only, never
    from model output, and must be frozen before predictions are scored. Recurring defects
    seen again after a fabric rotation appear as separate candidates and need review.
    """
    out = []
    df = manifest[manifest["binary_label"] == 1].sort_values(["sequence_id", "frame_index"])
    for seq, g in df.groupby("sequence_id"):
        frames = g["frame_index"].to_numpy()
        start = prev = frames[0]
        for f in list(frames[1:]) + [None]:
            if f is not None and f - prev <= max_gap:
                prev = f
                continue
            out.append(
                {
                    "event_id": f"{seq}:{start}",
                    "sequence_id": seq,
                    "start_frame": int(start),
                    "end_frame": int(prev),
                    "status": "candidate_unverified",
                }
            )
            if f is not None:
                start = prev = f
    return out
