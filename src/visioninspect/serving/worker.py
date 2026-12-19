"""Frame worker with a bounded queue, backpressure and an explicit degraded state."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field


@dataclass
class WorkerState:
    status: str = "starting"  # starting | ok | degraded | stopped
    reason: str | None = None
    processed: int = 0
    dropped: int = 0
    errors: int = 0
    consecutive_errors: int = 0
    last_frame_at: float | None = None
    latencies_ms: list[float] = field(default_factory=list)


class FrameWorker:
    """Consumes frames from a bounded queue. ``submit`` never blocks: when the queue is full
    the frame is counted as dropped and ``False`` is returned (backpressure to the source).
    After ``error_limit`` consecutive failures, or no frame for ``stall_s`` while running,
    the worker reports ``degraded``; it recovers on the next successful frame."""

    def __init__(self, handle, maxsize: int = 64, error_limit: int = 5, stall_s: float = 10.0):
        self.handle = handle
        self.q: queue.Queue = queue.Queue(maxsize=maxsize)
        self.state = WorkerState()
        self.error_limit, self.stall_s = error_limit, stall_s
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._lock = threading.Lock()

    def start(self):
        self.state.status = "ok"
        self._t.start()
        return self

    def stop(self, timeout: float = 5.0):
        self._stop.set()
        self._t.join(timeout)
        self.state.status = "stopped"

    def submit(self, item) -> bool:
        try:
            self.q.put_nowait(item)
            return True
        except queue.Full:
            with self._lock:
                self.state.dropped += 1
            return False

    def _loop(self):
        while not self._stop.is_set():
            try:
                item = self.q.get(timeout=0.2)
            except queue.Empty:
                last = self.state.last_frame_at
                if last is not None and time.time() - last > self.stall_s:
                    self._degrade("no frames received")
                continue
            t0 = time.perf_counter()
            try:
                self.handle(item)
            except Exception as e:
                with self._lock:
                    self.state.errors += 1
                    self.state.consecutive_errors += 1
                    if self.state.consecutive_errors >= self.error_limit:
                        self._degrade(f"{type(e).__name__}: {e}")
                continue
            with self._lock:
                self.state.processed += 1
                self.state.consecutive_errors = 0
                self.state.last_frame_at = time.time()
                self.state.latencies_ms = (
                    self.state.latencies_ms + [1e3 * (time.perf_counter() - t0)]
                )[-1000:]
                if self.state.status == "degraded":
                    self.state.status, self.state.reason = "ok", None

    def _degrade(self, reason: str):
        self.state.status, self.state.reason = "degraded", reason

    @property
    def queue_depth(self) -> int:
        return self.q.qsize()
