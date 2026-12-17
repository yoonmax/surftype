"""Shared machinery for live frame sources (latest-frame slot, stats, transforms)."""

from __future__ import annotations

import threading
import time
from collections import deque

import cv2
import numpy as np

from ..core.types import Frame, SourceStats
from .dedup import Deduplicator

_ROTATE_CODES = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


class RollingRate:
    """Events per second over a sliding window. Thread-safe."""

    def __init__(self, window_s: float = 2.0) -> None:
        self.window_s = window_s
        self._ts: deque[float] = deque()
        self._lock = threading.Lock()

    def add(self, t: float | None = None) -> None:
        t = time.monotonic() if t is None else t
        with self._lock:
            self._ts.append(t)
            self._trim(t)

    def _trim(self, now: float) -> None:
        while self._ts and now - self._ts[0] > self.window_s:
            self._ts.popleft()

    def rate(self, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        with self._lock:
            self._trim(now)
            if len(self._ts) < 2:
                return 0.0
            span = max(now - self._ts[0], self._ts[-1] - self._ts[0], 1e-6)
            return (len(self._ts) - 1) / span


def apply_transform(image: np.ndarray, mirror: bool, rotate: int) -> np.ndarray:
    """Rotate (clockwise degrees: 0/90/180/270) then mirror horizontally."""
    rotate = rotate % 360
    if rotate:
        if rotate not in _ROTATE_CODES:
            raise ValueError(f"rotate must be 0, 90, 180 or 270 (got {rotate})")
        image = cv2.rotate(image, _ROTATE_CODES[rotate])
    if mirror:
        image = cv2.flip(image, 1)
    return np.ascontiguousarray(image)


class LiveSource:
    """Base class: subclasses run a producer thread that calls :meth:`_ingest`.

    The consumer gets the newest unique frame via :meth:`read`; frames overwritten
    before being read are counted as ``dropped``.
    """

    is_live = True

    def __init__(
        self,
        source_id: str,
        *,
        dedup_threshold: float,
        mirror: bool = False,
        rotate: int = 0,
    ) -> None:
        self.source_id = source_id
        self.mirror = mirror
        self.rotate = rotate
        if rotate % 360 not in (0, 90, 180, 270):
            raise ValueError(f"rotate must be 0, 90, 180 or 270 (got {rotate})")
        self._dedup = Deduplicator(dedup_threshold)
        self._cond = threading.Condition()
        self._slot: Frame | None = None
        self._seq = 0
        self._closed = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._raw = RollingRate()
        self._unique = RollingRate()
        self._dropped = 0
        self._duplicates = 0
        self._connected = False
        self._error: str | None = None
        self._resolution: tuple[int, int] | None = None
        self._last_received: float | None = None
        self._meta: dict[str, object] = {}

    # -- producer side -----------------------------------------------------
    def _ingest(self, image: np.ndarray, t_capture: float | None = None, **meta: object) -> bool:
        """Offer a raw frame. Returns True if it was accepted as unique."""
        now = time.monotonic()
        if self._stop.is_set():
            return False
        self._raw.add(now)
        if self._dedup.is_duplicate(image):
            self._duplicates += 1
            return False
        image = apply_transform(image, self.mirror, self.rotate)
        with self._cond:
            if self._closed:
                return False
            self._seq += 1
            frame = Frame(
                image=image,
                t_capture=now if t_capture is None else t_capture,
                t_received=now,
                seq=self._seq,
                source_id=self.source_id,
                meta={**self._meta, **meta},
            )
            if self._slot is not None:
                self._dropped += 1
            self._slot = frame
            self._resolution = (image.shape[1], image.shape[0])
            self._last_received = now
            self._cond.notify_all()
        self._unique.add(now)
        return True

    def _set_state(self, connected: bool, error: str | None = None) -> None:
        self._connected = connected
        self._error = error

    def _start_thread(self, target, name: str) -> None:  # noqa: ANN001
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("previous capture is still stopping")
        self._stop.clear()
        self._closed = False
        self._thread = threading.Thread(target=target, name=name, daemon=True)
        self._thread.start()

    # -- consumer side -----------------------------------------------------
    def read(self, timeout: float = 1.0) -> Frame | None:
        with self._cond:
            self._cond.wait_for(lambda: self._slot is not None or self._closed, timeout)
            frame, self._slot = self._slot, None
            return frame

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._slot = None
            self._closed = True
            self._cond.notify_all()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)
        if self._thread is not None and self._thread.is_alive():
            self._set_state(False, "capture is still stopping")
            return
        self._thread = None
        self._dedup.reset()
        self._connected = False
        self._on_closed()

    def _on_closed(self) -> None:  # hook
        pass

    @property
    def finished(self) -> bool:
        return False

    def stats(self) -> SourceStats:
        now = time.monotonic()
        age = None if self._last_received is None else now - self._last_received
        return SourceStats(
            source_id=self.source_id,
            connected=self._connected,
            unique_fps=self._unique.rate(now),
            raw_fps=self._raw.rate(now),
            dropped=self._dropped,
            duplicates=self._duplicates,
            resolution=self._resolution,
            last_frame_age_s=age,
            error=self._error,
        )

    def __enter__(self):  # noqa: ANN204
        self.open()  # type: ignore[attr-defined]
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
