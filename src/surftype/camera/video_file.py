"""Video-file replay source: uses the file's own timestamps, nothing is dropped."""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path

import cv2

from ..core.config import CameraConfig
from ..core.types import Frame, SourceStats
from .base import RollingRate, apply_transform
from .dedup import Deduplicator

log = logging.getLogger(__name__)


class VideoFileSource:
    """Replays a video file.

    ``t_capture`` follows the file's timeline (``CAP_PROP_POS_MSEC``) anchored at the
    monotonic time the replay started, so recordings made from replays are consistent.
    ``realtime=True`` paces delivery to that timeline; ``False`` decodes as fast as the
    consumer pulls. The queue is a blocking FIFO: no frame is ever dropped.
    """

    is_live = False

    def __init__(
        self,
        path: str | Path,
        *,
        realtime: bool = True,
        loop: bool = False,
        dedup_threshold: float = 0.5,
        mirror: bool = False,
        rotate: int = 0,
        queue_size: int = 8,
    ) -> None:
        self.path = Path(path).expanduser()
        self.source_id = f"file:{self.path.name}"
        self.realtime = realtime
        self.loop = loop
        self.mirror = mirror
        self.rotate = rotate
        self._dedup = Deduplicator(dedup_threshold)
        self._q: queue.Queue[Frame] = queue.Queue(maxsize=max(1, queue_size))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._eof = threading.Event()
        self._raw = RollingRate()
        self._unique = RollingRate()
        self._duplicates = 0
        self._raw_count = 0
        self._seq = 0
        self._resolution: tuple[int, int] | None = None
        self._last_received: float | None = None
        self._error: str | None = None
        self._connected = False
        self.fps = 0.0
        self.frame_count = 0

    @classmethod
    def from_config(cls, cfg: CameraConfig) -> VideoFileSource:
        if not cfg.file_path:
            raise ValueError("camera.source = 'file' needs camera.file_path (or --file PATH)")
        return cls(
            cfg.file_path,
            realtime=cfg.file_realtime,
            loop=cfg.file_loop,
            dedup_threshold=cfg.dedup_threshold,
            mirror=cfg.mirror,
            rotate=cfg.rotate,
        )

    # ------------------------------------------------------------------
    def open(self) -> None:
        if self._thread is not None:
            return
        if not self.path.is_file():
            raise FileNotFoundError(f"video file not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise OSError(f"OpenCV could not open video file: {self.path}")
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self._stop.clear()
        self._eof.clear()
        self._connected = True
        self._thread = threading.Thread(target=self._run, args=(cap,), name="video-file", daemon=True)
        self._thread.start()

    def _put(self, frame: Frame) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(frame, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _run(self, cap: cv2.VideoCapture) -> None:
        base = time.monotonic()
        offset = 0.0  # accumulated timeline across loops
        first_pos: float | None = None
        last_t = -1.0
        dt_nominal = 1.0 / self.fps if self.fps > 0 else 1.0 / 30.0
        index = 0
        try:
            while not self._stop.is_set():
                ok, img = cap.read()
                if not ok or img is None:
                    if self.loop and index > 0:
                        offset = last_t + dt_nominal
                        first_pos = None
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self._dedup.reset()
                        index = 0
                        continue
                    break
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if first_pos is None:
                    first_pos = pos_ms
                t_rel = offset + (pos_ms - first_pos) / 1000.0
                if t_rel <= last_t:  # container without usable timestamps
                    t_rel = last_t + dt_nominal
                last_t = t_rel
                index += 1
                self._raw_count += 1
                if self.realtime:
                    delay = base + t_rel - time.monotonic()
                    if delay > 0 and self._stop.wait(delay):
                        break
                self._raw.add()
                if self._dedup.is_duplicate(img):
                    self._duplicates += 1
                    continue
                img = apply_transform(img, self.mirror, self.rotate)
                now = time.monotonic()
                self._seq += 1
                frame = Frame(
                    image=img,
                    t_capture=base + t_rel,
                    t_received=now,
                    seq=self._seq,
                    source_id=self.source_id,
                    meta={"pos_msec": pos_ms, "file_time_s": t_rel},
                )
                self._resolution = (img.shape[1], img.shape[0])
                if not self._put(frame):
                    break
                self._last_received = now
                self._unique.add(now)
        except Exception as exc:  # noqa: BLE001
            log.exception("video file reader failed")
            self._error = f"{type(exc).__name__}: {exc}"
        finally:
            cap.release()
            self._eof.set()

    def read(self, timeout: float = 1.0) -> Frame | None:
        deadline = time.monotonic() + timeout
        while True:
            try:
                return self._q.get(timeout=max(0.0, min(0.05, deadline - time.monotonic())))
            except queue.Empty:
                if self._eof.is_set() and self._q.empty():
                    return None  # exhausted: do not make callers wait out the timeout
                if time.monotonic() >= deadline:
                    return None

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3.0)
        self._thread = None
        self._connected = False

    @property
    def finished(self) -> bool:
        return self._eof.is_set() and self._q.empty()

    def stats(self) -> SourceStats:
        now = time.monotonic()
        age = None if self._last_received is None else now - self._last_received
        return SourceStats(
            source_id=self.source_id,
            connected=self._connected and not self.finished,
            unique_fps=self._unique.rate(now),
            raw_fps=self._raw.rate(now),
            dropped=0,
            duplicates=self._duplicates,
            resolution=self._resolution,
            last_frame_age_s=age,
            error=self._error,
        )

    def __enter__(self) -> VideoFileSource:
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
