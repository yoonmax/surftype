"""Webcam source: OpenCV AVFoundation backend, reader thread, reconnect with backoff."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import cv2

from ..core.config import CameraConfig
from .base import LiveSource
from .permissions import camera_hint, camera_permission

log = logging.getLogger(__name__)

# Webcam frames are real sensor reads (never repainted), so only catch exact repeats.
WEBCAM_DEDUP_THRESHOLD = 0.05
_MAX_BACKOFF_S = 5.0
_READ_FAILS_BEFORE_RECONNECT = 30


def _default_capture(index: int) -> Any:
    backend = getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY)
    return cv2.VideoCapture(index, backend)


class WebcamSource(LiveSource):
    def __init__(
        self,
        cfg: CameraConfig,
        *,
        capture_factory: Callable[[int], Any] | None = None,
        dedup_threshold: float | None = None,
    ) -> None:
        super().__init__(
            f"webcam:{cfg.webcam_index}",
            dedup_threshold=WEBCAM_DEDUP_THRESHOLD if dedup_threshold is None else dedup_threshold,
            mirror=cfg.mirror,
            rotate=cfg.rotate,
        )
        self.cfg = cfg
        self._factory = capture_factory or _default_capture
        self.reconnects = 0

    def open(self) -> None:
        """Start the reader thread. Never raises on a missing camera: the failure is
        reported in ``stats().error`` and opening is retried with backoff."""
        if self._thread is not None and self._thread.is_alive() and not self._stop.is_set():
            return
        self._start_thread(self._run, f"webcam-{self.cfg.webcam_index}")

    def _open_capture(self) -> Any | None:
        try:
            cap = self._factory(self.cfg.webcam_index)
        except Exception as exc:  # noqa: BLE001
            log.warning("webcam open raised: %s", exc)
            return None
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            return None
        if self.cfg.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.cfg.width))
        if self.cfg.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.cfg.height))
        if self.cfg.target_fps:
            cap.set(cv2.CAP_PROP_FPS, float(self.cfg.target_fps))
        return cap

    def _run(self) -> None:
        backoff = 0.5
        while not self._stop.is_set():
            cap = self._open_capture()
            if cap is None:
                self._set_state(False, camera_hint())
                log.warning("webcam %d unavailable: %s", self.cfg.webcam_index, self._error)
                if self._stop.wait(backoff):
                    break
                backoff = min(backoff * 2, _MAX_BACKOFF_S)
                continue
            self._set_state(True, None)
            backoff = 0.5
            log.info("webcam %d opened", self.cfg.webcam_index)
            fails = 0
            while not self._stop.is_set():
                try:
                    ok, img = cap.read()
                except Exception as exc:  # noqa: BLE001
                    log.warning("webcam read raised: %s", exc)
                    ok, img = False, None
                if not ok or img is None:
                    fails += 1
                    if fails >= _READ_FAILS_BEFORE_RECONNECT:
                        break
                    time.sleep(0.03)
                    continue
                fails = 0
                self._ingest(img)
            cap.release()
            if not self._stop.is_set():
                self.reconnects += 1
                self._set_state(False, "camera stream lost; reconnecting. " + camera_hint(camera_permission()))
                if self._stop.wait(backoff):
                    break
        self._set_state(False, self._error)
