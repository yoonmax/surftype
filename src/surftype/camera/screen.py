"""Screen/window capture of one window (e.g. a WhatsApp call) via ScreenCaptureKit.

Primary transport: SCStream on a single-window ``SCContentFilter`` (30 FPS, BGRA, no cursor)
delivered on a dispatch queue. Idle (unchanged) frames reported by SCK are skipped. If
ScreenCaptureKit cannot be started, a ``screencapture -x -o -l <windowID>`` loop is used instead
at low FPS; this is flagged in ``stats().error`` and ``Frame.meta['transport']``.

All macOS-only imports are lazy so importing this module never fails on other platforms.
"""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from functools import cache
from typing import Any

import cv2
import numpy as np

from ..core.config import CameraConfig
from .base import LiveSource
from .permissions import IS_MACOS, screen_hint, screen_permission

log = logging.getLogger(__name__)

K_PIXEL_FORMAT_BGRA = 0x42475241  # 'BGRA'
MIN_WINDOW_SIZE = 100  # ignore tiny helper windows (points)
FALLBACK_INTERVAL_S = 0.5


@dataclass(slots=True)
class WindowInfo:
    window_id: int
    app: str
    title: str
    x: float
    y: float
    width: float
    height: float
    on_screen: bool = True
    pid: int = 0

    def __str__(self) -> str:
        title = f" - {self.title}" if self.title else ""
        return f"[{self.window_id}] {self.app}{title} ({int(self.width)}x{int(self.height)})"


# ---------------------------------------------------------------------------
# Pure helpers (unit tested)
# ---------------------------------------------------------------------------


def match_window(windows: list[WindowInfo], app: str, title: str = "") -> WindowInfo | None:
    """Best on-screen window owned by an app whose name contains ``app`` (case-insensitive),
    optionally with ``title`` as a substring. Largest window wins."""
    app_l, title_l = app.lower(), title.lower()
    cands = [
        w
        for w in windows
        if w.on_screen
        and (not app_l or app_l in w.app.lower())
        and (not title_l or title_l in w.title.lower())
        and w.width >= MIN_WINDOW_SIZE
        and w.height >= MIN_WINDOW_SIZE
    ]
    if not cands:
        return None
    return max(cands, key=lambda w: w.width * w.height)


def bgra_buffer_to_bgr(buf: Any, width: int, height: int, bytes_per_row: int) -> np.ndarray:
    """Copy a (possibly row-padded) BGRA pixel buffer into a contiguous BGR array."""
    arr = np.frombuffer(buf, dtype=np.uint8, count=bytes_per_row * height).reshape(height, bytes_per_row)
    bgra = arr[:, : width * 4].reshape(height, width, 4)
    return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)


def crop_fractions(image: np.ndarray, crop: tuple[float, float, float, float] | None) -> np.ndarray:
    """Crop to (x, y, w, h) given as fractions (0-1) of the image."""
    if not crop:
        return image
    x, y, w, h = crop
    ih, iw = image.shape[:2]
    x0 = int(round(max(0.0, min(1.0, x)) * iw))
    y0 = int(round(max(0.0, min(1.0, y)) * ih))
    x1 = int(round(max(0.0, min(1.0, x + w)) * iw))
    y1 = int(round(max(0.0, min(1.0, y + h)) * ih))
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError(f"screen_crop {crop} leaves no pixels")
    return np.ascontiguousarray(image[y0:y1, x0:x1])


# ---------------------------------------------------------------------------
# Window listing
# ---------------------------------------------------------------------------


def _sck_shareable_windows(timeout: float = 5.0) -> list[Any]:
    import ScreenCaptureKit as sck

    _ensure_window_server_connection()
    done = threading.Event()
    box: dict[str, Any] = {}

    def handler(content: Any, error: Any) -> None:
        box["content"], box["error"] = content, error
        done.set()

    sck.SCShareableContent.getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler_(
        False, True, handler
    )
    if not done.wait(timeout):
        raise TimeoutError("ScreenCaptureKit did not answer in time")
    if box.get("content") is None:
        raise PermissionError(f"ScreenCaptureKit refused: {box.get('error')}")
    return list(box["content"].windows())


def _sck_info(w: Any) -> WindowInfo:
    app = w.owningApplication()
    fr = w.frame()
    return WindowInfo(
        window_id=int(w.windowID()),
        app=str(app.applicationName()) if app is not None else "",
        title=str(w.title() or ""),
        x=float(fr.origin.x),
        y=float(fr.origin.y),
        width=float(fr.size.width),
        height=float(fr.size.height),
        on_screen=bool(w.isOnScreen()),
        pid=int(app.processID()) if app is not None else 0,
    )


def _quartz_windows() -> list[WindowInfo]:
    import Quartz

    opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
    out: list[WindowInfo] = []
    for d in Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []:
        b = d.get("kCGWindowBounds", {})
        out.append(
            WindowInfo(
                window_id=int(d.get("kCGWindowNumber", 0)),
                app=str(d.get("kCGWindowOwnerName", "")),
                title=str(d.get("kCGWindowName", "") or ""),
                x=float(b.get("X", 0)),
                y=float(b.get("Y", 0)),
                width=float(b.get("Width", 0)),
                height=float(b.get("Height", 0)),
                on_screen=bool(d.get("kCGWindowIsOnscreen", True)),
                pid=int(d.get("kCGWindowOwnerPID", 0)),
            )
        )
    return out


def list_windows() -> list[WindowInfo]:
    """On-screen windows (ScreenCaptureKit, falling back to Quartz window info)."""
    if not IS_MACOS:
        return []
    try:
        return [_sck_info(w) for w in _sck_shareable_windows()]
    except Exception as exc:  # noqa: BLE001
        log.info("ScreenCaptureKit window listing failed (%s); using Quartz", exc)
    try:
        return _quartz_windows()
    except Exception as exc:  # noqa: BLE001
        log.warning("Quartz window listing failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# ScreenCaptureKit stream
# ---------------------------------------------------------------------------


def _ensure_window_server_connection() -> None:
    """ScreenCaptureKit aborts in processes without a CoreGraphics session; creating the shared
    NSApplication (activation policy 'prohibited' for CLI processes: no Dock icon) initialises it."""
    import AppKit

    AppKit.NSApplication.sharedApplication()


def _dispatch_queue(label: bytes) -> Any:
    """A serial dispatch queue as an Objective-C object (no libdispatch pyobjc wrapper needed)."""
    import objc

    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    lib.dispatch_queue_create.restype = ctypes.c_void_p
    lib.dispatch_queue_create.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    ptr = lib.dispatch_queue_create(label, None)
    return objc.objc_object(c_void_p=ptr)


@cache  # PyObjC registers the class name process-wide, including across restarts.
def _make_output_class() -> Any:
    import objc
    import ScreenCaptureKit as sck  # noqa: F401  (registers the protocols)

    ns_object = objc.lookUpClass("NSObject")
    protocols = [objc.protocolNamed("SCStreamOutput"), objc.protocolNamed("SCStreamDelegate")]

    class SurfTypeStreamOutput(ns_object, protocols=protocols):  # type: ignore[misc, valid-type]
        def initWithOwner_(self, owner: Any) -> Any:
            self = objc.super(SurfTypeStreamOutput, self).init()
            if self is None:
                return None
            self._owner = owner
            return self

        def stream_didOutputSampleBuffer_ofType_(self, stream: Any, sample_buffer: Any, out_type: Any) -> None:
            try:
                self._owner._on_sample(sample_buffer)
            except Exception:  # noqa: BLE001
                log.exception("screen sample handler failed")

        def stream_didStopWithError_(self, stream: Any, error: Any) -> None:
            self._owner._on_stream_stopped(error)

    return SurfTypeStreamOutput


class ScreenSource(LiveSource):
    def __init__(self, cfg: CameraConfig) -> None:
        title = f"/{cfg.screen_window_title}" if cfg.screen_window_title else ""
        super().__init__(
            f"screen:{cfg.screen_app}{title}",
            dedup_threshold=cfg.dedup_threshold,
            mirror=cfg.mirror,
            rotate=cfg.rotate,
        )
        self.cfg = cfg
        self._selected: tuple[int, int] | None = None  # PID and window ID, pinned across reconnects
        self._stream: Any = None
        self._output: Any = None
        self._stream_dead = threading.Event()
        self._tmpdir: str | None = None

    # -- lifecycle ---------------------------------------------------------
    def open(self) -> None:
        if self._thread is not None and self._thread.is_alive() and not self._stop.is_set():
            return
        if not IS_MACOS:
            self._set_state(False, "screen capture is only available on macOS")
            raise RuntimeError("screen capture is only available on macOS")
        if not self.cfg.screen_app.strip() or (
            self.cfg.screen_window_id is None and not self.cfg.screen_window_title.strip()
        ):
            raise ValueError("Select the call with --window-id from surftype sources or a unique screen_window_title")
        self._start_thread(self._run, "screen-capture")

    def _on_closed(self) -> None:
        if self._tmpdir:
            for name in os.listdir(self._tmpdir):
                try:
                    os.unlink(os.path.join(self._tmpdir, name))
                except OSError:
                    pass
            try:
                os.rmdir(self._tmpdir)
            except OSError:
                pass
            self._tmpdir = None

    # -- main loop ---------------------------------------------------------
    def _run(self) -> None:
        retry = 1.0
        while not self._stop.is_set():
            try:
                found = self._find_sck_window()
            except ValueError as exc:
                self._set_state(False, str(exc))
                self._stop.wait(1.0)
                continue
            except Exception as exc:  # noqa: BLE001
                self._set_state(False, f"cannot list windows ({exc}). {screen_hint()}")
                if self._stop.wait(min(retry, 5.0)):
                    break
                retry = min(retry * 2, 5.0)
                continue
            if found is None:
                wanted = self.cfg.screen_app + (f" / '{self.cfg.screen_window_title}'" if self.cfg.screen_window_title else "")
                self._set_state(False, f"no on-screen window found for {wanted}; open it (and make it visible)")
                if self._stop.wait(min(retry, 5.0)):
                    break
                retry = min(retry * 2, 5.0)
                continue
            if self._stop.is_set():
                break
            retry = 1.0
            sck_window, info = found
            self._meta = {"window_id": info.window_id, "window_title": info.title, "app": info.app}
            self._stream_dead.clear()
            self._meta["transport"] = "screencapturekit"
            try:
                self._start_stream(sck_window)
            except Exception as exc:  # noqa: BLE001
                log.warning("ScreenCaptureKit start failed: %s", exc)
                if not self._stop.is_set():
                    self._run_fallback(info, f"ScreenCaptureKit unavailable ({exc})")
                continue
            self._set_state(True, None)
            log.info("capturing window %s via ScreenCaptureKit", info)
            while not self._stop.is_set() and not self._stream_dead.is_set():
                self._stop.wait(0.25)
            self._stop_stream()
            if not self._stop.is_set():
                self._set_state(False, "screen stream stopped; reconnecting")
                self._stop.wait(1.0)
        self._stop_stream()

    def _find_sck_window(self) -> tuple[Any, WindowInfo] | None:
        windows = _sck_shareable_windows()
        infos = [(w, _sck_info(w)) for w in windows]
        matches = [
            (window, info) for window, info in infos
            if info.app.casefold() == self.cfg.screen_app.strip().casefold()
            and (self.cfg.screen_window_id is None or self.cfg.screen_window_id == info.window_id)
            and (self._selected is None or self._selected == (info.pid, info.window_id))
            and match_window([info], self.cfg.screen_app, self.cfg.screen_window_title)
        ]
        if len(matches) > 1:
            raise ValueError("multiple windows match, specify the call's --window-id")
        if not matches:
            return None
        window, info = matches[0]
        self._selected = (info.pid, info.window_id)
        return window, info

    # -- SCStream ----------------------------------------------------------
    def _start_stream(self, sck_window: Any) -> None:
        import CoreMedia
        import ScreenCaptureKit as sck

        _ensure_window_server_connection()
        flt = sck.SCContentFilter.alloc().initWithDesktopIndependentWindow_(sck_window)
        conf = sck.SCStreamConfiguration.alloc().init()
        scale = 2.0
        try:  # macOS 14+: true pixels-per-point of the window
            scale = float(sck.SCShareableContent.infoForFilter_(flt).pointPixelScale())
        except Exception:  # noqa: BLE001
            pass
        frame = sck_window.frame()
        conf.setWidth_(max(2, int(frame.size.width * scale)))
        conf.setHeight_(max(2, int(frame.size.height * scale)))
        fps = max(1, int(round(self.cfg.target_fps or 30)))
        conf.setMinimumFrameInterval_(CoreMedia.CMTimeMake(1, min(fps, 30)))
        conf.setPixelFormat_(K_PIXEL_FORMAT_BGRA)
        conf.setShowsCursor_(False)
        conf.setQueueDepth_(3)

        output_cls = _make_output_class()
        self._output = output_cls.alloc().initWithOwner_(self)
        stream = sck.SCStream.alloc().initWithFilter_configuration_delegate_(flt, conf, self._output)
        queue = _dispatch_queue(b"surftype.screen.capture")
        ok, err = stream.addStreamOutput_type_sampleHandlerQueue_error_(
            self._output, sck.SCStreamOutputTypeScreen, queue, None
        )
        if not ok:
            raise RuntimeError(f"addStreamOutput failed: {err}")
        done = threading.Event()
        box: dict[str, Any] = {}

        def started(error: Any) -> None:
            box["error"] = error
            done.set()

        stream.startCaptureWithCompletionHandler_(started)
        if not done.wait(10.0):
            raise TimeoutError("SCStream start timed out")
        if box.get("error") is not None:
            raise RuntimeError(str(box["error"]))
        self._stream = stream
        self._queue = queue

    def _stop_stream(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        done = threading.Event()
        try:
            stream.stopCaptureWithCompletionHandler_(lambda err: done.set())
            done.wait(3.0)
        except Exception:  # noqa: BLE001
            log.debug("stopCapture failed", exc_info=True)

    def _on_stream_stopped(self, error: Any) -> None:
        log.warning("SCStream stopped: %s", error)
        self._stream_dead.set()

    def _on_sample(self, sample_buffer: Any) -> None:
        """Runs on the SCK dispatch queue for every sample buffer."""
        import CoreMedia
        import Quartz
        import ScreenCaptureKit as sck

        atts = CoreMedia.CMSampleBufferGetSampleAttachmentsArray(sample_buffer, False)
        if not atts:
            return
        status = atts[0].get(sck.SCStreamFrameInfoStatus)
        if status is None or int(status) != int(sck.SCFrameStatusComplete):
            return  # idle / blank / suspended / started / stopped
        pixel_buffer = CoreMedia.CMSampleBufferGetImageBuffer(sample_buffer)
        if pixel_buffer is None:
            return
        t = time.monotonic()
        Quartz.CVPixelBufferLockBaseAddress(pixel_buffer, Quartz.kCVPixelBufferLock_ReadOnly)
        try:
            w = int(Quartz.CVPixelBufferGetWidth(pixel_buffer))
            h = int(Quartz.CVPixelBufferGetHeight(pixel_buffer))
            bpr = int(Quartz.CVPixelBufferGetBytesPerRow(pixel_buffer))
            base = Quartz.CVPixelBufferGetBaseAddress(pixel_buffer)
            bgr = bgra_buffer_to_bgr(base.as_buffer(bpr * h), w, h, bpr)
        finally:
            Quartz.CVPixelBufferUnlockBaseAddress(pixel_buffer, Quartz.kCVPixelBufferLock_ReadOnly)
        self._offer(bgr, t)

    def _offer(self, bgr: np.ndarray, t: float) -> None:
        self._ingest(crop_fractions(bgr, self.cfg.screen_crop), t)

    # -- screencapture fallback -------------------------------------------
    def _run_fallback(self, info: WindowInfo, reason: str) -> None:
        """Poll ``screencapture -l <id>`` until stop or the window goes away."""
        if self._tmpdir is None:
            self._tmpdir = tempfile.mkdtemp(prefix="surftype-screen-")
        path = os.path.join(self._tmpdir, "w.png")
        msg = f"{reason}; using slow screencapture fallback (low FPS)"
        self._meta["transport"] = "screencapture"
        self._set_state(True, msg)
        log.warning(msg)
        failures = 0
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                res = subprocess.run(
                    ["screencapture", "-x", "-o", "-l", str(info.window_id), "-t", "png", path],
                    capture_output=True,
                    timeout=5,
                )
                img = cv2.imread(path) if res.returncode == 0 and os.path.exists(path) else None
            except (OSError, subprocess.SubprocessError):
                img = None
            if img is None:
                failures += 1
                if failures >= 3:
                    self._set_state(False, f"{msg}; screencapture failed. {screen_hint()}")
                    self._stop.wait(2.0)
                    return  # outer loop re-resolves the window
            else:
                failures = 0
                self._set_state(True, msg)
                self._offer(img, time.monotonic())
            self._stop.wait(max(0.0, FALLBACK_INTERVAL_S - (time.monotonic() - t0)))

    def permission_status(self) -> str:
        return screen_permission()
