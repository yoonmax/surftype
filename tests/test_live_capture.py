"""Live source activation, explicit window selection and opt-in transport verification."""

import os
import sys
import time

import numpy as np
import pytest

from conftest import FakeEngine, FakeSession, FakeTracker
from surftype.app.runtime import Pipeline
from surftype.camera import screen
from surftype.camera.base import LiveSource
from surftype.camera.screen import ScreenSource, WindowInfo
from surftype.cli import _config_from_args, build_parser
from surftype.core.config import CameraConfig


class TestPattern(LiveSource):
    __test__ = False

    def __init__(self):
        super().__init__("pattern", dedup_threshold=0)
        self.opens = 0

    def open(self):
        self.opens += 1
        self._start_thread(self.emit, "test-pattern")

    def emit(self):
        while not self._stop.wait(0.02):
            self._ingest(np.full((24, 32, 3), 25, np.uint8))


def test_live_activation_stop_and_restart(cfg):
    source = TestPattern()
    pipe = Pipeline(cfg, source=source, tracker=FakeTracker(), engine=FakeEngine(), session=FakeSession())
    pipe.start(wait_for_activation=True)
    try:
        assert source.opens == 0 and pipe.latest_preview() is None
        assert not pipe.snapshot()["recognition_active"]
        with pytest.raises(RuntimeError, match="Start capture"):
            pipe.start_recording()
        for attempt in (1, 2):
            pipe.start_recognition()
            deadline = time.monotonic() + 2
            while pipe.latest_preview() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert pipe.latest_preview() is not None and source.opens == attempt
            pipe.start_recording("test")
            pipe.stop_recognition()
            assert source._thread is None and pipe.latest_preview() is None
            assert not pipe.recording_status()["active"]
            assert not pipe.snapshot()["engine_debug"]
    finally:
        pipe.stop()


def test_selection_is_bound_to_window_and_process(monkeypatch):
    args = build_parser().parse_args(["run", "--window-id", "11", "--view", "egocentric"])
    cfg = _config_from_args(args)
    assert cfg.camera.source == "screen" and cfg.camera.screen_window_id == 11
    windows = [
        WindowInfo(11, "WhatsApp", "Call", 0, 0, 400, 300, pid=42),
        WindowInfo(22, "WhatsApp", "Chats", 0, 0, 900, 700, pid=42),
    ]
    monkeypatch.setattr(screen, "_sck_shareable_windows", lambda: windows)
    monkeypatch.setattr(screen, "_sck_info", lambda w: w)
    src = ScreenSource(cfg.camera)
    assert src._find_sck_window()[1] is windows[0]
    windows[0].pid += 1
    assert src._find_sck_window() is None
    windows.pop(0)
    assert src._find_sck_window() is None
    monkeypatch.setattr(screen, "IS_MACOS", True)
    with pytest.raises(ValueError, match="window-id"):
        ScreenSource(CameraConfig(source="screen")).open()


def test_ambiguous_title_never_selects_largest(monkeypatch):
    windows = [WindowInfo(i, "WhatsApp", "Call", 0, 0, i * 200, 300) for i in (1, 2)]
    monkeypatch.setattr(screen, "_sck_shareable_windows", lambda: windows)
    monkeypatch.setattr(screen, "_sck_info", lambda w: w)
    src = ScreenSource(CameraConfig(source="screen", screen_window_title="Call"))
    with pytest.raises(ValueError, match="multiple windows"):
        src._find_sck_window()
    windows.pop()
    assert src._find_sck_window()[1] is windows[0]
    windows[0].window_id = 9
    assert src._find_sck_window() is None


@pytest.mark.hardware
@pytest.mark.skipif(sys.platform != "darwin", reason="macOS ScreenCaptureKit")
def test_screen_capture_only_own_window_and_restart():
    """Change a dedicated window's fill. Never read a different window or save a frame."""
    import AppKit

    if screen.screen_permission() != "authorized":
        pytest.skip("requires Screen Recording permission")
    AppKit.NSApplication.sharedApplication()
    window = AppKit.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
        ((60, 60), (320, 180)), AppKit.NSWindowStyleMaskTitled, AppKit.NSBackingStoreBuffered, False
    )
    window.setReleasedWhenClosed_(False)
    name = f"SurfType capture test {os.getpid()}"
    window.setTitle_(name)
    window.orderFrontRegardless()

    def paint(i):
        window.setBackgroundColor_(
            AppKit.NSColor.colorWithCalibratedRed_green_blue_alpha_(0.15 + i % 2 * 0.65, 0.45, 0.5, 1.0)
        )
        window.display()
        AppKit.NSRunLoop.currentRunLoop().runUntilDate_(AppKit.NSDate.dateWithTimeIntervalSinceNow_(0.018))

    try:
        paint(0)
        info = next(w for w in screen.list_windows() if w.pid == os.getpid() and w.title == name)
        source = ScreenSource(
            CameraConfig(
                source="screen",
                screen_app=info.app,
                screen_window_title=name,
                screen_window_id=int(window.windowNumber()),
            )
        )
        for _ in range(2):
            samples = []
            source.open()
            try:
                for i in range(110):
                    paint(i)
                    frame = source.read(0.02)
                    if frame is not None:
                        assert frame.meta["window_id"] == int(window.windowNumber())
                        assert frame.meta["transport"] == "screencapturekit"
                        samples.append(int(frame.image[frame.size[1] // 2, frame.size[0] // 2, 2]))
                        if len(samples) >= 12:
                            break
                assert len(samples) >= 3 and max(samples) - min(samples) > 80, source.stats()
            finally:
                source.close()
    finally:
        window.close()
