from __future__ import annotations

import threading
import time

import cv2
import numpy as np
import pytest

from conftest import write_video
from surftype.camera import VideoFileSource, WebcamSource, make_source
from surftype.camera.base import RollingRate, apply_transform
from surftype.camera.dedup import Deduplicator
from surftype.camera.screen import (
    ScreenSource,
    WindowInfo,
    bgra_buffer_to_bgr,
    crop_fractions,
    match_window,
)
from surftype.core.config import CameraConfig, SurfTypeConfig
from surftype.core.interfaces import FrameSource

# ----------------------------------------------------------------- dedup / helpers


def test_dedup_flags_identical_and_accepts_changes():
    d = Deduplicator(0.5)
    a = np.full((90, 160, 3), 100, np.uint8)
    assert not d.is_duplicate(a)
    assert d.is_duplicate(a.copy())
    assert d.is_duplicate(a + 0)  # same
    b = a.copy()
    b[:, 80:] = 200
    assert not d.is_duplicate(b)
    assert d.is_duplicate(b)


def test_dedup_tolerates_small_noise_and_can_be_disabled():
    rng = np.random.default_rng(1)
    a = np.full((90, 160, 3), 128, np.uint8)
    noisy = np.clip(a + rng.integers(-2, 3, a.shape), 0, 255).astype(np.uint8)
    d = Deduplicator(0.5)
    d.is_duplicate(a)
    assert d.is_duplicate(noisy)
    off = Deduplicator(0)
    assert not off.is_duplicate(a) and not off.is_duplicate(a)


def test_rolling_rate():
    r = RollingRate(window_s=2.0)
    for i in range(11):
        r.add(100.0 + i * 0.1)
    assert r.rate(101.0) == pytest.approx(10.0, rel=0.05)
    assert r.rate(200.0) == 0.0  # everything expired


def test_apply_transform():
    img = np.zeros((10, 20, 3), np.uint8)
    img[0, 0] = (1, 2, 3)
    assert apply_transform(img, False, 90).shape[:2] == (20, 10)
    assert apply_transform(img, False, 0) is not None
    flipped = apply_transform(img, True, 0)
    assert tuple(flipped[0, -1]) == (1, 2, 3)
    with pytest.raises(ValueError):
        apply_transform(img, False, 45)


# ----------------------------------------------------------------- video file


def drain(src, limit=1000):
    frames = []
    while len(frames) < limit:
        f = src.read(2.0)
        if f is None:
            if src.finished:
                break
            continue
        frames.append(f)
    return frames


def test_video_file_fast_delivers_all_unique_frames(synth_video):
    with VideoFileSource(synth_video, realtime=False) as src:
        assert isinstance(src, FrameSource) and not src.is_live
        frames = drain(src)
        assert src.finished
        st = src.stats()
    assert len(frames) == 30
    seqs = [f.seq for f in frames]
    assert seqs == sorted(set(seqs)) and seqs[0] == 1
    ts = [f.t_capture for f in frames]
    assert all(b > a for a, b in zip(ts, ts[1:], strict=False))
    assert ts[-1] - ts[0] == pytest.approx(29 / 30, abs=0.05)  # file timeline, not wall clock
    assert frames[0].source_id == "file:synth.mp4" and frames[0].size == (160, 120)
    assert st.dropped == 0 and st.duplicates == 0 and st.resolution == (160, 120)


def test_video_file_realtime_paces_to_file_clock(synth_video):
    t0 = time.monotonic()
    with VideoFileSource(synth_video, realtime=True) as src:
        frames = drain(src)
    elapsed = time.monotonic() - t0
    assert len(frames) == 30
    assert elapsed >= 0.9  # ~29/30 s of content


def test_video_file_counts_duplicates(tmp_path):
    path = write_video(tmp_path / "static.mp4", n=12, static=True)
    with VideoFileSource(path, realtime=False) as src:
        frames = drain(src)
        st = src.stats()
    assert len(frames) == 1 and st.duplicates == 11
    with VideoFileSource(path, realtime=False, dedup_threshold=0) as src:
        assert len(drain(src)) == 12


def test_video_file_loop_keeps_time_and_seq_increasing(synth_video):
    with VideoFileSource(synth_video, realtime=False, loop=True) as src:
        frames = []
        while len(frames) < 75:
            f = src.read(2.0)
            assert f is not None
            frames.append(f)
        assert not src.finished
    assert all(b.seq == a.seq + 1 for a, b in zip(frames, frames[1:], strict=False))
    assert all(b.t_capture > a.t_capture for a, b in zip(frames, frames[1:], strict=False))


def test_video_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoFileSource(tmp_path / "nope.mp4").open()
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(OSError):
        VideoFileSource(bad).open()
    with pytest.raises(ValueError):
        VideoFileSource.from_config(CameraConfig(source="file"))


def test_video_file_close_while_blocked(synth_video):
    src = VideoFileSource(synth_video, realtime=False, queue_size=1)
    src.open()
    src.read(1.0)
    t0 = time.monotonic()
    src.close()
    assert time.monotonic() - t0 < 2.0


# ----------------------------------------------------------------- webcam (fake capture)


class FakeCap:
    def __init__(self, opened=True, frames=None, fail_after=None):
        self._opened = opened
        self.frames = frames
        self.n = 0
        self.fail_after = fail_after
        self.props = {}
        self.released = False

    def isOpened(self):  # noqa: N802
        return self._opened

    def set(self, prop, val):
        self.props[prop] = val
        return True

    def read(self):
        if self.fail_after is not None and self.n >= self.fail_after:
            return False, None
        self.n += 1
        time.sleep(0.004)
        img = np.zeros((48, 64, 3), np.uint8)
        img[:, : (self.n * 5) % 64] = 255  # every frame differs
        img[0, 0] = (1, 2, 3)
        return True, img

    def release(self):
        self.released = True


def test_webcam_delivers_unique_increasing_frames_and_applies_transform():
    cap = FakeCap()
    cfg = CameraConfig(webcam_index=2, width=640, height=480, target_fps=60, mirror=True, rotate=90)
    src = WebcamSource(cfg, capture_factory=lambda i: cap)
    src.open()
    try:
        frames = [src.read(2.0) for _ in range(5)]
        assert all(f is not None for f in frames)
        seqs = [f.seq for f in frames]
        assert seqs == sorted(set(seqs))
        assert frames[0].source_id == "webcam:2" and frames[0].image.shape[:2] == (64, 48)  # rotated
        st = src.stats()
        assert st.connected and st.raw_fps > 0 and st.error is None
        assert src.is_live and not src.finished
    finally:
        src.close()
    assert cap.props[cv2.CAP_PROP_FRAME_WIDTH] == 640 and cap.props[cv2.CAP_PROP_FPS] == 60
    assert cap.released


def test_webcam_slow_consumer_drops_stale_frames():
    src = WebcamSource(CameraConfig(), capture_factory=lambda i: FakeCap())
    src.open()
    try:
        src.read(2.0)
        time.sleep(0.3)  # consumer falls behind: only the newest frame must remain
        f = src.read(1.0)
        assert f is not None
        assert src.stats().dropped > 5
    finally:
        src.close()


def test_webcam_open_failure_is_reported_then_recovers():
    caps = [FakeCap(opened=False), FakeCap()]
    src = WebcamSource(CameraConfig(), capture_factory=lambda i: caps.pop(0))
    src.open()
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and src.stats().error is None and not src.stats().connected:
            time.sleep(0.02)
        first_err = src.stats().error
        f = src.read(5.0)  # reconnect after 0.5 s backoff
        assert f is not None
    finally:
        src.close()
    assert first_err is None or "Camera" in first_err and "System Settings" in first_err


def test_webcam_reconnects_after_stream_loss():
    made = []

    def factory(i):
        cap = FakeCap(fail_after=5) if not made else FakeCap()
        made.append(cap)
        return cap

    src = WebcamSource(CameraConfig(), capture_factory=factory)
    src.open()
    try:
        seen = 0
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and len(made) < 2:
            if src.read(0.2) is not None:
                seen += 1
        assert len(made) >= 2 and src.reconnects >= 1
        assert src.read(3.0) is not None
    finally:
        src.close()


# ----------------------------------------------------------------- screen


def win(wid, app, title="", w=800, h=600, on=True):
    return WindowInfo(wid, app, title, 0, 0, w, h, on)


def test_match_window_prefers_largest_matching_on_screen_window():
    ws = [
        win(1, "WhatsApp", "", 50, 50),
        win(2, "WhatsApp", "Call", 400, 300),
        win(3, "WhatsApp", "Chats", 900, 700),
        win(4, "WhatsApp", "Hidden", 2000, 2000, on=False),
        win(5, "Safari", "WhatsApp Web", 1200, 800),
    ]
    assert match_window(ws, "whatsapp").window_id == 3
    assert match_window(ws, "WhatsApp", "call").window_id == 2
    assert match_window(ws, "Slack") is None
    assert match_window(ws, "whatsapp", "nothing") is None


def test_bgra_buffer_with_row_padding_to_bgr():
    h, w, bpr = 4, 5, 32  # 5*4=20 bytes of pixels + 12 padding
    raw = np.zeros((h, bpr), np.uint8)
    px = np.arange(h * w * 4, dtype=np.uint8).reshape(h, w * 4)
    raw[:, : w * 4] = px
    out = bgra_buffer_to_bgr(raw.tobytes(), w, h, bpr)
    assert out.shape == (h, w, 3) and out.flags["C_CONTIGUOUS"]
    assert np.array_equal(out[1, 2], px[1, 8:11])


def test_crop_fractions():
    img = np.arange(100 * 200 * 3, dtype=np.uint8).reshape(100, 200, 3)
    out = crop_fractions(img, (0.25, 0.5, 0.5, 0.25))
    assert out.shape[:2] == (25, 100)
    assert np.array_equal(out, img[50:75, 50:150])
    assert crop_fractions(img, None) is img
    with pytest.raises(ValueError):
        crop_fractions(img, (0.0, 0.0, 0.0, 0.5))


def test_screen_source_crops_and_dedups_offered_frames():
    cfg = CameraConfig(source="screen", screen_app="WhatsApp", screen_crop=(0.0, 0.0, 0.5, 0.5))
    src = ScreenSource(cfg)
    assert src.source_id == "screen:WhatsApp"
    img = np.zeros((100, 200, 3), np.uint8)
    img[:50, :100] = 200
    src._offer(img, time.monotonic())
    src._offer(img.copy(), time.monotonic())  # duplicate idle repaint
    f = src.read(0.5)
    assert f is not None and f.size == (100, 50)
    assert src.read(0.05) is None
    st = src.stats()
    assert st.duplicates == 1 and st.raw_fps >= 0


def test_screen_fallback_uses_screencapture_and_flags_it(monkeypatch, tmp_path):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        out = cmd[-1]
        k = len(calls)
        img = np.full((60, 80, 3), (k * 40) % 255, np.uint8)
        cv2.imwrite(out, img)
        return type("R", (), {"returncode": 0})()

    monkeypatch.setattr("surftype.camera.screen.subprocess.run", fake_run)
    monkeypatch.setattr("surftype.camera.screen.FALLBACK_INTERVAL_S", 0.01)
    src = ScreenSource(CameraConfig(source="screen"))
    info = win(4242, "WhatsApp")
    th = threading.Thread(target=src._run_fallback, args=(info, "ScreenCaptureKit unavailable (test)"), daemon=True)
    th.start()
    try:
        frames = [src.read(2.0) for _ in range(3)]
        assert all(f is not None for f in frames)
        assert frames[0].meta["transport"] == "screencapture"
        assert "fallback" in (src.stats().error or "")
    finally:
        src._stop.set()
        th.join(2)
        src.close()
    assert calls[0][:6] == ["screencapture", "-x", "-o", "-l", "4242", "-t"]


# ----------------------------------------------------------------- factory


def test_make_source_selects_by_config(synth_video):
    cfg = SurfTypeConfig()
    assert isinstance(make_source(cfg), WebcamSource)
    cfg.camera.source = "file"
    cfg.camera.file_path = str(synth_video)
    assert isinstance(make_source(cfg), VideoFileSource)
    cfg.camera.source = "screen"
    assert isinstance(make_source(cfg), ScreenSource)
    cfg.camera.source = "bogus"
    with pytest.raises(ValueError):
        make_source(cfg)


def test_make_source_file_requires_path():
    cfg = SurfTypeConfig()
    cfg.camera.source = "file"
    with pytest.raises(ValueError):
        make_source(cfg)


@pytest.mark.hardware
def test_live_screen_window_listing():
    from surftype.camera.screen import list_windows

    assert isinstance(list_windows(), list)


