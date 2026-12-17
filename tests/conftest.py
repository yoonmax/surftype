"""Shared fixtures and fakes for the capture / tracking / runtime / CLI tests."""

from __future__ import annotations

import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from surftype.core.config import SurfTypeConfig
from surftype.core.types import (
    CalibrationState,
    ControlAction,
    ControlEvent,
    Finger,
    Frame,
    Handedness,
    HandFrame,
    HandObservation,
    KeyCandidates,
    TapEvent,
    TextState,
    TrackingState,
)

ASSET_URL = "https://storage.googleapis.com/mediapipe-assets/{name}"  # public MediaPipe test images


def write_video(path: Path, n: int = 30, fps: float = 30.0, size: tuple[int, int] = (160, 120), static: bool = False) -> Path:
    """Synthesize an mp4 of a moving disc on a gradient (``static`` repeats frame 0)."""
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), "OpenCV cannot write mp4 here"
    rng = np.random.default_rng(0)
    base = np.tile(np.linspace(0, 255, w, dtype=np.uint8), (h, 1))
    base = np.dstack([base, base[::-1], np.full_like(base, 90)])
    for i in range(n):
        img = base.copy()
        k = 0 if static else i
        cv2.circle(img, (10 + (k * 7) % (w - 20), h // 2 + int(20 * np.sin(k / 3))), 12, (255, 255, 255), -1)
        if not static:
            img = np.clip(img.astype(np.int16) + rng.integers(-2, 3, img.shape), 0, 255).astype(np.uint8)
        writer.write(img)
    writer.release()
    return path


@pytest.fixture(scope="session")
def synth_video(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_video(tmp_path_factory.mktemp("video") / "synth.mp4", n=30)


@pytest.fixture
def cfg(tmp_path: Path) -> SurfTypeConfig:
    c = SurfTypeConfig(data_dir=str(tmp_path / "data"))
    c.ui.preview_fps = 1000.0
    return c


@pytest.fixture(scope="session")
def real_model_cfg() -> SurfTypeConfig:
    """Config pointing at the real data dir so the (7 MB) model is downloaded once."""
    from surftype.tracking.model import ensure_model

    c = SurfTypeConfig()
    try:
        ensure_model(c)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"hand landmarker model unavailable: {exc}")
    return c


def fetch_asset(name: str) -> Path:
    path = SurfTypeConfig().path("cache", "test-assets", name)
    if not path.exists() or path.stat().st_size < 1000:
        try:
            with urllib.request.urlopen(ASSET_URL.format(name=name), timeout=30) as r:  # noqa: S310
                data = r.read()
            path.write_bytes(data)
        except Exception as exc:  # noqa: BLE001
            pytest.skip(f"cannot download test image {name}: {exc}")
    return path


@pytest.fixture(scope="session")
def hand_image() -> np.ndarray:
    """A real photograph of two hands (MediaPipe test asset), BGR."""
    img = cv2.imread(str(fetch_asset("woman_hands.jpg")))
    assert img is not None
    return img


def make_frame(image: np.ndarray, t: float, seq: int = 1) -> Frame:
    return Frame(image=image, t_capture=t, t_received=t, seq=seq, source_id="test")


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------


def hand_obs(h: Handedness, x: float = 0.5, tracked: bool = True) -> HandObservation:
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[:, 0] = x
    pts[:, 1] = np.linspace(0.4, 0.6, 21)
    return HandObservation(h, pts, pts * 0.1, 0.9, tracked, pts.copy())


class FakeTracker:
    """One right hand whose x follows the frame sequence; ``empty`` yields frames without hands."""

    def __init__(self, empty: bool = False) -> None:
        self.empty = empty
        self.closed = False
        self.calls = 0

    def process(self, frame: Frame) -> HandFrame:
        self.calls += 1
        hands = {} if self.empty else {Handedness.RIGHT: hand_obs(Handedness.RIGHT, 0.2 + 0.01 * (frame.seq % 50))}
        return HandFrame(t=frame.t_capture, seq=frame.seq, frame_size=frame.size, hands=hands, t_processed=time.monotonic())

    def tracking_state(self) -> TrackingState:
        return TrackingState.NO_HANDS if self.empty else TrackingState.ONE_HAND

    def reset(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class FakeEngine:
    """Emits a key every 5th frame and a SUBMIT gesture on frame 3."""

    def __init__(self) -> None:
        self.processed: list[int] = []
        self.calibrations = 0
        self._cal = CalibrationState.UNCALIBRATED

    def process(self, hf: HandFrame) -> list:
        self.processed.append(hf.seq)
        out: list = []
        if hf.seq % 5 == 0:
            tap = TapEvent(hf.t, hf.t_processed, Handedness.RIGHT, Finger.INDEX, (0.0, 0.0), 0.9)
            out.append(KeyCandidates(tap, [("j", -0.1), ("k", -2.5)]))
        if hf.seq == 3:
            out.append(ControlEvent(ControlAction.SUBMIT, hf.t, "gesture:both_fists"))
        return out

    def calibration_state(self) -> CalibrationState:
        return self._cal

    def start_calibration(self) -> None:
        self.calibrations += 1
        self._cal = CalibrationState.COLLECTING

    def reset(self) -> None:
        pass

    def debug_state(self) -> dict:
        return {}


class FakeSession:
    def __init__(self) -> None:
        self.keys: list[KeyCandidates] = []
        self.controls: list[ControlEvent] = []
        self.closed = False

    def handle_keys(self, kc: KeyCandidates) -> None:
        self.keys.append(kc)

    def handle_control(self, ev: ControlEvent) -> None:
        self.controls.append(ev)

    def text_state(self) -> TextState:
        return TextState(raw="j" * len(self.keys), corrected="j" * len(self.keys), pending_word_taps=len(self.keys))

    def history(self) -> list[dict]:
        return [{"question": "q", "raw": "q", "answer": "a", "t": 1.0, "latency": {}}]

    def close(self) -> None:
        self.closed = True
