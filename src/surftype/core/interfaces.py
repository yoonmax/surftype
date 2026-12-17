"""Stage interfaces. Every replaceable component implements one of these.

Implementations must not import each other across stages; they communicate
only through these protocols, the types in ``core.types`` and the event bus.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from .types import (
    CalibrationState,
    ControlAction,
    ControlEvent,
    Frame,
    HandFrame,
    KeyCandidates,
    SourceStats,
    TapEvent,
    TextState,
    TrackingState,
)

if TYPE_CHECKING:
    from .events import EventBus


@runtime_checkable
class FrameSource(Protocol):
    """A camera-like source of unique, timestamped frames.

    ``read`` returns the next *unique* frame or ``None`` on timeout. Sources
    must never return the same image twice (duplicate suppression is the
    source's job) and must keep ``Frame.seq`` strictly increasing.
    Sources that can fall behind (live) should drop stale frames, keeping
    latency low, and count them in ``SourceStats.dropped``.
    """

    source_id: str

    def open(self) -> None: ...
    def read(self, timeout: float = 1.0) -> Frame | None: ...
    def close(self) -> None: ...
    def stats(self) -> SourceStats: ...

    @property
    def is_live(self) -> bool:
        """True for real-time sources (webcam, screen); False for replay."""
        ...

    @property
    def finished(self) -> bool:
        """True once a finite source (file replay) is exhausted."""
        ...


class HandTracker(Protocol):
    """Frame -> HandFrame. Owns landmark detection, handedness, smoothing,
    short-gap prediction and tracking-state estimation."""

    def process(self, frame: Frame) -> HandFrame: ...
    def tracking_state(self) -> TrackingState: ...
    def close(self) -> None: ...


class RecognitionEngine(Protocol):
    """HandFrame stream -> taps, key candidates and gesture controls.

    Stateful: owns calibration, drift tracking, tap detection and key mapping.
    ``process`` must be cheap (< 2 ms typical) and is called once per HandFrame
    in timestamp order.
    """

    def process(self, hf: HandFrame) -> list[KeyCandidates | ControlEvent]: ...
    def calibration_state(self) -> CalibrationState: ...
    def start_calibration(self) -> None: ...
    def reset(self) -> None: ...
    def debug_state(self) -> dict:
        """JSON-serialisable snapshot for the debug UI (keyboard frames,
        per-finger signals, thresholds)."""
        ...


class TextDecoder(Protocol):
    """Key candidates -> raw and corrected text."""

    def push(self, kc: KeyCandidates) -> TextState: ...
    def backspace(self) -> TextState: ...
    def delete_word(self) -> TextState: ...
    def clear(self) -> TextState: ...
    def accept_alternative(self, index: int) -> TextState: ...
    def finalize(self) -> TextState:
        """Commit the in-progress word (called before submit)."""
        ...

    def state(self) -> TextState: ...


class LLMClient(Protocol):
    """Local question answering. Never receives video frames."""

    def available(self) -> tuple[bool, str]:
        """(ok, human-readable status) e.g. (False, 'ollama not running')."""
        ...

    def ask(self, question: str) -> Iterator[str]:
        """Stream answer text chunks. Keeps its own conversation history."""
        ...

    def reset_conversation(self) -> None: ...


class Speaker(Protocol):
    """Text-to-speech output with queueing and interruption."""

    def say(self, text: str, *, interrupt: bool = False) -> None: ...
    def stop(self) -> None: ...
    def is_speaking(self) -> bool: ...
    def repeat_last(self) -> None: ...
    def status(self) -> dict:
        """{'backend': str, 'device': str | None, 'ok': bool, 'detail': str}"""
        ...


class Session(Protocol):
    """Composition state machine: text buffer, submission, assistant, speech.

    The runtime forwards recognition output here; the UI forwards commands
    (via AppController). Implementations publish ``text``, ``question``,
    ``answer.*`` and ``speech`` events on the bus.
    """

    def handle_keys(self, kc: KeyCandidates) -> None: ...
    def handle_control(self, ev: ControlEvent) -> None: ...
    def text_state(self) -> TextState: ...
    def history(self) -> list[dict]:
        """[{'question': str, 'raw': str, 'answer': str, 't': float, 'latency': {...}}]"""
        ...

    def close(self) -> None: ...


class AppController(Protocol):
    """What the UI and CLI may ask the running app to do. Implemented by
    ``app.runtime.Pipeline``. All methods are thread-safe and non-blocking."""

    @property
    def bus(self) -> "EventBus": ...

    def start_recognition(self) -> None: ...
    def stop_recognition(self) -> None: ...
    def calibrate(self) -> None: ...
    def command(self, action: ControlAction) -> None:
        """Submit/clear/backspace/repeat/stop-speech/confirm/reject; same
        path as gesture-generated ControlEvents (source='ui')."""
        ...

    def set_source(self, kind: str, **params: object) -> None: ...
    def start_recording(self, prompt: str = "", save_video: bool = False) -> str:
        """Begin a local recording session; returns its directory path."""
        ...

    def stop_recording(self) -> str | None: ...
    def add_label(self, label: dict) -> None:
        """Attach a ground-truth label to the active recording (e.g. a
        physical keystroke captured by the UI: {'type': 'key', 'key': 'a',
        't': monotonic_s})."""
        ...

    def snapshot(self) -> dict:
        """JSON-serialisable full state for a newly connected UI client."""
        ...

    def latest_preview(self) -> tuple[bytes, dict] | None:
        """(JPEG bytes, {'seq', 't', 'w', 'h'}) of the newest frame, downscaled
        to ui.preview_width. None if no frame yet."""
        ...


__all__ = [
    "AppController",
    "Session",
    "FrameSource",
    "HandTracker",
    "LLMClient",
    "RecognitionEngine",
    "Speaker",
    "TapEvent",
    "TextDecoder",
]
