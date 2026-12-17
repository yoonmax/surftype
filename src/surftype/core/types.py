"""Shared data types for the SurfType pipeline.

These dataclasses are the contracts between pipeline stages. Changing a field
here is an interface change: update ARCHITECTURE.md and every consumer.

Coordinate conventions
----------------------
* ``image`` landmarks: MediaPipe normalized image coordinates. x, y in [0, 1]
  (origin top-left of the processed frame), z is MediaPipe's relative depth
  (same scale as x, negative = closer to the camera than the wrist).
* ``world`` landmarks: MediaPipe world coordinates in metres, origin at the
  hand's approximate geometric centre. Viewpoint-dependent rotation, but
  metric and roughly invariant to hand distance from the camera.
* Time is always ``float`` seconds on a monotonic clock (``time.monotonic()``)
  unless a field says otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Hand anatomy
# ---------------------------------------------------------------------------


class Landmark(IntEnum):
    """MediaPipe 21-point hand landmark indices."""

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


class Finger(IntEnum):
    THUMB = 0
    INDEX = 1
    MIDDLE = 2
    RING = 3
    PINKY = 4


# (mcp, pip, dip, tip) landmark indices per finger. Thumb uses (cmc, mcp, ip, tip).
FINGER_JOINTS: dict[Finger, tuple[int, int, int, int]] = {
    Finger.THUMB: (1, 2, 3, 4),
    Finger.INDEX: (5, 6, 7, 8),
    Finger.MIDDLE: (9, 10, 11, 12),
    Finger.RING: (13, 14, 15, 16),
    Finger.PINKY: (17, 18, 19, 20),
}

FINGERTIPS: dict[Finger, int] = {f: j[3] for f, j in FINGER_JOINTS.items()}


class Handedness(StrEnum):
    """Anatomical hand (the user's left or right hand), not image side.

    The tracker is responsible for resolving MediaPipe's mirrored-image
    convention so downstream code always sees the true anatomical hand.
    """

    LEFT = "left"
    RIGHT = "right"


# ---------------------------------------------------------------------------
# Camera stage
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Frame:
    """One unique video frame entering the pipeline."""

    image: np.ndarray  # HxWx3 uint8, BGR (OpenCV convention)
    t_capture: float  # best estimate of when the source produced it (monotonic s)
    t_received: float  # when SurfType received it (monotonic s)
    seq: int  # monotonically increasing per source, counts unique frames only
    source_id: str  # e.g. "webcam:0", "file:clip.mp4", "screen:WhatsApp"
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h


@dataclass(slots=True)
class SourceStats:
    source_id: str
    connected: bool
    unique_fps: float  # unique (non-duplicate) frames per second, rolling
    raw_fps: float  # all frames delivered by the device/OS, rolling
    dropped: int  # frames discarded because the consumer was behind
    duplicates: int  # frames discarded as identical to the previous one
    resolution: tuple[int, int] | None
    last_frame_age_s: float | None  # now - t_received of newest frame
    error: str | None = None


# ---------------------------------------------------------------------------
# Hand tracking stage
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class HandObservation:
    handedness: Handedness
    image: np.ndarray  # (21, 3) float32, smoothed normalized image coords
    world: np.ndarray  # (21, 3) float32, smoothed world coords (metres)
    score: float  # detection/handedness confidence in [0, 1]
    tracked: bool = True  # False if this observation is a short-gap prediction
    raw_image: np.ndarray | None = None  # unsmoothed, for debugging/training
    raw_world: np.ndarray | None = None  # (21, 3) metres before tracking filters, for tap timing and noise


@dataclass(slots=True)
class HandFrame:
    """All hands observed in one frame. The unit consumed by recognition."""

    t: float  # = Frame.t_capture
    seq: int
    frame_size: tuple[int, int]  # (w, h) of the image the landmarks refer to
    hands: dict[Handedness, HandObservation]
    t_processed: float = 0.0  # monotonic time tracking finished (latency stats)

    def hand(self, h: Handedness) -> HandObservation | None:
        return self.hands.get(h)


# ---------------------------------------------------------------------------
# Recognition stage
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TapEvent:
    """A detected intentional finger press on the (blank) surface."""

    t: float  # estimated moment of contact
    t_detected: float  # when the detector emitted it (>= t)
    hand: Handedness
    finger: Finger
    # Fingertip position at the start of the press ("aim point") in the
    # calibrated per-hand keyboard frame, in key-pitch units. +x = toward the
    # user's right, +y = away from the user (toward the number row).
    # Origin = the calibrated home key of this finger.
    offset: tuple[float, float]
    confidence: float  # P(this is a real intentional tap) in [0, 1]
    features: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class KeyCandidates:
    """Ranked key hypotheses for one tap. Log-probabilities sum (logsumexp) to ~0."""

    tap: TapEvent
    candidates: list[tuple[str, float]]  # (key, log_prob), best first

    @property
    def best(self) -> str:
        return self.candidates[0][0]


# Special (non-printing) key names used by layout, decoder and session.
SPACE = "space"
BACKSPACE = "backspace"
ENTER = "enter"


class ControlAction(StrEnum):
    SUBMIT = "submit"
    BACKSPACE = "backspace"
    DELETE_WORD = "delete_word"
    CLEAR = "clear"
    CONFIRM = "confirm"
    REJECT = "reject"
    REPEAT_RESPONSE = "repeat_response"
    STOP_SPEECH = "stop_speech"
    START_RECOGNITION = "start_recognition"
    STOP_RECOGNITION = "stop_recognition"
    CALIBRATE = "calibrate"


@dataclass(slots=True)
class ControlEvent:
    action: ControlAction
    t: float
    source: str  # "gesture:both_fists", "ui", "hotkey", ...


class TrackingState(StrEnum):
    NO_HANDS = "no_hands"
    ONE_HAND = "one_hand"
    TRACKING = "tracking"  # both hands, good confidence
    DEGRADED = "degraded"  # hands present but low confidence / jittery


class CalibrationState(StrEnum):
    UNCALIBRATED = "uncalibrated"
    COLLECTING = "collecting"  # waiting for hands to rest still on home row
    CALIBRATED = "calibrated"


# ---------------------------------------------------------------------------
# Decoding / text stage
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class WordHypothesis:
    text: str
    log_score: float


@dataclass(slots=True)
class TextState:
    """Current composed text. Raw and corrected are always kept distinct."""

    raw: str  # per-tap argmax characters, no correction
    corrected: str  # decoder output (committed words + current best partial)
    pending_word_taps: int  # taps in the word currently being typed
    alternatives: list[WordHypothesis] = field(default_factory=list)  # for first unresolved word or current word
    ambiguous: bool = False  # a word needs user confirmation
    confidence: float = 1.0  # decoder confidence in last committed word, [0, 1]
