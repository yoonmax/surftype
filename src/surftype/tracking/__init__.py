"""Hand tracking. ``make_tracker(cfg)`` builds the MediaPipe tracker (downloads the model on first use)."""

from __future__ import annotations

from ..core.config import SurfTypeConfig
from ..core.interfaces import HandTracker
from .smoothing import OneEuroFilter


def make_tracker(cfg: SurfTypeConfig) -> HandTracker:
    from .mediapipe_tracker import MediaPipeTracker

    return MediaPipeTracker(cfg)


__all__ = ["OneEuroFilter", "make_tracker"]
