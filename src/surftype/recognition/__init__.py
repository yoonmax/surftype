"""Landmark-only recognition: calibration, drift, tap detection, key mapping, gestures."""

from __future__ import annotations

import logging

from ..core.config import SurfTypeConfig
from ..core.interfaces import RecognitionEngine
from .engine import RuleBasedEngine
from .personal import PersonalKeyModel

__all__ = ["PersonalKeyModel", "RuleBasedEngine", "make_engine"]

log = logging.getLogger(__name__)


def make_engine(cfg: SurfTypeConfig) -> RecognitionEngine:
    if cfg.recognition.detector != "rule":
        log.warning(
            "recognition.detector=%r is not implemented yet; using the rule-based engine",
            cfg.recognition.detector,
        )
    return RuleBasedEngine(cfg)
