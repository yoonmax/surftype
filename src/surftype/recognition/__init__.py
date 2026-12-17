"""Landmark-only recognition: calibration, drift, tap detection, key mapping, gestures."""

from __future__ import annotations

from ..core.config import SurfTypeConfig
from ..core.interfaces import RecognitionEngine
from .engine import RuleBasedEngine
from .network import fit_tap_model, load_scorer
from .personal import PersonalKeyModel
from .temporal import TemporalDetector, iter_tap_windows

__all__ = ["PersonalKeyModel", "RuleBasedEngine", "make_engine", "iter_tap_windows", "fit_tap_model"]


def make_engine(cfg: SurfTypeConfig) -> RecognitionEngine:
    rc = cfg.recognition
    if rc.detector == "rule":
        return RuleBasedEngine(cfg)
    if rc.detector == "learned":
        score = load_scorer(rc.learned_model_path)
        return RuleBasedEngine(cfg, detector_factory=lambda hand: TemporalDetector(rc, hand, score))
    raise ValueError("recognition.detector must be rule or learned")
