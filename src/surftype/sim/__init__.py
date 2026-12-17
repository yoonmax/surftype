"""Synthetic two-hand typing simulator (regression and tuning harness; numbers are synthetic)."""

from .noise import NOISE_HIGH, NOISE_LOW, NOISE_NONE, Noise
from .simulator import SimResult, simulate_gestures, simulate_script, simulate_typing

__all__ = [
    "NOISE_HIGH",
    "NOISE_LOW",
    "NOISE_NONE",
    "Noise",
    "SimResult",
    "simulate_gestures",
    "simulate_script",
    "simulate_typing",
]
