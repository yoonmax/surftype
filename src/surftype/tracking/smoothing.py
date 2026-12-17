"""One Euro filter (Casiez et al. 2012), vectorised over arbitrary arrays (e.g. 21x3 landmarks)."""

from __future__ import annotations

import math

import numpy as np


def _alpha(cutoff: float | np.ndarray, dt: float) -> float | np.ndarray:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Adaptive low-pass filter: heavy smoothing at rest, light smoothing in fast motion.

    ``scale`` converts input units to the units the parameters were tuned for (``beta`` multiplies the
    speed in filter units per second). The tracker filters image landmarks in pixels (scale = frame
    width) and world landmarks in millimetres (scale = 1000).
    """

    def __init__(
        self,
        min_cutoff: float = 1.5,
        beta: float = 0.02,
        d_cutoff: float = 1.0,
        scale: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.scale = scale
        self._x: np.ndarray | None = None
        self._dx: np.ndarray | None = None
        self._t: float | None = None

    def reset(self) -> None:
        self._x = self._dx = None
        self._t = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64) * self.scale
        if self._x is None or self._t is None or t <= self._t:
            if self._x is not None and self._t is not None and t <= self._t:
                return (self._x / self.scale).astype(np.float32)  # non-increasing time: hold
            self._x, self._dx, self._t = x.copy(), np.zeros_like(x), t
            return (x / self.scale).astype(np.float32)
        dt = t - self._t
        dx = (x - self._x) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx  # type: ignore[operator]
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = _alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x
        self._x, self._dx, self._t = x_hat, dx_hat, t
        return (x_hat / self.scale).astype(np.float32)
