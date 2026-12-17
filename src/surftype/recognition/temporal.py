"""Time-normalized per-finger windows shared by offline fitting and streaming inference."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import numpy as np

from ..core.config import RecognitionConfig, SurfTypeConfig
from ..core.types import Handedness, HandFrame
from .engine import RuleBasedEngine
from .tap_detector import Candidate, HandTapDetector

# Contact at sample 10. Four later samples show whether the finger rebounds.
GRID = np.arange(-14, 1) / 30
CONTACT = 10
THRESHOLD = 0.90


@dataclass(slots=True)
class TapWindow:
    hand: Handedness
    t: float
    values: np.ndarray  # (5 fingers, 5 features, 15 samples)


def features(times: np.ndarray, channels: np.ndarray) -> np.ndarray:
    """Interpolate all three detector channels onto one 30 Hz time grid."""
    grid = times[-1] + GRID
    hi = np.clip(np.searchsorted(times, grid), 1, len(times) - 1)
    lo = hi - 1
    alpha = np.clip((grid - times[lo]) / (times[hi] - times[lo]), 0, 1)
    x = channels[lo] + alpha[:, None, None] * (channels[hi] - channels[lo])
    # Center each finger on its initial position. Include height and dip relative
    # to the other fingers to distinguish individual presses from hand motion.
    x -= x[:4].mean(axis=0)
    x *= np.array([-8.0, 1.0, 5.0])[None, :, None]
    motion = x[:, [0, 2], :]
    relative = motion - motion.mean(axis=2, keepdims=True)
    return np.concatenate((x, relative), axis=1).transpose(2, 1, 0).astype(np.float32)


class TemporalDetector(HandTapDetector):
    """A model scores all five fingers. Keep the existing coupling and gesture safeguards."""

    def __init__(
        self, cfg: RecognitionConfig, hand: Handedness, score: Callable[[TapWindow], np.ndarray | None]
    ):
        self.hand = hand
        self.score = score
        super().__init__(cfg)

    def reset(self) -> None:
        super().reset()
        self.history: deque[tuple[float, np.ndarray]] = deque(maxlen=120)
        self.peaks: deque[tuple[TapWindow, np.ndarray]] = deque(maxlen=3)

    def interrupt(self) -> None:
        super().interrupt()
        self.history.clear()
        self.peaks.clear()
        self.p_s.fill(0)

    def mid_press(self) -> bool:
        return bool(self.pending) or bool((self.p_s >= THRESHOLD).any())

    def update(self, idx: int, t: float, chans: np.ndarray, hand_speed: float = 0.0) -> list[Candidate]:
        if self.t_prev is not None and not 0 < t - self.t_prev <= 0.1:
            self.interrupt()
        self.t_prev = t
        self.history.append((t, chans))
        while len(self.history) > 2 and self.history[1][0] <= t + GRID[0]:
            self.history.popleft()
        if self.history[0][0] > t + GRID[0] + 1e-6:
            return []
        times, signals = zip(*self.history, strict=True)
        window = TapWindow(self.hand, t + GRID[CONTACT], features(np.asarray(times), np.asarray(signals)))
        scores = self.score(window)
        if scores is None:  # offline window collection
            return []
        self.p_s = scores
        self.peaks.append((window, scores))
        if len(self.peaks) < 3:
            return []
        (_, left), (w, middle), (_, right) = self.peaks
        for f in range(5):
            p = float(middle[f])
            if not (p >= THRESHOLD and left[f] < p >= right[f]):
                continue
            if w.t - self.last_t[f] <= self.cfg.tap_refractory_s:
                continue
            height = w.values[f, 0] / 8
            dip = w.values[f, 2] / 5
            depth = float(height[CONTACT] - height[:CONTACT].min())
            velocity = float(np.diff(height[: CONTACT + 1]).max() * 30)
            # A single depth outlier can score well. Check a sustained down/up arc,
            # combining world height with projected dip as in the rule detector.
            contact = float(height[9:12].mean())
            down = contact - float(height[4:8].mean())
            rebound = contact - float(height[-2:].mean())
            projected = float(dip[9:12].mean() - dip[4:8].mean())
            travel = (0.5 * (down + rebound) + 0.6 * projected) / 1.6
            if (
                min(down, rebound) <= 0
                or travel < 0.8 * self.cfg.tap_min_depth
                or velocity < self.cfg.tap_min_velocity / 2
            ):
                continue
            self.last_t[f] = w.t
            self.pending.append(
                Candidate(
                    finger=f,
                    t=float(w.t),
                    t_emit=t,
                    P=max(0.0, depth),
                    v=velocity,
                    duration=t - w.t,
                    chans=(float(height[CONTACT]), float(w.values[f, 1, CONTACT]), float(dip[CONTACT])),
                    onset_idx=idx,
                    hand_speed=hand_speed,
                    probability=p,
                )
            )
        return self._resolve(t)

    def snapshot(self) -> dict:
        return {
            "probabilities": self.p_s.tolist(),
            "threshold": THRESHOLD,
            "state": ["pressing" if p >= THRESHOLD else "idle" for p in self.p_s],
        }


def iter_tap_windows(cfg: SurfTypeConfig, frames: Iterable[HandFrame]) -> Iterator[TapWindow]:
    """Replay the same calibration and masking path without invoking a model."""
    ready: list[TapWindow] = []
    engine = RuleBasedEngine(
        cfg, detector_factory=lambda hand: TemporalDetector(cfg.recognition, hand, ready.append)
    )
    engine.start_calibration()
    for frame in frames:
        engine.process(frame)
        yield from ready
        ready.clear()
