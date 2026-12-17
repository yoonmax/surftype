"""Marker-free calibration from a still resting pose (ARCHITECTURE.md 5.2)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..core.config import RecognitionConfig
from ..core.types import Handedness, HandObservation
from .geometry import HandGeometry, compute_geometry

PITCH_RANGE = (0.18, 0.45)  # palm widths; the spec's 0.2 floor is loosened slightly for relaxed hands
PITCH_FALLBACK = 0.30


@dataclass(slots=True)
class HandCalibration:
    hand: Handedness
    A0: np.ndarray
    xhat0: np.ndarray
    yhat0: np.ndarray
    pw_img0: float
    pw0: float
    rest: np.ndarray  # (5, 2) rest vector per finger (thumb first) in palm widths, (lateral, forward)
    pitch: float  # key pitch in palm widths
    fy: float  # forward foreshortening factor
    n_sign: float  # +1 / -1: orientation fix for the dorsal normal
    h3_rest: np.ndarray  # (5,) fingertip heights at rest (palm widths)


class StillnessTracker:
    """Seconds for which all five fingertips moved slower than ``thr`` palm widths per second.

    Fed with fingertip positions in the palm frame, so whole-hand translation and camera motion
    (head movement) do not count as motion: only the hand *pose* has to be still.
    """

    def __init__(self, thr: float, window_s: float = 0.5) -> None:
        self.thr = thr
        self.window = window_s
        self.buf: deque[tuple[float, np.ndarray]] = deque(maxlen=120)
        self.still_since: float | None = None
        self.scale = 0.0
        self.ref: np.ndarray | None = None

    def reset(self) -> None:
        self.buf.clear()
        self.still_since = None
        self.scale = 0.0
        self.ref = None

    def update(self, t: float, tips_px: np.ndarray, pw_img: float) -> float:
        # positions are normalised by a slowly varying scale: per-frame pw_img noise would otherwise
        # masquerade as motion of the (large) absolute pixel coordinates
        if self.ref is None:
            self.ref = tips_px.copy()
        self.scale = pw_img if self.scale == 0.0 else self.scale + 0.05 * (pw_img - self.scale)
        self.buf.append((t, (tips_px - self.ref) / self.scale))
        if len(self.buf) < 10 or t - self.buf[0][0] < self.window:
            return 0.0
        k = len(self.buf) - 1
        while k > 0 and self.buf[k][0] > t - self.window:
            k -= 1
        lo, hi = max(k - 2, 0), min(k + 3, len(self.buf))
        old = np.mean([self.buf[i][1] for i in range(lo, hi)], axis=0)
        t_old = float(np.mean([self.buf[i][0] for i in range(lo, hi)]))
        new = np.mean([self.buf[i][1] for i in range(len(self.buf) - 5, len(self.buf))], axis=0)
        t_new = float(np.mean([self.buf[i][0] for i in range(len(self.buf) - 5, len(self.buf))]))
        speed = float(np.linalg.norm(new - old, axis=1).max() / max(t_new - t_old, 1e-3))
        if speed < self.thr:
            if self.still_since is None:
                self.still_since = t - self.window
            return t - self.still_since
        self.still_since = None
        return 0.0


def calibrate_hand(
    obs: HandObservation, frame_size: tuple[int, int], desk_pitch: float = 0.0
) -> HandCalibration:
    g = compute_geometry(obs, frame_size, 1.0, desk_pitch)
    # At rest the fingertips hang below the palm plane. If the labelled normal says otherwise, the
    # handedness/chirality convention of the tracker is inverted: flip.
    n_sign = -1.0 if float(g.h3[1:].mean()) > 0.10 else 1.0
    if n_sign < 0:
        g = compute_geometry(obs, frame_size, n_sign, desk_pitch)
    d = g.tips_px - g.A
    rest = np.stack([d @ g.xhat, d @ g.yhat], axis=1) / g.pw_img
    spacing = abs(float(rest[4, 0] - rest[1, 0])) / 3.0
    pitch = spacing if PITCH_RANGE[0] <= spacing <= PITCH_RANGE[1] else PITCH_FALLBACK
    fy = float(np.clip(g.fy_obs, 1.0, 4.0))
    return HandCalibration(
        obs.handedness,
        g.A.copy(),
        g.xhat.copy(),
        g.yhat.copy(),
        g.pw_img,
        g.pw,
        rest,
        pitch,
        fy,
        n_sign,
        g.h3.copy(),
    )


class Calibrator:
    """Collects still, open, tracked frames per hand and emits a HandCalibration when ready."""

    def __init__(self, cfg: RecognitionConfig) -> None:
        self.cfg = cfg
        self._still: dict[Handedness, StillnessTracker] = {}
        self._buf: dict[Handedness, deque[tuple[np.ndarray, np.ndarray]]] = {}
        self.progress: dict[Handedness, float] = {}

    def reset(self) -> None:
        self._still.clear()
        self._buf.clear()
        self.progress.clear()

    def drop(self, hand: Handedness) -> None:
        if hand in self._still:
            self._still[hand].reset()
            self._buf[hand].clear()
        self.progress[hand] = 0.0

    def update(
        self, t: float, obs: HandObservation, geom: HandGeometry, frame_size: tuple[int, int]
    ) -> HandCalibration | None:
        h = obs.handedness
        if h not in self._still:
            self._still[h] = StillnessTracker(self.cfg.calibration_still_speed)
            self._buf[h] = deque(maxlen=120)
        st = self._still[h]
        still = st.update(t, geom.tips_palm, geom.pw_img)
        if still <= 0.0:
            self._buf[h].clear()
            self.progress[h] = 0.0
            return None
        self._buf[h].append((obs.image, obs.world))
        self.progress[h] = min(1.0, still / self.cfg.calibration_still_s)
        if still < self.cfg.calibration_still_s or len(self._buf[h]) < 5:
            return None
        img = np.mean([b[0] for b in self._buf[h]], axis=0)
        wld = np.mean([b[1] for b in self._buf[h]], axis=0)
        mean_obs = HandObservation(h, img.astype(np.float32), wld.astype(np.float32), obs.score, True)
        self.drop(h)
        return calibrate_hand(mean_obs, frame_size, self.cfg.desk_pitch_rad)
