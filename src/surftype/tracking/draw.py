"""Landmark overlay drawing (used by ``surftype preview``)."""

from __future__ import annotations

import cv2
import numpy as np

from ..core.types import Handedness, HandFrame

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)  # fmt: skip

_COLORS = {Handedness.LEFT: (255, 160, 40), Handedness.RIGHT: (60, 200, 255)}  # BGR


def draw_hands(image: np.ndarray, hf: HandFrame) -> np.ndarray:
    """Draw skeletons onto ``image`` in place (landmarks are normalized to the image)."""
    h, w = image.shape[:2]
    for hand, obs in hf.hands.items():
        color = _COLORS[hand] if obs.tracked else (140, 140, 140)
        pts = (obs.image[:, :2] * np.array([w, h], dtype=np.float32)).astype(int)
        for a, b in HAND_CONNECTIONS:
            cv2.line(image, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
        for p in pts:
            cv2.circle(image, tuple(p), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            image, f"{hand.value} {obs.score:.2f}", (int(pts[0][0]) - 20, int(pts[0][1]) + 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
        )  # fmt: skip
    return image
