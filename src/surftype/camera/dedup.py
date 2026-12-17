"""Duplicate-frame detection on a tiny grayscale thumbnail."""

from __future__ import annotations

import cv2
import numpy as np

THUMB_SIZE = (64, 36)  # (w, h)


def thumbnail(image: np.ndarray) -> np.ndarray:
    """64x36 grayscale float32 thumbnail of a BGR/BGRA/gray image."""
    if image.ndim == 3:
        code = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(image, code)
    else:
        gray = image
    return cv2.resize(gray, THUMB_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32)


class Deduplicator:
    """Compares each frame with the last *accepted* frame.

    ``threshold`` is the mean absolute pixel difference (0-255) of the thumbnails
    below which a frame counts as a duplicate. ``threshold <= 0`` disables it.
    """

    def __init__(self, threshold: float) -> None:
        self.threshold = float(threshold)
        self._last: np.ndarray | None = None

    def reset(self) -> None:
        self._last = None

    def is_duplicate(self, image: np.ndarray) -> bool:
        """True if ``image`` duplicates the last accepted frame. Accepted frames become the reference."""
        if self.threshold <= 0:
            return False
        thumb = thumbnail(image)
        if self._last is not None and float(np.mean(np.abs(thumb - self._last))) < self.threshold:
            return True
        self._last = thumb
        return False
