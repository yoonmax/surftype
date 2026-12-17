"""Build supervised tap and non-tap examples from explicitly timed local recordings."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.config import SurfTypeConfig
from ..core.layout import KEY_FINGER
from ..core.serialization import Recording
from ..core.types import SPACE, Finger, Handedness
from ..eval import truth_from_recording
from ..recognition import fit_tap_model, iter_tap_windows


def _target(label: dict) -> tuple[float, Handedness | None, Finger | None]:
    t = float(label["t"])
    if not np.isfinite(t):
        raise ValueError("non-finite contact time")
    if "hand" in label and "finger" in label:
        return t, Handedness(label["hand"]), Finger(label["finger"])
    if label["key"] in (SPACE, " "):
        return t, None, Finger.THUMB
    return t, *KEY_FINGER.get(label["key"], (None, None))


def train_temporal(cfg: SurfTypeConfig, records: list[Recording], path: Path, epochs: int) -> dict:
    if not 1 <= epochs <= 200:
        raise ValueError("epochs must be between 1 and 200")
    samples, targets = [], []
    for rec in records:
        labels, _, _ = truth_from_recording(rec)
        if not labels:
            raise ValueError("temporal training needs timed key or tap labels in each recording")
        contacts = [_target(lb) for lb in labels]
        start = len(targets)
        pos = 0
        cursor = 0
        for window in iter_tap_windows(cfg, rec.handframes):
            # Ignore the shoulders of a press rather than calling them idle. Unknown
            # thumb side on a physical keyboard cannot supervise either thumb.
            while cursor < len(contacts) and contacts[cursor][0] < window.t - 0.10:
                cursor += 1
            valid = np.ones(5, dtype=bool)
            hit = np.zeros(5, dtype=bool)
            for i in range(cursor, len(contacts)):
                t, hand, finger = contacts[i]
                if t > window.t + 0.10:
                    break
                if hand is not None and hand != window.hand:
                    continue
                if finger is None:
                    valid[:] = False
                elif hand is None or abs(t - window.t) > 0.04:
                    valid[finger] = False
                else:
                    hit[finger] = True
            include = valid | hit
            samples.append(window.values[include])
            targets.extend(hit[include])
            pos += int(hit.sum())
        if not pos or len(targets) == start:
            raise ValueError(
                "no timed contacts in calibrated windows. Check the recording lead-in and labels"
            )
    x, y = np.concatenate(samples), np.asarray(targets, dtype=np.float32)
    fit_tap_model(x, y, path, epochs)
    return {"finger_windows": len(y), "positive_windows": int(y.sum()), "epochs": epochs}
