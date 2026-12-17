"""Align explicit training labels to detected taps, without language-model output."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..core.layout import KEY_FINGER
from ..core.types import SPACE, Finger, KeyCandidates, TapEvent

Pair = tuple[TapEvent, str]


def _compatible(tap: TapEvent, key: str) -> bool:
    if key == SPACE:
        return tap.finger == Finger.THUMB
    return KEY_FINGER.get(key) == (tap.hand, tap.finger)


def align_timed(keys: Sequence[KeyCandidates], labels: Sequence[dict], tolerance: float) -> list[Pair]:
    """Use each physical press and each detection at most once, closest first."""
    edges = []
    for i, label in enumerate(labels):
        key = label["key"]
        for j, kc in enumerate(keys):
            delta = abs(kc.tap.t - label["t"])
            if delta > tolerance or not _compatible(kc.tap, key):
                continue
            if (
                label.get("hand", kc.tap.hand) != kc.tap.hand
                or int(label.get("finger", kc.tap.finger)) != kc.tap.finger
            ):
                continue
            edges.append((delta, i, j))
    used_labels, used_taps = set(), set()
    pairs = []
    for _, i, j in sorted(edges):
        if i not in used_labels and j not in used_taps:
            used_labels.add(i)
            used_taps.add(j)
            pairs.append((keys[j].tap, labels[i]["key"]))
    return sorted(pairs, key=lambda pair: pair[0].t)


def align_prompt(keys: Sequence[KeyCandidates], prompt: str) -> list[Pair]:
    """Monotonic weighted edit alignment for a single prompted blank-surface sentence.

    Keep only finger-compatible observations supported by the key mapper.
    Skipping a missed/extra tap is preferable to shifting every later label.
    """
    target = [SPACE if c.isspace() else c for c in prompt.lower() if c.isspace() or c in KEY_FINGER]
    n, m = len(keys), len(target)
    if not n or not m:
        return []
    # Only one byte per pair for backtracking, plus two rows of floating-point costs.
    steps = np.zeros((n, m), dtype=np.uint8)
    previous = list(range(m + 1))
    for i, kc in enumerate(keys):
        row = [i + 1]
        penalties = {key: min(1.5, 0.5 + (kc.candidates[0][1] - lp) / 8) for key, lp in kc.candidates}
        penalties[kc.best] = 0.0
        for j, key in enumerate(target):
            cost = penalties.get(key, 3.0) if _compatible(kc.tap, key) else 3.0
            diagonal, skip_tap, skip_char = previous[j] + cost, previous[j + 1] + 1, row[j] + 1
            best = min(diagonal, skip_tap, skip_char)
            row.append(best)
            steps[i, j] = 0 if best == diagonal else (1 if best == skip_tap else 2)
        previous = row
    pairs = []
    i, j = n, m
    while i and j:
        step = steps[i - 1, j - 1]
        if step == 0:
            pairs.append((keys[i - 1].tap, target[j - 1]))
        if step != 2:
            i -= 1
        if step != 1:
            j -= 1
    # A poor overall match is weak evidence even where a few letters coincide.
    if len(pairs) < 0.6 * max(n, m):
        return []
    return pairs[::-1]
