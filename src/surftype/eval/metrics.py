"""Text and tap metrics: Levenshtein CER / WER, WPM, tap precision / recall / F1 with time matching."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence


def levenshtein(a: Sequence, b: Sequence) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    ref, hyp = ref.strip(), hyp.strip()
    return levenshtein(ref, hyp) / max(len(ref), 1)


def wer(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    return levenshtein(r, h) / max(len(r), 1)


def wpm(text: str, seconds: float) -> float:
    """Words per minute with the standard 5-characters-per-word convention."""
    return (len(text) / 5.0) / (seconds / 60.0) if seconds > 0 else 0.0


def _hand(x) -> str | None:
    h = x.get("hand") if isinstance(x, dict) else getattr(x, "hand", None)
    return getattr(h, "value", h)


def match_taps(truth: Sequence[dict], pred: Sequence[dict], tol: float = 0.08) -> list[tuple[int, int]]:
    """Greedy one-to-one matching by time within ``tol`` seconds (same hand when both have one).
    Returns (truth_index, pred_index) pairs."""
    pairs = []
    for i, t in enumerate(truth):
        for j, p in enumerate(pred):
            dt = abs(t["t"] - p["t"])
            if dt <= tol:
                ht, hp = _hand(t), _hand(p)
                if ht is None or hp is None or ht == hp:
                    pairs.append((dt, i, j))
    pairs.sort()
    used_t, used_p, out = set(), set(), []
    for _dt, i, j in pairs:
        if i not in used_t and j not in used_p:
            used_t.add(i)
            used_p.add(j)
            out.append((i, j))
    return sorted(out)


def tap_metrics(truth: Sequence[dict], pred: Sequence[dict], tol: float = 0.08) -> dict:
    """Precision / recall / F1 (finger-agnostic), per-finger confusion and timing error."""
    pairs = match_taps(truth, pred, tol)
    tp = len(pairs)
    prec = tp / len(pred) if pred else 0.0
    rec = tp / len(truth) if truth else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    conf: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for i, j in pairs:
        if truth[i].get("finger") is not None and pred[j].get("finger") is not None:
            key = f"{_hand(truth[i])}:{int(truth[i]['finger'])}"
            conf[key][str(int(pred[j]["finger"]))] += 1
    fp = [
        (truth[i].get("finger"), pred[j].get("finger"))
        for i, j in pairs
        if truth[i].get("finger") is not None
    ]
    fing_acc = (sum(1 for a, b in fp if b is not None and int(a) == int(b)) / len(fp)) if fp else None
    dts = sorted(pred[j]["t"] - truth[i]["t"] for i, j in pairs)
    key_pairs = [(truth[i].get("key"), pred[j].get("key")) for i, j in pairs if truth[i].get("key")]
    return {
        "n_truth": len(truth),
        "n_pred": len(pred),
        "matched": tp,
        "false_taps": len(pred) - tp,
        "missed_taps": len(truth) - tp,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "finger_accuracy": fing_acc,
        "key_accuracy": (sum(1 for a, b in key_pairs if a == b) / len(key_pairs)) if key_pairs else None,
        "median_dt_s": dts[len(dts) // 2] if dts else None,
        "finger_confusion": {k: dict(v) for k, v in conf.items()},
    }
