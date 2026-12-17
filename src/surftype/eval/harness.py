"""Offline evaluation: HandFrames -> engine -> decoder -> metrics report.

Works on simulator output and on recordings (core.serialization) carrying 'tap' (hand, finger,
key, t) or 'key' (physical keystroke, t) labels. Synthetic numbers are never real-world numbers.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from statistics import median
from typing import Any

from ..core.config import SurfTypeConfig
from ..core.serialization import Recording
from ..core.types import ControlAction, ControlEvent, HandFrame, KeyCandidates
from ..decoding import Lexicon, make_decoder
from ..recognition import make_engine
from .metrics import cer, tap_metrics, wer, wpm


def run_pipeline(
    handframes: Sequence[HandFrame], cfg: SurfTypeConfig, lexicon: Lexicon | None = None
) -> dict[str, Any]:
    engine = make_engine(cfg)
    decoder = make_decoder(cfg, lexicon)
    if not cfg.recognition.auto_recalibrate:
        engine.start_calibration()
    kcs: list[KeyCandidates] = []
    controls: list[ControlEvent] = []
    per_frame: list[float] = []
    for hf in handframes:
        t0 = time.perf_counter()
        out = engine.process(hf)
        per_frame.append(time.perf_counter() - t0)
        for o in out:
            if isinstance(o, KeyCandidates):
                kcs.append(o)
                decoder.push(o)
            else:
                controls.append(o)
                if o.action is ControlAction.BACKSPACE:
                    decoder.backspace()
                elif o.action is ControlAction.CLEAR:
                    decoder.clear()
                elif o.action is ControlAction.SUBMIT:
                    decoder.finalize()
    state = decoder.finalize()
    per_frame.sort()
    return {
        "kcs": kcs,
        "controls": controls,
        "state": state,
        "engine_ms_median": 1000 * per_frame[len(per_frame) // 2] if per_frame else 0.0,
        "engine_ms_p95": 1000 * per_frame[int(len(per_frame) * 0.95)] if per_frame else 0.0,
        "calibration": engine.calibration_state().value,
    }


def _pred_taps(kcs: Sequence[KeyCandidates]) -> list[dict]:
    return [{"t": k.tap.t, "hand": k.tap.hand.value, "finger": int(k.tap.finger), "key": k.best} for k in kcs]


def evaluate(
    handframes: Sequence[HandFrame],
    truth_taps: Sequence[dict],
    truth_text: str,
    cfg: SurfTypeConfig | None = None,
    *,
    lexicon: Lexicon | None = None,
    tol: float = 0.08,
    label: str = "synthetic",
) -> dict[str, Any]:
    cfg = cfg or SurfTypeConfig()
    run = run_pipeline(handframes, cfg, lexicon)
    pred = _pred_taps(run["kcs"])
    st = run["state"]
    latency = [1000 * (k.tap.t_detected - k.tap.t) for k in run["kcs"]]
    times = [t["t"] for t in truth_taps]
    duration = max(times) - min(times) if times else 0.0
    ref = truth_text.strip()
    return {
        "taps": tap_metrics(truth_taps, pred, tol) if truth_taps else None,
        "predicted_taps": len(pred),
        "tap_latency_ms_median": median(latency) if latency else None,
        "text": {
            "truth": ref,
            "raw": st.raw.strip(),
            "corrected": st.corrected.strip(),
            "cer_raw": cer(ref, st.raw),
            "cer_corrected": cer(ref, st.corrected),
            "wer_raw": wer(ref, st.raw),
            "wer_corrected": wer(ref, st.corrected),
        },
        "wpm": wpm(ref[1:], duration) if duration > 0 else None,
        "controls": [c.action.value for c in run["controls"]],
        "calibration": run["calibration"],
        "engine_ms_median": run["engine_ms_median"],
        "engine_ms_p95": run["engine_ms_p95"],
        "label": label,
    }


def truth_from_recording(rec: Recording) -> tuple[list[dict], str, float]:
    """(truth taps, truth text, time tolerance) from labels. 'tap' labels carry hand/finger/key;
    'key' labels are physical keystrokes (time and key only, matched with a looser tolerance)."""
    taps = [{k: v for k, v in lb.items() if k != "type"} for lb in rec.labels if lb.get("type") == "tap"]
    tol = 0.08
    if not taps:
        keys = [lb for lb in rec.labels if lb.get("type") == "key"]
        taps = [{"t": lb["t"], "key": lb["key"]} for lb in keys]
        tol = 0.12
    taps.sort(key=lambda x: x["t"])
    text = rec.meta.get("prompt", "")
    for lb in rec.labels:
        if lb.get("type") == "prompt":
            text = lb.get("text", "")
    if not text:
        text = rec.meta.get("prompt", "").join(
            " " if t["key"] == "space" else t["key"]
            for t in taps
            if len(t["key"]) == 1 or t["key"] == "space"
        )
    return taps, text, tol


def evaluate_recording(rec: Recording, cfg: SurfTypeConfig | None = None, **kw: Any) -> dict[str, Any]:
    taps, text, tol = truth_from_recording(rec)
    if not rec.handframes:
        raise ValueError("recording has no handframes")
    if not text.strip():
        raise ValueError("recording needs a prompt or timed key labels")
    label = "synthetic" if rec.meta.get("synthetic") else "recorded"
    return evaluate(rec.handframes, taps, text, cfg, tol=tol, label=label, **kw)
