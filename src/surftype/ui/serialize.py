"""JSON conversion for bus payloads (dataclasses, enums, numpy, tuples)."""

from __future__ import annotations

import dataclasses
import math
from enum import Enum
from typing import Any

import numpy as np

from ..core.types import HandFrame, KeyCandidates

LANDMARK_DECIMALS = 4


def to_jsonable(obj: Any, decimals: int | None = 5) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return _num(obj, decimals)
    if isinstance(obj, Enum):
        return to_jsonable(obj.value, decimals)
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item(), decimals)
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist(), decimals)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name), decimals) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {_key(k): to_jsonable(v, decimals) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v, decimals) for v in obj]
    if isinstance(obj, (bytes, bytearray)):
        return f"<{len(obj)} bytes>"
    return str(obj)


def _num(x: float, decimals: int | None) -> float | None:
    if math.isnan(x) or math.isinf(x):
        return None
    return round(x, decimals) if decimals is not None else x


def _key(k: Any) -> str:
    if isinstance(k, Enum):
        k = k.value
    return str(k)


def hands_to_json(hf: HandFrame) -> dict:
    """Compact overlay payload: normalized image landmarks only (rounded)."""
    hands = {}
    for side, obs in hf.hands.items():
        pts = np.round(np.asarray(obs.image, dtype=float)[:, :2], LANDMARK_DECIMALS).tolist()
        hands[_key(side)] = {"image": pts, "score": round(float(obs.score), 3), "tracked": bool(obs.tracked)}
    return {"t": hf.t, "seq": hf.seq, "frame_size": list(hf.frame_size), "hands": hands}


def payload_to_json(topic: str, payload: Any) -> Any:
    if topic == "hands" and isinstance(payload, HandFrame):
        return hands_to_json(payload)
    if topic == "keys" and isinstance(payload, KeyCandidates):
        return {
            "best": payload.best if payload.candidates else None,
            "candidates": [[k, round(float(p), 3)] for k, p in payload.candidates[:5]],
            "t": payload.tap.t,
            "hand": _key(payload.tap.hand),
            "finger": int(payload.tap.finger),
        }
    return to_jsonable(payload)
