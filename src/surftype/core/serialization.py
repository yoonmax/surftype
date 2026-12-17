"""Stable on-disk format for recordings (landmark streams + labels).

A recording is a directory (under ``~/.surftype/recordings/``)::

    meta.json         {"version": 1, "created": iso8601, "source_id": str,
                       "frame_size": [w, h], "prompt": str, "config": {...},
                       "notes": str}
    handframes.jsonl  one HandFrame per line (see handframe_to_dict)
    labels.jsonl      one label per line, e.g.
                      {"type": "key", "key": "a", "t": 12.345}         physical keystroke
                      {"type": "prompt", "text": "hello world", "t": 10.0}
                      {"type": "tap", "t": .., "hand": "left", "finger": 2, "key": "d"}  (synthetic/annotated)
    video.mp4         optional, only if the user opted in

Times are the same monotonic clock as HandFrame.t. Floats are rounded to
keep files small (landmarks: 5 decimals).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .types import Handedness, HandFrame, HandObservation

FORMAT_VERSION = 1


def _arr(a: np.ndarray | None) -> list | None:
    if a is None:
        return None
    return np.round(np.asarray(a, dtype=np.float64), 5).tolist()


def handframe_to_dict(hf: HandFrame) -> dict[str, Any]:
    return {
        "t": round(hf.t, 5),
        "seq": hf.seq,
        "size": list(hf.frame_size),
        "hands": {
            h.value: {
                "image": _arr(o.image),
                "world": _arr(o.world),
                "score": round(float(o.score), 4),
                "tracked": o.tracked,
                **({"raw_image": _arr(o.raw_image)} if o.raw_image is not None else {}),
                **({"raw_world": _arr(o.raw_world)} if o.raw_world is not None else {}),
            }
            for h, o in hf.hands.items()
        },
    }


def handframe_from_dict(d: dict[str, Any]) -> HandFrame:
    hands = {}
    for k, o in d.get("hands", {}).items():
        h = Handedness(k)
        hands[h] = HandObservation(
            handedness=h,
            image=np.asarray(o["image"], dtype=np.float32),
            world=np.asarray(o["world"], dtype=np.float32),
            score=float(o.get("score", 1.0)),
            tracked=bool(o.get("tracked", True)),
            raw_image=np.asarray(o["raw_image"], dtype=np.float32) if o.get("raw_image") else None,
            raw_world=np.asarray(o["raw_world"], dtype=np.float32) if o.get("raw_world") else None,
        )
    return HandFrame(t=float(d["t"]), seq=int(d["seq"]), frame_size=tuple(d["size"]), hands=hands)


@dataclass
class Recording:
    path: Path | None
    meta: dict[str, Any]
    handframes: list[HandFrame]
    labels: list[dict[str, Any]] = field(default_factory=list)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def save_recording(rec: Recording, path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    meta = {"version": FORMAT_VERSION, **rec.meta}
    (path / "meta.json").write_text(json.dumps(meta, indent=2))
    write_jsonl(path / "handframes.jsonl", (handframe_to_dict(h) for h in rec.handframes))
    write_jsonl(path / "labels.jsonl", rec.labels)
    return path


def load_recording(path: str | Path) -> Recording:
    p = Path(path).expanduser()
    meta = json.loads((p / "meta.json").read_text()) if (p / "meta.json").exists() else {}
    hfs = [handframe_from_dict(d) for d in iter_jsonl(p / "handframes.jsonl")]
    labels = list(iter_jsonl(p / "labels.jsonl"))
    return Recording(path=p, meta=meta, handframes=hfs, labels=labels)
