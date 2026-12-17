"""Incremental recorder for the format defined in :mod:`surftype.core.serialization`.

``handframes.jsonl`` and ``labels.jsonl`` are appended while recording (a crash loses at most the
last line); ``meta.json`` is written at start and rewritten at stop. ``video.mp4`` only if requested.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.serialization import FORMAT_VERSION, handframe_to_dict
from ..core.types import HandFrame

log = logging.getLogger(__name__)


def slugify(text: str, default: str = "session", max_len: int = 32) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:max_len].strip("-")
    return slug or default


def _jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _jsonable(dataclasses.asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


class Recorder:
    def __init__(
        self,
        base_dir: str | Path,
        *,
        source_id: str = "",
        prompt: str = "",
        config: Any = None,
        save_video: bool = False,
        video_fps: float = 30.0,
        notes: str = "",
    ) -> None:
        self.base_dir = Path(base_dir).expanduser()
        self.source_id = source_id
        self.prompt = prompt
        self.save_video = save_video
        self.video_fps = video_fps if video_fps > 1 else 30.0
        self.notes = notes
        self._config = _jsonable(config) if config is not None else {}
        self.path: Path | None = None
        self._lock = threading.Lock()
        self._hf_file = None
        self._lb_file = None
        self._writer: cv2.VideoWriter | None = None
        self._frame_size: tuple[int, int] | None = None
        self._n_hf = 0
        self._n_labels = 0
        self._t_wall_start = 0.0
        self._created = ""
        self._active = False
        self._video_ok = False

    # ------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> Path:
        with self._lock:
            if self._active:
                assert self.path is not None
                return self.path
            now = datetime.now()
            stem = f"{now:%Y%m%d-%H%M%S}-{slugify(self.prompt)}"
            self.base_dir.mkdir(parents=True, exist_ok=True)
            path, n = self.base_dir / stem, 1
            while path.exists():
                n += 1
                path = self.base_dir / f"{stem}-{n}"
            path.mkdir(parents=True)
            self.path = path
            self._created = now.astimezone().isoformat(timespec="seconds")
            self._t_wall_start = time.monotonic()
            self._hf_file = (path / "handframes.jsonl").open("a", buffering=1)
            self._lb_file = (path / "labels.jsonl").open("a", buffering=1)
            self._active = True
            self._write_meta(final=False)
            log.info("recording to %s", path)
            return path

    def write_handframe(self, hf: HandFrame, image: np.ndarray | None = None) -> None:
        with self._lock:
            if not self._active or self._hf_file is None:
                return
            self._frame_size = hf.frame_size
            self._hf_file.write(json.dumps(handframe_to_dict(hf), separators=(",", ":")) + "\n")
            self._n_hf += 1
            if self.save_video and image is not None:
                self._write_video(image)

    def _write_video(self, image: np.ndarray) -> None:
        if self._writer is None:
            assert self.path is not None
            h, w = image.shape[:2]
            writer = cv2.VideoWriter(
                str(self.path / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), self.video_fps, (w, h)
            )
            if not writer.isOpened():
                log.warning("could not open video writer; recording landmarks only")
                self.save_video = False
                return
            self._writer = writer
            self._video_ok = True
        self._writer.write(image)

    def add_label(self, label: dict[str, Any]) -> None:
        row = dict(label)
        row.setdefault("t", time.monotonic())
        with self._lock:
            if not self._active or self._lb_file is None:
                return
            self._lb_file.write(json.dumps(_jsonable(row), separators=(",", ":")) + "\n")
            self._n_labels += 1

    def stop(self) -> Path | None:
        with self._lock:
            if not self._active:
                return self.path
            self._active = False
            for fh in (self._hf_file, self._lb_file):
                if fh is not None:
                    fh.close()
            self._hf_file = self._lb_file = None
            if self._writer is not None:
                self._writer.release()
                self._writer = None
            self._write_meta(final=True)
            return self.path

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": self._active,
                "path": str(self.path) if self.path else None,
                "handframes": self._n_hf,
                "labels": self._n_labels,
                "seconds": round(time.monotonic() - self._t_wall_start, 1) if self._active else 0.0,
                "video": self._video_ok,
            }

    # ------------------------------------------------------------------
    def _write_meta(self, *, final: bool) -> None:
        assert self.path is not None
        meta: dict[str, Any] = {
            "version": FORMAT_VERSION,
            "created": self._created,
            "source_id": self.source_id,
            "frame_size": list(self._frame_size) if self._frame_size else None,
            "prompt": self.prompt,
            "config": self._config,
            "notes": self.notes,
            "video": self._video_ok,
        }
        if final:
            meta.update(
                n_handframes=self._n_hf,
                n_labels=self._n_labels,
                duration_s=round(time.monotonic() - self._t_wall_start, 3),
            )
        tmp = self.path / "meta.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2))
        tmp.replace(self.path / "meta.json")
