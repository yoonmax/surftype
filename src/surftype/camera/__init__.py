"""Frame sources. ``make_source(cfg)`` builds the one selected by ``cfg.camera.source``."""

from __future__ import annotations

from ..core.config import SurfTypeConfig
from ..core.interfaces import FrameSource
from .dedup import Deduplicator
from .video_file import VideoFileSource
from .webcam import WebcamSource


def make_source(cfg: SurfTypeConfig) -> FrameSource:
    kind = cfg.camera.source
    if kind == "webcam":
        return WebcamSource(cfg.camera)
    if kind == "file":
        return VideoFileSource.from_config(cfg.camera)
    if kind == "screen":
        from .screen import ScreenSource

        return ScreenSource(cfg.camera)
    raise ValueError(f"unknown camera.source {kind!r} (expected webcam, file or screen)")


__all__ = ["Deduplicator", "VideoFileSource", "WebcamSource", "make_source"]
