"""Speech output and audio cues."""

from __future__ import annotations

from ..core.config import SurfTypeConfig
from ..core.interfaces import Speaker
from .devices import AudioDevice, blackhole_present, find_device, list_output_devices
from .earcons import Earcons, make_earcons
from .say import NullSpeaker, SaySpeaker


def make_speaker(cfg: SurfTypeConfig) -> Speaker:
    backend = cfg.audio.backend
    if backend == "say":
        return SaySpeaker(cfg.audio)
    if backend in ("none", ""):
        return NullSpeaker()
    raise ValueError(f"unknown audio backend: {backend!r}")


__all__ = [
    "AudioDevice",
    "Earcons",
    "NullSpeaker",
    "SaySpeaker",
    "blackhole_present",
    "find_device",
    "list_output_devices",
    "make_earcons",
    "make_speaker",
]
