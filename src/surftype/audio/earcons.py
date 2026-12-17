"""Short audio cues (macOS system sounds through ``afplay``). All optional."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable
from pathlib import Path

from ..core.config import SurfTypeConfig

log = logging.getLogger(__name__)

SOUND_DIR = Path("/System/Library/Sounds")
CUES = {
    "tap": "Tink",
    "submit": "Pop",
    "ready": "Glass",
    "ignored": "Funk",
    "error": "Basso",
}


class Earcons:
    def __init__(
        self,
        enabled: bool = True,
        tap_ack: bool = False,
        popen: Callable[..., object] = subprocess.Popen,
        sound_dir: Path = SOUND_DIR,
    ) -> None:
        self.enabled = enabled
        self.tap_ack = tap_ack
        self._popen = popen
        self._dir = sound_dir

    def play(self, cue: str) -> None:
        """Fire and forget; never raises. Plays on the default output (the operator's local cue)."""
        if not self.enabled or (cue == "tap" and not self.tap_ack):
            return
        name = CUES.get(cue)
        if name is None:
            return
        path = self._dir / f"{name}.aiff"
        try:
            self._popen(["afplay", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as e:
            log.debug("earcon %s failed: %s", cue, e)


def make_earcons(cfg: SurfTypeConfig) -> Earcons:
    return Earcons(enabled=cfg.audio.earcons, tap_ack=cfg.audio.earcon_tap_ack)
