"""Audio output device discovery through ``say -a '?'``."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

BLACKHOLE = "BlackHole 2ch"
_LINE = re.compile(r"^\s*(\d+)\s+(.+?)\s*$")

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class AudioDevice:
    id: int
    name: str


def parse_devices(output: str) -> list[AudioDevice]:
    out = []
    for line in output.splitlines():
        m = _LINE.match(line)
        if m:
            out.append(AudioDevice(int(m.group(1)), m.group(2)))
    return out


def list_output_devices(run: Runner = subprocess.run) -> list[AudioDevice]:
    """Output devices known to ``say``. Empty list if ``say`` is unavailable."""
    try:
        p = run(["say", "-a", "?"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_devices((p.stdout or "") + "\n" + (p.stderr or ""))


def find_device(name: str, devices: list[AudioDevice]) -> AudioDevice | None:
    want = name.strip().lower()
    for d in devices:
        if d.name.lower() == want:
            return d
    for d in devices:
        if want and want in d.name.lower():
            return d
    return None


def blackhole_present(run: Runner = subprocess.run) -> bool:
    return find_device(BLACKHOLE, list_output_devices(run)) is not None
