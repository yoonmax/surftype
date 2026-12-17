"""macOS ``say`` speaker: worker thread, FIFO queue, interruptible, optional local mirror."""

from __future__ import annotations

import logging
import queue
import subprocess
import threading
import time
from collections.abc import Callable
from typing import Any

from ..assistant.text import SentenceSplitter, speakable
from ..core.config import AudioConfig
from .devices import AudioDevice, find_device, list_output_devices

log = logging.getLogger(__name__)

Listener = Callable[[dict], None]


class SaySpeaker:
    """Implements ``Speaker``. ``on_event`` (settable) receives
    ``{'state': 'start'|'end'|'stopped', 'text': str}`` from the worker thread."""

    backend = "say"

    def __init__(
        self,
        cfg: AudioConfig,
        *,
        popen: Callable[..., Any] = subprocess.Popen,
        list_devices: Callable[[], list[AudioDevice]] = list_output_devices,
        on_event: Listener | None = None,
    ) -> None:
        self.cfg = cfg
        self._popen = popen
        self._list_devices = list_devices
        self.on_event = on_event
        self._q: queue.Queue[tuple[int, str]] = queue.Queue()
        self._gen = 0
        self._lock = threading.Lock()
        self._procs: list[Any] = []
        self._busy = False
        self._block: list[str] = []  # utterance(s) since the last interrupting say()
        self._closed = False
        self._dev_cache: tuple[float, list[AudioDevice]] | None = None
        self._thread = threading.Thread(target=self._run, name="speech-worker", daemon=True)
        self._thread.start()

    # -- command construction -------------------------------------------------
    def build_command(self, text: str, device: str | None) -> list[str]:
        cmd = ["say"]
        if self.cfg.voice:
            cmd += ["-v", self.cfg.voice]
        if self.cfg.rate_wpm:
            cmd += ["-r", str(int(self.cfg.rate_wpm))]
        if device:
            cmd += ["-a", device]
        return [*cmd, "--", text]

    def _devices(self) -> list[AudioDevice]:
        now = time.monotonic()
        if self._dev_cache is None or now - self._dev_cache[0] > 5.0:
            self._dev_cache = (now, self._list_devices())
        return self._dev_cache[1]

    def _target_devices(self) -> tuple[str | None, str | None]:
        """(main device, local mirror device or None). ``None`` main = system default."""
        want = self.cfg.output_device.strip()
        if not want:
            return None, None
        dev = find_device(want, self._devices())
        if dev is None:
            log.warning("audio device %r not found; speaking on the default output", want)
            return None, None
        mirror = None
        if self.cfg.also_play_locally:
            mirror = self.cfg.local_device or ""  # "" = system default
            return dev.name, mirror
        return dev.name, None

    # -- Speaker API ---------------------------------------------------------
    def say(self, text: str, *, interrupt: bool = False) -> None:
        clean = speakable(text)
        if not clean:
            return
        if interrupt:
            self._interrupt()
            self._block = []
        self._block.append(clean)
        sp = SentenceSplitter()
        parts = sp.feed(clean + " ")
        tail = sp.flush()
        if tail:
            parts.append(tail)
        with self._lock:
            gen = self._gen
            self._busy = True
        for p in parts:
            self._q.put((gen, p))

    def stop(self) -> None:
        had = self.is_speaking()
        self._interrupt()
        if had:
            self._emit("stopped", "")

    def is_speaking(self) -> bool:
        with self._lock:
            return self._busy or not self._q.empty()

    def repeat_last(self) -> None:
        block = list(self._block)
        if not block:
            return
        self._interrupt()
        with self._lock:
            gen = self._gen
            self._busy = True
        for t in block:
            sp = SentenceSplitter()
            parts = sp.feed(t + " ")
            tail = sp.flush()
            for p in parts + ([tail] if tail else []):
                self._q.put((gen, p))

    def status(self) -> dict:
        want = self.cfg.output_device.strip()
        devices = self._devices()
        if not want:
            return {"backend": "say", "device": None, "ok": True, "detail": "system default output"}
        found = find_device(want, devices)
        if found:
            detail = f"routing to {found.name}" + (" + local mirror" if self.cfg.also_play_locally else "")
            return {"backend": "say", "device": found.name, "ok": True, "detail": detail}
        hint = " (install BlackHole 2ch: brew install blackhole-2ch)" if "blackhole" in want.lower() else ""
        return {
            "backend": "say",
            "device": want,
            "ok": False,
            "detail": f"output device '{want}' not found{hint}; using default output",
        }

    def close(self) -> None:
        self._closed = True
        self._interrupt()
        self._q.put((-1, ""))
        self._thread.join(timeout=2)

    # -- internals -------------------------------------------------------------
    def _interrupt(self) -> None:
        with self._lock:
            self._gen += 1
            self._busy = False
            procs, self._procs = self._procs, []
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass

    def _emit(self, state: str, text: str) -> None:
        cb = self.on_event
        if cb:
            try:
                cb({"state": state, "text": text})
            except Exception:
                log.exception("speech listener failed")

    def _run(self) -> None:
        while True:
            gen, text = self._q.get()
            if gen < 0 or self._closed:
                return
            with self._lock:
                if gen != self._gen:
                    continue
            self._speak_one(gen, text)
            with self._lock:
                if self._q.empty() and gen == self._gen:
                    self._busy = False

    def _speak_one(self, gen: int, text: str) -> None:
        main, mirror = self._target_devices()
        cmds = [self.build_command(text, main)]
        if mirror is not None:
            cmds.append(self.build_command(text, mirror or None))
        procs = []
        try:
            with self._lock:
                if gen != self._gen:
                    return
                for c in cmds:
                    procs.append(
                        self._popen(c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    )
                self._procs = list(procs)
        except OSError as e:
            log.error("say failed to start: %s", e)
            for p in procs:
                try:
                    p.terminate()
                except Exception:
                    pass
            return
        self._emit("start", text)
        for p in procs:
            try:
                p.wait()
            except Exception:
                pass
        with self._lock:
            interrupted = gen != self._gen
            if not interrupted:
                self._procs = []
        if not interrupted:
            self._emit("end", text)


class NullSpeaker:
    """Speaker that discards everything (``audio.backend = "none"``)."""

    backend = "none"

    def __init__(self) -> None:
        self.on_event: Listener | None = None
        self.said: list[str] = []

    def say(self, text: str, *, interrupt: bool = False) -> None:
        self.said.append(text)

    def stop(self) -> None: ...
    def is_speaking(self) -> bool:
        return False

    def repeat_last(self) -> None: ...
    def close(self) -> None: ...

    def status(self) -> dict:
        return {"backend": "none", "device": None, "ok": True, "detail": "speech disabled"}
