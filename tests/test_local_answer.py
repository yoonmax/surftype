"""Opt-in local answer test. Synthesize to a temporary file without audible playback."""

import shutil
import subprocess
import threading
import time

import numpy as np
import pytest

from surftype.app.session import SurfSession
from surftype.assistant import make_llm
from surftype.assistant.local import LocalServer
from surftype.audio.say import SaySpeaker
from surftype.core.events import EventBus
from surftype.core.types import ControlAction, ControlEvent, Finger, Handedness, KeyCandidates, TapEvent
from surftype.decoding import make_decoder


@pytest.mark.hardware
def test_local_answer_to_speech_file(cfg, tmp_path, request):
    if not shutil.which("say"):
        pytest.skip("requires macOS speech synthesis")
    server = LocalServer(cfg.assistant)
    request.addfinalizer(server.close)
    server.start()
    client = make_llm(cfg)
    ok, detail = client.available()
    if not ok:
        pytest.skip(detail)
    cfg.audio.earcons = False
    done = threading.Event()
    bus = EventBus()
    bus.subscribe("answer.done", lambda *_: done.set())
    paths = []

    def to_file(command, **kwargs):
        path = tmp_path / f"answer-{len(paths)}.aiff"
        paths.append(path)
        return subprocess.Popen(["say", "-o", str(path), *command[1:]], **kwargs)

    speaker = SaySpeaker(cfg.audio, popen=to_file)
    session = SurfSession(cfg, bus, make_decoder(cfg), client, speaker)
    try:
        for ch in "what is three plus four":
            tap = TapEvent(1, 1, Handedness.LEFT, Finger.INDEX, (0, 0), 1)
            session.handle_keys(KeyCandidates(tap, [("space" if ch == " " else ch, 0.0)]))
        assert not client.history()
        assert session.text_state().corrected == "what is three plus four"
        session.handle_control(ControlEvent(ControlAction.SUBMIT, time.monotonic(), "test"))
        assert done.wait(90)
        entry = session.history()[0]
        assert not entry["error"] and ("7" in entry["answer"] or "seven" in entry["answer"].lower())
        deadline = time.monotonic() + 20
        while speaker.is_speaking() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not speaker.is_speaking() and paths
        # AIFF has a short binary header before the uncompressed PCM samples.
        audio = paths[0].read_bytes()
        assert audio[:4] == b"FORM" and b"SSND" in audio
        assert len(audio) > 4000 and np.std(np.frombuffer(audio[1024:], dtype=np.uint8)) > 1
        print("Local answer timings (s)", entry["latency"], "AIFF bytes", len(audio))
    finally:
        session.close()
