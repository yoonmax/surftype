from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

import pytest

from surftype.audio import Earcons, NullSpeaker, SaySpeaker, make_speaker
from surftype.audio.devices import (
    AudioDevice,
    blackhole_present,
    find_device,
    list_output_devices,
    parse_devices,
)
from surftype.core.config import AudioConfig, SurfTypeConfig

DEVICES = [AudioDevice(97, "MacBook Pro Speakers"), AudioDevice(120, "BlackHole 2ch")]


class FakeProc:
    def __init__(self, cmd, hold):
        self.cmd = cmd
        self.terminated = False
        self._done = threading.Event()
        if not hold:
            self._done.set()

    def wait(self):
        self._done.wait(5)

    def terminate(self):
        self.terminated = True
        self._done.set()

    def finish(self):
        self._done.set()


class FakePopen:
    def __init__(self, hold=False):
        self.hold = hold
        self.procs: list[FakeProc] = []

    def __call__(self, cmd, **kw):
        p = FakeProc(cmd, self.hold)
        self.procs.append(p)
        return p


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def speaker(popen, **kw):
    cfg = AudioConfig(**kw)
    return SaySpeaker(cfg, popen=popen, list_devices=lambda: DEVICES)


def test_parse_devices_and_find():
    out = " 97 MacBook Pro Speakers\n120 BlackHole 2ch\n"
    devs = parse_devices(out)
    assert devs == DEVICES
    assert find_device("blackhole 2ch", devs).id == 120
    assert find_device("Nope", devs) is None

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    assert list_output_devices(fake_run) == DEVICES
    assert blackhole_present(fake_run)


def test_command_construction_default_device():
    p = FakePopen()
    s = speaker(p, voice="Samantha", rate_wpm=200)
    s.say("Hello there. Second one.")
    assert wait_for(lambda: len(p.procs) == 2)
    assert p.procs[0].cmd == ["say", "-v", "Samantha", "-r", "200", "--", "Hello there."]
    assert p.procs[1].cmd[-1] == "Second one."
    s.close()


def test_routes_to_blackhole_and_mirrors():
    p = FakePopen()
    s = speaker(p, output_device="BlackHole 2ch", also_play_locally=True)
    s.say("Hi.")
    assert wait_for(lambda: len(p.procs) == 2)
    cmds = [x.cmd for x in p.procs]
    assert ["say", "-r", "190", "-a", "BlackHole 2ch", "--", "Hi."] in cmds
    assert ["say", "-r", "190", "--", "Hi."] in cmds
    s.close()


def test_missing_device_falls_back_and_status():
    p = FakePopen()
    s = SaySpeaker(AudioConfig(output_device="BlackHole 2ch"), popen=p, list_devices=lambda: DEVICES[:1])
    st = s.status()
    assert not st["ok"] and "brew install blackhole-2ch" in st["detail"]
    s.say("Hi.")
    assert wait_for(lambda: len(p.procs) == 1)
    assert "-a" not in p.procs[0].cmd
    s.close()
    ok = speaker(FakePopen(), output_device="BlackHole 2ch")
    assert ok.status()["ok"] and ok.status()["device"] == "BlackHole 2ch"
    ok.close()


def test_queue_interrupt_and_repeat():
    p = FakePopen(hold=True)
    events = []
    s = speaker(p)
    s.on_event = events.append
    s.say("One. Two. Three.")
    assert wait_for(lambda: len(p.procs) == 1)
    assert s.is_speaking()
    s.stop()
    assert p.procs[0].terminated
    assert wait_for(lambda: not s.is_speaking())
    time.sleep(0.1)
    assert len(p.procs) == 1  # queue cleared: Two/Three never spoken
    assert any(e["state"] == "stopped" for e in events)
    # repeat replays everything said since the last interrupting say()
    p.hold = False
    s.repeat_last()
    assert wait_for(lambda: [x.cmd[-1] for x in p.procs[1:]] == ["One.", "Two.", "Three."])
    assert wait_for(lambda: any(e["state"] == "end" for e in events))
    s.say("Fresh.", interrupt=True)
    assert wait_for(lambda: p.procs[-1].cmd[-1] == "Fresh.")
    s.repeat_last()
    assert wait_for(lambda: p.procs[-1].cmd[-1] == "Fresh." and len(p.procs) >= 6)
    s.close()


def test_markdown_and_empty_not_spoken():
    p = FakePopen()
    s = speaker(p)
    s.say("   ")
    s.say("**Bold** move.")
    assert wait_for(lambda: len(p.procs) == 1)
    assert p.procs[0].cmd[-1] == "Bold move."
    s.close()


def test_null_and_make_speaker():
    cfg = SurfTypeConfig()
    cfg.audio.backend = "none"
    sp = make_speaker(cfg)
    assert isinstance(sp, NullSpeaker)
    sp.say("x")
    assert sp.status()["ok"] and not sp.is_speaking()
    cfg.audio.backend = "bogus"
    with pytest.raises(ValueError):
        make_speaker(cfg)


def test_earcons():
    calls = []
    e = Earcons(enabled=True, tap_ack=False, popen=lambda cmd, **kw: calls.append(cmd))
    e.play("tap")
    assert calls == []
    e.play("submit")
    assert calls[0][0] == "afplay" and calls[0][1].endswith("Pop.aiff")
    Earcons(enabled=False, popen=lambda *a, **k: calls.append(a)).play("error")
    assert len(calls) == 1
    Earcons(tap_ack=True, popen=lambda cmd, **k: calls.append(cmd)).play("tap")
    assert len(calls) == 2


def test_real_say_renders_to_file_without_playing(tmp_path: Path):
    """Proves the voice/rate flags and `--` separator work with the real `say` (no audio is played)."""
    import shutil

    if not shutil.which("say"):
        pytest.skip("say not available")
    out = tmp_path / "out.aiff"
    s = SaySpeaker(AudioConfig(rate_wpm=220), popen=lambda c, **kw: None, list_devices=lambda: [])
    cmd = s.build_command("-dash start. Testing speech.", None)
    cmd = cmd[:-2] + ["-o", str(out), *cmd[-2:]]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    s.close()
    assert r.returncode == 0, r.stderr
    assert out.stat().st_size > 1000
