from __future__ import annotations

import json
import time

import cv2
import numpy as np
import pytest

from conftest import FakeEngine, FakeSession, FakeTracker
from surftype.app.runtime import Pipeline, to_jsonable
from surftype.camera import VideoFileSource
from surftype.core.events import EventBus
from surftype.core.serialization import load_recording
from surftype.core.types import CalibrationState, ControlAction, KeyCandidates, TextState


def file_pipeline(cfg, video, *, realtime=False, **kw):
    kw.setdefault("tracker", FakeTracker())
    src = VideoFileSource(video, realtime=realtime)
    return Pipeline(cfg, source=src, **kw)


def collect(bus: EventBus):
    seen: dict[str, list] = {}
    bus.subscribe("*", lambda topic, payload: seen.setdefault(topic, []).append(payload))
    return seen


def test_end_to_end_replay_with_fakes(cfg, synth_video):
    engine, session = FakeEngine(), FakeSession()
    p = file_pipeline(cfg, synth_video, engine=engine, session=session)
    seen = collect(p.bus)
    p.start()
    assert p.wait_finished(10)
    p.stop()

    assert len(seen["hands"]) == 30 and len(seen["frame"]) == 30
    assert engine.processed == list(range(1, 31))  # replay: every frame, in order
    keys = [kc for kc in seen["keys"] if isinstance(kc, KeyCandidates)]
    assert len(keys) == 6 and len(seen["tap"]) == 6
    assert len(session.keys) == 6
    assert [c.action for c in session.controls] == [ControlAction.SUBMIT]
    assert [c.action for c in seen["control"]] == [ControlAction.SUBMIT]
    assert seen["calibration"][0] is CalibrationState.UNCALIBRATED
    assert session.closed and p._tracker.closed


def test_stats_are_published_and_complete(cfg, synth_video):
    p = file_pipeline(cfg, synth_video, realtime=True, engine=FakeEngine(), session=FakeSession())
    seen = collect(p.bus)
    p.start()
    p.wait_finished(10)
    time.sleep(0.6)
    p.stop()
    assert seen.get("stats"), "stats thread must publish at ~2 Hz"
    s = seen["stats"][-1]
    for key in ("unique_fps", "processing_fps", "latency_ms", "tracking_state", "calibration_state", "source", "recording"):
        assert key in s
    assert s["latency_ms"]["p50"] is not None and s["latency_ms"]["p95"] >= s["latency_ms"]["p50"]
    assert s["source"]["source_id"] == "file:synth.mp4" and s["frames_processed"] == 30
    json.dumps(s)


def test_commands_route_like_gestures(cfg, synth_video):
    engine, session = FakeEngine(), FakeSession()
    p = file_pipeline(cfg, synth_video, realtime=True, engine=engine, session=session)
    seen = collect(p.bus)
    p.start()
    p.command(ControlAction.CLEAR)
    p.command(ControlAction.REPEAT_RESPONSE)
    ui = [c for c in session.controls if c.source == "ui"]
    assert [c.action for c in ui] == [ControlAction.CLEAR, ControlAction.REPEAT_RESPONSE]
    # CALIBRATE is handled by the pipeline itself
    p.command(ControlAction.CALIBRATE)
    assert engine.calibrations == 1
    assert ControlAction.CALIBRATE not in [c.action for c in session.controls]
    assert seen["calibration"][-1] in (CalibrationState.COLLECTING, CalibrationState.UNCALIBRATED)
    # STOP/START recognition toggles engine processing
    p.command(ControlAction.STOP_RECOGNITION)
    n = len(engine.processed)
    time.sleep(0.3)
    assert len(engine.processed) == n
    p.command(ControlAction.START_RECOGNITION)
    p.wait_finished(10)
    p.stop()
    assert len(engine.processed) > n
    assert ControlAction.START_RECOGNITION not in [c.action for c in session.controls]


def test_recording_roundtrip(cfg, synth_video):
    p = file_pipeline(cfg, synth_video, realtime=True, engine=FakeEngine(), session=FakeSession())
    p.start()
    path = p.start_recording(prompt="Hello World!", save_video=True)
    assert "hello-world" in path
    with pytest.raises(RuntimeError):
        p.start_recording()
    time.sleep(0.2)
    p.add_label({"type": "key", "key": "a", "t": 12.5})
    assert p.recording_status()["active"]
    p.wait_finished(10)
    out = p.stop_recording()
    p.stop()
    assert out == path and p.stop_recording() is None

    rec = load_recording(path)
    assert rec.meta["version"] == 1 and rec.meta["prompt"] == "Hello World!"
    assert rec.meta["source_id"] == "file:synth.mp4" and rec.meta["frame_size"] == [160, 120]
    assert rec.meta["n_handframes"] == len(rec.handframes) > 5
    assert [h.seq for h in rec.handframes] == sorted({h.seq for h in rec.handframes})
    kinds = [lab["type"] for lab in rec.labels]
    assert kinds == ["prompt", "key"] and rec.labels[1]["t"] == 12.5
    cap = cv2.VideoCapture(f"{path}/video.mp4")
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 5
    cap.release()


def test_labels_without_recording_are_ignored(cfg, synth_video):
    p = file_pipeline(cfg, synth_video)
    p.add_label({"type": "key", "key": "a"})  # must not raise
    assert p.stop_recording() is None


def test_preview_jpeg_is_downscaled_and_rate_limited(cfg, synth_video):
    cfg.ui.preview_width = 80
    cfg.ui.preview_fps = 1000
    p = file_pipeline(cfg, synth_video, realtime=True, with_recognition=False)
    assert p.latest_preview() is None
    p.start()
    deadline = time.monotonic() + 5
    prev = None
    while prev is None and time.monotonic() < deadline:
        prev = p.latest_preview()
        time.sleep(0.01)
    assert prev is not None
    jpg, meta = prev
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 80 and meta["w"] == 80 and meta["h"] == img.shape[0] and "seq" in meta
    p.wait_finished(10)
    p.stop()

    cfg.ui.preview_fps = 0.5  # at most one encode per 2 s
    again = p.latest_preview()
    assert p.latest_preview() is again  # cached object


def test_snapshot_is_json_serialisable(cfg, synth_video):
    p = file_pipeline(cfg, synth_video, engine=FakeEngine(), session=FakeSession())
    p.start()
    p.wait_finished(10)
    snap = p.snapshot()
    p.stop()
    json.dumps(snap)
    assert snap["text"]["raw"] == "jjjjjj" and snap["history"][0]["answer"] == "a"
    assert snap["config"]["source"] == "webcam" and snap["components"] == {"engine": True, "session": True, "tracker": True}
    assert snap["source"]["source_id"] == "file:synth.mp4" and snap["finished"] is True


def test_degrades_gracefully_when_components_are_missing(cfg, synth_video, monkeypatch):
    monkeypatch.setattr(Pipeline, "_factory", lambda self, module, name, what: None)
    p = file_pipeline(cfg, synth_video)
    seen = collect(p.bus)
    p.start()
    assert p.wait_finished(10)
    snap = p.snapshot()
    p.stop()
    assert len(seen["hands"]) == 30 and "keys" not in seen
    assert snap["components"]["engine"] is False and snap["components"]["session"] is False
    assert any("recognition engine unavailable" in w for w in snap["warnings"])
    assert snap["text"]["corrected"] == ""
    assert any(e["level"] == "warning" for e in seen["log"])


def test_failing_factory_does_not_crash(cfg, synth_video, monkeypatch):
    def boom(_cfg):
        raise RuntimeError("model file missing")

    monkeypatch.setattr(Pipeline, "_factory", lambda self, module, name, what: boom)
    p = file_pipeline(cfg, synth_video)
    p.start()
    assert p.wait_finished(10)
    assert any("model file missing" in w for w in p.snapshot()["warnings"])
    p.stop()


def test_factories_are_used_when_nothing_injected(cfg, synth_video, monkeypatch):
    built = {}

    def fake_factory(self, module, name, what):
        def make(*args):
            built[name] = args
            return {
                "make_engine": FakeEngine,
                "make_decoder": lambda c: object(),
                "make_llm": lambda c: object(),
                "make_speaker": lambda c: object(),
                "SurfSession": lambda c, bus, d, llm, s: FakeSession(),
            }[name](*args) if name != "make_engine" else FakeEngine()

        return make

    monkeypatch.setattr(Pipeline, "_factory", fake_factory)
    p = file_pipeline(cfg, synth_video)
    p.start()
    p.wait_finished(10)
    p.stop()
    assert set(built) == {"make_engine", "make_decoder", "make_llm", "make_speaker", "SurfSession"}
    assert built["SurfSession"][1] is p.bus and built["SurfSession"][0] is cfg


def test_processing_errors_do_not_kill_the_loop(cfg, synth_video):
    class Flaky(FakeTracker):
        def process(self, frame):
            if frame.seq == 2:
                raise RuntimeError("boom")
            return super().process(frame)

    p = file_pipeline(cfg, synth_video, tracker=Flaky(), with_recognition=False)
    seen = collect(p.bus)
    p.start()
    p.wait_finished(10)
    p.stop()
    assert len(seen["hands"]) == 29 and p.stats_payload()["errors"] == 1


def test_set_source_switches_to_file_replay(cfg, synth_video):
    class Idle:
        source_id = "idle"
        is_live = True
        finished = False

        def open(self):
            pass

        def read(self, timeout=1.0):
            time.sleep(min(timeout, 0.05))

        def close(self):
            self.closed = True

        def stats(self):
            from surftype.core.types import SourceStats

            return SourceStats("idle", True, 0, 0, 0, 0, None, None)

    idle = Idle()
    p = Pipeline(cfg, source=idle, tracker=FakeTracker(), with_recognition=False)
    seen = collect(p.bus)
    p.start()
    p.set_source("file", file=str(synth_video), file_realtime=False)
    assert p.wait_finished(10) or len(seen.get("hands", [])) == 30
    deadline = time.monotonic() + 5
    while len(seen.get("hands", [])) < 30 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert len(seen["hands"]) == 30 and idle.closed
    assert cfg.camera.source == "file"
    with pytest.raises(ValueError):
        p.set_source("file", bogus=1)
    p.stop()


def test_to_jsonable_handles_core_types():
    ts = TextState(raw="a", corrected="b", pending_word_taps=1)
    out = to_jsonable({"t": ts, "a": np.float32(1.5), "arr": np.zeros(2), "tup": (1, 2), "e": ControlAction.SUBMIT})
    assert out == {"t": {**out["t"]}, "a": 1.5, "arr": [0.0, 0.0], "tup": [1, 2], "e": "submit"}
    json.dumps(out)
