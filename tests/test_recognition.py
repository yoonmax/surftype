"""Synthetic regression tests. The only real-image fixture tests wiring, not typing accuracy."""

import json
import math
import string
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from conftest import write_video
from surftype.app.runtime import Pipeline
from surftype.camera import VideoFileSource
from surftype.controls import GestureRecognizer
from surftype.core.layout import KEY_FINGER, home_pos, key_pos
from surftype.core.types import (
    CalibrationState,
    ControlAction,
    Finger,
    Handedness,
    KeyCandidates,
    TapEvent,
)
from surftype.decoding import Lexicon, make_decoder
from surftype.recognition import make_engine
from surftype.recognition.geometry import compute_geometry
from surftype.recognition.key_mapper import KeyMapper
from surftype.recognition.tap_detector import Candidate, HandTapDetector
from surftype.sim import simulate_gestures, simulate_script, simulate_typing
from surftype.sim.camera import camera_rotation
from surftype.tracking import OneEuroFilter
from surftype.tracking.mediapipe_tracker import MediaPipeTracker


def ideal(text, view="egocentric"):
    return simulate_typing(text, view=view, noise="none", seed=3, aim_noise=0, drift=0, head_motion=0, wpm=22)


@pytest.mark.parametrize("view", ["facing", "egocentric"])
def test_calibrated_geometry_and_two_hand_typing(cfg, view):
    sim = ideal("hello world", view)
    engine = make_engine(cfg)
    for hand in sim.handframes[0].hands.values():
        geom = compute_geometry(hand, sim.handframes[0].frame_size)
        assert geom.n @ camera_rotation(view)[:, 2] > 0.9
        assert abs(geom.xhat @ geom.yhat) < 1e-6
    events = [item for hf in sim.handframes for item in engine.process(hf)]
    assert all(isinstance(item, KeyCandidates) for item in events)
    assert "".join(" " if e.best == "space" else e.best for e in events) == sim.text
    assert all(e.tap.t_detected >= e.tap.t and 0 <= e.tap.confidence <= 1 for e in events)
    state = engine.debug_state()
    json.dumps(state, allow_nan=False)
    assert set(string.ascii_lowercase) <= {k["key"] for k in state["keyboard"]}
    assert state["calibration_progress"] == {"left": 1, "right": 1}


def test_manual_calibration_and_tracking_gaps(cfg):
    cfg.recognition.auto_recalibrate = False
    engine = make_engine(cfg)
    frames = ideal("").handframes
    for frame in frames:
        assert engine.process(frame) == []
    assert engine.calibration_state() == CalibrationState.UNCALIBRATED
    engine.start_calibration()
    for i, frame in enumerate(frames):
        hf = replace(frame, t=frame.t + 5)
        if i % 12 == 0:
            hf.hands = {k: replace(o, tracked=False) for k, o in frame.hands.items()}
        assert engine.process(hf) == []
    assert engine.calibration_state() == CalibrationState.COLLECTING
    for i, frame in enumerate(frames, 1):
        assert engine.process(replace(frame, t=hf.t + i / 30)) == []
    assert engine.calibration_state() == CalibrationState.CALIBRATED
    engine.reset()
    assert not engine.debug_state()["keyboard"]


def test_invalid_hands_cannot_calibrate_or_submit(cfg):
    engine = make_engine(cfg)
    for frame in ideal("").handframes:
        for o in frame.hands.values():
            o.world[:] = 0
        assert engine.process(frame) == []
    assert engine.calibration_state() == CalibrationState.COLLECTING


def test_mapper_covers_all_letters_and_thumbs(cfg):
    mapper = KeyMapper(cfg.recognition)
    for key in string.ascii_lowercase:
        h, f = KEY_FINGER[key]
        aim = tuple(np.subtract(key_pos(key), home_pos(h, f)))
        kc = mapper.map(TapEvent(1, 1.1, h, f, aim, 1))
        assert kc.best == key
        assert sum(math.exp(p) for _, p in kc.candidates) == pytest.approx(1, abs=1e-3)
    for hand in Handedness:
        kc = mapper.map(TapEvent(1, 1.1, hand, Finger.THUMB, (0, 0), 1))
        assert kc.candidates == [("space", 0.0)]


def test_coupling_rejects_weak_neighbour_and_whole_hand(cfg):
    det = HandTapDetector(cfg.recognition)

    def candidate(f, depth):
        return Candidate(f, 1, 1.1, depth, 1, 0.1, (0, 0, 0), 0)

    det.pending = [candidate(1, 0.2), candidate(2, 0.1)]
    assert not det._resolve(1.12)
    assert [c.finger for c in det._resolve(1.2)] == [1]
    det.reset()
    det.pending = [candidate(f, 0.2) for f in range(1, 5)]
    assert not det._resolve(1.2)
    det.pending = [candidate(1, 0.2)]
    det.update(1, 2, np.zeros((3, 5)))
    assert not det.pending


def test_fists_trigger_controls_without_typing(cfg):
    sim = simulate_gestures(
        [("fist", "both", 1.35), ("rest", 0.8), ("fist", "right", 0.7), ("rest", 0.6), ("fist", "left", 2.0)],
        noise="none",
    )
    e = make_engine(cfg)
    events = [o for hf in sim.handframes for o in e.process(hf)]
    assert [o.action for o in events] == [ControlAction.SUBMIT, ControlAction.BACKSPACE, ControlAction.CLEAR]


def test_submit_requires_continuous_hold_and_reopening(cfg):
    gestures = GestureRecognizer(cfg.gestures)
    left, right = Handedness.LEFT, Handedness.RIGHT
    now = 0

    def hold(a, b, n):
        nonlocal now
        out = []
        for _ in range(n):
            now += 0.05
            out.extend(ev.action for ev in gestures.update(now, {left: a, right: b}))
        return out

    assert hold(0.7, 0.7, 6) == []
    now += 2
    assert hold(0.7, 0.7, 4) == []
    assert hold(0.7, 0.7, 30) == [ControlAction.SUBMIT]
    assert not hold(None, 0.7, 30) and not hold(0.7, 0.7, 30)
    assert not hold(1.6, 1.6, 10)
    assert hold(0.7, 0.7, 30) == [ControlAction.SUBMIT]


def test_video_tracker_filters_engine_decoder_session(cfg, tmp_path):
    # The video drives the real file source and MediaPipe wrapper. Only the neural
    # network output is scripted, using synthetic normalized and metric landmarks.
    sim = ideal("fff jjj")
    frames = iter(sim.handframes)
    cfg.tracking.view = "egocentric"
    cfg.audio.backend = "none"
    cfg.audio.earcons = False

    def points(arr):
        return [SimpleNamespace(x=x, y=y, z=z) for x, y, z in arr]

    def detect(image, ts):
        hands = list(next(frames).hands.values())
        return SimpleNamespace(
            hand_landmarks=[points(o.image) for o in hands],
            hand_world_landmarks=[points(o.world) for o in hands],
            handedness=[[SimpleNamespace(category_name=o.handedness.value, score=o.score)] for o in hands],
        )

    tracker = MediaPipeTracker(cfg, landmarker=SimpleNamespace(detect_for_video=detect))
    video = write_video(tmp_path / "sim.mp4", n=len(sim.handframes), size=(320, 180))
    decoder = make_decoder(cfg, Lexicon.from_words(["fff", "jjj"]))
    pipe = Pipeline(
        cfg,
        source=VideoFileSource(video, realtime=False, dedup_threshold=0),
        tracker=tracker,
        decoder=decoder,
    )
    taps, questions = [], []
    pipe.bus.subscribe("tap", lambda _, p: taps.append(p))
    pipe.bus.subscribe("question", lambda _, p: questions.append(p))
    pipe.start()
    try:
        assert pipe.wait_finished(10)
        stats = pipe.snapshot()
        assert not stats["errors"] and not stats["warnings"]
        assert stats["frames_processed"] == len(sim.handframes)
        assert stats["text"]["raw"] == sim.text and len(taps) == len(sim.taps)
        assert not questions
        assert stats["tap_latency_ms"]["p50"] > 0 and stats["engine_debug"]["keyboard"]
        pipe.stop_recognition()
        assert pipe.snapshot()["calibration_state"] == "uncalibrated"
    finally:
        pipe.stop()


def test_real_model_replay_into_default_engine_and_session(
    cfg, real_model_cfg, hand_image, tmp_path, monkeypatch
):
    monkeypatch.setenv("SURFTYPE_HAND_MODEL", str(real_model_cfg.models_dir / "hand_landmarker.task"))
    path = tmp_path / "fixture.mp4"
    h, w = hand_image.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for _ in range(48):
        writer.write(hand_image)
    writer.release()
    cfg.camera.source, cfg.camera.file_path = "file", str(path)
    cfg.camera.file_realtime, cfg.camera.dedup_threshold = False, 0
    cfg.audio.backend, cfg.audio.earcons = "none", False
    cfg.decoder.lexicon_size = 500
    pipe = Pipeline(cfg)
    pipe.start()
    try:
        assert pipe.wait_finished(15)
        snap = pipe.snapshot()
        assert all(snap["components"].values()) and not snap["warnings"]
        assert snap["frames_processed"] == 48 and not snap["errors"]
        assert snap["tracking_state"] in ("tracking", "degraded")
        assert not snap["text"]["raw"] and not snap["history"]
    finally:
        pipe.stop()


@pytest.mark.parametrize("noise", ["low", "high"])
def test_filtered_stationary_hands_do_not_type(cfg, noise):
    sim = simulate_script([("rest", 20)], noise=noise, seed=0)
    engine = make_engine(cfg)
    filters = {h: (OneEuroFilter(scale=1280), OneEuroFilter(scale=1000)) for h in Handedness}
    for hf in sim.handframes:
        for h, o in hf.hands.items():
            if o.tracked:
                image, world = filters[h]
                o.raw_world = o.world
                o.image, o.world = image(o.image, hf.t), world(o.world, hf.t)
        assert engine.process(hf) == []
    assert (engine.calibration_state() is CalibrationState.CALIBRATED) == (noise == "low")
    if noise == "high":
        assert any(h["unreliable"] for h in engine.debug_state()["hands"].values())


def test_invalid_raw_world_cannot_calibrate(cfg):
    e = make_engine(cfg)
    for hf in ideal("").handframes:
        for o in hf.hands.values():
            o.raw_world = np.full_like(o.world, np.nan)
        assert e.process(hf) == []
    assert e.calibration_state() is CalibrationState.COLLECTING
