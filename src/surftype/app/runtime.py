"""Pipeline runtime: wires source -> tracker -> recognition -> session and implements AppController.

Threads: the source's own capture thread(s), one *processing* thread (this module) and a 2 Hz
*stats* thread. Components other engineers own are built lazily from their package factories and
may be injected (tests, tools). A missing/failing optional component degrades the pipeline
(logged, published on ``log`` and reported in ``snapshot()['warnings']``) instead of crashing it.
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import threading
import time
from collections import deque
from enum import Enum
from typing import Any

import cv2
import numpy as np

from ..core.config import CameraConfig, SurfTypeConfig
from ..core.events import EventBus
from ..core.interfaces import FrameSource, HandTracker, RecognitionEngine, Session
from ..core.types import (
    CalibrationState,
    ControlAction,
    ControlEvent,
    Frame,
    HandFrame,
    KeyCandidates,
    TextState,
    TrackingState,
)
from ..training.recorder import Recorder

log = logging.getLogger(__name__)

STATS_PERIOD_S = 0.5


def to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses, enums, numpy values and tuples to JSON-safe types."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {str(to_jsonable(k)): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, deque)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _percentiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None}
    return {
        "p50": round(float(np.percentile(values, 50)), 2),
        "p95": round(float(np.percentile(values, 95)), 2),
    }


_SOURCE_PARAM_ALIASES = {
    "file": "file_path",
    "path": "file_path",
    "index": "webcam_index",
    "app": "screen_app",
    "title": "screen_window_title",
}


class Pipeline:
    """Implements :class:`surftype.core.interfaces.AppController`."""

    def __init__(
        self,
        cfg: SurfTypeConfig,
        bus: EventBus | None = None,
        *,
        source: FrameSource | None = None,
        tracker: HandTracker | None = None,
        engine: RecognitionEngine | None = None,
        session: Session | None = None,
        decoder: Any | None = None,
        llm: Any | None = None,
        speaker: Any | None = None,
        with_recognition: bool = True,
    ) -> None:
        self.cfg = cfg
        self._bus = bus or EventBus()
        self._source = source
        self._tracker = tracker
        self._engine = engine
        self._session = session
        self._decoder, self._llm, self._speaker = decoder, llm, speaker
        self._with_recognition = with_recognition

        self._stop = threading.Event()
        self._proc_thread: threading.Thread | None = None
        self._stats_thread: threading.Thread | None = None
        self._started = False
        self._source_lock = threading.RLock()
        self._engine_lock = threading.RLock()
        self._session_lock = threading.RLock()
        self._recognition_active = True
        self._generation = 0
        self._calibration = CalibrationState.UNCALIBRATED
        self._warnings: list[str] = []
        self._services: dict[str, dict] = {}

        self._latest_frame: Frame | None = None
        self._preview_lock = threading.Lock()
        self._preview: tuple[bytes, dict[str, Any]] | None = None
        self._preview_seq = -1
        self._preview_t = 0.0

        self._recorder: Recorder | None = None
        self._rec_lock = threading.Lock()

        self._latency_ms: deque[float] = deque(maxlen=300)
        self._tap_ms: deque[float] = deque(maxlen=300)
        self._proc_ms: deque[float] = deque(maxlen=300)
        self._proc_times: deque[float] = deque()
        self._frames_processed = 0
        self._errors = 0
        self._last_hf: HandFrame | None = None

    # ------------------------------------------------------------------ AppController
    @property
    def bus(self) -> EventBus:
        return self._bus

    @property
    def finished(self) -> bool:
        """True once a finite source (file replay) has been fully processed."""
        t = self._proc_thread
        src = self._source
        return self._started and (t is None or not t.is_alive()) and src is not None and src.finished

    def wait_finished(self, timeout: float | None = None) -> bool:
        t = self._proc_thread
        if t is not None:
            t.join(timeout)
        return self.finished

    # ------------------------------------------------------------------ lifecycle
    def start(
        self, *, wait_for_activation: bool = False, record_prompt: str | None = None, record_video: bool = False
    ) -> None:
        if self._started:
            return
        self._build()
        assert self._source is not None
        self._recognition_active = not (wait_for_activation and self._source.is_live)
        if self._recognition_active:
            self._source.open()
        self._started = True
        self._stop.clear()
        if record_prompt is not None:
            # Arm before the first read. Fast replay otherwise loses its first calibration frames.
            self.start_recording(prompt=record_prompt, save_video=record_video)
        self._spawn_processing()
        self._stats_thread = threading.Thread(target=self._stats_loop, name="stats", daemon=True)
        self._stats_thread.start()

    def stop(self) -> None:
        if not self._started:
            return
        self._stop.set()
        self._recognition_active = False
        for t in (self._proc_thread, self._stats_thread):
            if t is not None and t is not threading.current_thread():
                t.join(timeout=3.0)
        with self._source_lock:
            self._invalidate_capture()
            if self._source is not None:
                self._source.close()
        if self._tracker is not None:
            self._tracker.close()
        with self._session_lock:
            if self._session is not None:
                try:
                    self._session.close()
                except Exception:  # noqa: BLE001
                    log.exception("session close failed")
        self._started = False

    def _spawn_processing(self) -> None:
        self._proc_thread = threading.Thread(target=self._process_loop, name="processing", daemon=True)
        self._proc_thread.start()

    # ------------------------------------------------------------------ construction
    def _warn(self, msg: str) -> None:
        log.warning(msg)
        self._warnings.append(msg)
        self._bus.publish("log", {"level": "warning", "msg": msg})

    def _factory(self, module: str, name: str, what: str) -> Any | None:
        try:
            return getattr(importlib.import_module(module), name)
        except (ImportError, AttributeError) as exc:
            log.info("%s unavailable (%s.%s: %s)", what, module, name, exc)
            return None

    def _build_component(self, current: Any, module: str, name: str, what: str) -> Any | None:
        if current is not None:
            return current
        factory = self._factory(module, name, what)
        if factory is None:
            self._warn(f"{what} unavailable (could not import {module}.{name})")
            return None
        try:
            return factory(self.cfg)
        except Exception as exc:  # noqa: BLE001
            self._warn(f"{what} failed to start: {type(exc).__name__}: {exc}")
            return None

    def _build(self) -> None:
        if self._source is None:
            from ..camera import make_source

            self._source = make_source(self.cfg)
        if self._tracker is None:
            from ..tracking import make_tracker

            self._tracker = make_tracker(self.cfg)
        if not self._with_recognition:
            self._engine = self._session = None
            return
        self._engine = self._build_component(self._engine, "surftype.recognition", "make_engine", "recognition engine")
        if self._session is None:
            self._decoder = self._build_component(self._decoder, "surftype.decoding", "make_decoder", "text decoder")
            self._llm = self._build_component(self._llm, "surftype.assistant", "make_llm", "assistant")
            self._speaker = self._build_component(self._speaker, "surftype.audio", "make_speaker", "speech output")
            if None in (self._decoder, self._llm, self._speaker):
                self._warn("session disabled: typed text will not be decoded or answered")
                return
            cls = self._factory("surftype.app.session", "SurfSession", "session")
            if cls is None:
                self._warn("session unavailable (could not import surftype.app.session.SurfSession)")
                return
            try:
                self._session = cls(self.cfg, self._bus, self._decoder, self._llm, self._speaker)
            except Exception as exc:  # noqa: BLE001
                self._warn(f"session failed to start: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ processing thread
    def _process_loop(self) -> None:
        last_cal_publish = None
        while not self._stop.is_set():
            with self._source_lock:
                source = self._source
                active, generation = self._recognition_active, self._generation
            if not active:
                self._stop.wait(0.05)
                continue
            if source is None:
                break
            try:
                frame = source.read(0.2)
            except Exception:  # noqa: BLE001
                log.exception("source read failed")
                self._stop.wait(0.2)
                continue
            try:
                with self._source_lock:
                    if generation != self._generation or self._stop.is_set():
                        continue  # An in-flight read from a stopped or replaced source.
                    if frame is None:
                        if source.finished:
                            self._bus.publish("log", {"level": "info", "msg": "source finished"})
                            break
                        continue
                    self._handle_frame(source, frame)
                    cal = self._calibration_state()
                    self._calibration = cal
                    if cal != last_cal_publish:
                        last_cal_publish = cal
                        self._bus.publish("calibration", cal)
            except Exception:  # noqa: BLE001
                self._errors += 1
                if self._errors <= 5 or self._errors % 100 == 0:
                    log.exception("frame processing failed (%d errors so far)", self._errors)

    def _handle_frame(self, source: FrameSource, frame: Frame) -> None:
        assert self._tracker is not None
        self._latest_frame = frame
        self._bus.publish("frame", frame)
        t0 = time.perf_counter()
        hf = self._tracker.process(frame)
        if not hf.t_processed:
            hf.t_processed = time.monotonic()
        self._last_hf = hf
        ref = frame.t_capture if source.is_live else frame.t_received
        self._latency_ms.append((hf.t_processed - ref) * 1000.0)
        self._bus.publish("hands", hf)

        with self._rec_lock:
            rec = self._recorder
        if rec is not None:
            rec.write_handframe(hf, frame.image if rec.save_video else None)

        if self._recognition_active and self._engine is not None:
            with self._engine_lock:
                outputs = self._engine.process(hf)
            for out in outputs:
                if isinstance(out, KeyCandidates):
                    self._tap_ms.append((out.tap.t_detected - out.tap.t) * 1000)
                    self._bus.publish("tap", out.tap)
                    self._bus.publish("keys", out)
                    with self._session_lock:
                        if self._session is not None:
                            self._session.handle_keys(out)
                elif isinstance(out, ControlEvent) and rec is None:
                    self._dispatch_control(out)
        done = time.perf_counter()
        self._proc_ms.append((done - t0) * 1000.0)
        self._frames_processed += 1
        now = time.monotonic()
        self._proc_times.append(now)
        while self._proc_times and now - self._proc_times[0] > 2.0:
            self._proc_times.popleft()

    def _calibration_state(self) -> CalibrationState:
        if self._engine is None:
            return CalibrationState.UNCALIBRATED
        with self._engine_lock:
            return self._engine.calibration_state()

    # ------------------------------------------------------------------ controls
    def _dispatch_control(self, ev: ControlEvent) -> None:
        self._bus.publish("control", ev)
        a = ev.action
        if a is ControlAction.CALIBRATE:
            self.calibrate()
        elif a is ControlAction.START_RECOGNITION:
            self.start_recognition()
        elif a is ControlAction.STOP_RECOGNITION:
            self.stop_recognition()
        else:
            with self._session_lock:
                if self._session is not None:
                    self._session.handle_control(ev)

    def start_recognition(self) -> None:
        with self._source_lock:
            if self._recognition_active:
                return
            if self._source is not None and self._source.is_live:
                self._source.open()
            self._recognition_active = True
        self._bus.publish("stats", self.stats_payload())

    def stop_recognition(self) -> None:
        with self._source_lock:
            self._recognition_active = False
            self._invalidate_capture()
            if self._source is not None and self._source.is_live:
                self._source.close()
        self._bus.publish("stats", self.stats_payload())

    def _invalidate_capture(self) -> None:
        self._generation += 1
        self.stop_recording()
        if self._tracker is not None and hasattr(self._tracker, "reset"):
            self._tracker.reset()
        self._reset_engine()
        self._latest_frame = self._last_hf = None
        with self._preview_lock:
            self._preview = None
            self._preview_seq = -1
        self._latency_ms.clear()
        self._tap_ms.clear()
        self._proc_ms.clear()
        self._proc_times.clear()

    def _reset_engine(self) -> None:
        with self._engine_lock:
            if self._engine is not None:
                self._engine.reset()
            self._calibration = CalibrationState.UNCALIBRATED

    def calibrate(self) -> None:
        """Start calibration. Calibration progresses on live frames, so it also (re)activates recognition."""
        self.start_recognition()
        if self._engine is None:
            self._warn("calibration requested but no recognition engine is available")
            return
        with self._engine_lock:
            self._engine.start_calibration()
            state = self._engine.calibration_state()
        self._calibration = state
        self._bus.publish("calibration", state)

    def command(self, action: ControlAction) -> None:
        self._dispatch_control(ControlEvent(ControlAction(action), time.monotonic(), "ui"))

    # ------------------------------------------------------------------ source switching
    def set_source(self, kind: str, **params: object) -> None:
        """Switch the frame source at runtime (``file``/``webcam``/``screen`` + CameraConfig params)."""
        from ..camera import make_source

        updates: dict[str, Any] = {"source": kind}
        valid = {f.name for f in dataclasses.fields(CameraConfig)}
        for k, v in params.items():
            name = _SOURCE_PARAM_ALIASES.get(k, k)
            if name not in valid:
                raise ValueError(f"unknown source parameter {k!r}")
            updates[name] = v
        cam = dataclasses.replace(self.cfg.camera, **updates)
        new_cfg = dataclasses.replace(self.cfg, camera=cam)
        new_source = make_source(new_cfg)
        with self._source_lock:
            if self._recognition_active or not new_source.is_live:
                new_source.open()
            self._invalidate_capture()
            old, self._source = self._source, new_source
            self.cfg.camera = cam
        if old is not None:
            old.close()
        if self._started and (self._proc_thread is None or not self._proc_thread.is_alive()):
            self._spawn_processing()

    # ------------------------------------------------------------------ recording
    def start_recording(self, prompt: str = "", save_video: bool = False) -> str:
        with self._source_lock, self._rec_lock:
            if not self._recognition_active:
                raise RuntimeError("Start capture before recording")
            if self._recorder is not None and self._recorder.active:
                raise RuntimeError("a recording is already running")
            src = self._source
            fps = src.stats().unique_fps if src is not None else 0.0
            rec = Recorder(
                self.cfg.recordings_dir,
                source_id=src.source_id if src is not None else "",
                prompt=prompt,
                config=self.cfg,
                save_video=save_video,
                video_fps=fps or self.cfg.camera.target_fps,
            )
            path = rec.start()
            self._recorder = rec
        if prompt:
            rec.add_label({"type": "prompt", "text": prompt, "t": time.monotonic()})
        return str(path)

    def stop_recording(self) -> str | None:
        with self._rec_lock:
            rec, self._recorder = self._recorder, None
        if rec is None:
            return None
        path = rec.stop()
        return str(path) if path else None

    def add_label(self, label: dict) -> None:
        with self._rec_lock:
            rec = self._recorder
        if rec is not None:
            rec.add_label(label)

    def recording_status(self) -> dict[str, Any]:
        with self._rec_lock:
            rec = self._recorder
        return rec.status() if rec is not None else {"active": False}

    # ------------------------------------------------------------------ preview / snapshot
    def latest_preview(self) -> tuple[bytes, dict] | None:
        with self._preview_lock:
            frame = self._latest_frame
            if frame is None or not self._recognition_active:
                return None
            now = time.monotonic()
            min_dt = 1.0 / max(self.cfg.ui.preview_fps, 1e-3)
            if self._preview is not None and (frame.seq == self._preview_seq or now - self._preview_t < min_dt):
                return self._preview
            img = frame.image
            h, w = img.shape[:2]
            pw = self.cfg.ui.preview_width
            if pw and w > pw:
                img = cv2.resize(img, (pw, max(1, round(h * pw / w))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ok:
                return self._preview
            meta = {"seq": frame.seq, "t": frame.t_capture, "w": img.shape[1], "h": img.shape[0]}
            self._preview = (buf.tobytes(), meta)
            self._preview_seq, self._preview_t = frame.seq, now
            return self._preview

    def tracking_state(self) -> TrackingState:
        return self._tracker.tracking_state() if self._tracker is not None else TrackingState.NO_HANDS

    def _text_state(self) -> TextState:
        with self._session_lock:
            if self._session is not None:
                return self._session.text_state()
        return TextState(raw="", corrected="", pending_word_taps=0)

    def _history(self) -> list[dict]:
        with self._session_lock:
            return list(self._session.history()) if self._session is not None else []

    def processing_fps(self) -> float:
        times = list(self._proc_times)
        if len(times) < 2:
            return 0.0
        return (len(times) - 1) / max(time.monotonic() - times[0], times[-1] - times[0], 1e-6)

    def stats_payload(self) -> dict[str, Any]:
        src = self._source
        sstats = src.stats() if src is not None else None
        with self._engine_lock:
            debug = self._engine.debug_state() if self._engine and self._recognition_active else {}
        return {
            "t": time.monotonic(),
            "unique_fps": round(sstats.unique_fps, 2) if sstats else 0.0,
            "processing_fps": round(self.processing_fps(), 2),
            "latency_ms": _percentiles(list(self._latency_ms)),  # capture -> landmarks
            "engine_debug": debug,
            "tap_latency_ms": _percentiles(list(self._tap_ms)),
            "processing_ms": _percentiles(list(self._proc_ms)),
            "frames_processed": self._frames_processed,
            "errors": self._errors,
            "tracking_state": self.tracking_state().value,
            "calibration_state": self._calibration.value,
            "recognition_active": self._recognition_active,
            "source": to_jsonable(sstats),
            **self._services,
            "recording": self.recording_status(),
            "finished": self.finished,
        }

    def snapshot(self) -> dict:
        cfg = self.cfg
        return to_jsonable(
            {
                "config": {
                    "source": cfg.camera.source,
                    "view": cfg.tracking.view,
                    "mirror": cfg.camera.mirror,
                    "rotate": cfg.camera.rotate,
                    "target_fps": cfg.camera.target_fps,
                    "detector": cfg.recognition.detector,
                    "audio_backend": cfg.audio.backend,
                    "assistant_model": cfg.assistant.model,
                    "gestures_enabled": cfg.gestures.enabled,
                    "preview_fps": cfg.ui.preview_fps,
                    "preview_width": cfg.ui.preview_width,
                },
                "running": self._started and not self._stop.is_set(),
                "components": {
                    "engine": self._engine is not None,
                    "session": self._session is not None,
                    "tracker": self._tracker is not None,
                },
                "warnings": list(self._warnings),
                "text": self._text_state(),
                "history": self._history(),
                **self.stats_payload(),
            }
        )

    # ------------------------------------------------------------------ stats thread
    def _stats_loop(self) -> None:
        next_check = 0.0
        while not self._stop.wait(STATS_PERIOD_S):
            try:
                if time.monotonic() >= next_check:
                    next_check = time.monotonic() + 5
                    services = {}
                    if hasattr(self._llm, "available"):
                        ok, detail = self._llm.available()
                        services["assistant"] = {"ok": ok, "model": self.cfg.assistant.model, "detail": detail}
                    if hasattr(self._speaker, "status"):
                        services["audio"] = self._speaker.status()
                    self._services = services
                self._bus.publish("stats", self.stats_payload())
            except Exception:  # noqa: BLE001
                log.exception("stats publish failed")
