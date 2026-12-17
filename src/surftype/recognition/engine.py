"""Rule-based RecognitionEngine: calibration, drift baseline, tap detection, key mapping, gestures."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..controls.gestures import GestureRecognizer
from ..core.config import SurfTypeConfig
from ..core.layout import KEY_FINGER, home_pos, key_pos
from ..core.types import (
    CalibrationState,
    ControlEvent,
    Finger,
    Handedness,
    HandFrame,
    KeyCandidates,
    TapEvent,
)
from .calibration import Calibrator, HandCalibration, StillnessTracker
from .geometry import TIPS, HandGeometry, compute_geometry, finger_heights
from .key_mapper import KeyMapper
from .personal import PersonalKeyModel
from .tap_detector import Candidate, HandTapDetector

AIM_LEAD_S = 0.095
HANDS = (Handedness.LEFT, Handedness.RIGHT)


@dataclass(slots=True)
class _Entry:
    idx: int
    t: float
    A: np.ndarray
    B: np.ndarray
    xhat: np.ndarray
    yhat: np.ndarray
    pw_img: float
    tips_px: np.ndarray
    h3: np.ndarray
    nv: np.ndarray


class _HandState:
    def __init__(self, hand: Handedness, cfg: SurfTypeConfig, detector: HandTapDetector) -> None:
        self.hand = hand
        self.cfg = cfg
        self.det = detector
        self.reanchor = StillnessTracker(cfg.recognition.calibration_still_speed)
        self.reset()

    def reset(self) -> None:
        self.calib: HandCalibration | None = None
        self.n_sign = 1.0
        self.B: np.ndarray | None = None
        self.n_ref: np.ndarray | None = None
        self.hist: deque[_Entry] = deque(maxlen=40)
        self.last_t: float | None = None
        self.last_A: np.ndarray | None = None
        self.det.reset()
        self.reanchor.reset()
        self.lengths: deque[np.ndarray] = deque(maxlen=20)
        self.jitter = 0.0

    def reliable(self, world: np.ndarray, width: float) -> bool:
        # Finger bones do not stretch. Large changes across multiple distal
        # links mean the depth estimates cannot reliably discriminate a press.
        self.lengths.append(np.linalg.norm(world[TIPS] - world[TIPS - 1], axis=1))
        if len(self.lengths) >= 10:
            self.jitter = float(np.median(np.std(self.lengths, axis=0))) / width
        return self.jitter <= self.cfg.recognition.max_bone_jitter


class RuleBasedEngine:
    def __init__(
        self,
        cfg: SurfTypeConfig,
        personal: PersonalKeyModel | None = None,
        *,
        detector_factory: Callable[[Handedness], HandTapDetector] | None = None,
    ) -> None:
        self.cfg = cfg
        self.rc = cfg.recognition
        if personal is None and self.rc.personal_key_model_path:
            personal = PersonalKeyModel.load(self.rc.personal_key_model_path)
        self.mapper = KeyMapper(self.rc, personal)
        self.gestures = GestureRecognizer(cfg.gestures)
        self.calibrator = Calibrator(self.rc)
        self.hands = {
            h: _HandState(h, cfg, detector_factory(h) if detector_factory else HandTapDetector(self.rc))
            for h in HANDS
        }
        self._idx = 0
        self._state = CalibrationState.UNCALIBRATED
        self._frame_size = (1280, 720)
        self._t = 0.0

    # ------------------------------------------------------------------ interface
    def calibration_state(self) -> CalibrationState:
        return self._state

    def start_calibration(self) -> None:
        self._idx = 0
        for hs in self.hands.values():
            hs.reset()
        self.calibrator.reset()
        self.gestures.reset()
        self._state = CalibrationState.COLLECTING

    def reset(self) -> None:
        self.start_calibration()
        self._state = CalibrationState.UNCALIBRATED

    # ------------------------------------------------------------------ main loop
    def process(self, hf: HandFrame) -> list[KeyCandidates | ControlEvent]:
        t = hf.t
        if self._idx and (hf.frame_size != self._frame_size or t <= self._t or t - self._t > 0.5):
            # A new timeline, a resized stream or a stalled camera invalidates pixel anchors and hold timers.
            self.reset()
        self._idx += 1
        self._t = t
        self._frame_size = hf.frame_size
        if self._state is CalibrationState.UNCALIBRATED and self.rc.auto_recalibrate:
            self._state = CalibrationState.COLLECTING
        geoms: dict[Handedness, HandGeometry] = {}
        for h, obs in hf.hands.items():
            if not obs.tracked or h not in self.hands or not obs.score >= 0.5:
                continue
            if not np.isfinite(obs.image).all() or not np.isfinite(obs.world).all():
                continue
            if obs.raw_world is not None and (
                obs.raw_world.shape != (21, 3) or not np.isfinite(obs.raw_world).all()
            ):
                continue
            g = compute_geometry(
                obs, hf.frame_size, self.hands[h].n_sign, self.rc.desk_pitch_rad, self.hands[h].n_ref
            )
            if g.pw_img >= 5 and g.pw > 0.005 and g.n @ g.n > 0.9 and g.yhat @ g.yhat > 0.9:
                # Smoothing can hide impossible bone changes in an otherwise stationary hand.
                world = obs.raw_world if obs.raw_world is not None else obs.world
                if self.hands[h].reliable(world, g.pw):
                    geoms[h] = g
        out: list[KeyCandidates | ControlEvent] = []
        out.extend(self.gestures.update(t, {h: (geoms[h].curl if h in geoms else None) for h in HANDS}))
        suppressed = self.gestures.taps_suppressed(t)
        for h in HANDS:
            hs = self.hands[h]
            g = geoms.get(h)
            if g is None:
                hs.det.interrupt()
                hs.hist.clear()
                hs.reanchor.reset()
                self.calibrator.drop(h)
                continue
            if hs.calib is None:
                if self._state is not CalibrationState.UNCALIBRATED and not self.gestures.fist[h]:
                    cal = self.calibrator.update(t, hf.hands[h], g, hf.frame_size)
                    if cal is not None:
                        hs.calib, hs.n_sign, hs.B = cal, cal.n_sign, cal.A0.copy()
                        self._state = CalibrationState.CALIBRATED
                elif self.gestures.fist[h]:
                    self.calibrator.drop(h)
                continue
            out.extend(self._process_hand(hs, g, t, suppressed, hf.hands[h].raw_world))
        return sorted(out, key=lambda event: event.tap.t if isinstance(event, KeyCandidates) else event.t)

    def _process_hand(
        self, hs: _HandState, g: HandGeometry, t: float, suppressed: bool, raw_world: np.ndarray | None
    ) -> list[KeyCandidates]:
        cal = hs.calib
        assert cal is not None and hs.B is not None
        dt = (t - hs.last_t) if hs.last_t is not None else 0.0
        if dt > 0:
            a = 1.0 - math.exp(-dt / self.rc.drift_time_constant_s)
            if not hs.det.mid_press():
                hs.B = hs.B + a * (g.A - hs.B)
        speed = (
            float(np.linalg.norm(g.A - hs.last_A) / max(dt, 1e-3) / g.pw_img)
            if hs.last_A is not None and dt > 0
            else 0.0
        )
        hs.last_t, hs.last_A = t, g.A
        # vertical reference: slow EMA of the estimated desk normal (follows camera rotation)
        a_n = 1.0 - math.exp(-max(dt, 0.0) / 0.3)
        nref = g.nd if hs.n_ref is None else hs.n_ref + a_n * (g.nd - hs.n_ref)
        hs.n_ref = nref / max(float(np.linalg.norm(nref)), 1e-9)
        # pressing moves the tip along -vertical in the image; sign/weight of the 2D-dip channel
        s = float(-hs.n_ref[:2] @ g.yhat)
        d2 = ((g.tips_px - g.A) @ g.yhat) / g.pw_img * float(np.clip(s / 0.25, -1.0, 1.0))
        hs.hist.append(
            _Entry(self._idx, t, g.A, hs.B.copy(), g.xhat, g.yhat, g.pw_img, g.tips_px, g.h3, hs.n_ref)
        )
        if suppressed or self.gestures.fist[hs.hand]:
            hs.det.interrupt()
            return []
        # The detector already low-passes press depth. Filtering twice can erase short taps.
        # Keep the smoothed geometry for orientation, aim, calibration and gestures.
        depth = g.h3
        if raw_world is not None:
            depth = 0.7 * finger_heights(raw_world, hs.n_ref, g.pw) + 0.3 * g.h3
        cands = hs.det.update(self._idx, t, np.stack([depth, g.flex, d2]), speed)
        # re-anchoring: resting still near the home positions
        still = hs.reanchor.update(t, g.tips_palm, g.pw_img)
        if still >= self.rc.reanchor_still_s and not hs.det.mid_press():
            offs = [self._offset(cal, hs.hist[-1], f) for f in range(1, 5)]
            if all(abs(o[0]) < 0.5 and abs(o[1]) < 0.5 for o in offs):
                hs.B = g.A.copy()
        res: list[KeyCandidates] = []
        for c in cands:
            kc = self._to_keys(hs, cal, c, t)
            if kc is not None:
                res.append(kc)
        return res

    def _offset(self, cal: HandCalibration, e: _Entry, finger: int) -> tuple[float, float]:
        # bring the tip back to its calibrated rest height (a lifted finger projects to a shifted
        # image position), then express it relative to the drift baseline
        tip = e.tips_px[finger] - (e.h3[finger] - cal.h3_rest[finger]) * e.pw_img * e.nv[:2]
        d = tip - e.B
        lat = float(d @ e.xhat) / e.pw_img
        fwd = float(d @ e.yhat) / e.pw_img
        r = cal.rest[finger]
        return (lat - float(r[0])) / cal.pitch, cal.fy * (fwd - float(r[1])) / cal.pitch

    def _aim(self, cal: HandCalibration, e: _Entry, finger: int) -> np.ndarray:
        # Three non-striking fingers provide a robust local reference for
        # common camera translation. Retain some palm reach from the slow EMA.
        offsets = np.array([self._offset(cal, e, f) for f in range(5)])
        others = [i for i in range(1, 5) if i != finger]
        return offsets[finger] - 0.85 * np.median(offsets[others], axis=0)

    def _to_keys(
        self, hs: _HandState, cal: HandCalibration, c: Candidate, now: float
    ) -> KeyCandidates | None:
        # Estimate aim in time, independent of frame rate or dropped frames.
        target = c.t - AIM_LEAD_S
        samples = sorted((e for e in hs.hist if e.t <= c.t), key=lambda e: abs(e.t - target))[:3]
        if not samples:
            return None
        off = np.median([self._aim(cal, e, c.finger) for e in samples], axis=0)
        conf = c.probability
        if conf is None:
            margin = (c.P / max(c.depth_on, 1e-6) - 1.5) * 1.5 + (c.v / max(c.v_on, 1e-6) - 1.5)
            conf = 1.0 / (1.0 + math.exp(-margin))
        tap = TapEvent(
            t=c.t,
            t_detected=now,
            hand=hs.hand,
            finger=Finger(c.finger),
            offset=(float(off[0]), float(off[1])),
            confidence=float(conf),
            features={
                "P": c.P,
                "v": c.v,
                "depth_h3": c.chans[0],
                "depth_flex": c.chans[1],
                "depth_d2": c.chans[2],
                "duration": c.duration,
                "hand_speed": c.hand_speed,
                "depth_on": c.depth_on,
                "v_on": c.v_on,
            },
        )
        return self.mapper.map(tap)

    # ------------------------------------------------------------------ debug
    def debug_state(self) -> dict:
        w, h = self._frame_size
        keyboard: list[dict] = []
        hands: dict[str, dict] = {}
        for hand, hs in self.hands.items():
            hands[hand.value] = {
                "calibrated": hs.calib is not None,
                "bone_jitter": hs.jitter,
                "unreliable": hs.jitter > self.rc.max_bone_jitter,
                "fist": bool(self.gestures.fist[hand]),
                "fingers": hs.det.snapshot(),
            }
            cal, e = hs.calib, (hs.hist[-1] if hs.hist else None)
            if cal is None or e is None:
                continue
            hands[hand.value].update(
                {
                    "pitch": cal.pitch,
                    "fy": cal.fy,
                    "B": [float(v) / s for v, s in zip(e.B, (w, h), strict=True)],
                }
            )
            for k, (kh, kf) in KEY_FINGER.items():
                if kh is not hand:
                    continue
                kx, ky = key_pos(k)
                hx, hy = home_pos(kh, kf)
                r = cal.rest[int(kf)]
                lat = (kx - hx) * cal.pitch + float(r[0])
                fwd = (ky - hy) * cal.pitch / cal.fy + float(r[1])
                px = e.B + (lat * e.xhat + fwd * e.yhat) * e.pw_img
                keyboard.append({"key": k, "hand": hand.value, "x": float(px[0]) / w, "y": float(px[1]) / h})
        return {
            "calibration": self._state.value,
            "keyboard": keyboard,
            "hands": hands,
            "fingers": {hd.value: hands[hd.value]["fingers"] for hd in HANDS},
            "gestures": {hd.value: bool(self.gestures.fist[hd]) for hd in HANDS},
            "calibration_progress": {
                hd.value: 1.0
                if self.hands[hd].calib is not None
                else float(self.calibrator.progress.get(hd, 0.0))
                for hd in HANDS
            },
            "t": self._t,
        }
