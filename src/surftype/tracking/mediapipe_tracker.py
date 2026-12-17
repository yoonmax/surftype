"""MediaPipe Tasks HandLandmarker wrapper implementing :class:`HandTracker`."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.config import SurfTypeConfig
from ..core.types import Frame, Handedness, HandFrame, HandObservation, TrackingState
from .model import ensure_model
from .smoothing import OneEuroFilter

log = logging.getLogger(__name__)

CONTINUITY_WINDOW_S = 0.5  # how long a hand's last wrist position is used to keep its label
CONTINUITY_RADIUS = 0.25  # normalized image distance over which continuity gives (decaying) support
FILTER_RESET_GAP_S = 0.5  # a hand missing this long restarts its smoothing filters
DEGRADED_SCORE = 0.6  # mean hand score below this -> DEGRADED
DEGRADED_JITTER = 0.12  # EMA of landmark second-difference / palm width above this -> DEGRADED
# (model, continuity, position) support weights per handedness mode
_WEIGHTS = {"model": (1.0, 0.0, 0.01), "position": (0.0, 0.0, 1.0), "auto": (1.0, 2.0, 0.5)}
_WORLD_SCALE = 1000.0  # world landmarks are smoothed in millimetres


@dataclass(slots=True)
class _Detection:
    label: Handedness  # model label after view/swap correction
    score: float
    image: np.ndarray  # (21, 3) float32 raw
    world: np.ndarray  # (21, 3) float32 raw

    @property
    def wrist(self) -> np.ndarray:
        return self.image[0, :2]


class _HandState:
    """Per-anatomical-hand smoothing and bookkeeping."""

    def __init__(self, cfg: SurfTypeConfig, width: int) -> None:
        t = cfg.tracking
        self.f_image = OneEuroFilter(t.smoothing_min_cutoff, t.smoothing_beta, t.smoothing_d_cutoff, scale=float(width))
        self.f_world = OneEuroFilter(t.smoothing_min_cutoff, t.smoothing_beta, t.smoothing_d_cutoff, scale=_WORLD_SCALE)
        self.last_obs: HandObservation | None = None
        self.last_t = -1e9
        self.last_wrist: np.ndarray | None = None
        self.raw_hist: list[np.ndarray] = []
        self.jitter = 0.0

    def reset_filters(self) -> None:
        self.f_image.reset()
        self.f_world.reset()
        self.raw_hist.clear()
        self.jitter = 0.0


class MediaPipeTracker:
    def __init__(
        self,
        cfg: SurfTypeConfig,
        *,
        landmarker: Any | None = None,
        model_path: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        t = cfg.tracking
        if t.handedness_mode not in _WEIGHTS:
            raise ValueError(f"tracking.handedness_mode must be one of {sorted(_WEIGHTS)}")
        if t.view not in ("facing", "egocentric"):
            raise ValueError("tracking.view must be 'facing' or 'egocentric'")
        # In which image half does the user's LEFT hand appear? Also decides whether MediaPipe's
        # label (which assumes a selfie-mirrored image) must be swapped.
        self._left_on_image_left = (t.view == "egocentric") != bool(cfg.camera.mirror)
        self._swap_labels = (not self._left_on_image_left) != bool(t.handedness_swap)
        self._landmarker = landmarker if landmarker is not None else self._create_landmarker(model_path)
        self._states: dict[Handedness, _HandState] = {}
        self._last_ts_ms = -1
        self._state = TrackingState.NO_HANDS
        self.last_infer_ms = 0.0

    # ------------------------------------------------------------------
    def _create_landmarker(self, model_path: str | Path | None) -> Any:
        from mediapipe.tasks.python import BaseOptions, vision

        t = self.cfg.tracking
        path = Path(model_path) if model_path else ensure_model(self.cfg)
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=t.max_hands,
            min_hand_detection_confidence=t.min_detection_confidence,
            min_hand_presence_confidence=t.min_presence_confidence,
            min_tracking_confidence=t.min_tracking_confidence,
        )
        return vision.HandLandmarker.create_from_options(opts)

    def close(self) -> None:
        lm, self._landmarker = self._landmarker, None
        if lm is not None and hasattr(lm, "close"):
            lm.close()

    def tracking_state(self) -> TrackingState:
        return self._state

    def reset(self) -> None:
        self._states.clear()
        self._state = TrackingState.NO_HANDS

    # ------------------------------------------------------------------
    def _next_timestamp_ms(self, t_capture: float) -> int:
        ts = max(int(t_capture * 1000.0), self._last_ts_ms + 1)
        self._last_ts_ms = ts
        return ts

    def _detect(self, frame: Frame) -> list[_Detection]:
        import mediapipe as mp

        img = frame.image
        h, w = img.shape[:2]
        pw = self.cfg.tracking.process_width
        if pw and w > pw:
            img = cv2.resize(img, (pw, max(1, round(h * pw / w))), interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        t0 = time.perf_counter()
        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp_ms(frame.t_capture))
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        dets: list[_Detection] = []
        for i, lms in enumerate(result.hand_landmarks or []):
            cat = result.handedness[i][0]
            label = Handedness.LEFT if cat.category_name.lower() == "left" else Handedness.RIGHT
            if self._swap_labels:
                label = Handedness.RIGHT if label is Handedness.LEFT else Handedness.LEFT
            image = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            world = np.array([[p.x, p.y, p.z] for p in result.hand_world_landmarks[i]], dtype=np.float32)
            dets.append(_Detection(label, float(cat.score), image, world))
        dets.sort(key=lambda d: -d.score)
        return dets[:2]

    # ------------------------------------------------------------------
    def _assign(self, dets: list[_Detection], t: float) -> dict[Handedness, _Detection]:
        """Give each detection a distinct anatomical label by maximising summed support from
        the model label, wrist continuity and image position."""
        if not dets:
            return {}
        w_model, w_cont, w_pos = _WEIGHTS[self.cfg.tracking.handedness_mode]
        left_x = 0.0 if self._left_on_image_left else 1.0  # image side where LEFT usually appears

        def support(d: _Detection, label: Handedness, order: float) -> float:
            s = w_model * d.score if d.label is label else 0.0
            st = self._states.get(label)
            if w_cont and st is not None and st.last_wrist is not None and t - st.last_t <= CONTINUITY_WINDOW_S:
                dist = float(np.linalg.norm(d.wrist - st.last_wrist))
                s += w_cont * max(0.0, 1.0 - dist / CONTINUITY_RADIUS)
            if w_pos:
                # position support: -1..1 where +1 = this label's usual image side
                side = 1.0 - 2.0 * abs(order - left_x)
                s += w_pos * (side if label is Handedness.LEFT else -side)
            return s

        if len(dets) == 1:
            d = dets[0]
            x = float(d.wrist[0])
            best = max((Handedness.LEFT, Handedness.RIGHT), key=lambda lab: support(d, lab, x))
            return {best: d}
        a, b = sorted(dets, key=lambda d: float(d.wrist[0]))  # a is leftmost in the image
        # ``order`` for two hands is 0 (image-left hand) / 1 (image-right hand)
        options = [
            ({Handedness.LEFT: a, Handedness.RIGHT: b}),
            ({Handedness.LEFT: b, Handedness.RIGHT: a}),
        ]

        def total(opt: dict[Handedness, _Detection]) -> float:
            s = 0.0
            for lab, d in opt.items():
                order = 0.0 if d is a else 1.0
                s += support(d, lab, order)
            return s

        return max(options, key=total)

    # ------------------------------------------------------------------
    def process(self, frame: Frame) -> HandFrame:
        w, h = frame.size
        dets = self._detect(frame)
        assigned = self._assign(dets, frame.t_capture)
        t = frame.t_capture
        hands: dict[Handedness, HandObservation] = {}
        jit_max = 0.0

        for label, det in assigned.items():
            st = self._states.get(label)
            if st is None:
                st = self._states[label] = _HandState(self.cfg, w)
            if t - st.last_t > FILTER_RESET_GAP_S:
                st.reset_filters()
            smooth_img = st.f_image(det.image, t)
            smooth_world = st.f_world(det.world, t)
            obs = HandObservation(
                handedness=label,
                image=smooth_img,
                world=smooth_world,
                score=det.score,
                tracked=True,
                raw_image=det.image.copy(),
                raw_world=det.world.copy(),
            )
            hands[label] = obs
            st.last_obs, st.last_t, st.last_wrist = obs, t, det.wrist.copy()
            st.jitter = self._update_jitter(st, det.image, (w, h))
            jit_max = max(jit_max, st.jitter)

        # short-gap prediction: repeat the last observation, flagged tracked=False
        max_gap = self.cfg.tracking.max_gap_s
        for label, st in self._states.items():
            if label in hands or st.last_obs is None:
                continue
            if t - st.last_t <= max_gap:
                last = st.last_obs
                hands[label] = HandObservation(
                    handedness=label,
                    image=last.image.copy(),
                    world=last.world.copy(),
                    score=last.score,
                    tracked=False,
                    raw_image=None,
                )

        self._state = self._classify(assigned, jit_max)
        return HandFrame(
            t=t,
            seq=frame.seq,
            frame_size=(w, h),
            hands=hands,
            t_processed=time.monotonic(),
        )

    @staticmethod
    def _update_jitter(st: _HandState, raw: np.ndarray, size: tuple[int, int]) -> float:
        px = raw[:, :2] * np.array(size, dtype=np.float32)
        st.raw_hist.append(px)
        del st.raw_hist[:-3]
        if len(st.raw_hist) < 3:
            return st.jitter
        p0, p1, p2 = st.raw_hist
        palm = float(np.linalg.norm(p2[5] - p2[17])) + 1e-6
        second_diff = float(np.mean(np.linalg.norm(p2 - 2 * p1 + p0, axis=1))) / palm
        return 0.7 * st.jitter + 0.3 * second_diff

    @staticmethod
    def _classify(assigned: dict[Handedness, _Detection], jitter: float) -> TrackingState:
        if not assigned:
            return TrackingState.NO_HANDS
        mean_score = sum(d.score for d in assigned.values()) / len(assigned)
        if mean_score < DEGRADED_SCORE or jitter > DEGRADED_JITTER:
            return TrackingState.DEGRADED
        return TrackingState.TRACKING if len(assigned) >= 2 else TrackingState.ONE_HAND

