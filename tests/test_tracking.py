from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import make_frame
from surftype.core.config import SurfTypeConfig
from surftype.core.serialization import handframe_from_dict, handframe_to_dict
from surftype.core.types import Handedness, TrackingState
from surftype.tracking import OneEuroFilter, model
from surftype.tracking.mediapipe_tracker import MediaPipeTracker

# ----------------------------------------------------------------- One Euro filter


def test_one_euro_passes_constant_signal_and_keeps_shape():
    f = OneEuroFilter()
    x = np.random.default_rng(0).random((21, 3)).astype(np.float32)
    for i in range(10):
        y = f(x, i / 30)
    assert y.shape == (21, 3) and y.dtype == np.float32
    assert np.allclose(y, x, atol=1e-5)


def test_one_euro_reduces_jitter_but_tracks_fast_motion():
    rng = np.random.default_rng(1)
    noisy_f, ref = OneEuroFilter(1.0, 0.0, 1.0), []
    out = []
    for i in range(300):
        x = np.full((21, 3), 0.5) + rng.normal(0, 0.01, (21, 3))
        out.append(noisy_f(x, i / 30))
        ref.append(x)
    assert np.std(np.array(out)[100:]) < 0.5 * np.std(np.array(ref)[100:])

    # high beta follows a step far faster than a low-beta filter
    lazy, agile = OneEuroFilter(1.0, 0.0), OneEuroFilter(1.0, 50.0)
    for flt in (lazy, agile):
        flt(np.zeros(3), 0.0)
    for i in range(1, 4):
        a, b = lazy(np.ones(3), i / 30), agile(np.ones(3), i / 30)
    assert b.mean() > a.mean()


def test_one_euro_holds_on_non_increasing_time_and_resets():
    f = OneEuroFilter()
    f(np.zeros(3), 1.0)
    held = f(np.ones(3), 1.0)
    assert np.allclose(held, 0)
    f.reset()
    assert np.allclose(f(np.ones(3), 0.5), 1)


# ----------------------------------------------------------------- tracker with a scripted landmarker


def lm_hand(wrist_x: float, y: float = 0.5):
    pts = [SimpleNamespace(x=wrist_x + 0.01 * i, y=y - 0.01 * i, z=0.0) for i in range(21)]
    pts[0] = SimpleNamespace(x=wrist_x, y=y, z=0.0)
    world = [SimpleNamespace(x=0.001 * i, y=0.002 * i, z=0.0) for i in range(21)]
    return pts, world


class ScriptedLandmarker:
    """Returns queued results: each entry is a list of (wrist_x, model_label, score)."""

    def __init__(self):
        self.queue: list[list[tuple[float, str, float]]] = []
        self.timestamps: list[int] = []
        self.widths: list[int] = []
        self.closed = False

    def detect_for_video(self, image, ts_ms):
        self.timestamps.append(ts_ms)
        self.widths.append(image.width)
        spec = self.queue.pop(0) if self.queue else []
        hands = [lm_hand(x) for x, _, _ in spec]
        return SimpleNamespace(
            hand_landmarks=[h[0] for h in hands],
            hand_world_landmarks=[h[1] for h in hands],
            handedness=[[SimpleNamespace(category_name=lab, score=s)] for _, lab, s in spec],
        )

    def close(self):
        self.closed = True


def make_tracker(view="facing", mode="auto", swap=False, mirror=False, **tracking):
    cfg = SurfTypeConfig()
    cfg.tracking.view, cfg.tracking.handedness_mode, cfg.tracking.handedness_swap = view, mode, swap
    cfg.camera.mirror = mirror
    for k, v in tracking.items():
        setattr(cfg.tracking, k, v)
    lm = ScriptedLandmarker()
    return MediaPipeTracker(cfg, landmarker=lm), lm


BLANK = np.zeros((120, 160, 3), np.uint8)


def run(tr, lm, spec, t, seq=1):
    lm.queue.append(spec)
    return tr.process(make_frame(BLANK, t, seq))


def test_timestamps_strictly_increasing_even_for_equal_capture_times():
    tr, lm = make_tracker()
    for i in range(4):
        run(tr, lm, [], 5.0, i)  # identical t_capture
    run(tr, lm, [], 4.0, 9)  # going backwards
    assert all(b > a for a, b in zip(lm.timestamps, lm.timestamps[1:], strict=False))


def test_handedness_swapped_for_unmirrored_facing_camera_but_not_egocentric():
    # facing + unflipped frames: MediaPipe's "Right" label is the user's LEFT hand
    tr, lm = make_tracker(view="facing", mode="model")
    hf = run(tr, lm, [(0.7, "Right", 0.9)], 1.0)
    assert list(hf.hands) == [Handedness.LEFT]
    tr, lm = make_tracker(view="egocentric", mode="model")
    assert list(run(tr, lm, [(0.3, "Right", 0.9)], 1.0).hands) == [Handedness.RIGHT]
    # facing + mirrored frames behaves like egocentric (selfie view)
    tr, lm = make_tracker(view="facing", mode="model", mirror=True)
    assert list(run(tr, lm, [(0.3, "Right", 0.9)], 1.0).hands) == [Handedness.RIGHT]
    # manual swap
    tr, lm = make_tracker(view="egocentric", mode="model", swap=True)
    assert list(run(tr, lm, [(0.3, "Right", 0.9)], 1.0).hands) == [Handedness.LEFT]


def test_never_duplicate_labels_and_position_resolves_conflicts():
    tr, lm = make_tracker(view="facing", mode="auto")
    # model claims both are "Left" (-> RIGHT after facing swap); position must split them:
    hf = run(tr, lm, [(0.25, "Left", 0.8), (0.75, "Left", 0.8)], 1.0)
    assert set(hf.hands) == {Handedness.LEFT, Handedness.RIGHT}
    # facing: the user's left hand is on the image right
    assert hf.hands[Handedness.LEFT].image[0, 0] == pytest.approx(0.75, abs=1e-3)
    tr, lm = make_tracker(view="egocentric", mode="auto")
    hf = run(tr, lm, [(0.25, "Right", 0.8), (0.75, "Right", 0.8)], 1.0)
    assert hf.hands[Handedness.LEFT].image[0, 0] == pytest.approx(0.25, abs=1e-3)


def test_position_mode_ignores_model_label():
    tr, lm = make_tracker(view="egocentric", mode="position")
    hf = run(tr, lm, [(0.2, "Right", 0.99), (0.8, "Left", 0.99)], 1.0)
    assert hf.hands[Handedness.LEFT].image[0, 0] == pytest.approx(0.2, abs=1e-3)


def test_continuity_keeps_labels_when_model_flips():
    tr, lm = make_tracker(view="egocentric", mode="auto")
    hf = run(tr, lm, [(0.3, "Left", 0.9), (0.7, "Right", 0.9)], 1.0)
    assert hf.hands[Handedness.LEFT].image[0, 0] == pytest.approx(0.3, abs=1e-3)
    # model now mislabels both (low confidence); the hands barely moved
    hf = run(tr, lm, [(0.31, "Right", 0.55), (0.69, "Left", 0.55)], 1.033, 2)
    assert hf.hands[Handedness.LEFT].image[0, 0] < 0.4
    assert hf.hands[Handedness.RIGHT].image[0, 0] > 0.6
    # single hand near the old left wrist stays LEFT despite a wrong label
    hf = run(tr, lm, [(0.32, "Right", 0.6)], 1.066, 3)
    assert Handedness.LEFT in hf.hands and hf.hands[Handedness.LEFT].tracked


def test_gap_fill_marks_untracked_then_expires():
    tr, lm = make_tracker(view="egocentric", max_gap_s=0.15)
    run(tr, lm, [(0.3, "Left", 0.9), (0.7, "Right", 0.9)], 1.0)
    hf = run(tr, lm, [(0.7, "Right", 0.9)], 1.05, 2)  # left dropped out
    assert hf.hands[Handedness.LEFT].tracked is False
    assert hf.hands[Handedness.LEFT].raw_world is None
    assert hf.hands[Handedness.RIGHT].tracked is True
    hf = run(tr, lm, [(0.7, "Right", 0.9)], 1.4, 3)
    assert Handedness.LEFT not in hf.hands


def test_observation_shapes_raw_and_smoothing():
    tr, lm = make_tracker(view="egocentric")
    for i in range(5):
        hf = run(tr, lm, [(0.5 + 0.001 * (-1) ** i, "Left", 0.9)], 1.0 + i / 30, i)
    obs = hf.hands[Handedness.LEFT]
    assert obs.image.shape == (21, 3) and obs.world.shape == (21, 3) and obs.raw_image.shape == (21, 3)
    assert obs.image.dtype == np.float32
    assert obs.raw_world.shape == (21, 3) and not np.shares_memory(obs.raw_world, obs.world)
    payload = handframe_to_dict(hf)
    replay = handframe_from_dict(payload).hands[Handedness.LEFT]
    assert np.allclose(replay.raw_world, obs.raw_world, atol=1e-5)
    del payload["hands"]["left"]["raw_world"]
    assert handframe_from_dict(payload).hands[Handedness.LEFT].raw_world is None
    assert hf.frame_size == (160, 120) and hf.t_processed > 0
    assert abs(obs.image[0, 0] - 0.5) < abs(obs.raw_image[0, 0] - 0.5) + 1e-4  # jitter is damped


def test_tracking_state_transitions():
    tr, lm = make_tracker(view="egocentric")
    assert tr.tracking_state() is TrackingState.NO_HANDS
    run(tr, lm, [(0.3, "Left", 0.9)], 1.0)
    assert tr.tracking_state() is TrackingState.ONE_HAND
    run(tr, lm, [(0.3, "Left", 0.9), (0.7, "Right", 0.9)], 1.03, 2)
    assert tr.tracking_state() is TrackingState.TRACKING
    run(tr, lm, [(0.3, "Left", 0.4), (0.7, "Right", 0.5)], 1.06, 3)
    assert tr.tracking_state() is TrackingState.DEGRADED
    run(tr, lm, [], 1.09, 4)
    assert tr.tracking_state() is TrackingState.NO_HANDS


def test_process_width_downscales_input():
    tr, lm = make_tracker(process_width=80)
    run(tr, lm, [], 1.0)
    assert lm.widths == [80]
    tr, lm = make_tracker(process_width=0)
    run(tr, lm, [], 1.0)
    assert lm.widths == [160]


def test_invalid_config_and_close():
    cfg = SurfTypeConfig()
    cfg.tracking.view = "sideways"
    with pytest.raises(ValueError):
        MediaPipeTracker(cfg, landmarker=ScriptedLandmarker())
    tr, lm = make_tracker()
    tr.close()
    assert lm.closed


# ----------------------------------------------------------------- model download


def test_model_path_and_env_override(cfg, monkeypatch, tmp_path):
    assert model.model_path(cfg).parent == cfg.models_dir
    monkeypatch.setenv("SURFTYPE_HAND_MODEL", str(tmp_path / "x.task"))
    assert model.model_path(cfg) == tmp_path / "x.task"


def test_ensure_model_missing_without_download_raises(cfg):
    with pytest.raises(model.ModelError):
        model.ensure_model(cfg, download=False)


def test_ensure_model_atomic_download_and_verify(cfg, monkeypatch):
    payload = b"x" * (model.MIN_MODEL_BYTES + 10)
    verified = []

    class Resp:
        def __init__(self):
            self.data = payload

        def read(self, n):
            chunk, self.data = self.data[:n], self.data[n:]
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(model.urllib.request, "urlopen", lambda url, timeout: Resp())
    monkeypatch.setattr(model, "verify_model", lambda p: verified.append(p.name))
    path = model.ensure_model(cfg)
    assert path.read_bytes() == payload and verified
    assert not list(path.parent.glob("*.part"))
    assert model.ensure_model(cfg) == path  # cached, no second download


def test_ensure_model_rejects_truncated_or_unloadable_download(cfg, monkeypatch):
    class Resp:
        def read(self, n):
            return b""

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(model.urllib.request, "urlopen", lambda url, timeout: Resp())
    with pytest.raises(model.ModelError):
        model.ensure_model(cfg)
    assert not list(cfg.models_dir.glob("*"))

    def boom(url, timeout):
        raise OSError("offline")

    monkeypatch.setattr(model.urllib.request, "urlopen", boom)
    with pytest.raises(model.ModelError, match="offline"):
        model.ensure_model(cfg)


def test_verify_model_rejects_garbage(tmp_path):
    p = tmp_path / "bad.task"
    p.write_bytes(b"garbage" * 1000)
    with pytest.raises(model.ModelError):
        model.verify_model(p)


# ----------------------------------------------------------------- real MediaPipe model


def test_real_model_blank_frame_has_no_hands(real_model_cfg):
    from surftype.tracking import make_tracker as make

    tr = make(real_model_cfg)
    try:
        hf = tr.process(make_frame(np.zeros((240, 320, 3), np.uint8), 1.0))
        assert hf.hands == {} and tr.tracking_state() is TrackingState.NO_HANDS
    finally:
        tr.close()


def test_real_model_detects_two_real_hands(real_model_cfg, hand_image):
    cfg = SurfTypeConfig()
    tr = MediaPipeTracker(cfg)
    try:
        hf = None
        for i in range(3):  # VIDEO mode: several frames, strictly increasing time
            hf = tr.process(make_frame(hand_image, 1.0 + i / 30, i + 1))
        assert hf is not None and set(hf.hands) == {Handedness.LEFT, Handedness.RIGHT}
        assert tr.tracking_state() in (TrackingState.TRACKING, TrackingState.DEGRADED)
        for obs in hf.hands.values():
            assert obs.tracked and obs.score > 0.5
            assert obs.image.shape == (21, 3) and obs.world.shape == (21, 3)
            assert np.all((obs.image[:, :2] > -0.2) & (obs.image[:, :2] < 1.2))
            assert np.abs(obs.world).max() < 0.25  # metres, hand-centred
            palm = np.linalg.norm(obs.world[5] - obs.world[17])
            assert 0.04 < palm < 0.12  # a plausible palm width in metres
        assert hf.frame_size == (hand_image.shape[1], hand_image.shape[0])
    finally:
        tr.close()
