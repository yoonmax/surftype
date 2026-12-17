"""Optional learned detector checks. Fixtures and models live only in pytest temp dirs."""

import json
from pathlib import Path

import numpy as np
import pytest

from surftype import cli
from surftype.core.serialization import Recording, save_recording
from surftype.core.types import Finger, Handedness
from surftype.recognition import iter_tap_windows, make_engine
from surftype.recognition.temporal import TemporalDetector, features
from surftype.sim import simulate_typing
from surftype.training.cli import train
from surftype.training.temporal import _target


def timed_recording(path, text, *, with_times=True):
    sim = simulate_typing(text, noise="none", seed=4, wpm=25)
    labels = [{"type": "key", "key": k["key"], "t": k["t"]} for k in sim.taps] if with_times else []
    return str(
        save_recording(Recording(None, {"prompt": text, "synthetic": True}, sim.handframes, labels), path)
    )


def test_window_interpolation_is_independent_of_constant_offsets_and_fps():
    def generate(fps):
        t = np.linspace(0, 1, fps + 1)
        channels = np.zeros((len(t), 3, 5))
        channels[:, 0, 2] = -t
        channels[:, 2] = t[:, None]
        return features(t, channels + fps)

    a, b = generate(24), generate(60)
    assert a.shape == (5, 5, 15) and np.allclose(a, b, atol=1e-5)
    assert a[2, 0, -1] > 0 and np.allclose(a[:, 4], 0)


def test_no_window_bridges_lost_tracking(cfg):
    frames = simulate_typing("ff", noise="none").handframes
    midpoint = len(frames) // 2
    missing = frames[midpoint]
    missing.hands = {}
    windows = list(iter_tap_windows(cfg, frames))
    assert windows and any(w.t < missing.t for w in windows) and any(w.t > missing.t for w in windows)
    assert not any(w.t - 10 / 30 <= missing.t <= w.t + 4 / 30 for w in windows)


def test_temporal_local_maximum_needs_physical_motion_and_release_from_interruption(cfg):
    def score(window):
        return np.array([0, 0.95 if abs(window.t - 0.6) < 0.01 else 0.01, 0, 0, 0])

    def run(depth, interrupt, width=1):
        det = TemporalDetector(cfg.recognition, Handedness.LEFT, score)
        events = []
        for i in range(40):
            signals = np.zeros((3, 5))
            signals[0, 1] = -depth if abs(i - 18) <= width else 0
            if interrupt and i == 24:
                det.interrupt()
            events.extend(det.update(i, i / 30, signals))
        return events

    assert not run(0, False)
    assert not run(0.18, False, width=0)
    assert not run(0.18, True)
    (candidate,) = run(0.18, False)
    assert candidate.finger == Finger.INDEX
    assert candidate.probability == 0.95 and candidate.t == pytest.approx(0.6)


def test_training_requires_timed_labels_and_never_guesses_thumb_side(cfg, tmp_path):
    recording = timed_recording(tmp_path / "prompt", "test", with_times=False)
    with pytest.raises(ValueError, match="timed"):
        train(cfg, [recording], [], temporal=True)
    assert _target({"key": "space", "t": 2}) == (2, None, Finger.THUMB)
    assert _target({"key": "space", "t": 2, "hand": "left", "finger": 0}) == (
        2,
        Handedness.LEFT,
        Finger.THUMB,
    )
    assert _target({"key": "f", "t": 3}) == (3, Handedness.LEFT, Finger.INDEX)
    assert not list(cfg.models_dir.glob("*.npz"))


def test_explicit_learned_configuration_needs_a_model(cfg):
    cfg.recognition.detector = "learned"
    with pytest.raises(ValueError, match="learned_model_path"):
        make_engine(cfg)
    cfg.recognition.detector = "typo"
    with pytest.raises(ValueError, match="detector"):
        make_engine(cfg)


def test_cli_fit_and_compare_with_untouched_prompts(tmp_path, cfg, capsys):
    pytest.importorskip("torch")
    records = [timed_recording(tmp_path / str(i), text) for i, text in enumerate(["test data", "hi"])]
    config = tmp_path / "train.toml"
    config.write_text(f'data_dir = "{cfg.data_dir}"\n[decoder]\nlexicon_size=300\n')
    assert (
        cli.main(
            [
                "train",
                "--config",
                str(config),
                "--temporal",
                "--epochs",
                "1",
                records[0],
                "--holdout",
                records[1],
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["label"] == "synthetic" and report["samples"]["positive_windows"] > 0
    for name in ["baseline", "learned"]:
        assert 0 <= report["holdout"][name]["tap_f1"] <= 1
    assert cfg.recognition.detector == "rule"
    model = Path(report["model"])
    assert model.parent == cfg.models_dir
    with np.load(model, allow_pickle=False) as archive:
        weights = {name: archive[name] for name in archive.files}
    assert all(x.dtype.kind in "if" for x in weights.values())
    cfg.recognition.detector = "learned"
    cfg.recognition.learned_model_path = str(model)
    engine = make_engine(cfg)
    for hf in simulate_typing("hi", noise="none").handframes:
        engine.process(hf)
    json.dumps(engine.debug_state(), allow_nan=False)
    weights["conv.weight"][0, 0, 0] = np.nan
    invalid = tmp_path / "invalid.npz"
    np.savez(invalid, **weights)
    cfg.recognition.learned_model_path = str(invalid)
    with pytest.raises(ValueError, match="invalid temporal"):
        make_engine(cfg)
