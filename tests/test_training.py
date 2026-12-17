"""Only temporary synthetic data, with separate training and test prompts."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from surftype import cli
from surftype.core.layout import KEY_FINGER
from surftype.core.serialization import Recording, save_recording
from surftype.core.types import KeyCandidates, TapEvent
from surftype.recognition import PersonalKeyModel, make_engine
from surftype.sim import simulate_typing
from surftype.training.alignment import align_prompt, align_timed
from surftype.training.cli import train


def detection(key, timestamp=1, **alts):
    hand, finger = KEY_FINGER[key]
    tap = TapEvent(timestamp, timestamp + 0.15, hand, finger, (0.25, -0.1), 0.9)
    return KeyCandidates(tap, [(key, 0.0), *alts.items()])


def test_weak_alignment_skips_insertions_and_deletions():
    keys = [detection("c"), detection("x"), detection("a"), detection("r", t=-0.4)]
    pairs = align_prompt(keys, "cat")
    assert [k for _, k in pairs] == list("cat")
    assert pairs[-1][0] == keys[-1].tap
    assert [k for _, k in align_prompt(keys[:3], "cxa")] == list("cxa")
    assert [k for _, k in align_prompt([keys[0], keys[2]], "cat")] == list("ca")
    assert not align_prompt(keys, "no connection")


def test_timed_labels_take_nearest_compatible_tap_once():
    keys = [detection("a", 0.98), detection("a", 1.01), detection("j", 1.4)]
    labels = [{"t": 1.0, "key": "a"}, {"t": 1.4, "key": "f"}, {"t": 2.0, "key": "j"}]
    assert align_timed(keys, labels, 0.12) == [(keys[1].tap, "a")]
    assert align_timed(keys, [{"t": 1.0, "key": "a", "finger": 1}], 0.12) == []


def recording(path, prompt, seed=3, timed=False):
    sim = simulate_typing(prompt, noise="none", aim_noise=0, head_motion=0, drift=0, wpm=22, seed=seed)
    labels = [{"type": "key", "key": t["key"], "t": t["t"]} for t in sim.taps] if timed else []
    rec = Recording(None, {"prompt": prompt, "synthetic": True}, sim.handframes, labels)
    return str(save_recording(rec, path))


def test_train_cli_uses_local_models_and_unseen_holdout(tmp_path, capsys):
    physical = recording(tmp_path / "physical", "dad", timed=True)
    surface = recording(tmp_path / "surface", "fff jjj")
    test = recording(tmp_path / "evaluation", "sad")
    cfg = tmp_path / "train.toml"
    cfg.write_text(f'data_dir = "{tmp_path}"\n[decoder]\nlexicon_size=300\n')
    assert cli.main(["train", "--config", str(cfg), physical, surface, "--holdout", test]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["label"] == "synthetic" and result["samples"] == {"timed": 3, "weak": 6}
    assert set(result["holdout"]) == {"recordings", "baseline", "personal"}
    path = Path(result["model"])
    assert path.parent == tmp_path / "models"
    assert "dad" not in path.read_text()
    model = PersonalKeyModel.load(path)
    assert model.get(*KEY_FINGER["s"], "s") is None  # only appeared in the holdout
    assert model.get(*KEY_FINGER["f"], "f").n == 3
    assert model.get(*KEY_FINGER["d"], "d").n == 2
    assert np.isfinite(result["holdout"]["personal"]["cer_corrected"])


def test_training_rejects_duplicate_stream_or_prompt(cfg, tmp_path):
    stream = recording(tmp_path / "one", "dad")
    copy = shutil.copytree(stream, tmp_path / "two")
    other = recording(tmp_path / "three", "dad", seed=7)
    with pytest.raises(ValueError, match="duplicate"):
        train(cfg, [stream], [str(copy)])
    with pytest.raises(ValueError, match="unseen"):
        train(cfg, [stream], [other])
    assert not list(cfg.models_dir.glob("*.json"))


def test_gaussian_shrinkage_and_invalid_distribution(cfg, tmp_path):
    h, f = KEY_FINGER["f"]
    model = PersonalKeyModel().fit([(h, f, "f", (0.6, 0.2))] * 4)
    fit = model.get(h, f, "f")
    assert 0 < fit.mu[0] < 0.6 and np.linalg.eigvalsh(fit.cov).min() > 0
    path = model.save(tmp_path / "model.json")
    cfg.recognition.personal_key_model_path = str(path)
    assert make_engine(cfg).mapper.personal.get(h, f, "f") == fit
    obj = json.loads(path.read_text())
    obj["keys"][0]["cov"] = [[0, 0], [0, 0]]
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="distribution"):
        make_engine(cfg)
