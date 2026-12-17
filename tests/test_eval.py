import json

import pytest

from surftype import cli
from surftype.core.serialization import Recording, save_recording
from surftype.decoding import Lexicon
from surftype.eval import cer, evaluate, evaluate_recording, match_taps, tap_metrics, wer, wpm
from surftype.eval.sentences import HELDOUT, TUNING
from surftype.sim import simulate_script, simulate_typing


def test_metrics_and_one_to_one_matching():
    assert cer("abc", "axc") == pytest.approx(1 / 3)
    assert wer("one two", "one three four") == 1
    assert wpm("hello", 6) == 10 and wpm("hi", 0) == 0
    truth = [{"t": 1, "hand": "left", "finger": 1}, {"t": 2, "hand": "right"}]
    pred = [{"t": 1.02, "finger": 2}, {"t": 1.01, "finger": 1}, {"t": 2, "hand": "left"}]
    assert match_taps(truth, pred) == [(0, 1)]
    m = tap_metrics(truth, pred)
    assert m["finger_accuracy"] == 1
    assert (m["false_taps"], m["missed_taps"], m["f1"]) == (2, 1, 0.4)
    assert not set(HELDOUT).intersection(TUNING)


@pytest.mark.parametrize("view", ["facing", "egocentric"])
def test_synthetic_tuning_sentence_survives_drift(cfg, view):
    sim = simulate_typing(TUNING[0], view=view, noise="low", seed=0)
    report = evaluate(sim.handframes, sim.taps, sim.text, cfg, lexicon=Lexicon.from_words([]))
    assert report["label"] == "synthetic"
    assert report["taps"]["precision"] >= 0.90
    assert report["taps"]["recall"] >= 0.80
    assert report["text"]["cer_raw"] < 0.30
    assert report["tap_latency_ms_median"] > 0


@pytest.mark.parametrize("noise", ["low", "high"])
def test_no_idle_taps_including_unreliable_depth(cfg, noise):
    from surftype.recognition import make_engine

    sim = simulate_script([("rest", 10)], noise=noise)
    engine = make_engine(cfg)
    assert not [o for hf in sim.handframes for o in engine.process(hf)]
    assert (engine.calibration_state().value == "calibrated") == (noise == "low")


def test_prompt_only_has_no_fictitious_tap_metrics(cfg):
    sim = simulate_typing("a", noise="none")
    rec = Recording(None, {"prompt": "a", "synthetic": True}, sim.handframes)
    result = evaluate_recording(rec, cfg, lexicon=Lexicon.from_words(["a"]))
    assert result["taps"] is None and result["wpm"] is None
    assert result["label"] == "synthetic"
    rec.meta = {}
    with pytest.raises(ValueError, match="prompt"):
        evaluate_recording(rec, cfg)


def test_annotated_recording_provenance_and_cli_privacy(tmp_path, capsys):
    config = tmp_path / "settings.toml"
    config.write_text(f'data_dir = "{tmp_path}"\n[decoder]\nlexicon_size = 100\n')
    sim = simulate_typing("dad", noise="none")
    rec = Recording(None, {"prompt": sim.text}, sim.handframes, [{"type": "tap", **t} for t in sim.taps])
    path = save_recording(rec, tmp_path / "fixture")
    args = ["eval", str(path), "--config", str(config)]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["label"] == "recorded" and result["taps"]["n_truth"] == 3
    assert not {"truth", "raw", "corrected"}.intersection(result["text"])
    assert cli.main([*args, "--show-text"]) == 0
    assert json.loads(capsys.readouterr().out)["text"]["truth"] == "dad"
    assert cli.main(["eval", "sim", "--config", str(config), "--text", "dad"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == "synthetic"
    assert cli.main(["eval", str(tmp_path / "missing")]) != 0


def test_offline_calibration_reports_both_hands_and_unstable_depth(capsys, monkeypatch):
    from surftype import camera

    monkeypatch.setattr(camera, "make_source", lambda cfg: pytest.fail("opened a live source"))
    assert cli.main(["calibrate", "sim", "--require-both", "--noise", "none"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ready_hands"] == 2 and result["label"] == "synthetic"
    assert all(row["first_ready_s"] >= 1 for row in result["hands"].values())
    assert cli.main(["calibrate", "sim", "--noise", "high"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["ready_hands"] == 0
    assert all(row["status"] == "unstable depth" for row in result["hands"].values())


def test_offline_calibration_needs_no_prompt_and_honors_require_both(tmp_path, capsys):
    from surftype.core.types import Handedness

    sim = simulate_script([("rest", 2)], noise="none")
    for hf in sim.handframes:
        del hf.hands[Handedness.LEFT]
    directory = save_recording(Recording(None, {"synthetic": True}, sim.handframes), tmp_path / "partial")
    args = ["calibrate", str(directory)]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["hands"]["left"]["status"] == "hand not tracked"
    assert result["ready_hands"] == 1 and "text" not in result
    assert cli.main([*args, "--require-both"]) == 1
    assert cli.main(["calibrate", str(tmp_path / "missing")]) == 1
    assert "calibration check failed" in capsys.readouterr().err
