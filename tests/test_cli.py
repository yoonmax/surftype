from __future__ import annotations

import cv2
import pytest

from conftest import FakeTracker
from surftype import cli
from surftype.app.runtime import Pipeline


@pytest.fixture
def cfg_file(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text(f'data_dir = "{tmp_path / "data"}"\n[assistant]\nollama_url = "http://127.0.0.1:9"\n')
    return str(p)


@pytest.fixture
def fake_tracker(monkeypatch):
    import surftype.tracking as tracking

    monkeypatch.setattr(tracking, "make_tracker", lambda cfg: FakeTracker())


def test_parser_has_all_commands_and_extension_points():
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if getattr(a, "choices", None))
    for name in ("run", "preview", "record", "sources", "doctor", "bench-tracking", "calibrate", "eval", "train"):
        assert name in sub.choices


def test_bare_invocation_defaults_to_run(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "cmd_run", lambda args: seen.setdefault("args", args) and 0)
    monkeypatch.setattr(cli.sys, "argv", ["surftype", "--no-ui", "--no-browser", "--source", "screen", "--view", "egocentric"])
    # parser binds cmd_run at build time, so rebuild through main()
    assert cli.main() == 0
    a = seen["args"]
    assert a.command == "run" and a.no_ui and a.no_browser and a.source == "screen" and a.view == "egocentric"


def test_flags_override_config(cfg_file, tmp_path):
    video = tmp_path / "v.mp4"
    args = cli.build_parser().parse_args(
        ["run", "--config", cfg_file, "--file", str(video), "--view", "egocentric", "--no-ui", "--no-browser", "--fast", "--loop"]
    )
    cfg = cli._config_from_args(args)
    assert cfg.camera.source == "file" and cfg.camera.file_path == str(video)
    assert cfg.camera.file_realtime is False and cfg.camera.file_loop is True
    assert cfg.tracking.view == "egocentric" and cfg.ui.enabled is False and cfg.ui.open_browser is False
    assert cfg.data_dir == str(tmp_path / "data")  # from the file


def test_unavailable_extension_commands_fail_clearly(capsys):
    stub = cli._stub("train", "surftype.training.cli")
    assert stub(None) == 2
    assert "not available yet" in capsys.readouterr().err


def test_doctor_prints_checklist_and_never_crashes(cfg_file, capsys):
    rc = cli.main(["doctor", "--config", cfg_file])
    out = capsys.readouterr().out
    assert rc == 0
    for needle in ("python", "opencv", "mediapipe", "hand model", "camera permission", "ollama", "say voices", "BlackHole"):
        assert needle in out
    assert "[ ok ]" in out and "ok," in out and "warnings" in out
    assert "not reachable" in out  # nothing listens on port 9


def test_doctor_survives_missing_tools(cfg_file, monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli, "_run", lambda cmd, timeout=10.0: None)
    assert cli.main(["doctor", "--config", cfg_file]) == 0
    assert "could not query audio devices" in capsys.readouterr().out


def test_bench_tracking_reports_numbers(cfg_file, synth_video, fake_tracker, capsys):
    rc = cli.main(["bench-tracking", "--config", cfg_file, "--file", str(synth_video)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "unique frames: 30" in out and "ms/frame: p50" in out and "p95" in out
    assert "hands detected: 100.0%" in out


def test_bench_tracking_missing_file(cfg_file, fake_tracker, tmp_path, capsys):
    assert cli.main(["bench-tracking", "--config", cfg_file, "--file", str(tmp_path / "no.mp4")]) == 1
    assert "not found" in capsys.readouterr().err


def test_bench_tracking_with_real_model_on_real_hands(cfg_file, real_model_cfg, hand_image, tmp_path, capsys):
    path = tmp_path / "hands.mp4"
    h, w = hand_image.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    for i in range(12):
        M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.0)
        M[0, 2] += i  # slow drift so frames are unique
        writer.write(cv2.warpAffine(hand_image, M, (w, h)))
    writer.release()
    import os

    os.environ["SURFTYPE_HAND_MODEL"] = str(real_model_cfg.models_dir / "hand_landmarker.task")
    try:
        assert cli.main(["bench-tracking", "--config", cfg_file, "--file", str(path)]) == 0
    finally:
        del os.environ["SURFTYPE_HAND_MODEL"]
    out = capsys.readouterr().out
    assert "unique frames: 12" in out
    ratio = float(out.split("hands detected: ")[1].split("%")[0])
    assert ratio >= 80.0


def test_preview_headless_runs_on_file(cfg_file, synth_video, fake_tracker, capsys):
    assert cli.main(["preview", "--config", cfg_file, "--file", str(synth_video), "--fast", "--no-window", "--max-frames", "7"]) == 0
    assert "7 frames" in capsys.readouterr().out


def test_run_headless_replay_exits_when_source_finishes(cfg_file, synth_video, fake_tracker, monkeypatch, capsys):
    monkeypatch.setattr(Pipeline, "_factory", lambda self, module, name, what: None)
    assert cli.main(["run", "--config", cfg_file, "--file", str(synth_video), "--fast", "--no-ui"]) == 0
    out = capsys.readouterr().out
    assert "source: file:synth.mp4" in out and "source finished" in out


def test_run_starts_and_stops_ui(cfg_file, synth_video, fake_tracker, monkeypatch, capsys):
    import sys
    import types

    events = []

    class FakeUI:
        url = "http://127.0.0.1:1/"

        def stop(self):
            events.append("stopped")

    def serve(controller, cfg):
        events.append(("serve", type(controller).__name__))
        return FakeUI()

    mod = types.ModuleType("surftype.ui.server")
    mod.serve = serve
    monkeypatch.setitem(sys.modules, "surftype.ui.server", mod)
    monkeypatch.setattr(Pipeline, "_factory", lambda self, module, name, what: None)
    opened = []
    import webbrowser

    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    # with a UI the CLI keeps serving after the file ends: interrupt it like Ctrl-C
    real_sleep = cli.time.sleep
    calls = {"n": 0}

    def sleep(s):
        calls["n"] += 1
        if calls["n"] > 6:
            raise KeyboardInterrupt
        real_sleep(s)

    monkeypatch.setattr(cli.time, "sleep", sleep)
    assert cli.main(["run", "--config", cfg_file, "--file", str(synth_video), "--fast"]) == 0
    assert events == [("serve", "Pipeline"), "stopped"]
    assert opened == ["http://127.0.0.1:1/"]
    assert "UI: http://127.0.0.1:1/" in capsys.readouterr().out


def test_run_reports_unstartable_source(cfg_file, fake_tracker, tmp_path, capsys):
    assert cli.main(["run", "--config", cfg_file, "--no-ui", "--file", str(tmp_path / "missing.mp4")]) == 1
    assert "could not start" in capsys.readouterr().err


def test_record_command_writes_recording(cfg_file, synth_video, fake_tracker, tmp_path, capsys):
    assert cli.main(["record", "--config", cfg_file, "--file", str(synth_video), "--fast", "--prompt", "cli test"]) == 0
    out = capsys.readouterr().out
    assert "saved" in out
    rec_dir = tmp_path / "data" / "recordings"
    dirs = list(rec_dir.iterdir())
    assert len(dirs) == 1 and "cli-test" in dirs[0].name and (dirs[0] / "meta.json").exists()
    assert len((dirs[0] / "handframes.jsonl").read_text().splitlines()) == 30


def test_sources_lists_without_opening_cameras(cfg_file, capsys, monkeypatch):
    from surftype.camera import permissions, screen

    monkeypatch.setattr(permissions, "camera_permission", lambda: "authorized")
    monkeypatch.setattr(screen, "list_windows", lambda: [])
    monkeypatch.setattr(cv2, "VideoCapture", lambda *args: pytest.fail("implicit camera access"))
    assert cli.main(["sources", "--config", cfg_file]) == 0
    out = capsys.readouterr().out
    assert "Webcams" in out and "Capturable windows" in out and "--probe" in out


def test_doctor_rejects_unconfigured_learned_detector(cfg_file, capsys, monkeypatch):
    from pathlib import Path

    settings = Path(cfg_file)
    settings.write_text(settings.read_text() + '\n[recognition]\ndetector = "learned"\n')
    monkeypatch.setattr(cli, "_run", lambda *args, **kwargs: None)
    assert cli.main(["doctor", "--config", cfg_file]) == 1
    out = capsys.readouterr().out
    assert "[FAIL] recognition detector" in out and "learned_model_path" in out
