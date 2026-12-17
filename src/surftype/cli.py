"""SurfType command line. ``surftype`` / ``python -m surftype``.

Subcommands: run (default), preview, record, sources, doctor, bench-tracking. Other packages add
``calibrate``, ``eval`` and ``train`` by providing ``surftype.<pkg>.cli.add_parser(subparsers, common)``
(see ``EXTENSIONS``); until they exist those commands print a clear "not available" message.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("GLOG_minloglevel", "2")  # quiet MediaPipe/absl native logging
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from .core.config import SurfTypeConfig, load_config  # noqa: E402

log = logging.getLogger("surftype")

# command name -> module providing ``add_parser(subparsers, common)``
EXTENSIONS: dict[str, str] = {
    "calibrate": "surftype.controls.cli",
    "eval": "surftype.eval.cli",
    "train": "surftype.training.cli",
}
COMMANDS = ("run", "preview", "record", "sources", "doctor", "bench-tracking", *EXTENSIONS)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def _config_from_args(args: argparse.Namespace) -> SurfTypeConfig:
    overrides: dict[str, Any] = {}
    cam: dict[str, Any] = {}
    if getattr(args, "file", None):
        cam["file_path"] = str(Path(args.file).expanduser())
        cam["source"] = "file"
    if getattr(args, "source", None):
        cam["source"] = args.source
    if getattr(args, "window_id", None) is not None:
        cam.update(source="screen", screen_window_id=args.window_id)
    if getattr(args, "fast", False):
        cam["file_realtime"] = False
    if getattr(args, "loop", False):
        cam["file_loop"] = True
    if cam:
        overrides["camera"] = cam
    if getattr(args, "view", None):
        overrides["tracking"] = {"view": args.view}
    ui: dict[str, Any] = {}
    if getattr(args, "no_browser", False):
        ui["open_browser"] = False
    if getattr(args, "no_ui", False):
        ui["enabled"] = False
    if ui:
        overrides["ui"] = ui
    return load_config(getattr(args, "config", None), overrides)


def _install_sigterm() -> None:
    def _raise(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    try:
        signal.signal(signal.SIGTERM, _raise)
    except ValueError:  # not main thread
        pass


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _fmt_stats(s: dict[str, Any]) -> str:
    lat = s["latency_ms"]["p50"]
    return (
        f"unique {s['unique_fps']:.1f} fps | processing {s['processing_fps']:.1f} fps | "
        f"latency p50 {lat if lat is not None else '-'} ms | {s['tracking_state']} | {s['calibration_state']}"
    )


def cmd_run(args: argparse.Namespace) -> int:
    from .app.runtime import Pipeline

    cfg = _config_from_args(args)
    pipeline = Pipeline(cfg)
    try:
        pipeline.start(wait_for_activation=cfg.ui.enabled and cfg.camera.source != "file")
    except Exception as exc:  # noqa: BLE001
        print(f"error: could not start the pipeline: {exc}", file=sys.stderr)
        return 1
    _install_sigterm()
    ui = None
    try:
        if cfg.ui.enabled:
            try:
                from .ui.server import serve

                ui = serve(pipeline, cfg)
                print(f"UI: {ui.url}")
                if cfg.ui.open_browser:
                    import webbrowser

                    webbrowser.open(ui.url)
            except ImportError as exc:
                print(f"note: UI not available ({exc}); running headless", file=sys.stderr)
            except Exception as exc:  # noqa: BLE001
                print(f"error: UI failed to start: {exc}", file=sys.stderr)
                return 1
        print(f"source: {pipeline._source.source_id if pipeline._source else '?'}  (Ctrl-C to quit)")
        for w in pipeline.snapshot().get("warnings", []):
            print(f"warning: {w}", file=sys.stderr)
        last_print, last_err = 0.0, None
        while True:
            time.sleep(0.25)
            if pipeline.finished and ui is None:
                print("source finished")
                break
            now = time.monotonic()
            src_err = pipeline.stats_payload()["source"]["error"] if pipeline._source else None
            if src_err and src_err != last_err:
                print(f"source: {src_err}", file=sys.stderr)
            last_err = src_err
            if ui is None and now - last_print > 2.0:
                last_print = now
                print(_fmt_stats(pipeline.stats_payload()))
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        if ui is not None:
            ui.stop()
        pipeline.stop()
    return 0


# ---------------------------------------------------------------------------
# preview
# ---------------------------------------------------------------------------


def cmd_preview(args: argparse.Namespace) -> int:
    import cv2

    from .camera import make_source
    from .tracking import make_tracker
    from .tracking.draw import draw_hands

    cfg = _config_from_args(args)
    source = make_source(cfg)
    try:
        tracker = make_tracker(cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"error: hand tracker unavailable: {exc}", file=sys.stderr)
        return 1
    try:
        source.open()
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _install_sigterm()
    n, t_start, last_report, warned = 0, time.monotonic(), 0.0, False
    fps_hist: list[float] = []
    try:
        while True:
            frame = source.read(0.5)
            now = time.monotonic()
            if frame is None:
                if source.finished:
                    break
                st = source.stats()
                if st.error and not warned and now - t_start > 3.0:
                    print(f"error: {st.error}", file=sys.stderr)
                    warned = True
                continue
            hf = tracker.process(frame)
            n += 1
            fps_hist.append(now)
            fps_hist = [t for t in fps_hist if now - t < 2.0]
            fps = (len(fps_hist) - 1) / max(now - fps_hist[0], 1e-6) if len(fps_hist) > 1 else 0.0
            if not args.no_window:
                vis = frame.image.copy()
                draw_hands(vis, hf)
                st = source.stats()
                cv2.putText(
                    vis, f"{fps:.0f} fps | unique {st.unique_fps:.0f} | {tracker.tracking_state().value}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
                )  # fmt: skip
                cv2.imshow("SurfType preview (q to quit)", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            elif now - last_report > 1.0:
                last_report = now
                print(f"{fps:.1f} fps | hands {len(hf.hands)} | {tracker.tracking_state().value}")
            if args.max_frames and n >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        source.close()
        tracker.close()
        if not args.no_window:
            cv2.destroyAllWindows()
    print(f"{n} frames")
    return 0


# ---------------------------------------------------------------------------
# record
# ---------------------------------------------------------------------------


def cmd_record(args: argparse.Namespace) -> int:
    from .app.runtime import Pipeline

    cfg = _config_from_args(args)
    pipeline = Pipeline(cfg, with_recognition=False)
    try:
        pipeline.start()
        path = pipeline.start_recording(prompt=args.prompt, save_video=args.video)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        pipeline.stop()
        return 1
    _install_sigterm()
    print(f"recording to {path} (Ctrl-C to stop)")
    t0 = time.monotonic()
    try:
        while not pipeline.finished and not (args.seconds and time.monotonic() - t0 >= args.seconds):
            time.sleep(0.25)
    except KeyboardInterrupt:
        pass
    finally:
        status = pipeline.recording_status()
        done = pipeline.stop_recording()
        pipeline.stop()
    print(f"saved {done} ({status.get('handframes', 0)} frames)")
    return 0


# ---------------------------------------------------------------------------
# sources
# ---------------------------------------------------------------------------


def cmd_sources(args: argparse.Namespace) -> int:
    from .camera.permissions import camera_hint, camera_permission, screen_hint, screen_permission
    from .camera.screen import list_windows

    perm = camera_permission()
    print(f"Webcams (camera permission: {perm})")
    names: list[str] = []
    if sys.platform == "darwin":
        try:
            import AVFoundation as av

            names = [str(d.localizedName()) for d in av.AVCaptureDevice.devicesWithMediaType_(av.AVMediaTypeVideo)]
        except Exception:  # noqa: BLE001
            pass
    for i, name in enumerate(names):
        print(f"  index {i}: {name}")
    if perm == "authorized" or args.probe:
        import cv2

        backend = getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY)
        for i in range(args.max_index):
            cap = cv2.VideoCapture(i, backend)
            if cap.isOpened():
                ok, img = cap.read()
                size = f"{img.shape[1]}x{img.shape[0]}" if ok and img is not None else "no frame"
                print(f"  probe {i}: opens ({size})")
            cap.release()
    else:
        print(f"  (not probing: {camera_hint(perm)} Use --probe to try anyway.)")
    sp = screen_permission()
    print(f"\nCapturable windows (screen recording permission: {sp})")
    if sp == "denied":
        print(f"  {screen_hint()}")
    wins = [w for w in list_windows() if w.on_screen and w.width >= 100 and w.height >= 100 and w.app]
    for w in sorted(wins, key=lambda w: (w.app.lower(), w.title)):
        print(f"  {w}")
    if not wins:
        print("  none found")
    return 0


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------

OK, WARN, FAIL = "ok", "warn", "fail"


@dataclass
class Check:
    status: str
    name: str
    detail: str = ""

    def line(self) -> str:
        tag = {OK: "[ ok ]", WARN: "[warn]", FAIL: "[FAIL]"}[self.status]
        return f"{tag} {self.name}" + (f": {self.detail}" if self.detail else "")


def _run(cmd: list[str], timeout: float = 10.0) -> str | None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return res.stdout + res.stderr
    except (OSError, subprocess.SubprocessError):
        return None


def _check_import(name: str, module: str, required: bool = True) -> Check:
    try:
        mod = importlib.import_module(module)
        return Check(OK, name, str(getattr(mod, "__version__", "installed")))
    except Exception as exc:  # noqa: BLE001
        return Check(FAIL if required else WARN, name, f"not importable: {exc}")


def run_doctor(cfg: SurfTypeConfig) -> list[Check]:
    from .camera.permissions import (
        camera_hint,
        camera_permission,
        screen_hint,
        screen_permission,
        terminal_app_name,
    )
    from .tracking.model import model_path

    checks: list[Check] = []
    ok_py = sys.version_info[:2] == (3, 12)
    checks.append(Check(OK if ok_py else WARN, "python", f"{platform.python_version()}" + ("" if ok_py else " (3.12 expected)")))
    checks.append(Check(OK if sys.platform == "darwin" else WARN, "platform", f"{platform.system()} {platform.mac_ver()[0]}".strip()))
    checks.append(_check_import("opencv", "cv2"))
    checks.append(_check_import("mediapipe", "mediapipe"))
    checks.append(_check_import("numpy", "numpy"))
    checks.append(_check_import("aiohttp (UI server)", "aiohttp", required=False))
    if sys.platform == "darwin":
        checks.append(_check_import("pyobjc ScreenCaptureKit", "ScreenCaptureKit", required=False))
    try:
        mp = model_path(cfg)
        if mp.exists():
            checks.append(Check(OK, "hand model", f"{mp} ({mp.stat().st_size // 1024} KiB)"))
        else:
            checks.append(Check(WARN, "hand model", f"not downloaded yet ({mp}); fetched automatically on first run"))
    except Exception as exc:  # noqa: BLE001
        checks.append(Check(WARN, "hand model", str(exc)))

    cp = camera_permission()
    app = terminal_app_name()
    if cp == "authorized":
        checks.append(Check(OK, "camera permission", f"granted to {app}"))
    elif cp == "unknown":
        checks.append(Check(WARN, "camera permission", "cannot determine on this platform"))
    else:
        checks.append(Check(WARN, "camera permission", f"{cp}: {camera_hint(cp)}"))
    sp = screen_permission()
    if sp == "authorized":
        checks.append(Check(OK, "screen recording permission", f"granted to {app}"))
    elif sp == "unknown":
        checks.append(Check(WARN, "screen recording permission", "cannot determine on this platform"))
    else:
        checks.append(Check(WARN, "screen recording permission", screen_hint() + " (only needed for source = screen)"))

    url = cfg.assistant.ollama_url.rstrip("/")
    try:
        with urllib.request.urlopen(url + "/api/tags", timeout=1.5) as resp:  # noqa: S310
            data = json.loads(resp.read().decode("utf-8", "replace"))
        models = [m.get("name", "") for m in data.get("models", [])]
        want = cfg.assistant.model
        if any(m == want or m.split(":")[0] == want.split(":")[0] and ":" not in want for m in models):
            checks.append(Check(OK, "ollama", f"{url}, model {want} available"))
        else:
            checks.append(Check(WARN, "ollama", f"{url} reachable but model '{want}' not pulled (run: ollama pull {want})"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        checks.append(Check(WARN, "ollama", f"not reachable at {url} ({getattr(exc, 'reason', exc)}); start it with `ollama serve`"))

    if shutil.which("say"):
        out = _run(["say", "-v", "?"]) or ""
        voices = [ln for ln in out.splitlines() if ln.strip()]
        want = cfg.audio.voice
        detail = f"{len(voices)} voices"
        if want and not any(ln.lower().startswith(want.lower()) for ln in voices):
            checks.append(Check(WARN, "say voices", f"{detail}; configured voice '{want}' not found"))
        else:
            checks.append(Check(OK if voices else WARN, "say voices", detail))
    else:
        checks.append(Check(WARN, "say voices", "`say` not found (macOS only)"))

    if sys.platform == "darwin":
        out = _run(["system_profiler", "SPAudioDataType"], timeout=20.0)
        if out is None:
            checks.append(Check(WARN, "BlackHole audio device", "could not query audio devices"))
        elif "blackhole" in out.lower():
            checks.append(Check(OK, "BlackHole audio device", "found"))
        else:
            checks.append(Check(WARN, "BlackHole audio device", "not found (only needed to route speech into a call; brew install blackhole-2ch)"))
    try:
        cfg.root.mkdir(parents=True, exist_ok=True)
        checks.append(Check(OK, "data dir", str(cfg.root)))
    except OSError as exc:
        checks.append(Check(FAIL, "data dir", f"{cfg.root}: {exc}"))
    return checks


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = _config_from_args(args)
    checks = run_doctor(cfg)
    print("SurfType doctor")
    for c in checks:
        print("  " + c.line())
    fails = [c for c in checks if c.status == FAIL]
    warns = [c for c in checks if c.status == WARN]
    print(f"\n{len(checks) - len(fails) - len(warns)} ok, {len(warns)} warnings, {len(fails)} failures")
    return 1 if fails else 0


# ---------------------------------------------------------------------------
# bench-tracking
# ---------------------------------------------------------------------------


def cmd_bench_tracking(args: argparse.Namespace) -> int:
    import numpy as np

    from .camera.video_file import VideoFileSource
    from .tracking import make_tracker

    cfg = _config_from_args(args)
    path = Path(args.file).expanduser()
    source = VideoFileSource(
        path, realtime=False, dedup_threshold=0.0 if args.no_dedup else cfg.camera.dedup_threshold,
        mirror=cfg.camera.mirror, rotate=cfg.camera.rotate,
    )  # fmt: skip
    try:
        source.open()
        tracker = make_tracker(cfg)
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        source.close()
        return 1
    ms: list[float] = []
    with_hands = two_hands = 0
    t0 = time.perf_counter()
    try:
        while not args.max_frames or len(ms) < args.max_frames:
            frame = source.read(2.0)
            if frame is None:
                if source.finished:
                    break
                continue
            s = time.perf_counter()
            hf = tracker.process(frame)
            ms.append((time.perf_counter() - s) * 1000.0)
            tracked = sum(1 for o in hf.hands.values() if o.tracked)
            with_hands += tracked >= 1
            two_hands += tracked >= 2
    finally:
        wall = time.perf_counter() - t0
        stats = source.stats()
        source.close()
        tracker.close()
    if not ms:
        print("error: no frames processed", file=sys.stderr)
        return 1
    arr = np.array(ms)
    print(f"file: {path.name}")
    print(f"unique frames: {len(ms)} (duplicates skipped: {stats.duplicates})")
    print(f"ms/frame: p50 {np.percentile(arr, 50):.2f}  p95 {np.percentile(arr, 95):.2f}  mean {arr.mean():.2f}")
    print(f"throughput: {len(ms) / wall:.1f} frames/s (wall {wall:.2f}s, incl. decode)")
    print(f"hands detected: {with_hands / len(ms):.1%} of frames; both hands: {two_hands / len(ms):.1%}")
    return 0


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def _stub(name: str, module: str) -> Callable[[argparse.Namespace], int]:
    def run(args: argparse.Namespace) -> int:
        print(f"surftype {name}: not available yet (expected module {module}).", file=sys.stderr)
        return 2

    return run


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="config TOML (default: $SURFTYPE_CONFIG or ~/.surftype/config.toml)")
    common.add_argument("--source", choices=["webcam", "file", "screen"], help="frame source")
    common.add_argument("--window-id", type=int, help="exact call window ID from sources (implies screen)")
    common.add_argument("--file", help="video file to replay (implies --source file)")
    common.add_argument("--fast", action="store_true", help="replay files as fast as possible instead of real time")
    common.add_argument("--loop", action="store_true", help="loop file replay")
    common.add_argument("--view", choices=["facing", "egocentric"], help="camera viewpoint for handedness")

    parser = argparse.ArgumentParser(prog="surftype", description="Turn any surface into a keyboard.")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    p = sub.add_parser("run", parents=[common], help="run the live pipeline (default)")
    p.add_argument("--no-ui", action="store_true", help="headless: no web UI")
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("preview", parents=[common], help="OpenCV window with landmarks (no recognition)")
    p.add_argument("--no-window", action="store_true", help="print FPS instead of opening a window")
    p.add_argument("--max-frames", type=int, default=0)
    p.set_defaults(func=cmd_preview)

    p = sub.add_parser("record", parents=[common], help="record landmarks (no recognition)")
    p.add_argument("--prompt", default="", help="prompt text stored with the recording")
    p.add_argument("--video", action="store_true", help="also save video.mp4")
    p.add_argument("--seconds", type=float, default=0.0, help="stop after N seconds")
    p.set_defaults(func=cmd_record)

    p = sub.add_parser("sources", parents=[common], help="list webcams and capturable windows")
    p.add_argument("--probe", action="store_true", help="open each camera index (may trigger the permission prompt)")
    p.add_argument("--max-index", type=int, default=4)
    p.set_defaults(func=cmd_sources)

    p = sub.add_parser("doctor", parents=[common], help="check the environment")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("bench-tracking", parents=[common], help="benchmark hand tracking on a video file")
    p.add_argument("--no-dedup", action="store_true", help="process duplicate frames too")
    p.add_argument("--max-frames", type=int, default=0)
    p.set_defaults(func=cmd_bench_tracking)

    for name, module in EXTENSIONS.items():
        try:
            importlib.import_module(module).add_parser(sub, common)
        except (ImportError, AttributeError):
            sp = sub.add_parser(name, help=f"(not available yet: {module})")
            sp.set_defaults(func=_stub(name, module))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or (argv[0].startswith("-") and argv[0] not in ("-h", "--help")):
        argv.insert(0, "run")  # `surftype` == `surftype run`
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 0
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
