"""Check home-row calibration from a recording without opening capture or decoding text."""

from __future__ import annotations

import json
import sys
from dataclasses import replace

from ..core.config import SurfTypeConfig, load_config
from ..core.serialization import load_recording
from ..core.types import Handedness, HandFrame
from ..recognition import make_engine
from ..sim import simulate_script


def add_parser(subparsers, common):
    parser = subparsers.add_parser(
        "calibrate", help="check home-row calibration on a recording or 'sim' (offline)"
    )
    parser.add_argument("recording", metavar="RECORDING_DIR|sim")
    parser.add_argument("--config", help="config TOML")
    parser.add_argument("--view", choices=("facing", "egocentric"), help="synthetic camera view")
    parser.add_argument("--noise", choices=("none", "low", "high"), default="low", help="synthetic noise")
    parser.add_argument("--require-both", action="store_true", help="fail if only one hand calibrates")
    parser.set_defaults(func=run)


def calibration_report(frames: list[HandFrame], cfg: SurfTypeConfig) -> dict:
    if not frames:
        raise ValueError("recording has no handframes")
    # Calibration precedes either detector. Keep this diagnostic usable before any model is fitted.
    rule = replace(cfg.recognition, detector="rule", personal_key_model_path="")
    engine = make_engine(replace(cfg, recognition=rule))
    engine.start_calibration()
    stats = {
        hand.value: {"tracked_frames": 0, "unstable_frames": 0, "first_ready_s": None, "max_progress": 0.0}
        for hand in Handedness
    }
    for frame in frames:
        engine.process(frame)
        debug = engine.debug_state()
        for hand in Handedness:
            h = hand.value
            state = debug["hands"][h]
            row = stats[h]
            obs = frame.hands.get(hand)
            if obs is not None and obs.tracked:
                row["tracked_frames"] += 1
                row["unstable_frames"] += int(state["unreliable"])
            if state["calibrated"] and row["first_ready_s"] is None:
                row["first_ready_s"] = round(frame.t - frames[0].t, 3)
            row["max_progress"] = max(row["max_progress"], round(debug["calibration_progress"][h], 3))
            row["calibrated"] = state["calibrated"]
    for row in stats.values():
        if row["calibrated"]:
            row["status"] = "calibrated"
        elif not row["tracked_frames"]:
            row["status"] = "hand not tracked"
        elif row["unstable_frames"] > row["tracked_frames"] / 2:
            row["status"] = "unstable depth"
        elif row["first_ready_s"] is not None:
            row["status"] = "calibration reset after stream change"
        else:
            row["status"] = "insufficient stable open-hand frames"
    return {
        "frames": len(frames),
        "hands": stats,
        "ready_hands": sum(r["calibrated"] for r in stats.values()),
    }


def run(args) -> int:
    try:
        cfg = load_config(args.config)
        if args.recording == "sim":
            frames = simulate_script(
                [("rest", 3)], view=args.view or cfg.tracking.view, noise=args.noise, seed=0
            ).handframes
            label = "synthetic"
        else:
            rec = load_recording(args.recording)
            frames = rec.handframes
            label = "synthetic" if rec.meta.get("synthetic") else "recorded"
        report = calibration_report(frames, cfg)
        print(json.dumps({"label": label, **report}, indent=2, allow_nan=False))
        return 0 if report["ready_hands"] >= (2 if args.require_both else 1) else 1
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"calibration check failed: {exc}", file=sys.stderr)
        return 1
