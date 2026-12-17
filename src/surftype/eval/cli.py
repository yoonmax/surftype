"""Read-only landmark evaluation. Never creates a session or sends text to a model."""

import json
import sys

from ..core.config import load_config
from ..core.serialization import load_recording
from ..sim import simulate_typing
from .harness import evaluate, evaluate_recording
from .sentences import TUNING


def add_parser(subparsers, common):
    parser = subparsers.add_parser("eval", parents=[common], help="evaluate a labelled recording or 'sim'")
    parser.add_argument("recording", metavar="RECORDING_DIR|sim")
    parser.add_argument("--text", default=TUNING[0], help="synthetic prompt")
    parser.add_argument("--noise", choices=("none", "low", "high"), default="low")
    parser.add_argument("--wpm", type=float, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--show-text", action="store_true", help="include private recorded text in terminal output"
    )
    parser.set_defaults(func=run)


def run(args):
    try:
        cfg = load_config(args.config)
        if args.recording == "sim":
            if not 0 < args.wpm <= 200 or args.seed < 0:
                raise ValueError("expected positive WPM up to 200 and a nonnegative seed")
            sim = simulate_typing(
                args.text, view=args.view or cfg.tracking.view, noise=args.noise, seed=args.seed, wpm=args.wpm
            )
            if not sim.text.strip():
                raise ValueError("provide at least one supported character")
            report = evaluate(sim.handframes, sim.taps, sim.text, cfg)
            report["simulation"] = {**sim.meta, "noise": args.noise}
        else:
            report = evaluate_recording(load_recording(args.recording), cfg)
            if not args.show_text:
                for key in ("truth", "raw", "corrected"):
                    report["text"].pop(key)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"evaluation failed: {exc}", file=sys.stderr)
        return 1
