"""Fit a local key model, optionally comparing against an untouched set of prompts."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean
from uuid import uuid4

from ..core.config import SurfTypeConfig, load_config
from ..core.serialization import Recording, load_recording
from ..core.types import SPACE, KeyCandidates
from ..eval import evaluate_recording, truth_from_recording
from ..recognition import PersonalKeyModel, make_engine
from .alignment import align_prompt, align_timed


def add_parser(subparsers, common):
    parser = subparsers.add_parser(
        "train", parents=[common], help="fit a private key model from labelled recordings"
    )
    parser.add_argument("recordings", nargs="+", metavar="RECORDING_DIR")
    parser.add_argument(
        "--holdout", nargs="+", default=[], metavar="DIR", help="separate recordings with unseen prompts"
    )
    parser.add_argument(
        "--temporal", action="store_true", help="train an optional Conv1D/GRU tap detector from timed labels"
    )
    parser.add_argument("--epochs", type=int, default=8, help="temporal training passes (default 8)")
    parser.set_defaults(func=run)


def _load(paths: list[str], seen: set[bytes]) -> list[Recording]:
    recordings = []
    for path in paths:
        directory = Path(path).expanduser()
        with (directory / "handframes.jsonl").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").digest()
        if digest in seen:
            raise ValueError("duplicate landmark recording across inputs")
        seen.add(digest)
        rec = load_recording(directory)
        if not rec.handframes or not truth_from_recording(rec)[1].strip():
            raise ValueError("each recording needs handframes and a prompt or timed labels")
        recordings.append(rec)
    return recordings


def _prompts(records: list[Recording]) -> set[str]:
    return {" ".join(truth_from_recording(r)[1].casefold().split()) for r in records}


def _scores(records: list[Recording], cfg: SurfTypeConfig) -> dict:
    rows = [evaluate_recording(r, cfg) for r in records]
    result = {
        key: mean(row["text"][key] for row in rows)
        for key in ("cer_raw", "cer_corrected", "wer_raw", "wer_corrected")
    }
    if all(row["taps"] is not None for row in rows):
        for key in ("precision", "recall", "f1"):
            result[f"tap_{key}"] = mean(row["taps"][key] for row in rows)
    return result


def train(
    cfg: SurfTypeConfig, inputs: list[str], holdout: list[str], *, temporal: bool = False, epochs: int = 8
) -> dict:
    seen = set()
    records = _load(inputs, seen)
    test = _load(holdout, seen)
    if _prompts(records) & _prompts(test):
        raise ValueError("use unseen prompts for held-out evaluation")
    kinds = {bool(r.meta.get("synthetic")) for r in records + test}
    if len(kinds) != 1:
        raise ValueError("keep synthetic and recorded sessions separate")
    # Never let an existing personal model influence the training labels or baseline.
    baseline = replace(cfg, recognition=replace(cfg.recognition, personal_key_model_path="", detector="rule"))
    if temporal:
        from .temporal import train_temporal

        path = cfg.models_dir / f"temporal-{uuid4().hex}.npz"
        counts = train_temporal(baseline, records, path, epochs)
        result = {
            "label": "synthetic" if True in kinds else "recorded",
            "detector": "learned",
            "samples": counts,
            "model": str(path),
            "holdout": None,
        }
        if test:
            learned = replace(
                baseline,
                recognition=replace(baseline.recognition, detector="learned", learned_model_path=str(path)),
            )
            result["holdout"] = {
                "recordings": len(test),
                "baseline": _scores(test, baseline),
                "learned": _scores(test, learned),
            }
        return result

    samples = []
    counts = {"timed": 0, "weak": 0}
    for rec in records:
        engine = make_engine(baseline)
        engine.start_calibration()
        keys = [k for hf in rec.handframes for k in engine.process(hf) if isinstance(k, KeyCandidates)]
        labels, text, tolerance = truth_from_recording(rec)
        pairs = align_timed(keys, labels, tolerance) if labels else align_prompt(keys, text)
        usable = [(tap.hand, tap.finger, key, tap.offset) for tap, key in pairs if key != SPACE]
        if not usable:
            raise ValueError(
                "no reliable training matches for a recording. Include a still lead-in and check labels"
            )
        counts["timed" if labels else "weak"] += len(usable)
        samples.extend(usable)

    model = PersonalKeyModel(prior_sigma=baseline.recognition.key_sigma).fit(samples)
    path = cfg.models_dir / f"personal-{uuid4().hex}.json"
    model.save(path)
    report = {
        "label": "synthetic" if True in kinds else "recorded",
        "samples": counts,
        "fitted_keys": len(model.params),
        "model": str(path),
        "holdout": None,
    }
    if test:
        adapted = replace(
            baseline, recognition=replace(baseline.recognition, personal_key_model_path=str(path))
        )
        report["holdout"] = {
            "recordings": len(test),
            "baseline": _scores(test, baseline),
            "personal": _scores(test, adapted),
        }
    return report


def run(args):
    try:
        report = train(
            load_config(args.config),
            args.recordings,
            args.holdout,
            temporal=args.temporal,
            epochs=args.epochs,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"training failed: {exc}", file=sys.stderr)
        return 1
