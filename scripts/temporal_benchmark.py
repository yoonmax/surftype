"""Fit on synthetic tuning prompts and compare fresh, held-out typing. No persistent weights."""

from itertools import product
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import torch
from sim_benchmark import filtered_frames

from surftype.core.config import SurfTypeConfig
from surftype.core.serialization import Recording
from surftype.eval import evaluate
from surftype.eval.sentences import HELDOUT, TUNING
from surftype.sim import simulate_script, simulate_typing
from surftype.training.temporal import train_temporal

VIEWS = ("facing", "egocentric")


def fit(cfg, path):
    recordings = []
    for i, (prompt, view) in enumerate(product(TUNING, VIEWS)):
        sim = simulate_typing(prompt, view=view, seed=i, noise="low", wpm=(20, 30, 40)[i % 3])
        recordings.append(
            Recording(
                None,
                {"synthetic": True, "prompt": prompt},
                list(filtered_frames(sim.handframes, cfg)),
                [{"type": "tap", **t} for t in sim.taps],
            )
        )
    print("Training", train_temporal(cfg, recordings, path, epochs=8), flush=True)


def evaluate_set(cfg, view, speed):
    rows = []
    for seed, text in enumerate(HELDOUT, 100):
        sim = simulate_typing(text, view=view, seed=seed, noise="low", wpm=speed)
        rows.append(evaluate(list(filtered_frames(sim.handframes, cfg)), sim.taps, text, cfg))
    scores = [mean(row["taps"][k] for row in rows) for k in ("precision", "recall", "f1")]
    scores.extend(mean(row["text"][k] for row in rows) for k in ("cer_raw", "cer_corrected", "wer_corrected"))
    ms = [
        median(row[k] for row in rows) for k in ("engine_ms_median", "engine_ms_p95", "tap_latency_ms_median")
    ]
    print(
        f"{cfg.recognition.detector:7} {view:10} {speed:3}",
        *(f"{x:6.1%}" for x in scores),
        *(f"{t:6.2f}" for t in ms),
        flush=True,
    )


def main():
    torch.set_num_threads(1)
    print("SYNTHETIC low-noise held-out prompts, tracker filters enabled. No camera or AI assistant.")
    with TemporaryDirectory() as tmp:
        cfg = SurfTypeConfig(data_dir=tmp)
        path = Path(tmp) / "trial.npz"
        fit(cfg, path)
        cfg.recognition.learned_model_path = str(path)
        print("method  view       wpm      P      R     F1 rawCER corCER corWER p50_ms p95_ms tap_ms")
        for view, speed, detector in product(VIEWS, (20, 40), ("rule", "learned")):
            cfg.recognition.detector = detector
            evaluate_set(cfg, view, speed)
        cfg.recognition.detector = "learned"
        for view, noise in product(VIEWS, ("low", "high")):
            total = ready = 0
            for seed in range(10, 20):
                sim = simulate_script([("rest", 20)], view=view, seed=seed, noise=noise)
                row = evaluate(list(filtered_frames(sim.handframes, cfg)), [], "", cfg)
                ready += row["calibration"] == "calibrated"
                total += row["predicted_taps"]
            print(f"learned idle {view:10} {noise:4} {ready}/10 ready, {total} false taps", flush=True)


if __name__ == "__main__":
    main()
