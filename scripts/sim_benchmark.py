"""Held-out landmark simulation. No camera, personal model, assistant or audio."""

import argparse
from itertools import product
from statistics import mean, median

from surftype.core.config import SurfTypeConfig
from surftype.eval import evaluate
from surftype.eval.sentences import HELDOUT
from surftype.sim import simulate_typing


def benchmark(cfg, view, noise, speed, count):
    rows = []
    for seed, text in enumerate(HELDOUT[:count], 100):
        sim = simulate_typing(text, view=view, wpm=speed, noise=noise, seed=seed)
        rows.append(evaluate(sim.handframes, sim.taps, sim.text, cfg))
    n = len(rows)
    ready = sum(r["calibration"] == "calibrated" for r in rows)
    metrics = [mean(r["taps"][k] for r in rows) for k in ("precision", "recall", "f1")]
    metrics += [mean(r["text"][k] for r in rows) for k in ("cer_raw", "cer_corrected", "wer_corrected")]
    times = [median(r[k] for r in rows) for k in ("wpm", "engine_ms_median", "engine_ms_p95")]
    print(
        f"{view:10} {noise:4} {speed:3} {ready:2}/{n:<2}",
        *(f"{m:6.1%}" for m in metrics),
        *(f"{t:6.2f}" for t in times),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=len(HELDOUT), help="sentences per condition")
    args = parser.parse_args()
    if not 1 <= args.count <= len(HELDOUT):
        parser.error(f"count must be in 1..{len(HELDOUT)}")
    cfg = SurfTypeConfig()
    print("SYNTHETIC held-out landmarks. Means over all sentences including failed calibration.")
    print("view       noise set ready      P      R     F1 rawCER corCER corWER    WPM p50_ms p95_ms")
    for view, noise, speed in product(("facing", "egocentric"), ("low", "high"), (20, 40)):
        benchmark(cfg, view, noise, speed, args.count)


if __name__ == "__main__":
    main()
