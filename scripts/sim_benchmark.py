"""Held-out landmark simulation. No camera, personal model, assistant or audio."""

import argparse
from dataclasses import replace
from itertools import product
from statistics import mean, median

from surftype.core.config import SurfTypeConfig
from surftype.eval import evaluate
from surftype.eval.sentences import HELDOUT
from surftype.sim import simulate_script, simulate_typing
from surftype.tracking import OneEuroFilter


def filtered_frames(frames, cfg):
    """Exercise the tracker filters on synthetic detections. No video or neural inference."""
    state = {}
    tc = cfg.tracking
    params = (tc.smoothing_min_cutoff, tc.smoothing_beta, tc.smoothing_d_cutoff)
    for hf in frames:
        hands = {}
        for h, obs in hf.hands.items():
            if not obs.tracked:
                continue
            if h not in state or hf.t - state[h][0] > 0.5:
                image = OneEuroFilter(*params, scale=hf.frame_size[0])
                world = OneEuroFilter(*params, scale=1000)
            else:
                _, image, world = state[h]
            state[h] = hf.t, image, world
            hands[h] = replace(
                obs,
                image=image(obs.image, hf.t),
                world=world(obs.world, hf.t),
                raw_image=obs.image,
                raw_world=obs.world,
            )
        yield replace(hf, hands=hands)


def benchmark(cfg, view, noise, speed, count, filters):
    rows = []
    for seed, text in enumerate(HELDOUT[:count], 100):
        sim = simulate_typing(text, view=view, wpm=speed, noise=noise, seed=seed)
        frames = list(filtered_frames(sim.handframes, cfg)) if filters else sim.handframes
        rows.append(evaluate(frames, sim.taps, sim.text, cfg))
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
    parser.add_argument(
        "--tracker-filters", action="store_true", help="apply One Euro filters before recognition"
    )
    parser.add_argument(
        "--idle", action="store_true", help="measure false taps over stationary hands instead"
    )
    args = parser.parse_args()
    if not 1 <= args.count <= len(HELDOUT):
        parser.error(f"count must be in 1..{len(HELDOUT)}")
    cfg = SurfTypeConfig()
    print("Tracker filters:", "enabled" if args.tracker_filters else "disabled")
    if args.idle:
        print("SYNTHETIC idle, 20 seconds per trial. Includes uncalibrated runs.")
        for view, noise in product(("facing", "egocentric"), ("low", "high")):
            ready = events = 0
            for seed in range(args.count):
                sim = simulate_script([("rest", 20)], view=view, noise=noise, seed=seed)
                frames = (
                    list(filtered_frames(sim.handframes, cfg)) if args.tracker_filters else sim.handframes
                )
                result = evaluate(frames, [], "", cfg)
                ready += result["calibration"] == "calibrated"
                events += result["predicted_taps"]
            print(f"{view:10} {noise:4} {ready}/{args.count} ready, {events} false taps", flush=True)
        return
    print("SYNTHETIC held-out landmarks. Means over all sentences including failed calibration.")
    print("view       noise set ready      P      R     F1 rawCER corCER corWER    WPM p50_ms p95_ms")
    for view, noise, speed in product(("facing", "egocentric"), ("low", "high"), (20, 40)):
        benchmark(cfg, view, noise, speed, args.count, args.tracker_filters)


if __name__ == "__main__":
    main()
