"""Draw simulator frames to PNG for visual sanity checks.

uv run python -m surftype.sim.render --out DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..core.types import Handedness, HandFrame
from .simulator import simulate_gestures, simulate_typing

BONES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (0, 17),
    (17, 18),
    (18, 19),
    (19, 20),
]
COLOURS = {Handedness.LEFT: (255, 160, 60), Handedness.RIGHT: (60, 180, 255)}


def draw_frame(hf: HandFrame, scale: float = 1.0) -> np.ndarray:
    w, h = hf.frame_size
    img = np.full((int(h * scale), int(w * scale), 3), 30, np.uint8)
    for hand, ob in hf.hands.items():
        pts = (ob.image[:, :2] * np.array([w, h]) * scale).astype(int)
        col = COLOURS[hand]
        for a, b in BONES:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), col, 2, cv2.LINE_AA)
        for i, p in enumerate(pts):
            cv2.circle(img, tuple(p), 4 if i in (4, 8, 12, 16, 20) else 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(img, hand.value, tuple(pts[0] + [-20, 30]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    return img


def render_samples(out: Path, seed: int = 3) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for view in ("facing", "egocentric"):
        res = simulate_typing("the quick brown fox", view=view, seed=seed, noise="low")
        taps = res.taps
        picks = {"rest": res.handframes[20]}
        for tp in (taps[2], taps[8]):
            i = int(np.argmin([abs(f.t - tp["t"]) for f in res.handframes]))
            picks[f"tap_{tp['hand']}_{tp['key']}"] = res.handframes[i]
        g = simulate_gestures([("fist", "both", 1.0)], view=view, seed=seed)
        gi = int(np.argmin([abs(f.t - (g.gestures[0]["t0"] + 0.7)) for f in g.handframes]))
        picks["fist_both"] = g.handframes[gi]
        for name, hf in picks.items():
            p = out / f"{view}_{name}.png"
            cv2.imwrite(str(p), draw_frame(hf, 0.75))
            paths.append(p)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    for p in render_samples(Path(a.out), a.seed):
        print(p)


if __name__ == "__main__":
    main()
