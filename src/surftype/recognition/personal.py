"""Per-(hand, finger, key) tap-offset Gaussians fitted from labelled taps, with shrinkage toward
the layout defaults (ARCHITECTURE.md 5.5)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.layout import KEY_FINGER, home_pos, key_pos
from ..core.types import Finger, Handedness


@dataclass
class KeyGaussian:
    mu: tuple[float, float]
    cov: tuple[tuple[float, float], tuple[float, float]]
    n: int = 0


class PersonalKeyModel:
    def __init__(self, prior_sigma: float = 0.45, kappa: float = 5.0) -> None:
        self.prior_sigma = prior_sigma
        self.kappa = kappa  # pseudo-count of the prior
        self.params: dict[tuple[str, int, str], KeyGaussian] = {}

    def get(self, hand: Handedness, finger: Finger, key: str) -> KeyGaussian | None:
        return self.params.get((hand.value, int(finger), key))

    def fit(self, samples: Iterable[tuple[Handedness, Finger, str, tuple[float, float]]]) -> PersonalKeyModel:
        """samples: (hand, finger, key, offset) with offsets as in TapEvent.offset."""
        groups: dict[tuple[str, int, str], list[tuple[float, float]]] = defaultdict(list)
        for hand, finger, key, off in samples:
            groups[(hand.value, int(finger), key)].append(off)
        for (hv, fv, key), offs in groups.items():
            hand, finger = Handedness(hv), Finger(fv)
            hx, hy = home_pos(hand, finger)
            kx, ky = key_pos(key)
            mu0 = np.array([kx - hx, ky - hy])
            x = np.asarray(offs, dtype=float)
            n = len(x)
            mean = x.mean(axis=0)
            scatter = ((x - mean).T @ (x - mean)) if n > 1 else np.zeros((2, 2))
            k = self.kappa
            mu = (n * mean + k * mu0) / (n + k)
            diff = (mean - mu0)[:, None]
            cov0 = np.eye(2) * self.prior_sigma**2
            cov = (scatter + k * cov0 + (n * k / (n + k)) * (diff @ diff.T)) / (n + k)
            cov += np.eye(2) * 1e-4
            self.params[(hv, fv, key)] = KeyGaussian(
                (float(mu[0]), float(mu[1])),
                ((float(cov[0, 0]), float(cov[0, 1])), (float(cov[1, 0]), float(cov[1, 1]))),
                n,
            )
        return self

    def save(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        rows = [
            {"hand": h, "finger": f, "key": k, "mu": list(g.mu), "cov": [list(r) for r in g.cov], "n": g.n}
            for (h, f, k), g in sorted(self.params.items())
        ]
        p.write_text(
            json.dumps({"version": 1, "prior_sigma": self.prior_sigma, "kappa": self.kappa, "keys": rows})
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> PersonalKeyModel:
        d = json.loads(Path(path).expanduser().read_text())
        if d.get("version") != 1 or not d.get("keys"):
            raise ValueError("unsupported or empty personal key model")
        m = cls(d.get("prior_sigma", 0.45), d.get("kappa", 5.0))
        for r in d["keys"]:
            hand, finger = Handedness(r["hand"]), Finger(r["finger"])
            mu, cov = np.asarray(r["mu"], dtype=float), np.asarray(r["cov"], dtype=float)
            if (
                r["key"] not in KEY_FINGER
                or finger == Finger.THUMB
                or mu.shape != (2,)
                or cov.shape != (2, 2)
                or not np.isfinite(mu).all()
                or not np.isfinite(cov).all()
                or not np.allclose(cov.T, cov)
                or np.linalg.eigvalsh(cov).min() <= 0
            ):
                raise ValueError("invalid key model distribution")
            m.params[(hand.value, int(finger), r["key"])] = KeyGaussian(
                (float(mu[0]), float(mu[1])),
                ((float(cov[0, 0]), float(cov[0, 1])), (float(cov[1, 0]), float(cov[1, 1]))),
                r.get("n", 0),
            )
        return m
