"""Probabilistic key mapping: tap offset -> ranked KeyCandidates (ARCHITECTURE.md 5.5)."""

from __future__ import annotations

import numpy as np

from ..core.config import RecognitionConfig
from ..core.layout import KEY_FINGER, LETTERS, home_pos, key_pos, keys_of_hand
from ..core.types import SPACE, Finger, Handedness, KeyCandidates, TapEvent
from .personal import PersonalKeyModel

LOGP_CUTOFF = -12.0
MAX_CANDIDATES = 8


class KeyMapper:
    def __init__(self, cfg: RecognitionConfig, personal: PersonalKeyModel | None = None) -> None:
        self.cfg = cfg
        self.personal = personal
        self._tables: dict[
            tuple[Handedness, Finger], tuple[list[str], np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = {}

    def _table(self, hand: Handedness, finger: Finger):
        tab = self._tables.get((hand, finger))
        if tab is not None:
            return tab
        keys = keys_of_hand(hand)
        hx, hy = home_pos(hand, finger)
        mu = np.zeros((len(keys), 2))
        icov = np.zeros((len(keys), 2, 2))
        logdet = np.zeros(len(keys))
        prior = np.zeros(len(keys))
        s2 = self.cfg.key_sigma**2
        for i, k in enumerate(keys):
            kx, ky = key_pos(k)
            m = np.array([kx - hx, ky - hy])
            cov = np.eye(2) * s2
            if self.personal is not None:
                g = self.personal.get(hand, finger, k)
                if g is not None:
                    m = np.array(g.mu)
                    cov = np.array(g.cov)
            mu[i] = m
            icov[i] = np.linalg.inv(cov)
            logdet[i] = np.log(np.linalg.det(cov))
            if KEY_FINGER[k] != (hand, finger):
                prior[i] += self.cfg.other_finger_logprob
            if k not in LETTERS:
                prior[i] += self.cfg.rare_key_logprob
        self._tables[(hand, finger)] = (keys, mu, icov, logdet, prior)
        return self._tables[(hand, finger)]

    def map(self, tap: TapEvent) -> KeyCandidates:
        if tap.finger is Finger.THUMB:
            return KeyCandidates(tap, [(SPACE, 0.0)])
        keys, mu, icov, logdet, prior = self._table(tap.hand, tap.finger)
        d = np.asarray(tap.offset) - mu
        maha = np.einsum("ki,kij,kj->k", d, icov, d)
        logp = -0.5 * maha - 0.5 * logdet - np.log(2 * np.pi) + prior
        mx = logp.max()
        logp = logp - (mx + np.log(np.exp(logp - mx).sum()))
        order = np.argsort(-logp)[:MAX_CANDIDATES]
        cands = [(keys[i], float(logp[i])) for i in order if logp[i] > LOGP_CUTOFF]
        return KeyCandidates(tap, cands)
