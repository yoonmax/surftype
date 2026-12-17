"""Rule-based per-hand tap detector (ARCHITECTURE.md 5.4).

Three channels per finger (height h3, flexion, signed 2D dip) are combined into a press depth
``p`` in palm-width-equivalent units. A per-finger state machine (IDLE / PRESSING) turns depth
and velocity into candidates, which pass through a per-hand coupling buffer for sympathetic
suppression.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from ..core.config import RecognitionConfig

IDLE, PRESSING = 0, 1
STATE_NAMES = ("idle", "pressing")
PROM_WINDOW_S = 0.25
THUMB_EXCLUSION_S = 0.10
THUMB_HOLD_S = 0.10
_K_ABS = 1.2533  # sigma = 1.2533 * E|x| for a zero-mean Gaussian


@dataclass(slots=True)
class Candidate:
    finger: int  # core Finger value (0 = thumb)
    t: float  # time of peak depth
    t_emit: float
    P: float
    v: float
    duration: float
    chans: tuple[float, float, float]
    onset_idx: int
    hand_speed: float = 0.0
    depth_on: float = 0.0
    v_on: float = 0.0
    probability: float | None = None  # optional learned detector score


class HandTapDetector:
    def __init__(self, cfg: RecognitionConfig) -> None:
        self.cfg = cfg
        self.w = np.asarray(cfg.depth_weights, dtype=np.float64)
        self.fscale = np.array([cfg.thumb_threshold_scale, 1.0, 1.0, 1.0, 1.0])
        self.reset()

    def reset(self) -> None:
        self.t_prev: float | None = None
        self.base = np.zeros((3, 5))
        self.p_s = np.zeros(5)
        self.v = np.zeros(5)
        s0 = self.cfg.tap_min_depth * self.fscale / (self.cfg.tap_noise_k * _K_ABS) * 0.6
        self.abs_p = s0.copy()
        self.abs_v = self.cfg.tap_min_velocity * self.fscale / (self.cfg.tap_noise_k * _K_ABS) * 0.6
        self.state = [IDLE] * 5
        self.t_onset = np.zeros(5)
        self.idx_onset = [0] * 5
        self.peak = np.zeros(5)
        self.t_peak = np.zeros(5)
        self.v_peak = np.zeros(5)
        self.chan_peak = np.zeros((5, 3))
        self.last_t = np.full(5, -9.0)
        self.pending: list[Candidate] = []
        self.stats = {"multi": 0, "sympathetic": 0, "thumb_excluded": 0}
        self.recent: list[Candidate] = []
        self.depth_on = self.cfg.tap_min_depth * self.fscale
        self.v_on = self.cfg.tap_min_velocity * self.fscale
        self.pbuf: deque[tuple[float, np.ndarray]] = deque(maxlen=20)

    # ------------------------------------------------------------------
    def mid_press(self) -> bool:
        return any(s == PRESSING for s in self.state)

    def interrupt(self) -> None:
        """Hand lost / fist / untracked: abandon all in-flight presses."""
        self.state = [IDLE] * 5
        self.pending.clear()
        self.recent.clear()
        self.t_prev = None

    def update(self, idx: int, t: float, chans: np.ndarray, hand_speed: float = 0.0) -> list[Candidate]:
        """chans: (3, 5) = [h3, flexion (rad), signed d2] per finger (thumb first).
        Returns resolved candidates (after sympathetic suppression)."""
        cfg = self.cfg
        if self.t_prev is None or t - self.t_prev > 0.25:
            self.interrupt()
            self.base = chans.copy()
            self.p_s[:] = 0
            self.pbuf.clear()
            self.v[:] = 0
            self.t_prev = t
            return []
        dt = max(t - self.t_prev, 1e-3)
        self.t_prev = t
        comp = np.empty((3, 5))
        comp[0] = self.base[0] - chans[0]
        comp[1] = (chans[1] - self.base[1]) * cfg.flex_scale
        comp[2] = chans[2] - self.base[2]
        p_raw = (self.w @ comp) / self.w.sum()
        p_new = 0.5 * p_raw + 0.5 * self.p_s
        v_new = 0.5 * self.v + 0.5 * (p_new - self.p_s) / dt
        self.p_s, self.v = p_new, v_new
        self.pbuf.append((t, p_new))
        idle = np.array([s == IDLE for s in self.state])
        # adaptive noise estimates from idle, non-moving samples (white-noise: sigma = 1.2533/sqrt2 * E|dp|)
        a_n = 0.02
        quiet = idle & (np.abs(v_new) < self.v_on)
        self.abs_p = np.where(
            quiet & (np.abs(p_new) < 2.0 * self.depth_on),
            (1 - a_n) * self.abs_p + a_n * np.abs(p_new),
            self.abs_p,
        )
        self.abs_v = np.where(quiet, (1 - a_n) * self.abs_v + a_n * np.abs(v_new), self.abs_v)
        self.depth_on = np.maximum(cfg.tap_min_depth * self.fscale, cfg.tap_noise_k * _K_ABS * self.abs_p)
        self.v_on = np.maximum(cfg.tap_min_velocity * self.fscale, cfg.tap_noise_k * _K_ABS * self.abs_v)
        # idle baseline (frozen while pressing or in refractory)
        ab = min(1.0, dt / cfg.baseline_tau_s)
        upd = idle & (t - self.last_t > cfg.tap_refractory_s)
        self.base = np.where(upd[None, :], self.base + ab * (chans - self.base), self.base)

        out: list[Candidate] = []
        for f in range(5):
            if self.state[f] == IDLE:
                if v_new[f] > self.v_on[f] and t - self.last_t[f] > cfg.tap_refractory_s:
                    self.state[f] = PRESSING
                    self.t_onset[f] = t
                    self.idx_onset[f] = idx
                    self.peak[f] = p_new[f]
                    self.t_peak[f] = t
                    self.v_peak[f] = v_new[f]
                    self.chan_peak[f] = comp[:, f]
            else:
                if p_new[f] > self.peak[f]:
                    self.peak[f] = p_new[f]
                    self.t_peak[f] = t
                    self.chan_peak[f] = comp[:, f]
                self.v_peak[f] = max(self.v_peak[f], v_new[f])
                # prominence: peak above the lowest value in the quarter second before it
                lo = min(
                    (pp[f] for tt, pp in self.pbuf if self.t_peak[f] - PROM_WINDOW_S <= tt <= self.t_peak[f]),
                    default=self.peak[f],
                )
                P = self.peak[f] - lo
                if P >= self.depth_on[f] and p_new[f] <= self.peak[f] - cfg.tap_rebound_fraction * P:
                    out.append(
                        Candidate(
                            finger=f,
                            t=float(self.t_peak[f] - min(dt, 0.04)),  # one sample of low-pass lag
                            t_emit=t,
                            P=float(P),
                            v=float(self.v_peak[f]),
                            duration=float(t - self.t_onset[f]),
                            chans=(
                                float(self.chan_peak[f, 0]),
                                float(self.chan_peak[f, 1]),
                                float(self.chan_peak[f, 2]),
                            ),
                            onset_idx=self.idx_onset[f],
                            hand_speed=hand_speed,
                            depth_on=float(self.depth_on[f]),
                            v_on=float(self.v_on[f]),
                        )
                    )
                    self.state[f] = IDLE
                    self.last_t[f] = self.t_peak[f]
                elif (
                    t - self.t_peak[f] > cfg.tap_max_duration_s
                    or t - self.t_onset[f] > 2 * cfg.tap_max_duration_s
                ):
                    self.state[f] = IDLE
                    self.last_t[f] = t - cfg.tap_refractory_s * 0.5
        self.pending.extend(out)
        return self._resolve(t)

    # ------------------------------------------------------------------
    def _resolve(self, now: float) -> list[Candidate]:
        cfg = self.cfg
        hold = cfg.coupling_hold_s
        self.recent = [c for c in self.recent if now - c.t_emit < 0.4]
        done: list[Candidate] = []
        keep: list[Candidate] = []
        for c in self.pending:
            if now - c.t_emit + 1e-9 < (THUMB_HOLD_S if c.finger == 0 else hold):
                keep.append(c)
                continue
            if c.finger == 0:
                # a thumb press while another finger of the hand is active is hand motion, not a space
                if any(
                    o.finger != 0 and abs(o.t - c.t) <= THUMB_EXCLUSION_S for o in self.pending + self.recent
                ):
                    self.stats["thumb_excluded"] += 1
                    self.recent.append(c)
                else:
                    done.append(c)
                continue
            group = [o for o in self.pending + self.recent if o.finger != 0 and abs(o.t - c.t) <= 0.06]
            pmax = max(o.P for o in group)
            strong = {o.finger for o in group if o.P >= cfg.sympathetic_ratio * pmax}
            if len(strong) >= cfg.multi_finger_reject:
                self.stats["multi"] += 1
                self.recent.append(c)
                continue
            if c.P < cfg.sympathetic_ratio * pmax and c is not max(group, key=lambda o: o.P):
                self.stats["sympathetic"] += 1
                self.recent.append(c)
                continue
            done.append(c)
        self.pending = keep
        for c in done:
            self.recent.append(c)
        return done

    def snapshot(self) -> dict:
        return {
            "p": [round(float(x), 4) for x in self.p_s],
            "v": [round(float(x), 3) for x in self.v],
            "depth_on": [round(float(x), 4) for x in self.depth_on],
            "v_on": [round(float(x), 3) for x in self.v_on],
            "state": [STATE_NAMES[s] for s in self.state],
        }


__all__ = ["Candidate", "HandTapDetector"]
