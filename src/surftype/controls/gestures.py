"""Fist-hold gesture state machine (ARCHITECTURE.md 5.6).

Both fists held -> SUBMIT (once; hands must open to re-arm). Right fist only held -> BACKSPACE
(repeating). Left fist only held -> CLEAR (once). Taps are suppressed while a fist is closed and
for ``reopen_guard_s`` after one opens.
"""

from __future__ import annotations

from ..core.config import GestureConfig
from ..core.types import ControlAction, ControlEvent, Handedness

L, R = Handedness.LEFT, Handedness.RIGHT
HYSTERESIS = 1.15
MIN_FIST_FRAMES = 2


class GestureRecognizer:
    def __init__(self, cfg: GestureConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.fist = {L: False, R: False}
        self._frames = {L: 0, R: 0}
        self._opened_at = {L: -9.0, R: -9.0}
        self._config_since = 0.0
        self._config: tuple[bool, bool] = (False, False)
        self._fired = False  # a one-shot already fired for the current fist configuration
        self._next_repeat = 0.0
        self._submitted = False
        self._last_t: float | None = None

    def update(self, t: float, curls: dict[Handedness, float | None]) -> list[ControlEvent]:
        """curls: curl value per hand, or None when the hand is not (reliably) observed."""
        if not self.cfg.enabled:
            return []
        if self._last_t is not None and t - self._last_t > 0.25:
            self._config_since = t
            self._next_repeat = t + self.cfg.backspace_hold_s
        self._last_t = t
        thr = self.cfg.fist_curl_threshold
        for h in (L, R):
            c = curls.get(h)
            if c is None:
                was = self.fist[h]
                self.fist[h] = False
                self._frames[h] = 0
                if was:
                    self._opened_at[h] = t
                continue
            if self.fist[h]:
                if c > thr * HYSTERESIS:
                    self.fist[h] = False
                    self._frames[h] = 0
                    self._opened_at[h] = t
            else:
                self._frames[h] = self._frames[h] + 1 if c < thr else 0
                if self._frames[h] >= MIN_FIST_FRAMES:
                    self.fist[h] = True
        cfg_now = (self.fist[L], self.fist[R])
        # Losing sight of a closed hand is not evidence of release. Never turn
        # a two-fist submit into a repeat submit or a one-fist edit on dropout.
        if self._submitted:
            if all(curls.get(h) is not None and curls[h] > thr * HYSTERESIS for h in (L, R)):
                self._submitted = False
            else:
                return []
        if cfg_now != self._config:
            self._config = cfg_now
            self._config_since = t
            self._fired = False
            self._next_repeat = t + self.cfg.backspace_hold_s
        held = t - self._config_since
        ev: list[ControlEvent] = []
        if cfg_now == (True, True):
            if not self._fired and held >= self.cfg.submit_hold_s:
                self._fired = True
                self._submitted = True
                ev.append(ControlEvent(ControlAction.SUBMIT, t, "gesture:both_fists"))
        elif cfg_now == (False, True):
            if held >= self.cfg.backspace_hold_s and t >= self._next_repeat:
                ev.append(ControlEvent(ControlAction.BACKSPACE, t, "gesture:right_fist"))
                self._next_repeat = t + self.cfg.backspace_repeat_s
        elif cfg_now == (True, False) and not self._fired and held >= self.cfg.clear_hold_s:
            self._fired = True
            ev.append(ControlEvent(ControlAction.CLEAR, t, "gesture:left_fist"))
        return ev

    def taps_suppressed(self, t: float, hand: Handedness | None = None) -> bool:
        """True while any fist is closed or within the reopen guard (either hand: typing with one
        hand while the other makes a fist is not intentional typing)."""
        if not self.cfg.enabled:
            return False
        hands = (L, R)
        return any(self.fist[h] or t - self._opened_at[h] < self.cfg.reopen_guard_s for h in hands)
