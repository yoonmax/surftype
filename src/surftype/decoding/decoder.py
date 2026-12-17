"""WordDecoder: KeyCandidates -> raw and corrected text. Raw and corrected are strictly separate."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

from ..core.config import DecoderConfig
from ..core.types import SPACE, KeyCandidates, TextState, WordHypothesis
from .beam import decode_word
from .lexicon import Lexicon
from .trie import Trie

PUNCT = ",./;'"
PUNCT_P = 0.6
LETTER_KEYS = frozenset("abcdefghijklmnopqrstuvwxyz'")


def _key_char(kc: KeyCandidates) -> str:
    b = kc.best
    return " " if b == SPACE else (b if len(b) == 1 else "")


@dataclass
class _Word:
    taps: list[KeyCandidates]
    text: str = ""
    alts: list[WordHypothesis] = field(default_factory=list)
    ambiguous: bool = False
    confidence: float = 1.0
    space_after: bool = False
    override: str | None = None  # user-accepted alternative

    @property
    def raw(self) -> str:
        return "".join(_key_char(k) for k in self.taps)


@lru_cache(maxsize=2)
def _shared_trie(lexicon: Lexicon) -> Trie:
    """Tries are immutable during decoding. Reuse them across isolated sessions."""
    return Trie(lexicon)


class WordDecoder:
    def __init__(self, cfg: DecoderConfig, lexicon: Lexicon) -> None:
        self.cfg = cfg
        self.trie = _shared_trie(lexicon)
        self._words: list[_Word] = []
        self._cur = _Word([])
        self._cur_dirty = True

    # ---------------------------------------------------------------- decoding
    def _decode(self, w: _Word) -> None:
        taps = w.taps
        if not taps:
            w.text, w.alts, w.ambiguous, w.confidence = "", [], False, 1.0
            return
        # trailing punctuation emitted literally when the tap is confidently a punctuation key
        tail = ""
        body = list(taps)
        while (
            len(body) > 1 and _key_char(body[-1]) in PUNCT and math.exp(body[-1].candidates[0][1]) > PUNCT_P
        ):
            tail = _key_char(body[-1]) + tail
            body.pop()
        if any(_key_char(k) not in LETTER_KEYS for k in body):
            # digits / symbols inside the word: no dictionary decoding, keep what was typed
            lit = "".join(_key_char(k) for k in body)
            w.text, w.alts, w.ambiguous, w.confidence = (
                lit + tail,
                [WordHypothesis(lit + tail, 0.0)],
                False,
                1.0,
            )
            return
        letter_taps = [{c: lp for c, lp in k.candidates if c in LETTER_KEYS} for k in body]
        raw = "".join(_key_char(k) for k in body)
        res = decode_word(self.trie, letter_taps, self.cfg, raw)
        if not res:
            w.text, w.alts, w.ambiguous, w.confidence = (
                raw + tail,
                [WordHypothesis(raw + tail, 0.0)],
                False,
                0.0,
            )
            return
        top = res[: max(2, self.cfg.max_alternatives)]
        w.alts = [WordHypothesis(t + tail, float(s)) for t, s in top]
        w.text = w.alts[0].text
        w.ambiguous = len(top) > 1 and (top[0][1] - top[1][1]) < self.cfg.ambiguity_margin
        mx = top[0][1]
        z = sum(math.exp(s - mx) for _, s in top)
        w.confidence = 1.0 / z
        if w.override is not None:
            w.text = w.override
            w.ambiguous = False

    def _refresh_cur(self) -> None:
        if self._cur_dirty:
            self._decode(self._cur)
            self._cur_dirty = False

    # ---------------------------------------------------------------- TextDecoder
    def _commit(self) -> None:
        if not self._cur.taps:
            return
        self._refresh_cur()
        if self._words and not self._words[-1].space_after:
            self._words[-1].space_after = True
        self._words.append(self._cur)
        self._cur = _Word([])
        self._cur_dirty = True

    def push(self, kc: KeyCandidates) -> TextState:
        if kc.best == SPACE:
            if self._cur.taps:
                self._commit()
                self._words[-1].space_after = True
            elif self._words:
                self._words[-1].space_after = True
        elif len(kc.best) == 1:
            if not self._cur.taps and self._words and not self._words[-1].space_after:
                self._words[-1].space_after = True
            self._cur.taps.append(kc)
            self._cur.override = None
            self._cur_dirty = True
        return self.state()

    def backspace(self) -> TextState:
        if self._cur.taps:
            self._cur.taps.pop()
            self._cur.override = None
            self._cur_dirty = True
        elif self._words:
            last = self._words.pop()
            if not last.space_after and last.taps:
                last.taps.pop()
            last.space_after = False
            last.override = None
            self._cur = last
            self._cur_dirty = True
        return self.state()

    def delete_word(self) -> TextState:
        if self._cur.taps:
            self._cur = _Word([])
            self._cur_dirty = True
        elif self._words:
            self._words.pop()
        return self.state()

    def clear(self) -> TextState:
        self._words.clear()
        self._cur = _Word([])
        self._cur_dirty = True
        return self.state()

    def accept_alternative(self, index: int) -> TextState:
        target = self._review_word()
        if target is not None:
            if target is self._cur:
                self._refresh_cur()
            if 0 <= index < len(target.alts):
                target.override = target.alts[index].text
                target.text = target.override
                target.ambiguous = False
        return self.state()

    def finalize(self) -> TextState:
        self._commit()
        return self.state()

    def _review_word(self) -> _Word | None:
        self._refresh_cur()
        for word in self._words:
            if word.ambiguous:
                return word
        return self._cur if self._cur.taps else (self._words[-1] if self._words else None)

    def state(self) -> TextState:
        self._refresh_cur()
        raw = "".join(w.raw + (" " if w.space_after else "") for w in self._words) + self._cur.raw
        corr = "".join(w.text + (" " if w.space_after else "") for w in self._words) + self._cur.text
        src = self._review_word()
        alts = list(src.alts) if src else []
        return TextState(
            raw=raw,
            corrected=corr,
            pending_word_taps=len(self._cur.taps),
            alternatives=alts,
            ambiguous=bool(src.ambiguous) if src else False,
            confidence=float(src.confidence) if src else 1.0,
        )
