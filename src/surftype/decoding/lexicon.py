"""English lexicon from wordfreq with a cached TSV (ARCHITECTURE.md section 6).

Frequencies are stored as log10 in the TSV and exposed as natural-log probabilities.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path

from ..core.config import SurfTypeConfig

_WORD_RE = re.compile(r"^[a-z]+(?:'[a-z]+)*$")
_MEMO: dict[Path, Lexicon] = {}
LN10 = math.log(10.0)


class Lexicon:
    def __init__(self, ln_prob: dict[str, float]) -> None:
        self._lp = ln_prob

    @classmethod
    def from_words(cls, words: Mapping[str, float] | list[str]) -> Lexicon:
        """Injectable lexicon (tests). A mapping gives relative frequencies/counts; a list gives a
        uniform distribution."""
        if not isinstance(words, Mapping):
            words = {w: 1.0 for w in words}
        total = float(sum(words.values()))
        return cls({w.lower(): math.log(f / total) for w, f in words.items() if _WORD_RE.match(w.lower())})

    def __len__(self) -> int:
        return len(self._lp)

    def __contains__(self, w: str) -> bool:
        return w in self._lp

    def logp(self, w: str) -> float | None:
        return self._lp.get(w)

    def items(self):
        return self._lp.items()


def _build(language: str, n: int) -> dict[str, float]:
    from wordfreq import top_n_list, word_frequency

    out: dict[str, float] = {}
    for w in top_n_list(language, n * 2, wordlist="best"):
        if _WORD_RE.match(w):
            f = word_frequency(w, language)
            if f > 0:
                out[w] = round(math.log10(f), 4)
        if len(out) >= n:
            break
    return out


def load_lexicon(cfg: SurfTypeConfig) -> Lexicon:
    """Top ``decoder.lexicon_size`` words, cached as TSV under ``cfg.cache_dir``."""
    path = cfg.cache_dir / f"lexicon_{cfg.decoder.language}_{cfg.decoder.lexicon_size}.tsv"
    if path in _MEMO:
        return _MEMO[path]
    data: dict[str, float] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            w, _, v = line.partition("\t")
            if w and v:
                data[w] = float(v)
    if not data:
        data = _build(cfg.decoder.language, cfg.decoder.lexicon_size)
        path.write_text("".join(f"{w}\t{v:.4f}\n" for w, v in data.items()))
    lex = Lexicon({w: v * LN10 for w, v in data.items()})
    _MEMO[path] = lex
    return lex
