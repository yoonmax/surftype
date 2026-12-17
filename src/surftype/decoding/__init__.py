"""Text decoding: lexicon trie + beam search -> raw and corrected text."""

from __future__ import annotations

from ..core.config import SurfTypeConfig
from ..core.interfaces import TextDecoder
from .decoder import WordDecoder
from .lexicon import Lexicon, load_lexicon

__all__ = ["Lexicon", "WordDecoder", "load_lexicon", "make_decoder"]


def make_decoder(cfg: SurfTypeConfig, lexicon: Lexicon | None = None) -> TextDecoder:
    return WordDecoder(cfg.decoder, lexicon if lexicon is not None else load_lexicon(cfg))
