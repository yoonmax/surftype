"""Word-level beam search over the trie (ARCHITECTURE.md section 6).

score = sum log p(char | tap) + lm_weight * ln P(word) + literal_bonus * [word == raw]
with two edit operations: skip a tap (false tap) and insert one letter without a tap (missed
tap, at most once per word). An out-of-vocabulary literal hypothesis (the per-tap argmax string)
competes with the dictionary words.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..core.config import DecoderConfig
from .trie import Node, Trie


@dataclass(slots=True)
class _Hyp:
    score: float
    node: Node
    text: str
    ins: int


def _prune(hyps: dict[tuple[int, str], _Hyp], width: int, lm_w: float) -> list[_Hyp]:
    ranked = sorted(hyps.values(), key=lambda h: h.score + lm_w * h.node.best, reverse=True)
    return ranked[:width]


def _add(table: dict[tuple[int, str], _Hyp], h: _Hyp) -> None:
    key = (id(h.node), h.text + str(h.ins))
    cur = table.get(key)
    if cur is None or h.score > cur.score:
        table[key] = h


def decode_word(
    trie: Trie, taps: list[dict[str, float]], cfg: DecoderConfig, raw: str | None = None
) -> list[tuple[str, float]]:
    """taps: per tap {char: log p} for characters in [a-z']. Returns [(word, score)] best first."""
    lm_w = cfg.lm_weight
    n = len(taps)
    if raw is None:
        raw = "".join(max(t, key=t.get) if t else "" for t in taps)
    beam = [_Hyp(0.0, trie.root, "", 0)]

    def insertions(hyps: list[_Hyp]) -> list[_Hyp]:
        out = list(hyps)
        for h in hyps:
            if h.ins == 0 and h.node.children:
                for ch, child in h.node.children.items():
                    out.append(_Hyp(h.score + cfg.deletion_penalty, child, h.text + ch, 1))
        return out

    for i in range(n):
        cand = insertions(beam)
        table: dict[tuple[int, str], _Hyp] = {}
        tap = taps[i]
        for h in cand:
            _add(table, _Hyp(h.score + cfg.insertion_penalty, h.node, h.text, h.ins))  # skip tap
            for ch, lp in tap.items():
                child = h.node.children.get(ch)
                if child is not None:
                    _add(table, _Hyp(h.score + lp, child, h.text + ch, h.ins))
        beam = _prune(table, cfg.beam_width, lm_w)
        if not beam:
            break
    final = insertions(beam) if beam else []
    best: dict[str, float] = {}
    for h in final:
        if h.node.lp is None or not h.text or len(h.text) <= h.ins:
            continue
        s = h.score + lm_w * h.node.lp + (cfg.literal_bonus if h.text == raw else 0.0)
        if s > best.get(h.text, -1e18):
            best[h.text] = s
    if cfg.allow_oov_literal and raw and raw not in best and n > 0 and len(raw) == n:
        lit = sum(max(t.values()) for t in taps) + cfg.oov_penalty + cfg.literal_bonus
        best[raw] = lit
    return sorted(best.items(), key=lambda kv: kv[1], reverse=True)
