"""Character trie over the lexicon, with the best descendant log-probability per node."""

from __future__ import annotations

from .lexicon import Lexicon


class Node:
    __slots__ = ("children", "lp", "best")

    def __init__(self) -> None:
        self.children: dict[str, Node] = {}
        self.lp: float | None = None  # ln P(word) if a word ends here
        self.best: float = -1e9  # max lp in the subtree (including this node)


class Trie:
    def __init__(self, lexicon: Lexicon) -> None:
        self.root = Node()
        for w, lp in lexicon.items():
            node = self.root
            path = [node]
            for ch in w:
                nxt = node.children.get(ch)
                if nxt is None:
                    nxt = node.children[ch] = Node()
                node = nxt
                path.append(node)
            node.lp = lp
            for p in path:
                if lp > p.best:
                    p.best = lp
        self.lexicon = lexicon
