"""Text helpers for model output: reasoning-block stripping, markdown removal, sentence splitting."""

from __future__ import annotations

import re

_OPEN, _CLOSE = "<think>", "</think>"


class ThinkFilter:
    """Streaming remover of ``<think>...</think>`` blocks, safe across chunk boundaries."""

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, chunk: str) -> str:
        self._buf += chunk
        out: list[str] = []
        while True:
            if self._in_think:
                i = self._buf.find(_CLOSE)
                if i < 0:
                    # keep a tail that could be the start of the closing tag
                    self._buf = self._buf[-(len(_CLOSE) - 1) :]
                    break
                self._buf = self._buf[i + len(_CLOSE) :].lstrip("\n")
                self._in_think = False
            else:
                i = self._buf.find(_OPEN)
                if i >= 0:
                    out.append(self._buf[:i])
                    self._buf = self._buf[i + len(_OPEN) :]
                    self._in_think = True
                    continue
                keep = _partial_suffix(self._buf, _OPEN)
                out.append(self._buf[: len(self._buf) - keep])
                self._buf = self._buf[len(self._buf) - keep :]
                break
        return "".join(out)

    def flush(self) -> str:
        rest = "" if self._in_think else self._buf
        self._buf = ""
        self._in_think = False
        return rest


def _partial_suffix(s: str, tag: str) -> int:
    for n in range(min(len(tag) - 1, len(s)), 0, -1):
        if s.endswith(tag[:n]):
            return n
    return 0


def strip_think(text: str) -> str:
    """Remove complete (and a trailing unterminated) think block from a full string."""
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.S)
    return re.sub(r"<think>.*$", "", text, flags=re.S).strip()


_MD_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"```.*?```", re.S), " "),
    (re.compile(r"`([^`]*)`"), r"\1"),
    (re.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),
    (re.compile(r"^\s*>\s?", re.M), ""),
    (re.compile(r"^\s*[-*+]\s+", re.M), ""),
    (re.compile(r"^\s*\d+[.)]\s+", re.M), ""),
    (re.compile(r"(\*\*|__)(.+?)\1", re.S), r"\2"),
    (re.compile(r"(?<![\w*])\*(?!\s)([^*\n]+?)\*(?![\w*])"), r"\1"),
    (re.compile(r"(?<![\w_])_(?!\s)([^_\n]+?)_(?![\w_])"), r"\1"),
    (re.compile(r"^\s*([-*_]\s*){3,}$", re.M), ""),
]


def strip_markdown(text: str) -> str:
    for pat, rep in _MD_RULES:
        text = pat.sub(rep, text)
    text = text.replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip()


def speakable(text: str) -> str:
    return strip_markdown(strip_think(text))


_ABBREV = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e", "no", "approx"}
_END = re.compile(r"([.!?]+[\"')\]]*)(\s+|$)|\n+")


class SentenceSplitter:
    """Accumulates streamed text and returns completed sentences as they appear."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> list[str]:
        self._buf += chunk
        out: list[str] = []
        start = 0
        for m in _END.finditer(self._buf):
            if m.group(0).strip() == "":  # newline boundary
                end = m.end()
            else:
                if m.end() == len(self._buf) and not m.group(2):
                    break  # terminator at the very end: wait, might be "3." of "3.5"
                head = self._buf[start : m.start()].split()
                last = head[-1].lower().rstrip(".") if head else ""
                if last in _ABBREV and m.group(1) == "." or (len(last) == 1 and last.isalpha() and m.group(1) == "."):
                    continue
                end = m.end()
            sent = self._buf[start:end].strip()
            if sent:
                out.append(sent)
            start = end
        self._buf = self._buf[start:]
        return out

    def flush(self) -> str | None:
        rest = self._buf.strip()
        self._buf = ""
        return rest or None
