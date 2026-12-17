"""Optional LLM repair of a decoded question (only when ``assistant.correct_question_with_llm``)."""

from __future__ import annotations

import re

from ..core.config import SurfTypeConfig
from .ollama import OllamaClient

REPAIR_PROMPT = (
    "You fix typos in a sentence that was typed on an invisible keyboard. "
    "Correct only spelling and obvious wrong-key letters. Do NOT add, remove or reorder words, "
    "do not add information, do not answer the sentence, do not explain. "
    "Reply with the corrected sentence only."
)


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower())


def accept_repair(original: str, repaired: str | None) -> str | None:
    """Guard against the model adding content: same word count (+-1), bounded length."""
    if not repaired:
        return None
    repaired = repaired.strip().strip('"').strip()
    if "\n" in repaired or len(repaired) > len(original) * 1.3 + 8:
        return None
    ow, rw = _words(original), _words(repaired)
    if not rw or abs(len(rw) - len(ow)) > 1:
        return None
    return repaired


class SentenceRepairer:
    def __init__(self, client: OllamaClient) -> None:
        self.client = client

    def repair(self, text: str) -> str | None:
        """Returns the repaired sentence, or None if unavailable/rejected/unchanged."""
        out = accept_repair(text, self.client.complete(REPAIR_PROMPT, text))
        if out is None or out == text:
            return None
        return out


def make_repairer(cfg: SurfTypeConfig) -> SentenceRepairer | None:
    if not cfg.assistant.correct_question_with_llm or cfg.assistant.backend != "ollama":
        return None
    return SentenceRepairer(OllamaClient(cfg))
