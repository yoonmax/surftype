"""Local AI assistant: Ollama client, answer text helpers, optional question repair."""

from __future__ import annotations

from ..core.config import SurfTypeConfig
from ..core.interfaces import LLMClient
from .ollama import OllamaClient
from .repair import SentenceRepairer, make_repairer
from .text import SentenceSplitter, ThinkFilter, speakable, strip_markdown, strip_think


def make_llm(cfg: SurfTypeConfig) -> LLMClient:
    if cfg.assistant.backend == "ollama":
        return OllamaClient(cfg)
    raise ValueError(f"unknown assistant backend: {cfg.assistant.backend!r}")


__all__ = [
    "OllamaClient",
    "SentenceRepairer",
    "SentenceSplitter",
    "ThinkFilter",
    "make_llm",
    "make_repairer",
    "speakable",
    "strip_markdown",
    "strip_think",
]
