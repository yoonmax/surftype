"""Application wiring (pipeline runtime). ``Pipeline`` is imported lazily to keep ``import surftype.app`` light."""

from __future__ import annotations

from typing import Any


def __getattr__(name: str) -> Any:
    if name == "Pipeline":
        from .runtime import Pipeline

        return Pipeline
    raise AttributeError(name)


__all__ = ["Pipeline"]
