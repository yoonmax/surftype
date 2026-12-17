"""Ollama REST client (streaming /api/chat) using only the standard library."""

from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator

from ..core.config import AssistantConfig, SurfTypeConfig
from .local import DEFAULT, local_endpoint, local_opener
from .text import ThinkFilter

log = logging.getLogger(__name__)


def build_system_prompt(cfg: AssistantConfig) -> str:
    try:
        return cfg.system_prompt.format(max_sentences=cfg.max_answer_sentences)
    except (KeyError, IndexError, ValueError):
        return cfg.system_prompt.replace("{max_sentences}", str(cfg.max_answer_sentences))


def _model_matches(wanted: str, installed: str) -> bool:
    if wanted == installed:
        return True
    if ":" not in wanted:  # "qwen3" matches "qwen3:latest"
        return installed == f"{wanted}:latest"
    return False


class OllamaClient:
    """Implements ``LLMClient``. Errors never propagate out of ``ask``: they are stored in
    ``last_error`` and the iterator simply ends."""

    def __init__(self, cfg: SurfTypeConfig | AssistantConfig) -> None:
        self.cfg: AssistantConfig = cfg.assistant if isinstance(cfg, SurfTypeConfig) else cfg
        self.base = local_endpoint(self.cfg)
        self._http = local_opener()
        self._history: list[dict[str, str]] = []
        self._lock = threading.Lock()
        self._resp: object | None = None
        self.last_error: str | None = None

    # -- status ---------------------------------------------------------
    def available(self) -> tuple[bool, str]:
        c = self.cfg
        try:
            with self._http.open(self.base + "/api/tags", timeout=c.connect_timeout_s) as r:
                data = json.load(r)
        except (urllib.error.URLError, OSError, ValueError, TimeoutError) as e:
            detail = f"ollama not reachable at {self.base} ({_reason(e)})"
            if c.auto_start_ollama and self.base == DEFAULT:
                return False, f"{detail}. SurfType attempts to start local Ollama when the app launches."
            return False, f"{detail}. Start a local server with ollama serve at the configured address."
        names = [m.get("name") or m.get("model") or "" for m in data.get("models", [])]
        if any(_model_matches(c.model, n) for n in names):
            return True, f"ollama ok, model {c.model}"
        return False, f"model {c.model} is not pulled; run: ollama pull {c.model}"

    # -- conversation ---------------------------------------------------
    def reset_conversation(self) -> None:
        with self._lock:
            self._history.clear()

    def history(self) -> list[dict[str, str]]:
        with self._lock:
            return list(self._history)

    def _trim(self) -> None:
        keep = max(0, self.cfg.keep_context_turns) * 2
        self._history = self._history[-keep:] if keep else []

    def _messages(self, question: str) -> list[dict[str, str]]:
        with self._lock:
            hist = list(self._history)
        keep = max(0, self.cfg.keep_context_turns) * 2
        hist = hist[-keep:] if keep else []
        return [
            {"role": "system", "content": build_system_prompt(self.cfg)},
            *hist,
            {"role": "user", "content": question},
        ]

    def cancel(self) -> None:
        """Abort an in-flight request (from another thread)."""
        r = self._resp
        if r is not None:
            try:
                r.close()  # type: ignore[attr-defined]
            except Exception:
                pass

    def ask(self, question: str) -> Iterator[str]:
        self.last_error = None
        payload = {
            "model": self.cfg.model,
            "messages": self._messages(question),
            "stream": True,
            "think": False,
            "options": {"temperature": self.cfg.temperature},
        }
        req = urllib.request.Request(
            self.base + "/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        tf = ThinkFilter()
        parts: list[str] = []
        completed = False
        try:
            resp = self._http.open(req, timeout=self.cfg.request_timeout_s)
            self._resp = resp
            try:
                for raw in resp:
                    line = raw.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if obj.get("error"):
                        self.last_error = str(obj["error"])
                        break
                    piece = (obj.get("message") or {}).get("content") or ""
                    if piece:
                        text = tf.feed(piece)
                        if text:
                            parts.append(text)
                            yield text
                    if obj.get("done"):
                        completed = True
                        break
            finally:
                self._resp = None
                resp.close()
            tail = tf.flush()
            if tail:
                parts.append(tail)
                yield tail
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = json.loads(e.read().decode() or "{}").get("error", "")
            except Exception:
                pass
            if e.code == 404:
                self.last_error = f"model {self.cfg.model} not found; run: ollama pull {self.cfg.model}"
            else:
                self.last_error = f"ollama HTTP {e.code}: {body or e.reason}"
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            self.last_error = f"ollama not reachable at {self.base} ({_reason(e)})"
        except ValueError as e:
            self.last_error = f"bad response from ollama: {e}"
        except GeneratorExit:
            raise
        if self.last_error:
            log.warning("ollama: %s", self.last_error)
            return
        answer = "".join(parts).strip()
        if completed and answer:
            with self._lock:
                self._history += [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
                self._trim()

    # -- one-shot (used by sentence repair) ---------------------------------
    def complete(self, system: str, user: str, *, max_tokens: int = 120) -> str | None:
        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": max_tokens},
        }
        req = urllib.request.Request(
            self.base + "/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._http.open(req, timeout=min(self.cfg.request_timeout_s, 20.0)) as r:
                content = (json.load(r).get("message") or {}).get("content", "")
        except (urllib.error.URLError, OSError, ValueError, TimeoutError) as e:
            log.warning("ollama one-shot failed: %s", e)
            return None
        f = ThinkFilter()
        return (f.feed(content) + f.flush()).strip() or None


def _reason(e: BaseException) -> str:
    return str(getattr(e, "reason", None) or e)
