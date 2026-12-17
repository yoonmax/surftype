"""Local transport policy and optional app-owned Ollama process."""

from __future__ import annotations

import logging
import os
import shutil
import socket
import subprocess
import time
import urllib.request
from urllib.parse import urlsplit

from ..core.config import AssistantConfig

log = logging.getLogger(__name__)
DEFAULT = "http://127.0.0.1:11434"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def local_opener():
    # Questions must never follow a redirect or an environment-configured proxy.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def local_endpoint(cfg: AssistantConfig) -> str:
    url = urlsplit(cfg.ollama_url)
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "localhost", "::1"}
        or url.username is not None
        or url.password is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        raise ValueError("Ollama must use a loopback HTTP endpoint")
    model = cfg.model.strip().casefold()
    if not model or model.endswith((":cloud", "-cloud")) or "ollama.com/" in model:
        raise ValueError("Choose a locally installed Ollama model")
    host = "[::1]" if url.hostname == "::1" else "127.0.0.1"
    return f"http://{host}:{url.port or 80}"


def _listening() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=0.25):
            return True
    except OSError:
        return False


class LocalServer:
    """Start only the default loopback endpoint. Leave pre-existing services alone."""

    def __init__(self, cfg: AssistantConfig):
        self.cfg = cfg
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        if not self.cfg.auto_start_ollama or self.cfg.backend != "ollama" or self.process is not None:
            return
        binary = shutil.which("ollama")
        if not binary or local_endpoint(self.cfg) != DEFAULT or _listening():
            return
        try:
            self.process = subprocess.Popen(
                [binary, "serve"],
                env={**os.environ, "OLLAMA_NO_CLOUD": "1", "OLLAMA_HOST": "127.0.0.1:11434"},
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            log.warning("Cannot start local Ollama: %s", exc)
            return
        deadline = time.monotonic() + 5
        while self.process.poll() is None and time.monotonic() < deadline:
            if _listening():
                return
            time.sleep(0.05)
        log.warning("Local Ollama is not ready. Recognition can still run.")

    def close(self) -> None:
        child, self.process = self.process, None
        if child is None or child.poll() is not None:
            return
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
