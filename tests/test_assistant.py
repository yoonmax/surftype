from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from surftype.assistant import (
    OllamaClient,
    SentenceSplitter,
    ThinkFilter,
    make_llm,
    speakable,
    strip_markdown,
)
from surftype.assistant.repair import accept_repair
from surftype.core.config import SurfTypeConfig


class FakeOllama:
    def __init__(self) -> None:
        self.models = ["qwen3:8b"]
        self.chunks = ["Hello", " there.", " How are you?"]
        self.requests: list[dict] = []
        self.chat_status = 200
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/api/tags":
                    body = json.dumps({"models": [{"name": m} for m in outer.models]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                n = int(self.headers["Content-Length"])
                req = json.loads(self.rfile.read(n))
                outer.requests.append(req)
                if outer.chat_status != 200:
                    body = json.dumps({"error": "boom"}).encode()
                    self.send_response(outer.chat_status)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for c in outer.chunks:
                    line = {"message": {"role": "assistant", "content": c}, "done": False}
                    self.wfile.write((json.dumps(line) + "\n").encode())
                    self.wfile.flush()
                self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode())

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def fake():
    f = FakeOllama()
    yield f
    f.close()


def make(fake, **kw):
    cfg = SurfTypeConfig()
    cfg.assistant.ollama_url = fake.url
    cfg.assistant.connect_timeout_s = 1
    cfg.assistant.request_timeout_s = 5
    for k, v in kw.items():
        setattr(cfg.assistant, k, v)
    return OllamaClient(cfg)


def test_streams_chunks_and_builds_request(fake):
    c = make(fake, max_answer_sentences=2, temperature=0.1)
    assert list(c.ask("hi")) == fake.chunks
    req = fake.requests[0]
    assert req["stream"] is True and req["model"] == "qwen3:8b"
    assert req["options"]["temperature"] == 0.1
    assert req["messages"][0]["role"] == "system" and "at most 2 short sentences" in req["messages"][0]["content"]
    assert req["messages"][-1] == {"role": "user", "content": "hi"}
    assert c.last_error is None


def test_history_kept_and_trimmed(fake):
    c = make(fake, keep_context_turns=2)
    for i in range(4):
        list(c.ask(f"q{i}"))
    msgs = fake.requests[-1]["messages"]
    users = [m["content"] for m in msgs if m["role"] == "user"]
    # last request: 2 kept turns (q1, q2) + the new question q3
    assert users == ["q1", "q2", "q3"]
    assert len(c.history()) == 4  # trimmed to 2 turns after the answer
    c.reset_conversation()
    assert c.history() == []


def test_think_blocks_stripped_across_chunks(fake):
    fake.chunks = ["<th", "ink>secret rea", "soning</thi", "nk>\nThe answer", " is 4."]
    c = make(fake)
    out = "".join(c.ask("2+2?"))
    assert out == "The answer is 4."
    assert "secret" not in json.dumps(c.history())


def test_available_states(fake):
    c = make(fake)
    ok, msg = c.available()
    assert ok and "qwen3:8b" in msg
    fake.models = ["llama3:8b"]
    ok, msg = c.available()
    assert not ok and "ollama pull qwen3:8b" in msg
    fake.models = ["qwen3:latest"]
    c2 = make(fake, model="qwen3")
    assert c2.available()[0]


def test_unavailable_server_reports_not_raises():
    cfg = SurfTypeConfig()
    cfg.assistant.ollama_url = "http://127.0.0.1:9"  # discard port, nothing listens
    cfg.assistant.connect_timeout_s = 0.5
    c = OllamaClient(cfg)
    ok, msg = c.available()
    assert not ok and "ollama serve" in msg
    assert list(c.ask("hello")) == []
    assert c.last_error and "not reachable" in c.last_error
    assert c.history() == []


def test_http_error_surfaced_and_not_in_history(fake):
    fake.chat_status = 404
    c = make(fake)
    assert list(c.ask("x")) == []
    assert "ollama pull qwen3:8b" in c.last_error
    assert c.history() == []


def test_make_llm(fake):
    cfg = SurfTypeConfig()
    assert isinstance(make_llm(cfg), OllamaClient)
    cfg.assistant.backend = "nope"
    with pytest.raises(ValueError):
        make_llm(cfg)


def test_text_helpers():
    f = ThinkFilter()
    assert f.feed("a<think>x</think>b") + f.flush() == "ab"
    assert strip_markdown("**Bold** and `code` and [link](http://x.y)\n- item\n# Head") == "Bold and code and link item Head"
    assert speakable("<think>hmm</think>*Hi* there") == "Hi there"
    sp = SentenceSplitter()
    out = sp.feed("Dr. Smith pays 3.5 dollars. Is it ok? Yes")
    assert out == ["Dr. Smith pays 3.5 dollars.", "Is it ok?"]
    assert sp.flush() == "Yes"


def test_repair_guard_rejects_added_content():
    assert accept_repair("whta is the moon", "What is the moon") == "What is the moon"
    assert accept_repair("whta is the moon", "What is the moon? It is a satellite of Earth orbiting.") is None
    assert accept_repair("hi", None) is None
@pytest.mark.parametrize("url", [
    "https://example.com", "http://127.0.0.1.example.com", "http://127.0.0.1@host",
    "http://user@localhost", "http://localhost/remote", "file:///tmp/path",
])
def test_ollama_rejects_nonlocal_endpoints(url):
    cfg = SurfTypeConfig()
    cfg.assistant.ollama_url = url
    with pytest.raises(ValueError, match="loopback"):
        make_llm(cfg)


def test_ollama_rejects_cloud_model():
    cfg = SurfTypeConfig()
    cfg.assistant.model = "example:8b-cloud"
    with pytest.raises(ValueError, match="locally"):
        make_llm(cfg)


def test_local_server_only_stops_the_child_it_started(monkeypatch):
    from unittest.mock import Mock

    from surftype.assistant import local

    child = Mock()
    child.poll.return_value = None
    popen = Mock(return_value=child)
    monkeypatch.setattr(local.shutil, "which", lambda name: "/usr/local/bin/ollama")
    monkeypatch.setattr(local.subprocess, "Popen", popen)
    monkeypatch.setattr(local, "_listening", Mock(side_effect=[True, False, True]))
    server = local.LocalServer(SurfTypeConfig().assistant)
    server.start()
    server.close()
    popen.assert_not_called()
    server.start()
    server.start()
    popen.assert_called_once()
    env = popen.call_args.kwargs["env"]
    assert env["OLLAMA_NO_CLOUD"] == "1" and env["OLLAMA_HOST"] == "127.0.0.1:11434"
    server.close()
    server.close()
    child.terminate.assert_called_once()
def test_passive_health_explains_automatic_startup(monkeypatch):
    client = OllamaClient(SurfTypeConfig())

    def offline(*args, **kwargs):
        raise ConnectionRefusedError("offline")

    monkeypatch.setattr(client._http, "open", offline)
    ok, message = client.available()
    assert not ok and "when the app launches" in message
    client.cfg.auto_start_ollama = False
    assert "ollama serve" in client.available()[1]
