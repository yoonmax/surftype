"""Local control UI: aiohttp on its own thread and event loop, bound to ``cfg.ui.host`` only."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from aiohttp import WSMsgType, web

from ..core.config import SurfTypeConfig
from ..core.interfaces import AppController
from ..core.types import ControlAction
from .serialize import payload_to_json, to_jsonable

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
FORWARDED = (
    "hands",
    "tap",
    "keys",
    "control",
    "text",
    "question",
    "answer.chunk",
    "answer.done",
    "speech",
    "calibration",
    "stats",
    "log",
)
_LOOPBACK = {"127.0.0.1", "localhost", "[::1]", "::1"}


class _Client:
    def __init__(self, ws: web.WebSocketResponse) -> None:
        self.ws = ws
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=512)
        self.offset_ms: float | None = None  # server_monotonic_ms - client_performance_ms


class UIServer:
    def __init__(self, controller: AppController, cfg: SurfTypeConfig) -> None:
        self.controller = controller
        self.cfg = cfg
        self.host = cfg.ui.host
        self.port = cfg.ui.port
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._stop_evt: asyncio.Event | None = None
        self._clients: set[_Client] = set()
        self._unsubs: list[Any] = []
        self._last_hands = 0.0
        self._hands_dt = 1.0 / max(1.0, cfg.ui.telemetry_hz)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    # ----------------------------------------------------------- lifecycle
    def start(self) -> UIServer:
        self._thread = threading.Thread(target=self._run, name="ui-server", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=10):
            raise RuntimeError("UI server did not start")
        if self._error:
            raise RuntimeError(f"UI server failed to start on {self.host}:{self.port}: {self._error}")
        for topic in FORWARDED:
            self._unsubs.append(self.controller.bus.subscribe(topic, self._on_bus))
        return self

    def stop(self) -> None:
        for u in self._unsubs:
            u()
        self._unsubs.clear()
        loop, evt = self._loop, self._stop_evt
        if loop and evt and loop.is_running():
            loop.call_soon_threadsafe(evt.set)
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._main())
        except BaseException as e:
            self._error = e
            self._ready.set()
        finally:
            loop.close()

    async def _main(self) -> None:
        self._stop_evt = asyncio.Event()
        app = web.Application(middlewares=[self._guard])
        app.router.add_get("/", self._index)
        app.router.add_get("/preview.jpg", self._preview)
        app.router.add_get("/ws", self._ws)
        app.router.add_static("/static/", STATIC_DIR, show_index=False)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, self.host, self.port)
        await site.start()
        socks = getattr(site._server, "sockets", None) or []
        if socks:
            self.port = socks[0].getsockname()[1]
        self._ready.set()
        await self._stop_evt.wait()
        for c in list(self._clients):
            await c.ws.close()
        await runner.cleanup()

    # ----------------------------------------------------------- http
    @web.middleware
    async def _guard(self, request: web.Request, handler):
        """Reject DNS-rebinding (bad Host) and cross-site WebSocket/API use (bad Origin)."""
        host = request.host.rsplit(":", 1)[0] if not request.host.startswith("[") else request.host.split("]")[0] + "]"
        if host not in _LOOPBACK and host != self.host:
            raise web.HTTPForbidden(text="bad host")
        origin = request.headers.get("Origin")
        if origin:
            o = origin.split("://", 1)[-1]
            o_host = o.rsplit(":", 1)[0] if not o.startswith("[") else o.split("]")[0] + "]"
            if o_host not in _LOOPBACK and o_host != self.host:
                raise web.HTTPForbidden(text="bad origin")
        return await handler(request)

    async def _index(self, request: web.Request) -> web.StreamResponse:
        return web.FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})

    async def _preview(self, request: web.Request) -> web.StreamResponse:
        try:
            res = self.controller.latest_preview()
        except Exception:
            log.exception("latest_preview failed")
            res = None
        if res is None:
            return web.Response(status=204, headers={"Cache-Control": "no-store"})
        jpeg, meta = res
        headers = {"Cache-Control": "no-store"}
        if meta:
            headers["X-Frame-Meta"] = json.dumps(to_jsonable(meta))
        return web.Response(body=jpeg, content_type="image/jpeg", headers=headers)

    # ----------------------------------------------------------- bus -> clients
    def _on_bus(self, topic: str, payload: Any) -> None:
        loop = self._loop
        if loop is None or not self._clients:
            return
        if topic == "hands":
            now = time.monotonic()
            if now - self._last_hands < self._hands_dt:
                return
            self._last_hands = now
        try:
            loop.call_soon_threadsafe(self._fanout, topic, payload)
        except RuntimeError:  # loop closed
            pass

    def _fanout(self, topic: str, payload: Any) -> None:
        if not self._clients:
            return
        try:
            msg = json.dumps({"topic": topic, "data": payload_to_json(topic, payload)})
        except Exception:
            log.exception("could not serialize %s", topic)
            return
        for c in self._clients:
            try:
                c.queue.put_nowait(msg)
            except asyncio.QueueFull:
                pass  # slow client: drop

    # ----------------------------------------------------------- websocket
    async def _ws(self, request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
        await ws.prepare(request)
        client = _Client(ws)
        try:
            snap = to_jsonable(self.controller.snapshot())
        except Exception as e:
            log.exception("snapshot failed")
            snap = {"error": str(e)}
        await ws.send_str(json.dumps({"topic": "snapshot", "data": snap}))
        await ws.send_str(
            json.dumps(
                {
                    "topic": "config",
                    "data": {
                        "preview_fps": self.cfg.ui.preview_fps,
                        "telemetry_hz": self.cfg.ui.telemetry_hz,
                        "server_time_s": time.monotonic(),
                    },
                }
            )
        )
        self._clients.add(client)
        sender = asyncio.create_task(self._sender(client))
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    await self._handle_message(client, msg.data)
                elif msg.type == WSMsgType.ERROR:
                    break
        finally:
            self._clients.discard(client)
            sender.cancel()
        return ws

    async def _sender(self, c: _Client) -> None:
        try:
            while True:
                await c.ws.send_str(await c.queue.get())
        except (asyncio.CancelledError, ConnectionResetError):
            pass

    async def _reply(self, c: _Client, topic: str, data: Any) -> None:
        await c.ws.send_str(json.dumps({"topic": topic, "data": to_jsonable(data)}))

    async def _handle_message(self, c: _Client, raw: str) -> None:
        try:
            msg = json.loads(raw)
            if not isinstance(msg, dict):
                raise ValueError("command must be an object")
            await self._dispatch(c, msg)
        except Exception as e:
            log.warning("bad UI command %r: %s", raw[:200], e)
            await self._reply(c, "log", {"level": "error", "msg": f"command failed: {e}"})

    async def _dispatch(self, c: _Client, msg: dict) -> None:
        ctl = self.controller
        cmd = msg.get("cmd")
        if cmd == "ping":
            await self._reply(c, "pong", {"t_client_ms": msg.get("t_client_ms"), "t_server_s": time.monotonic()})
        elif cmd == "clock_sync":
            best = None
            for s in msg.get("samples", []):
                c0, c1, srv = float(s["c0"]), float(s["c1"]), float(s["server_s"]) * 1000.0
                rtt = c1 - c0
                if best is None or rtt < best[0]:
                    best = (rtt, srv - (c0 + c1) / 2.0)
            if best:
                c.offset_ms = best[1]
                await self._reply(c, "clock", {"offset_ms": best[1], "rtt_ms": best[0]})
        elif cmd == "start":
            ctl.start_recognition()
        elif cmd == "stop":
            ctl.stop_recognition()
        elif cmd == "calibrate":
            ctl.calibrate()
        elif cmd == "action":
            ctl.command(ControlAction(msg["action"]))
        elif cmd == "source":
            params = msg.get("params") or {}
            if not isinstance(params, dict):
                raise ValueError("params must be an object")
            ctl.set_source(str(msg["kind"]), **params)
        elif cmd == "record_start":
            path = ctl.start_recording(str(msg.get("prompt", "")), bool(msg.get("save_video", False)))
            await self._reply(c, "recording", {"state": "started", "path": path})
        elif cmd == "record_stop":
            path = ctl.stop_recording()
            await self._reply(c, "recording", {"state": "stopped", "path": path})
        elif cmd == "label":
            label = dict(msg.get("label") or {})
            if label.get("type") == "key" and "t_client_ms" in label:
                t_ms = float(label.pop("t_client_ms"))
                if c.offset_ms is not None:
                    label["t"] = (t_ms + c.offset_ms) / 1000.0
                else:  # no clock sync yet: fall back to arrival time
                    label["t"] = time.monotonic()
                    label["approx_time"] = True
            ctl.add_label(label)
        else:
            raise ValueError(f"unknown command {cmd!r}")


def serve(controller: AppController, cfg: SurfTypeConfig) -> UIServer:
    """Start the UI server on its own thread and return it (``.url``, ``.stop()``)."""
    return UIServer(controller, cfg).start()
