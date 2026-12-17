from __future__ import annotations

import asyncio
import json
import time

import aiohttp
import numpy as np
import pytest

from surftype.core.config import SurfTypeConfig
from surftype.core.events import EventBus
from surftype.core.types import (
    CalibrationState,
    ControlAction,
    Finger,
    Handedness,
    HandFrame,
    HandObservation,
    TapEvent,
)
from surftype.ui import serve, to_jsonable


class FakeController:
    def __init__(self):
        self.bus = EventBus()
        self.calls: list[tuple] = []
        self.preview = (b"\xff\xd8\xff\xe0fakejpeg", {"seq": 3, "w": 4, "h": 4})

    def start_recognition(self):
        self.calls.append(("start",))

    def stop_recognition(self):
        self.calls.append(("stop",))

    def calibrate(self):
        self.calls.append(("calibrate",))

    def command(self, action):
        self.calls.append(("command", action))

    def set_source(self, kind, **params):
        self.calls.append(("source", kind, params))

    def start_recording(self, prompt="", save_video=False):
        self.calls.append(("record_start", prompt, save_video))
        return "/tmp/rec1"

    def stop_recording(self):
        self.calls.append(("record_stop",))
        return "/tmp/rec1"

    def add_label(self, label):
        self.calls.append(("label", label))

    def snapshot(self):
        return {"running": False, "calibration_state": CalibrationState.UNCALIBRATED, "history": []}

    def latest_preview(self):
        return self.preview


@pytest.fixture
def ui():
    cfg = SurfTypeConfig()
    cfg.ui.port = 0
    ctl = FakeController()
    srv = serve(ctl, cfg)
    yield srv, ctl
    srv.stop()


def run(coro):
    return asyncio.run(coro)


def test_index_static_and_preview(ui):
    srv, ctl = ui
    assert srv.url.startswith("http://127.0.0.1:") and srv.port != 0

    async def go():
        async with aiohttp.ClientSession() as s:
            r = await s.get(srv.url)
            html = await r.text()
            assert r.status == 200 and "SurfType" in html
            for path in ("/static/app.js", "/static/app.css"):
                assert (await s.get(srv.url.rstrip("/") + path)).status == 200
            r = await s.get(srv.url + "preview.jpg")
            assert r.status == 200 and r.content_type == "image/jpeg" and (await r.read()).startswith(b"\xff\xd8")
            ctl.preview = None
            assert (await s.get(srv.url + "preview.jpg")).status == 204
            # DNS-rebinding style and cross-site requests are refused
            assert (await s.get(srv.url, headers={"Host": "evil.example"})).status == 403
            ws_headers = {"Origin": "http://evil.example"}
            with pytest.raises(aiohttp.WSServerHandshakeError):
                await s.ws_connect(srv.url + "ws", headers=ws_headers)

    run(go())


async def recv_until(ws, topic, timeout=3):
    end = time.time() + timeout
    while time.time() < end:
        msg = await asyncio.wait_for(ws.receive_json(), timeout)
        if msg["topic"] == topic:
            return msg["data"]
    raise AssertionError(f"no {topic}")


def test_ws_snapshot_and_forwarding(ui):
    srv, ctl = ui

    async def go():
        async with aiohttp.ClientSession() as s, s.ws_connect(srv.url + "ws") as ws:
            snap = await recv_until(ws, "snapshot")
            assert snap["calibration_state"] == "uncalibrated"
            cfgmsg = await recv_until(ws, "config")
            assert cfgmsg["preview_fps"] == 15.0
            ctl.bus.publish("answer.chunk", "hello")
            assert await recv_until(ws, "answer.chunk") == "hello"
            ctl.bus.publish("calibration", CalibrationState.CALIBRATED)
            assert await recv_until(ws, "calibration") == "calibrated"
            tap = TapEvent(t=1.0, t_detected=1.1, hand=Handedness.LEFT, finger=Finger.INDEX, offset=(0.1, -0.2), confidence=0.9)
            ctl.bus.publish("tap", tap)
            d = await recv_until(ws, "tap")
            assert d["hand"] == "left" and d["finger"] == 1 and d["offset"] == [0.1, -0.2]
            obs = HandObservation(Handedness.RIGHT, np.full((21, 3), 0.123456789, dtype=np.float32), np.zeros((21, 3), np.float32), 0.9)
            ctl.bus.publish("hands", HandFrame(t=1.0, seq=1, frame_size=(640, 480), hands={Handedness.RIGHT: obs}))
            h = await recv_until(ws, "hands")
            assert h["hands"]["right"]["image"][0] == [0.1235, 0.1235] and h["frame_size"] == [640, 480]

    run(go())


def test_hands_rate_limited(ui):
    srv, ctl = ui

    async def go():
        async with aiohttp.ClientSession() as s, s.ws_connect(srv.url + "ws") as ws:
            await recv_until(ws, "config")
            obs = HandObservation(Handedness.LEFT, np.zeros((21, 3), np.float32), np.zeros((21, 3), np.float32), 0.9)
            hf = HandFrame(t=0, seq=0, frame_size=(2, 2), hands={Handedness.LEFT: obs})
            for _ in range(200):
                ctl.bus.publish("hands", hf)
            ctl.bus.publish("log", {"level": "info", "msg": "sentinel"})
            n = 0
            while True:
                m = await asyncio.wait_for(ws.receive_json(), 3)
                if m["topic"] == "hands":
                    n += 1
                if m["topic"] == "log":
                    break
            assert n <= 2

    run(go())


def test_inbound_commands_call_controller(ui):
    srv, ctl = ui

    async def go():
        async with aiohttp.ClientSession() as s, s.ws_connect(srv.url + "ws") as ws:
            await recv_until(ws, "config")
            for m in (
                {"cmd": "start"},
                {"cmd": "stop"},
                {"cmd": "calibrate"},
                {"cmd": "action", "action": "submit"},
                {"cmd": "source", "kind": "file", "params": {"path": "x.mp4"}},
            ):
                await ws.send_json(m)
            await ws.send_json({"cmd": "record_start", "prompt": "hello", "save_video": True})
            assert (await recv_until(ws, "recording"))["path"] == "/tmp/rec1"
            await ws.send_json({"cmd": "record_stop"})
            assert (await recv_until(ws, "recording"))["state"] == "stopped"
            await ws.send_json({"cmd": "bogus"})
            assert (await recv_until(ws, "log"))["level"] == "error"
            await ws.send_json({"cmd": "action", "action": "not_an_action"})
            assert (await recv_until(ws, "log"))["level"] == "error"

    run(go())
    assert ctl.calls == [
        ("start",),
        ("stop",),
        ("calibrate",),
        ("command", ControlAction.SUBMIT),
        ("source", "file", {"path": "x.mp4"}),
        ("record_start", "hello", True),
        ("record_stop",),
    ]


def test_label_clock_offset_conversion(ui):
    srv, ctl = ui

    async def go():
        async with aiohttp.ClientSession() as s, s.ws_connect(srv.url + "ws") as ws:
            await recv_until(ws, "config")
            await ws.send_json({"cmd": "ping", "t_client_ms": 5.0})
            pong = await recv_until(ws, "pong")
            assert pong["t_client_ms"] == 5.0 and pong["t_server_s"] > 0
            # client clock: c0=1000, c1=1010 (rtt 10); server stamped 50.005 s => offset = 50005 - 1005 = 49000 ms
            await ws.send_json({"cmd": "clock_sync", "samples": [{"c0": 1000, "c1": 1010, "server_s": 50.005}, {"c0": 2000, "c1": 2100, "server_s": 51.5}]})
            assert (await recv_until(ws, "clock"))["offset_ms"] == pytest.approx(49000)
            await ws.send_json({"cmd": "label", "label": {"type": "key", "key": "a", "t_client_ms": 3000.0}})
            await ws.send_json({"cmd": "ping", "t_client_ms": 0})  # round trip to ensure processed
            await recv_until(ws, "pong")

    run(go())
    label = next(c[1] for c in ctl.calls if c[0] == "label")
    assert label == {"type": "key", "key": "a", "t": pytest.approx(52.0)}


def test_label_without_sync_flagged_approximate(ui):
    srv, ctl = ui

    async def go():
        async with aiohttp.ClientSession() as s, s.ws_connect(srv.url + "ws") as ws:
            await recv_until(ws, "config")
            await ws.send_json({"cmd": "label", "label": {"type": "key", "key": "b", "t_client_ms": 1.0}})
            await ws.send_json({"cmd": "ping", "t_client_ms": 0})
            await recv_until(ws, "pong")

    run(go())
    label = next(c[1] for c in ctl.calls if c[0] == "label")
    assert label["approx_time"] is True and label["key"] == "b"


def test_serializer():
    d = to_jsonable({"a": np.float32(0.5), "b": (Handedness.LEFT, np.arange(2)), Handedness.RIGHT: float("nan")})
    assert d == {"a": 0.5, "b": ["left", [0, 1]], "right": None}
    json.dumps(d)


def test_stop_releases_port():
    cfg = SurfTypeConfig()
    cfg.ui.port = 0
    srv = serve(FakeController(), cfg)
    srv.stop()
    assert not srv._thread.is_alive()
