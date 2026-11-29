import json
import socket
import urllib.error
import urllib.request

import pytest

from hackathon.menu import load_menu
from hackathon.order_parse import Candidate, ParseResult
from hackathon.order_server import OrderApp, serve_orders
from hackathon.orders import OrderQueue

MENU = load_menu()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def server():
    def fake_parse(audio, menu):
        return ParseResult(heard="teh see gah dai", provider="fake", candidates=(
            Candidate(menu.get("teh_c_more_milk"), 0.7), Candidate(menu.get("teh_c"), 0.3)))

    q = OrderQueue(lambda o: "poured").start()
    port = free_port()
    httpd = serve_orders(OrderApp(MENU, q, parse_voice=fake_parse), port)
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()
    q.stop()


def call(url, data=None, ctype="application/json"):
    body = json.dumps(data).encode() if isinstance(data, dict) else data
    req = urllib.request.Request(url, data=body, headers={"Content-Type": ctype}, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read()) if r.headers.get_content_type() == "application/json" else r.read()
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_phone_page_and_menu(server):
    status, html = call(server + "/order")
    assert status == 200 and b"Hold" in html
    status, menu = call(server + "/api/menu")
    assert [i["id"] for i in menu["items"]] == [i.id for i in MENU.items]


def test_menu_order_then_status(server):
    status, o = call(server + "/api/menu-order", {"menu_id": "teh_c_less_milk"})
    assert status == 200 and o["item"]["target_fill_ratio"] == MENU.get("teh_c_less_milk").target_fill_ratio
    status, again = call(server + f"/api/order/{o['order_id']}")
    assert status == 200 and again["order_id"] == o["order_id"]


def test_voice_parse_returns_candidates_and_does_not_order(server):
    status, d = call(server + "/api/voice-parse", b"\0" * 5000, "audio/mp4")
    assert status == 200 and [c["id"] for c in d["candidates"]] == ["teh_c_more_milk", "teh_c"]
    status, _ = call(server + "/api/order/1")
    assert status == 404  # parsing alone never queues a drink
    status, o = call(server + "/api/confirm", {"menu_id": "teh_c", "heard": d["heard"]})
    assert status == 200 and o["source"] == "voice" and o["heard"] == "teh see gah dai"


def test_rejects_bad_input(server):
    assert call(server + "/api/menu-order", {"menu_id": "kopi"})[0] == 400
    assert call(server + "/api/voice-parse", b"\0" * 10, "audio/mp4")[0] == 400


@pytest.mark.parametrize("path", ["/api/stop", "/api/roi", "/api/ref", "/stream.mjpg", "/api/state", "/qr.svg"])
def test_operator_routes_do_not_exist_on_the_order_port(server, path):
    assert call(server + path)[0] == 404
    assert call(server + path, {"x": 1})[0] == 404


def test_live_view_endpoint_unconfigured_and_configured(server, monkeypatch):
    for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "HEBBIAN_LIVEKIT_ROOM", "LIVEKIT_ROOM"):
        monkeypatch.delenv(k, raising=False)
    status, data = call(server + "/api/live-view")
    assert status == 200 and data == {"available": False}

    monkeypatch.setenv("LIVEKIT_URL", "wss://demo.livekit.cloud")
    monkeypatch.setenv("LIVEKIT_API_KEY", "APIkey123")
    monkeypatch.setenv("LIVEKIT_API_SECRET", "supersecret456")
    monkeypatch.setenv("HEBBIAN_LIVEKIT_ROOM", "station-test")
    monkeypatch.setenv("LIVEKIT_CAMERA_LABELS", "overview-2:Overview,action4:Cup Cam")
    status, data = call(server + "/api/live-view")
    assert status == 200
    assert data["available"] is True
    assert data["url"] == "wss://demo.livekit.cloud"
    assert data["room"] == "station-test"
    assert data["labels"] == {"overview-2": "Overview", "action4": "Cup Cam"}
    assert len(data["token"].split(".")) == 3
    assert "supersecret456" not in json.dumps(data)


def test_qr_svg_is_valid_standalone_svg():
    from hackathon.order_server import qr_svg

    svg = qr_svg("https://example.trycloudflare.com/order")
    assert 'xmlns="http://www.w3.org/2000/svg"' in svg
