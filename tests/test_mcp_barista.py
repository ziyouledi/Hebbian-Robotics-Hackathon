import json
import socket

import pytest

from hackathon.mcp_barista import handle_message
from hackathon.menu import load_menu
from hackathon.order_server import OrderApp, serve_orders
from hackathon.orders import OrderQueue

MENU = load_menu()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture()
def barista_env(monkeypatch):
    q = OrderQueue(lambda o: "poured").start()
    port = _free_port()
    httpd = serve_orders(OrderApp(MENU, q), port)
    monkeypatch.setenv("ORDER_BASE_URL", f"http://127.0.0.1:{port}")
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()
    q.stop()


def test_mcp_initialize_and_list_tools():
    init = handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "ah-huat-barista"
    assert handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    listed = handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [t["name"] for t in listed["result"]["tools"]]
    assert names == ["list_menu", "place_order", "check_order_status"]


def test_mcp_list_place_and_check_order(barista_env):
    r_menu = handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_menu"}})
    assert not r_menu["result"]["isError"]
    menu_payload = json.loads(r_menu["result"]["content"][0]["text"])
    assert len(menu_payload["items"]) == len(MENU.items)

    r_place = handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "place_order", "arguments": {"drink": "kopi", "milk": "normal"}},
        }
    )
    assert not r_place["result"]["isError"]
    placed = json.loads(r_place["result"]["content"][0]["text"])
    assert placed["drink"] == "Kopi C" and placed["order_id"] >= 1

    r_check = handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "check_order_status", "arguments": {"order_id": placed["order_id"]}},
        }
    )
    assert not r_check["result"]["isError"]
    checked = json.loads(r_check["result"]["content"][0]["text"])
    assert checked["order_id"] == placed["order_id"] and checked["drink"] == "Kopi C"


def test_mcp_rejects_bad_arguments(barista_env):
    r_bad = handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "place_order", "arguments": {"drink": "latte", "milk": "oat"}},
        }
    )
    assert r_bad["result"]["isError"] is True

    r_404 = handle_message(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "check_order_status", "arguments": {"order_id": 9999}},
        }
    )
    assert r_404["result"]["isError"] is True
