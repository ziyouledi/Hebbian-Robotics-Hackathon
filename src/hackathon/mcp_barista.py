"""Zero-dependency MCP (Model Context Protocol) stdio server for Ah Huat Barista.

Wraps the safe customer-ordering HTTP API (`order_server.py` / `hud_server.py --order-port 8090`)
so XiaoZhi (via `mcp_pipe`) or any MCP host can list the menu, place a Teh/Kopi order, and check
order status without exposing operator or raw robot-arm controls.

Environment:
    ORDER_BASE_URL  Base URL of the order server (default: http://127.0.0.1:8090,
                    or your friend's https://<...>.trycloudflare.com tunnel URL).

Run:
    python -m hackathon.mcp_barista
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "ah-huat-barista", "version": "0.1.0"}

MENU_MAP: dict[tuple[str, str], str] = {
    ("teh", "none"): "teh_o",
    ("teh", "less"): "teh_c_less_milk",
    ("teh", "normal"): "teh_c",
    ("teh", "more"): "teh_c_more_milk",
    ("kopi", "none"): "kopi_o",
    ("kopi", "less"): "kopi_c_less_milk",
    ("kopi", "normal"): "kopi_c",
    ("kopi", "more"): "kopi_c_more_milk",
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_menu",
        "description": (
            "List the drinks available at Ah Huat Barista (Singapore kopitiam robot stall). "
            "Teh = tea, Kopi = coffee, O = no milk, C = evaporated milk."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "place_order",
        "description": (
            "Queue one drink order for the Ah Huat Barista SO-101 robot arm. "
            "Use drink='teh' (tea) or 'kopi' (coffee), and milk='none' (O), 'less', 'normal' (C), or 'more'."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "drink": {
                    "type": "string",
                    "enum": ["teh", "kopi"],
                    "description": "teh = tea, kopi = coffee",
                },
                "milk": {
                    "type": "string",
                    "enum": ["none", "less", "normal", "more"],
                    "description": "none = O (no milk), less = C less milk, normal = C, more = C extra milk",
                },
            },
            "required": ["drink", "milk"],
            "additionalProperties": False,
        },
    },
    {
        "name": "check_order_status",
        "description": "Check the current brewing status and queue position of an existing drink order.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Numeric order ID returned by place_order.",
                }
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
]


def order_base_url() -> str:
    return os.environ.get("ORDER_BASE_URL", "http://127.0.0.1:8090").rstrip("/")


def _http_json(path: str, payload: dict[str, Any] | None = None, timeout_s: float = 8.0) -> tuple[int, dict[str, Any]]:
    url = order_base_url() + path
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            body = {"error": f"http_{exc.code}"}
        return exc.code, body


def _compact_order(o: dict[str, Any]) -> dict[str, Any]:
    item = o.get("item") or {}
    return {
        "order_id": o.get("order_id"),
        "drink": item.get("name"),
        "status": o.get("status"),
        "position": o.get("position"),
    }


def call_tool(name: str, arguments: dict[str, Any] | None) -> tuple[dict[str, Any], bool]:
    args = arguments or {}
    try:
        if name == "list_menu":
            status, data = _http_json("/api/menu")
            if status != 200:
                return {"error": f"menu_unavailable ({status})"}, True
            items = [
                {"name": it["name"], "drink": "kopi" if it["base"] == "coffee" else "teh", "milk": it["milk"]}
                for it in data.get("items", [])
            ]
            return {"items": items, "note": "No sugar adjustment (O=no milk, C=evaporated milk)."}, False

        if name == "place_order":
            drink = str(args.get("drink", "")).strip().lower()
            milk = str(args.get("milk", "")).strip().lower()
            menu_id = MENU_MAP.get((drink, milk))
            if not menu_id:
                return {
                    "error": "invalid_drink_or_milk",
                    "allowed_drink": ["teh", "kopi"],
                    "allowed_milk": ["none", "less", "normal", "more"],
                }, True
            status, data = _http_json("/api/menu-order", {"menu_id": menu_id})
            if status != 200:
                return {"error": data.get("error", f"order_failed_{status}")}, True
            return _compact_order(data), False

        if name == "check_order_status":
            try:
                order_id = int(args["order_id"])
            except (KeyError, TypeError, ValueError):
                return {"error": "order_id must be an integer"}, True
            if order_id < 1:
                return {"error": "order_id must be >= 1"}, True
            status, data = _http_json(f"/api/order/{order_id}")
            if status == 404:
                return {"error": "order_not_found", "order_id": order_id}, True
            if status != 200:
                return {"error": data.get("error", f"status_failed_{status}")}, True
            return _compact_order(data), False

        return {"error": f"unknown_tool: {name}"}, True
    except Exception as exc:  # noqa: BLE001
        return {"error": f"barista_unreachable: {str(exc)[:160]}"}, True


def handle_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    # Notifications have no id and must not receive a JSON-RPC response.
    if req_id is None:
        return None

    if method == "initialize":
        client_ver = params.get("protocolVersion") or PROTOCOL_VERSION
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": client_ver,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        payload, is_err = call_tool(tool_name, params.get("arguments"))
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(payload, separators=(",", ":"))}],
                "isError": is_err,
            },
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> None:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        resp = handle_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
