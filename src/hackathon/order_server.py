"""Phone ordering server: customers scan a QR code, tap the menu or say their order.

Runs on its own port (default 8090) so a public tunnel can point at it without exposing the
operator HUD on 8080 (`/api/stop`, `/api/roi`, `/stream.mjpg` have no auth). Only the routes
below exist here; everything else is 404.

    GET  /order               phone page
    GET  /api/menu            menu items
    POST /api/menu-order      {"menu_id"} -> order
    POST /api/voice-parse     raw audio body -> {"heard", "candidates": [...]}; does not order
    POST /api/confirm         {"menu_id", "heard"?} -> order
    GET  /api/order/<id>      order status and queue position
    WS   /ws/live             live conversation with the Seed realtime "uncle" (realtime_order.py)

Voice: phone records with MediaRecorder (needs HTTPS, which the Cloudflare tunnel gives); the
server asks a model which menu items the customer could mean (see `default_voice_parser`) and
returns up to three candidates. The customer confirms one, or picks among several, before
anything is queued.

Standalone (no robot, for trying the phone page):
    python -m hackathon.order_server --fake-robot --tunnel
Gemini as the brain on the real-arm task runner (hackathon.real.planner): each order -> Gemini plan over
tasks/*.json -> scripts/run_task.py per task. offline/dry-run send no motion; live moves the arm:
    python -m hackathon.order_server --planner offline
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import threading
import time
from typing import Any, Callable

from hackathon.menu import DEFAULT_MENU_PATH, Menu, load_menu
from hackathon.order_parse import ParseResult, parse_order, parse_order_audio
from hackathon.orders import OrderQueue
from hackathon.realtime_order import LiveOrderSession, live_available

from aiohttp import WSMsgType, web

MAX_AUDIO_BYTES = 3_000_000  # ~8 s of compressed phone audio is well under 200 KB
TUNNEL_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
MASCOT_PNG_PATH = Path(__file__).resolve().parent / "assets" / "ah_huat_mascot.png"


class OrderApp:
    def __init__(
        self,
        menu: Menu,
        queue: OrderQueue,
        *,
        parse_voice: Callable[[bytes, Menu], ParseResult] | None = None,
    ) -> None:
        self.menu = menu
        self.queue = queue
        self._parse_voice = parse_voice or default_voice_parser()

    def voice_parse(self, audio: bytes) -> dict[str, Any]:
        return self._parse_voice(audio, self.menu).public()


def default_voice_parser() -> Callable[[bytes, Menu], ParseResult]:
    """VOICE_PIPELINE=audio (default): a model listens to the clip directly.
    VOICE_PIPELINE=asr+text: Seed ASR transcript, then a chat model maps the text."""
    if os.environ.get("VOICE_PIPELINE", "audio") == "asr+text":
        def asr_then_text(audio: bytes, menu: Menu) -> ParseResult:
            from hackathon.asr import transcribe_audio

            return parse_order(transcribe_audio(audio, hotwords=menu.asr_hotwords), menu)

        return asr_then_text
    return parse_order_audio


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def mint_livekit_viewer_token(
    api_key: str, api_secret: str, room: str, identity: str, ttl_s: int = 3600
) -> str:
    """Mint a subscribe-only, hidden LiveKit JWT using only the Python standard library."""
    now = int(time.time())
    header = _b64url(json.dumps({"alg": "HS256", "typ": "JWT"}, separators=(",", ":")).encode())
    payload = _b64url(
        json.dumps(
            {
                "iss": api_key,
                "sub": identity,
                "nbf": now - 10,
                "exp": now + ttl_s,
                "video": {
                    "roomJoin": True,
                    "room": room,
                    "canPublish": False,
                    "canSubscribe": True,
                    "canPublishData": False,
                    "hidden": True,
                },
            },
            separators=(",", ":"),
        ).encode()
    )
    signing_input = f"{header}.{payload}".encode("ascii")
    sig = _b64url(hmac.new(api_secret.encode("utf-8"), signing_input, hashlib.sha256).digest())
    return f"{header}.{payload}.{sig}"


def parse_camera_labels(raw: str) -> dict[str, str]:
    """Parse 'id:Label,id2:Label 2' into a dict for friendly camera tab names."""
    out: dict[str, str] = {}
    for pair in raw.split(","):
        if ":" in pair:
            k, v = pair.split(":", 1)
            k, v = k.strip(), v.strip()
            if k and v:
                out[k] = v
    return out


def live_view_config() -> dict[str, Any] | None:
    url = os.environ.get("LIVEKIT_URL", "").strip()
    api_key = os.environ.get("LIVEKIT_API_KEY", "").strip()
    api_secret = os.environ.get("LIVEKIT_API_SECRET", "").strip()
    room = (os.environ.get("HEBBIAN_LIVEKIT_ROOM") or os.environ.get("LIVEKIT_ROOM") or "").strip()
    if not (url and api_key and api_secret and room):
        return None
    labels = parse_camera_labels(os.environ.get("LIVEKIT_CAMERA_LABELS", ""))
    return {"url": url, "api_key": api_key, "api_secret": api_secret, "room": room, "labels": labels}


def make_web_app(app: OrderApp) -> web.Application:
    async def page(_req: web.Request) -> web.Response:
        return web.Response(text=PHONE_HTML, content_type="text/html", headers={"Cache-Control": "no-store"})

    async def menu(_req: web.Request) -> web.Response:
        return web.json_response({"items": [i.public() for i in app.menu.items],
                                  "live": live_available(),
                                  "live_view": live_view_config() is not None})

    async def live_view(_req: web.Request) -> web.Response:
        cfg = live_view_config()
        if cfg is None:
            return web.json_response({"available": False})
        identity = f"order-viewer-{secrets.token_hex(4)}"
        token = mint_livekit_viewer_token(cfg["api_key"], cfg["api_secret"], cfg["room"], identity)
        return web.json_response({
            "available": True,
            "url": cfg["url"],
            "room": cfg["room"],
            "token": token,
            "labels": cfg["labels"],
        })

    async def get_order(req: web.Request) -> web.Response:
        order = app.queue.get(int(req.match_info["id"]))
        return web.json_response(order) if order else web.json_response({"error": "not_found"}, status=404)

    async def _menu_item(req: web.Request):
        try:
            body = await req.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None, None, web.json_response({"error": "bad_json"}, status=400)
        item = app.menu.get(str(body.get("menu_id", "")))
        if item is None:
            return None, None, web.json_response({"error": "unknown_menu_id"}, status=400)
        return item, body, None

    async def menu_order(req: web.Request) -> web.Response:
        item, _body, err = await _menu_item(req)
        if err:
            return err
        return web.json_response(app.queue.get(app.queue.submit(item, source="menu").id))

    async def confirm(req: web.Request) -> web.Response:
        item, body, err = await _menu_item(req)
        if err:
            return err
        heard = body.get("heard")
        order = app.queue.submit(item, source="voice", heard=str(heard)[:200] if heard else None)
        return web.json_response(app.queue.get(order.id))

    async def voice_parse(req: web.Request) -> web.Response:
        audio = await req.read()
        if len(audio) < 1000:
            return web.json_response({"error": "too_short"}, status=400)
        try:
            out = await asyncio.get_running_loop().run_in_executor(None, app.voice_parse, audio)
        except Exception as exc:  # noqa: BLE001 — phone shows "try again / tap the menu"
            return web.json_response({"error": "asr_failed", "detail": str(exc)[:200]}, status=502)
        return web.json_response(out)

    async def live(req: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=1 << 20)
        await ws.prepare(req)
        if not live_available():
            await ws.send_json({"type": "error", "detail": "live voice not configured"})
            await ws.close()
            return ws

        async def receive():
            msg = await ws.receive()
            if msg.type == WSMsgType.BINARY:
                return msg.data
            if msg.type == WSMsgType.TEXT:
                return msg.data
            return None

        session = LiveOrderSession(app.menu, app.queue, send_json=ws.send_json,
                                   send_bytes=ws.send_bytes, receive=receive)
        try:
            await session.run()
        except Exception as exc:  # noqa: BLE001 — tell the phone so it falls back to record-and-send
            if not ws.closed:
                await ws.send_json({"type": "error", "detail": str(exc)[:200]})
        finally:
            await ws.close()
        return ws

    async def mascot_png(_req: web.Request) -> web.Response:
        if not MASCOT_PNG_PATH.is_file():
            return web.json_response({"error": "not_found"}, status=404)
        return web.Response(
            body=MASCOT_PNG_PATH.read_bytes(),
            content_type="image/png",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    async def not_found(_req: web.Request) -> web.Response:
        return web.json_response({"error": "not_found"}, status=404)

    wa = web.Application(client_max_size=MAX_AUDIO_BYTES)
    wa.add_routes([
        web.get("/", page), web.get("/order", page),
        web.get("/assets/ah-huat.png", mascot_png),
        web.get("/api/menu", menu),
        web.get("/api/live-view", live_view),
        web.get(r"/api/order/{id:\d+}", get_order),
        web.post("/api/menu-order", menu_order),
        web.post("/api/confirm", confirm),
        web.post("/api/voice-parse", voice_parse),
        web.get("/ws/live", live),
        web.route("*", "/{tail:.*}", not_found),
    ])
    return wa


class OrderServerHandle:
    """Runs the aiohttp app on its own event loop in a daemon thread (the HUD is threaded, not async)."""

    def __init__(self, app: OrderApp, port: int, host: str) -> None:
        self._loop = asyncio.new_event_loop()
        self._runner: web.AppRunner | None = None
        ready = threading.Event()

        def _run() -> None:
            asyncio.set_event_loop(self._loop)
            self._runner = web.AppRunner(make_web_app(app), access_log=None)
            self._loop.run_until_complete(self._runner.setup())
            self._loop.run_until_complete(web.TCPSite(self._runner, host, port).start())
            ready.set()
            self._loop.run_forever()

        threading.Thread(target=_run, name="order-http", daemon=True).start()
        if not ready.wait(10):
            raise RuntimeError("order server did not start")

    def shutdown(self) -> None:
        if self._runner is not None:
            asyncio.run_coroutine_threadsafe(self._runner.cleanup(), self._loop).result(5)
        self._loop.call_soon_threadsafe(self._loop.stop)


def serve_orders(app: OrderApp, port: int, host: str = "127.0.0.1") -> OrderServerHandle:
    return OrderServerHandle(app, port, host)


def start_tunnel(port: int, timeout_s: float = 30.0) -> tuple[subprocess.Popen, str]:
    """Start a Cloudflare quick tunnel to localhost:<port>; return (process, public https URL).

    The URL changes every time cloudflared restarts, so show the QR code from the live URL
    (HUD /qr.svg) instead of printing it in advance.
    """
    proc = subprocess.Popen(
        ["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://localhost:{port}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.time() + timeout_s
    assert proc.stderr is not None
    for line in proc.stderr:
        if m := TUNNEL_URL_RE.search(line):
            # keep draining stderr so cloudflared never blocks on a full pipe
            threading.Thread(target=lambda: [None for _ in proc.stderr], daemon=True).start()
            return proc, m.group(0)
        if time.time() > deadline:
            break
    proc.terminate()
    raise RuntimeError("cloudflared did not print a trycloudflare.com URL")


def qr_svg(url: str) -> str:
    import io
    import segno

    buf = io.BytesIO()
    segno.make(url, error="m").save(buf, kind="svg", scale=8, dark="#221813", light="#ffffff")
    return buf.getvalue().decode("utf-8")


PHONE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Ah Huat Barista — Order</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700;9..144,800&family=IBM+Plex+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@500;600;700&display=swap" rel="stylesheet">
<style>
  :root {
    --paper: #F5EFE2;
    --card: #FFFDF9;
    --ink: #221813;
    --muted: #5C493E;
    --kaya: #C84B24;
    --kaya-soft: #FCE8E0;
    --pandan: #1D5C4B;
    --pandan-soft: #E0EFEA;
    --butter: #F4B942;
    --butter-soft: #FDF2D6;
    --track: #EAE0CC;
    --on-pandan: #FFFFFF;
    --tea: #B8652B;
    --kopi: #4A2511;
    --milk: #F0DFC4;
    --danger: #B42318;
    --danger-soft: #FEE4E2;
    --display: 'Fraunces', Georgia, 'Times New Roman', serif;
    --body: 'Plus Jakarta Sans', -apple-system, 'Segoe UI', sans-serif;
    --mono: 'IBM Plex Mono', ui-monospace, Menlo, monospace;
    --tap: 44px;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  html { -webkit-text-size-adjust: 100%; }
  body {
    min-height: 100vh;
    background-color: var(--paper);
    background-image: radial-gradient(rgba(34, 24, 19, 0.065) 1px, transparent 1px);
    background-size: 20px 20px;
    color: var(--ink);
    font-family: var(--body);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
    overflow-x: hidden;
  }

  .page {
    max-width: 480px;
    margin: 0 auto;
    padding-top: max(22px, env(safe-area-inset-top, 0px));
    padding-bottom: max(40px, env(safe-area-inset-bottom, 0px));
    padding-left: max(16px, env(safe-area-inset-left, 0px));
    padding-right: max(16px, env(safe-area-inset-right, 0px));
    display: flex;
    flex-direction: column;
    gap: 18px;
  }

  /* Hero stall header: rock-solid Uncle portrait with gentle steam & pour shimmer */
  .hero {
    text-align: center;
    padding: 4px 6px 2px;
  }
  .mascot-wrap {
    position: relative;
    width: 136px;
    height: 136px;
    margin: 0 auto 12px;
    border-radius: 50%;
    border: 3px solid var(--ink);
    box-shadow: 0 6px 0 var(--ink);
    overflow: hidden;
    background: var(--butter);
    transition: box-shadow 200ms ease;
  }
  .mascot-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }
  .mascot-fx {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 2;
  }
  .mascot-fx .steam-line {
    animation: steamDrift 2.4s ease-in-out infinite;
  }
  .mascot-fx .steam-line.s2 { animation-delay: 0.8s; }
  .mascot-fx .steam-line.s3 { animation-delay: 1.5s; }
  .mascot-fx .pour-shimmer {
    stroke-dasharray: 5 7;
    animation: pourShimmer 0.9s linear infinite;
  }
  @keyframes steamDrift {
    0% { transform: translateY(4px); opacity: 0; }
    45% { opacity: 0.72; }
    100% { transform: translateY(-7px); opacity: 0; }
  }
  @keyframes pourShimmer {
    0% { stroke-dashoffset: 12; }
    100% { stroke-dashoffset: 0; }
  }
  .mascot-wrap.listening {
    box-shadow: 0 6px 0 var(--ink), 0 0 0 9px var(--kaya-soft);
  }
  .mascot-wrap.speaking {
    box-shadow: 0 6px 0 var(--ink), 0 0 0 9px var(--butter-soft);
  }
  .mascot-wrap.brewing {
    box-shadow: 0 6px 0 var(--ink), 0 0 0 8px var(--pandan-soft);
  }
  .badge {
    display: inline-block;
    background: var(--pandan);
    color: var(--on-pandan);
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.05em;
    padding: 5px 13px;
    border-radius: 999px;
    border: 2px solid var(--ink);
    box-shadow: 0 3px 0 var(--ink);
    margin-bottom: 12px;
  }
  h1 {
    font-family: var(--display);
    font-size: clamp(30px, 8.5vw, 40px);
    font-weight: 800;
    line-height: 1.06;
    letter-spacing: -0.025em;
    margin-bottom: 8px;
    text-wrap: balance;
  }
  h1 span { color: var(--kaya); }
  .sub {
    color: var(--muted);
    font-size: 14.5px;
    line-height: 1.48;
    max-width: 38ch;
    margin: 0 auto;
  }

  /* Signature tactile kopitiam cards */
  .card {
    background: var(--card);
    border: 3px solid var(--ink);
    border-radius: 20px;
    box-shadow: 0 8px 0 var(--ink);
    padding: 20px 18px;
  }

  /* Active order tickets */
  .tickets-wrap {
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .ticket-card {
    padding: 18px;
  }
  .ticket-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
  }
  .ticket-id {
    display: flex;
    align-items: baseline;
    gap: 8px;
  }
  .ticket-num {
    font-family: var(--display);
    font-size: 32px;
    font-weight: 800;
    line-height: 1;
    color: var(--kaya);
    font-variant-numeric: tabular-nums;
  }
  .ticket-name {
    font-weight: 700;
    font-size: 17px;
    line-height: 1.2;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 11px;
    border-radius: 999px;
    border: 2px solid var(--ink);
    font-family: var(--mono);
    font-size: 11.5px;
    font-weight: 600;
    white-space: nowrap;
    background: var(--butter-soft);
    color: var(--ink);
  }
  .pill[data-status="making"] { background: var(--kaya); color: #fff; }
  .pill[data-status="done"] { background: var(--pandan); color: var(--on-pandan); }
  .pill[data-status="failed"] { background: var(--danger-soft); color: var(--danger); }

  .bar-shell {
    width: 100%;
    height: 14px;
    background: var(--track);
    border: 2px solid var(--ink);
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 8px;
  }
  .bar-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--kaya), var(--butter));
    border-radius: 999px;
    transition: width 0.35s ease;
  }
  .bar-fill[data-status="making"] {
    background: linear-gradient(90deg, var(--kaya), var(--butter), var(--kaya));
    background-size: 200% 100%;
    animation: brewflow 1.8s linear infinite;
  }
  .bar-fill[data-status="done"] { background: var(--pandan); }
  .bar-fill[data-status="failed"] { background: var(--danger); }
  @keyframes brewflow {
    0% { background-position: 0% 0%; }
    100% { background-position: 200% 0%; }
  }
  .ticket-foot {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }

  /* Voice counter card */
  .voice {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 14px;
    text-align: center;
  }
  .mic {
    width: 118px;
    height: 118px;
    border-radius: 50%;
    border: 3px solid var(--ink);
    background: var(--pandan);
    color: var(--on-pandan);
    box-shadow: 0 6px 0 var(--ink);
    cursor: pointer;
    font-family: var(--body);
    font-weight: 700;
    font-size: 15px;
    line-height: 1.2;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 5px;
    touch-action: none;
    user-select: none;
    -webkit-user-select: none;
    -webkit-touch-callout: none;
    transition: transform 100ms ease, box-shadow 100ms ease, background 120ms ease;
  }
  .mic svg { width: 26px; height: 26px; flex-shrink: 0; }
  .mic:active, .mic.rec {
    transform: translateY(4px);
    box-shadow: 0 2px 0 var(--ink);
  }
  .mic.rec {
    background: var(--kaya);
    box-shadow: 0 2px 0 var(--ink), 0 0 0 10px var(--kaya-soft);
  }
  .mic:disabled {
    opacity: 0.55;
    cursor: not-allowed;
    box-shadow: 0 3px 0 var(--ink);
  }
  .hint-box {
    width: 100%;
    background: var(--pandan-soft);
    border: 2px solid var(--ink);
    border-radius: 12px;
    padding: 11px 14px;
    font-size: 13.5px;
    line-height: 1.45;
    color: var(--ink);
    min-height: 44px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .hint-box.reply {
    background: var(--butter-soft);
  }

  /* Confirmation drawer */
  #confirm { width: 100%; }
  .heard { font-size: 13.5px; color: var(--muted); margin-bottom: 2px; }
  .heard q { color: var(--ink); font-weight: 600; }
  .pick {
    font-family: var(--display);
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 10px;
  }
  .choices { display: flex; flex-direction: column; gap: 10px; }
  .choice {
    display: flex;
    align-items: center;
    gap: 12px;
    width: 100%;
    padding: 12px 14px;
    border-radius: 14px;
    text-align: left;
    background: var(--card);
    border: 2.5px solid var(--ink);
    box-shadow: 0 4px 0 var(--ink);
    color: var(--ink);
    font: inherit;
    cursor: pointer;
    min-height: var(--tap);
    transition: transform 90ms ease, box-shadow 90ms ease;
  }
  .choice:first-child { background: var(--pandan-soft); }
  .choice:active { transform: translateY(3px); box-shadow: 0 1px 0 var(--ink); }
  .choice .name { font-weight: 700; font-size: 15.5px; }
  .choice .desc { color: var(--muted); font-size: 13px; }
  .choice .go {
    margin-left: auto;
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 600;
    background: var(--pandan);
    color: var(--on-pandan);
    border: 2px solid var(--ink);
    border-radius: 999px;
    padding: 4px 10px;
    white-space: nowrap;
  }

  .btn {
    font: inherit;
    font-weight: 700;
    font-size: 14px;
    border-radius: 999px;
    padding: 10px 18px;
    min-height: var(--tap);
    border: 2px solid var(--ink);
    background: var(--butter);
    color: var(--ink);
    box-shadow: 0 3px 0 var(--ink);
    cursor: pointer;
  }
  .btn:active { transform: translateY(2px); box-shadow: 0 1px 0 var(--ink); }
  .btn-ghost { background: var(--card); }
  .row { display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; margin-top: 12px; }

  /* Menu board */
  .menu-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 6px;
  }
  .menu-head h2 {
    font-family: var(--display);
    font-size: 22px;
    font-weight: 800;
    line-height: 1.15;
  }
  .seg {
    display: inline-flex;
    border: 2px solid var(--ink);
    border-radius: 999px;
    overflow: hidden;
    background: var(--paper);
    font-family: var(--mono);
    font-size: 12px;
  }
  .seg button {
    font: inherit;
    font-weight: 600;
    color: var(--ink);
    background: transparent;
    border: 0;
    padding: 5px 12px;
    cursor: pointer;
    min-height: 32px;
  }
  .seg button + button { border-left: 2px solid var(--ink); }
  .seg button[aria-pressed="true"] { background: var(--ink); color: var(--card); }

  .menu-note {
    color: var(--muted);
    font-size: 13px;
    margin-bottom: 14px;
  }
  .menu {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }
  .drink {
    display: flex;
    flex-direction: column;
    gap: 8px;
    padding: 13px;
    border-radius: 16px;
    text-align: left;
    background: var(--paper);
    border: 2.5px solid var(--ink);
    box-shadow: 0 4px 0 var(--ink);
    color: var(--ink);
    font: inherit;
    cursor: pointer;
    min-height: var(--tap);
    transition: transform 90ms ease, box-shadow 90ms ease, background 120ms ease;
  }
  .drink:hover { background: var(--card); }
  .drink:active {
    transform: translateY(3px);
    box-shadow: 0 1px 0 var(--ink);
    background: var(--butter-soft);
  }
  .drink-top {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 8px;
  }
  .milk-tag {
    font-family: var(--mono);
    font-size: 10.5px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 999px;
    border: 1.5px solid var(--ink);
    background: var(--card);
    color: var(--muted);
    white-space: nowrap;
  }
  .drink .name {
    font-weight: 700;
    font-size: 15.5px;
    line-height: 1.2;
  }
  .drink .desc {
    color: var(--muted);
    font-size: 12.5px;
    line-height: 1.35;
  }

  /* Miniature clear kopitiam cup preview */
  .cup {
    position: relative;
    height: 46px;
    width: 36px;
    border: 2.5px solid var(--ink);
    border-top: 2px solid var(--ink);
    border-radius: 3px 3px 9px 9px;
    background: var(--card);
    overflow: hidden;
    flex-shrink: 0;
  }
  .cup .tea {
    position: absolute;
    left: -3px;
    right: -3px;
    bottom: -2px;
    background: var(--tea);
    transform-origin: 50% 0%;
    transition: transform 260ms ease;
  }
  .cup .tea.kopi { background: var(--kopi); }
  .cup .milk {
    position: absolute;
    left: -3px;
    right: -3px;
    background: var(--milk);
    border-top: 1.5px solid rgba(34, 24, 19, 0.25);
    transform-origin: 50% 0%;
    transition: transform 260ms ease;
  }
  .drink:hover .cup .tea,
  .drink:hover .cup .milk,
  .drink:focus-visible .cup .tea,
  .drink:focus-visible .cup .milk {
    animation: cupSlosh 1.2s ease-in-out infinite;
  }
  @keyframes cupSlosh {
    0%, 100% { transform: skewY(-2.5deg) translateY(0); }
    50% { transform: skewY(2.5deg) translateY(-1px); }
  }

  .hidden { display: none !important; }
  .foot {
    text-align: center;
    font-family: var(--mono);
    color: var(--muted);
    font-size: 11.5px;
    padding-top: 4px;
  }

  /* LiveKit camera viewer card */
  .cam-card {
    padding: 16px 18px;
  }
  .cam-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
  }
  .cam-title {
    display: flex;
    align-items: center;
    gap: 8px;
    font-family: var(--display);
    font-size: 19px;
    font-weight: 800;
    line-height: 1.15;
  }
  .live-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--kaya);
    border: 1.5px solid var(--ink);
    flex-shrink: 0;
  }
  .live-dot.on {
    background: var(--pandan);
    box-shadow: 0 0 0 4px var(--pandan-soft);
  }
  .cam-toggle {
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 600;
    padding: 6px 14px;
    min-height: 36px;
    border-radius: 999px;
    border: 2px solid var(--ink);
    background: var(--butter);
    color: var(--ink);
    box-shadow: 0 3px 0 var(--ink);
    cursor: pointer;
  }
  .cam-toggle:active { transform: translateY(2px); box-shadow: 0 1px 0 var(--ink); }
  .cam-toggle[aria-expanded="true"] { background: var(--paper); }
  .cam-body {
    margin-top: 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  .cam-tabs {
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .cam-pill-strip {
    display: flex;
    gap: 8px;
    overflow-x: auto;
    padding-bottom: 2px;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
  }
  .cam-pill-strip::-webkit-scrollbar { display: none; }
  .cam-pill {
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 600;
    padding: 6px 12px;
    min-height: 34px;
    border-radius: 999px;
    border: 2px solid var(--ink);
    background: var(--paper);
    color: var(--ink);
    cursor: pointer;
    white-space: nowrap;
    flex-shrink: 0;
  }
  .cam-pill[aria-pressed="true"] {
    background: var(--ink);
    color: var(--card);
  }
  .cam-stage {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    background: var(--ink);
    border: 2.5px solid var(--ink);
    border-radius: 14px;
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .cam-stage.grid {
    aspect-ratio: auto;
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 3px;
    background: var(--ink);
  }
  .cam-stage.grid.odd .cam-tile:first-child {
    grid-column: 1 / -1;
  }
  .cam-tile {
    position: relative;
    width: 100%;
    height: 100%;
    aspect-ratio: 16 / 9;
    background: #140f0c;
    overflow: hidden;
  }
  .cam-stage.grid .cam-tile {
    cursor: pointer;
  }
  .cam-tile video {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
  }
  .cam-tag {
    position: absolute;
    left: 8px;
    bottom: 8px;
    background: rgba(34, 24, 19, 0.82);
    color: var(--card);
    border: 1.5px solid rgba(255, 253, 249, 0.65);
    border-radius: 999px;
    padding: 2px 9px;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    pointer-events: none;
  }
  .cam-empty {
    color: var(--paper);
    font-family: var(--mono);
    font-size: 12.5px;
    padding: 16px;
    text-align: center;
  }
  .cam-status {
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
  }
  button:focus-visible { outline: 3px solid var(--kaya); outline-offset: 2px; }

  /* Desktop / wide booth display: 2-column layout with sticky live camera panel */
  @media (min-width: 900px) {
    .page.has-cam {
      max-width: 1040px;
      display: grid;
      grid-template-columns: minmax(0, 440px) minmax(0, 1fr);
      gap: 20px 24px;
      align-items: start;
    }
    .page.has-cam .hero {
      grid-column: 1 / -1;
      padding-bottom: 4px;
    }
    .page.has-cam #tickets,
    .page.has-cam #voiceCard,
    .page.has-cam .menu-card {
      grid-column: 1;
    }
    .page.has-cam #camCard {
      grid-column: 2;
      grid-row: 2 / span 4;
      position: sticky;
      top: 22px;
    }
    .page.has-cam .foot {
      grid-column: 1 / -1;
    }
  }

  @media (max-width: 360px) {
    .menu { grid-template-columns: 1fr; }
    .card { padding: 16px 14px; }
  }
  @media (prefers-reduced-motion: reduce) {
    .mascot-fx *, .cup .tea, .cup .milk { animation: none !important; }
    .bar-fill, .bar-fill[data-status="making"] { animation: none; transition: none; }
  }
</style>
</head>
<body>
<main class="page">
  <header class="hero">
    <div class="mascot-wrap" id="mascot">
      <img src="/assets/ah-huat.png" alt="Kopitiam Auntie brewing Nanyang kopi" width="136" height="136">
      <svg class="mascot-fx" viewBox="0 0 136 136" fill="none" aria-hidden="true">
        <!-- Animated kopi pour flow along the spout stream -->
        <path class="pour-shimmer" d="M62 84 Q66 94 68 106" stroke="#C87A42" stroke-width="2" stroke-linecap="round" opacity="0.8"/>
        <!-- Gentle rising steam from the cup & kettle -->
        <path class="steam-line" d="M61 100 C59 95, 62 91, 60 86" stroke="#FFFDF9" stroke-width="1.8" stroke-linecap="round"/>
        <path class="steam-line s2" d="M74 99 C72 93, 76 89, 73 83" stroke="#FFFDF9" stroke-width="1.8" stroke-linecap="round"/>
        <path class="steam-line s3" d="M44 50 C40 42, 48 34, 43 24" stroke="#FFFDF9" stroke-width="2" stroke-linecap="round"/>
      </svg>
    </div>
    <div class="badge">阿发咖啡厅 · SO-101 ROBOT BARISTA</div>
    <h1>Ah Huat <span>Barista</span></h1>
    <p class="sub">Chope your Teh or Kopi with Auntie, or tap any cup below — our robot arm brews it fresh.</p>
  </header>

  <section id="tickets" class="tickets-wrap hidden" aria-live="polite"></section>

  <section id="camCard" class="card cam-card hidden">
    <div class="cam-head">
      <div class="cam-title"><span class="live-dot" id="camDot"></span>Watch Auntie Brew Live</div>
      <button class="cam-toggle" id="camToggle" type="button" aria-expanded="false">Watch live</button>
    </div>
    <div class="cam-body hidden" id="camBody">
      <div class="cam-tabs">
        <div class="cam-pill-strip hidden" id="camSeg" role="group" aria-label="Camera angle"></div>
        <span class="cam-status" id="camStatus">Connecting…</span>
      </div>
      <div class="cam-stage" id="camStage">
        <span class="cam-empty" id="camEmpty">Connecting to kopitiam camera…</span>
      </div>
    </div>
  </section>

  <section class="card voice" id="voiceCard">
    <button class="mic" id="mic" type="button" aria-label="Hold to order">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <rect x="9" y="2" width="6" height="12" rx="3"/>
        <path d="M5 10a7 7 0 0 0 14 0"/>
        <line x1="12" y1="17" x2="12" y2="21"/>
        <line x1="8" y1="21" x2="16" y2="21"/>
      </svg>
      <span id="micLabel">Hold to order</span>
    </button>
    <p class="hint-box" id="hint">Try “Auntie, one Kopi C!” or “Teh O, thanks ah!”</p>
    <div id="confirm" class="hidden">
      <p class="heard">Heard <q id="heardText"></q></p>
      <p class="pick" id="askText"></p>
      <div class="choices" id="choices"></div>
      <div class="row">
        <button class="btn btn-ghost" id="no" type="button">None of these, say again</button>
      </div>
    </div>
  </section>

  <section class="card menu-card">
    <div class="menu-head">
      <h2>Kopitiam Menu</h2>
      <div class="seg" role="group" aria-label="Filter drinks">
        <button type="button" data-filter="all" aria-pressed="true">All</button>
        <button type="button" data-filter="tea" aria-pressed="false">Teh</button>
        <button type="button" data-filter="coffee" aria-pressed="false">Kopi</button>
      </div>
    </div>
    <p class="menu-note">Teh is tea, Kopi is coffee. O = no milk, C = evaporated milk.</p>
    <div class="menu" id="menu"></div>
  </section>

  <p class="foot">Ah Huat Barista · SO-101 Arm · Hebbian RUA · Gemini</p>
</main>

<script>
const $ = (id) => document.getElementById(id);
let menu = [], mine = [], activeFilter = 'all';

function setUncleMood(mood) {
  const el = $('mascot');
  if (!el) return;
  el.classList.remove('listening', 'speaking', 'brewing');
  if (mood) el.classList.add(mood);
}

const milkTag = (m) => m.milk === 'none' ? 'O' : m.milk === 'less' ? 'C · less' : m.milk === 'more' ? 'C · extra' : 'C';

function cupSvg(item) {
  const base = item.milk === 'none' ? 70 : (item.base === 'coffee' ? 40 : 45);
  const fill = item.milk === 'none' ? 70 : Math.round((item.target_fill_ratio || 0.7) * 100);
  const milkH = Math.max(0, fill - base);
  return `<div class="cup" aria-hidden="true">${milkH ? `<div class="milk" style="bottom:${base}%;height:${milkH}%"></div>` : ''}<div class="tea ${item.base === 'coffee' ? 'kopi' : ''}" style="height:${base}%"></div></div>`;
}

function renderMenu() {
  const shown = activeFilter === 'all' ? menu : menu.filter(m => m.base === activeFilter);
  $('menu').innerHTML = shown.map(m => `
    <button class="drink" type="button" data-id="${m.id}">
      <div class="drink-top">
        ${cupSvg(m)}
        <span class="milk-tag">${milkTag(m)}</span>
      </div>
      <span class="name">${m.name}</span>
      <span class="desc">${m.description}</span>
    </button>`).join('');
  document.querySelectorAll('.drink').forEach(b => b.addEventListener('click', () => order('/api/menu-order', {menu_id: b.dataset.id})));
}

document.querySelectorAll('.seg button').forEach(btn => {
  btn.addEventListener('click', () => {
    activeFilter = btn.dataset.filter;
    document.querySelectorAll('.seg button').forEach(b => b.setAttribute('aria-pressed', String(b === btn)));
    renderMenu();
  });
});

let liveOK = false;
async function loadMenu() {
  const r = await fetch('/api/menu'); const d = await r.json(); menu = d.items; liveOK = !!d.live;
  if (d.live_view) {
    $('camCard').classList.remove('hidden');
    document.querySelector('.page').classList.add('has-cam');
  }
  renderMenu();
}

function setHint(text, isReply = false) {
  $('hint').textContent = text;
  $('hint').classList.toggle('reply', isReply);
}

async function order(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (!r.ok) { setHint('Could not place the order, please try again.'); return; }
  const o = await r.json(); showOrder(o); resetVoice();
}

const statusText = (o) => o.status === 'queued' ? (o.position === 0 ? 'Next up' : `${o.position} ahead`)
  : o.status === 'making' ? 'Brewing now' : o.status === 'done' ? 'Swee! Ready' : 'Alamak, failed';

const statusPct = (o) => o.status === 'queued' ? (o.position === 0 ? 28 : 14)
  : o.status === 'making' ? 76 : o.status === 'done' ? 100 : 100;

const statusStage = (o) => o.status === 'queued'
  ? (o.position === 0 ? 'Auntie is setting out your cup…' : `Behind ${o.position} cup${o.position === 1 ? '' : 's'} — steady lah…`)
  : o.status === 'making' ? 'Robot arm is steeping & pulling your cup…'
  : o.status === 'done' ? 'Hot & ready — collect at the counter!'
  : 'Something went wrong — wave at the barista.';

function showOrder(o) {
  mine.unshift(o.order_id);
  render(o);
  if (navigator.vibrate) navigator.vibrate(30);
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

const tickets = {};
function render(o) {
  tickets[o.order_id] = o;
  const anyMaking = mine.slice(0, 3).some(id => tickets[id] && tickets[id].status === 'making');
  if (!live.holding && !rec) setUncleMood(anyMaking ? 'brewing' : '');
  $('tickets').classList.remove('hidden');
  $('tickets').innerHTML = mine.slice(0, 3).map(id => tickets[id]).filter(Boolean).map(t => `
    <div class="card ticket-card">
      <div class="ticket-top">
        <div class="ticket-id">
          <span class="ticket-num">#${t.order_id}</span>
          <span class="ticket-name">${t.item.name}</span>
        </div>
        <span class="pill" data-status="${t.status}">${statusText(t)}</span>
      </div>
      <div class="bar-shell" role="progressbar" aria-valuenow="${statusPct(t)}" aria-valuemin="0" aria-valuemax="100">
        <div class="bar-fill" data-status="${t.status}" style="width:${statusPct(t)}%"></div>
      </div>
      <div class="ticket-foot">
        <span>${statusStage(t)}</span>
        <span>${statusPct(t)}%</span>
      </div>
    </div>`).join('');
}

setInterval(async () => {
  for (const id of mine.slice(0, 3)) {
    const t = tickets[id]; if (t && (t.status === 'done' || t.status === 'failed')) continue;
    try { const r = await fetch(`/api/order/${id}`); if (r.ok) render(await r.json()); } catch (e) {}
  }
}, 1000);

/* ---- voice: hold to record, release to send ---- */
let stream = null, rec = null, chunks = [], startedAt = 0, stopTimer = null;
const mic = $('mic'), micLabel = $('micLabel');
const canRecord = !!(navigator.mediaDevices && window.MediaRecorder && window.isSecureContext);
if (!canRecord) { mic.disabled = true; setHint('Voice needs the HTTPS link. Tap any cup below instead.'); }

function pickMime() {
  for (const t of ['audio/mp4', 'audio/webm;codecs=opus', 'audio/webm', 'audio/ogg']) if (MediaRecorder.isTypeSupported(t)) return t;
  return '';
}

async function ensureMic() {
  if (stream) return true;
  try { stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true}}); return true; }
  catch (e) { setHint('Microphone blocked. Tap any cup below instead.'); return false; }
}

async function startRec(ev) {
  ev.preventDefault();
  if (rec || mic.disabled) return;
  const hadStream = !!stream;
  if (!(await ensureMic())) return;
  if (!hadStream) { setHint('Mic ready. Now hold the button and speak.'); return; }
  chunks = []; const mime = pickMime();
  rec = new MediaRecorder(stream, mime ? {mimeType: mime} : undefined);
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  rec.onstop = send;
  rec.start(); startedAt = Date.now();
  mic.classList.add('rec'); micLabel.textContent = 'Listening…'; setHint('Release when done!');
  setUncleMood('listening');
  stopTimer = setTimeout(stopRec, 8000);
}

function stopRec() {
  clearTimeout(stopTimer);
  if (!rec) return;
  if (rec.state !== 'inactive') rec.stop();
  mic.classList.remove('rec'); micLabel.textContent = 'Hold to order';
  setUncleMood('');
}

async function send() {
  const r0 = rec; rec = null;
  if (Date.now() - startedAt < 500) { setHint('Hold a bit longer while you speak.'); return; }
  const blob = new Blob(chunks, {type: r0.mimeType || 'audio/mp4'});
  mic.disabled = true; setHint('Listening to that…');
  try {
    const r = await fetch('/api/voice-parse', {method: 'POST', headers: {'Content-Type': blob.type}, body: blob});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'failed');
    showConfirm(d);
  } catch (e) { setHint('That did not go through. Try again or tap a drink.'); }
  finally { mic.disabled = false; }
}

function showConfirm(d) {
  const cands = d.candidates || [];
  $('heardText').textContent = d.heard || '…';
  if (!cands.length) {
    $('confirm').classList.add('hidden');
    setHint(`Heard “${d.heard || 'nothing'}”, which is not on the menu. Say it again or tap a drink.`);
    return;
  }
  $('askText').textContent = cands.length === 1 ? 'Is this your order?' : 'Which one did you mean?';
  $('choices').innerHTML = cands.map(c => `
    <button class="choice" type="button" data-id="${c.id}">
      ${cupSvg(c)}
      <span><span class="name">${c.name}</span><br><span class="desc">${c.description}</span></span>
      <span class="go">Order</span>
    </button>`).join('');
  document.querySelectorAll('.choice').forEach(b => b.addEventListener('click',
    () => order('/api/confirm', {menu_id: b.dataset.id, heard: d.heard})));
  $('confirm').classList.remove('hidden'); mic.classList.add('hidden'); $('hint').classList.add('hidden');
}

function resetVoice() {
  $('confirm').classList.add('hidden'); mic.classList.remove('hidden'); $('hint').classList.remove('hidden');
  if (canRecord) setHint('Try “Auntie, one Kopi C!” or “Teh O, thanks ah!”');
}


/* ---- live: hold to talk to the Seed realtime uncle; his voice streams back ---- */
const WORKLET = `class Down16k extends AudioWorkletProcessor {
  constructor() { super(); this.ratio = sampleRate / 16000; this.acc = 0; this.sum = 0; this.n = 0; this.buf = [];
    this.port.onmessage = () => this.flush(); }
  flush() { if (this.buf.length) { const a = new Int16Array(this.buf); this.buf = []; this.port.postMessage(a.buffer, [a.buffer]); } }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0]; if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.sum += ch[i]; this.n++; this.acc += 1;
      if (this.acc >= this.ratio) { this.acc -= this.ratio; const v = this.sum / this.n; this.sum = 0; this.n = 0;
        this.buf.push(Math.max(-1, Math.min(1, v)) * 32767); }
    }
    if (this.buf.length >= 1600) this.flush();   // 100 ms at 16 kHz
    return true;
  }
}
registerProcessor('down16k', Down16k);`;

const live = { ctx: null, node: null, ws: null, holding: false, playAt: 0, sources: [] };

async function liveAudio() {
  if (!live.ctx) live.ctx = new (window.AudioContext || window.webkitAudioContext)();
  if (live.ctx.state === 'suspended') await live.ctx.resume();
  if (live.node) return true;
  if (!(await ensureMic())) return false;
  const url = URL.createObjectURL(new Blob([WORKLET], {type: 'application/javascript'}));
  await live.ctx.audioWorklet.addModule(url);
  live.node = new AudioWorkletNode(live.ctx, 'down16k');
  live.ctx.createMediaStreamSource(stream).connect(live.node);
  const mute = live.ctx.createGain(); mute.gain.value = 0; live.node.connect(mute).connect(live.ctx.destination);
  live.node.port.onmessage = (e) => { if ((live.holding || live.flushing) && live.ws && live.ws.readyState === 1) live.ws.send(e.data); live.flushing = false; };
  return true;
}

function liveConnect() {
  return new Promise((resolve) => {
    if (live.ws && live.ws.readyState === 1) return resolve(true);
    const ws = new WebSocket((location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws/live');
    ws.binaryType = 'arraybuffer';
    const timer = setTimeout(() => { ws.close(); resolve(false); }, 5000);
    ws.onopen = () => { clearTimeout(timer); live.ws = ws; resolve(true); };
    ws.onerror = () => { clearTimeout(timer); resolve(false); };
    ws.onclose = () => { if (live.ws === ws) live.ws = null; };
    ws.onmessage = onLiveMessage;
  });
}

function stopPlayback() { live.sources.forEach(s => { try { s.stop(); } catch (e) {} }); live.sources = []; live.playAt = 0; }

function playPcm(buf) {
  const pcm = new Int16Array(buf); if (!pcm.length) return;
  const b = live.ctx.createBuffer(1, pcm.length, 24000); const ch = b.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  const src = live.ctx.createBufferSource(); src.buffer = b; src.connect(live.ctx.destination);
  live.playAt = Math.max(live.playAt, live.ctx.currentTime + 0.05); src.start(live.playAt); live.playAt += b.duration;
  live.sources.push(src); src.onended = () => { live.sources = live.sources.filter(x => x !== src); };
}

function onLiveMessage(e) {
  if (typeof e.data !== 'string') { playPcm(e.data); return; }
  const m = JSON.parse(e.data);
  if (m.type === 'speaking') { setHint('Auntie is answering…', true); setUncleMood('speaking'); }
  else if (m.type === 'reply' && m.text) { setHint(`Auntie: “${m.text}”`, true); setUncleMood('speaking'); }
  else if (m.type === 'done') { setUncleMood(''); }
  else if (m.type === 'cancel') { stopPlayback(); setUncleMood(''); }
  else if (m.type === 'order') { showOrder(m.order); setHint(`Got it! Order #${m.order.order_id}: ${m.order.item.name}. Hold to order another.`, true); }
  else if (m.type === 'error') { liveOK = false; setUncleMood(''); setHint('Live voice is unavailable, hold to record instead or tap a drink.'); }
}

async function liveStart(ev) {
  ev.preventDefault();
  if (live.holding || mic.disabled) return;
  const hadMic = !!stream;
  if (!(await liveAudio())) return;
  if (!hadMic) { setHint('Mic ready. Now hold the button and speak.'); return; }
  if (!(await liveConnect())) { liveOK = false; return startRec(ev); }
  stopPlayback();
  live.holding = true;
  mic.classList.add('rec'); micLabel.textContent = 'Listening…'; setHint('Release when done!');
  setUncleMood('listening');
}

function liveStop() {
  if (!live.holding) return;
  live.holding = false;
  mic.classList.remove('rec'); micLabel.textContent = 'Hold to order';
  setUncleMood('');
  live.flushing = true; live.node.port.postMessage('flush');
  setTimeout(() => { if (live.ws && live.ws.readyState === 1) live.ws.send(JSON.stringify({type: 'commit'})); }, 60);
  setHint('Auntie is listening…');
}

$('no').addEventListener('click', resetVoice);
mic.addEventListener('pointerdown', (ev) => (liveOK ? liveStart(ev) : startRec(ev)));
['pointerup', 'pointercancel', 'pointerleave'].forEach(t => mic.addEventListener(t, () => (live.holding ? liveStop() : stopRec())));
mic.addEventListener('contextmenu', (e) => e.preventDefault());

/* ---- live camera viewer (LiveKit WebRTC, loaded on demand) ---- */
const isDesktop = () => window.matchMedia('(min-width: 900px)').matches;
const camState = { open: false, room: null, tracks: new Map(), active: null, labels: {} };

function camLabel(id) {
  if (camState.labels[id]) return camState.labels[id];
  return id.replace(/[-_]+/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
}

function loadLivekitSdk() {
  if (window.LivekitClient) return Promise.resolve(window.LivekitClient);
  return new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = 'https://cdn.jsdelivr.net/npm/livekit-client@2/dist/livekit-client.umd.min.js';
    s.onload = () => resolve(window.LivekitClient);
    s.onerror = () => reject(new Error('Could not load LiveKit player'));
    document.head.appendChild(s);
  });
}

function makeCamTile(id, track, clickable) {
  const tile = document.createElement('div');
  tile.className = 'cam-tile';
  const el = track.attach();
  el.muted = true; el.playsInline = true; el.autoplay = true;
  tile.appendChild(el);
  const tag = document.createElement('span');
  tag.className = 'cam-tag';
  tag.textContent = camLabel(id);
  tile.appendChild(tag);
  if (clickable) {
    tile.title = `Focus ${camLabel(id)}`;
    tile.addEventListener('click', () => { camState.active = id; renderCamStage(); });
  }
  return tile;
}

function renderCamStage() {
  const names = Array.from(camState.tracks.keys());
  const seg = $('camSeg'), stage = $('camStage');
  stage.classList.remove('grid', 'odd');
  if (!names.length) {
    seg.classList.add('hidden');
    stage.innerHTML = '<span class="cam-empty">Waiting for a camera in the room…</span>';
    $('camStatus').textContent = 'Connected · no video yet';
    return;
  }
  if (!camState.active || (camState.active !== '__all__' && !camState.tracks.has(camState.active))) {
    camState.active = (names.length > 1 && isDesktop()) ? '__all__' : names[0];
  }
  if (names.length > 1) {
    seg.classList.remove('hidden');
    const pills = [
      `<button class="cam-pill" type="button" data-cam="__all__" aria-pressed="${camState.active === '__all__'}">All (${names.length})</button>`,
      ...names.map(n => `<button class="cam-pill" type="button" data-cam="${n}" aria-pressed="${n === camState.active}">${camLabel(n)}</button>`)
    ];
    seg.innerHTML = pills.join('');
    seg.querySelectorAll('button').forEach(b => b.addEventListener('click', () => { camState.active = b.dataset.cam; renderCamStage(); }));
  } else {
    seg.classList.add('hidden');
    camState.active = names[0];
  }

  stage.innerHTML = '';
  if (camState.active === '__all__' && names.length > 1) {
    stage.classList.add('grid');
    if (names.length % 2 === 1) stage.classList.add('odd');
    names.forEach(n => stage.appendChild(makeCamTile(n, camState.tracks.get(n), true)));
    $('camStatus').textContent = `Live · ${names.length} cameras (tap any to zoom)`;
  } else {
    stage.appendChild(makeCamTile(camState.active, camState.tracks.get(camState.active), false));
    $('camStatus').textContent = `Live · ${camLabel(camState.active)}`;
  }
}

async function openCam() {
  camState.open = true;
  $('camToggle').setAttribute('aria-expanded', 'true');
  $('camToggle').textContent = 'Hide';
  $('camBody').classList.remove('hidden');
  $('camStatus').textContent = 'Connecting…';
  $('camStage').classList.remove('grid');
  $('camStage').innerHTML = '<span class="cam-empty">Connecting to kopitiam camera…</span>';
  try {
    const [lk, r] = await Promise.all([loadLivekitSdk(), fetch('/api/live-view')]);
    const cfg = await r.json();
    if (!cfg.available) throw new Error('Live camera is not configured');
    camState.labels = cfg.labels || {};
    const room = new lk.Room({ adaptiveStream: true, dynacast: true });
    camState.room = room;
    const addTrack = (track, participant) => {
      if (track.kind !== lk.Track.Kind.Video) return;
      camState.tracks.set(participant.identity || 'camera', track);
      renderCamStage();
    };
    room.on(lk.RoomEvent.TrackSubscribed, (track, _pub, participant) => addTrack(track, participant));
    room.on(lk.RoomEvent.TrackUnsubscribed, (track, _pub, participant) => {
      if (track.kind !== lk.Track.Kind.Video) return;
      track.detach();
      camState.tracks.delete(participant.identity || 'camera');
      renderCamStage();
    });
    room.on(lk.RoomEvent.Disconnected, () => {
      $('camDot').classList.remove('on');
      if (camState.open) $('camStatus').textContent = 'Disconnected';
    });
    await room.connect(cfg.url, cfg.token);
    $('camDot').classList.add('on');
    room.remoteParticipants.forEach((p) => {
      p.trackPublications.forEach((pub) => { if (pub.track) addTrack(pub.track, p); });
    });
    renderCamStage();
  } catch (err) {
    $('camStatus').textContent = 'Unavailable';
    $('camStage').innerHTML = `<span class="cam-empty">${err.message || 'Could not connect to live camera.'}</span>`;
  }
}

function closeCam() {
  camState.open = false;
  $('camToggle').setAttribute('aria-expanded', 'false');
  $('camToggle').textContent = 'Watch live';
  $('camBody').classList.add('hidden');
  $('camDot').classList.remove('on');
  camState.tracks.forEach(t => { try { t.detach(); } catch (e) {} });
  camState.tracks.clear();
  camState.active = null;
  if (camState.room) { try { camState.room.disconnect(); } catch (e) {} camState.room = null; }
}

$('camToggle').addEventListener('click', () => (camState.open ? closeCam() : openCam()));
loadMenu();
</script>
</body>
</html>
"""


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv()
    ap = argparse.ArgumentParser(description="Phone ordering server (standalone; the HUD can also start it).")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--menu", type=Path, default=DEFAULT_MENU_PATH)
    ap.add_argument("--fake-robot", action="store_true", help="Pretend each pour takes 6 s (no RUA station).")
    ap.add_argument("--planner", choices=["offline", "dry-run", "live"], default=None,
                    help="Gemini plans each order over tasks/*.json and runs scripts/run_task.py in this mode "
                         "(offline/dry-run: no motion; live: MOVES THE ARM).")
    ap.add_argument("--tunnel", action="store_true", help="Open a Cloudflare quick tunnel and print a QR code.")
    args = ap.parse_args()
    if not args.fake_robot and not args.planner:
        raise SystemExit("Standalone mode needs --fake-robot or --planner MODE; for the sim arm run hackathon.hud_server --order-port.")

    def fake_pour(order) -> str:
        time.sleep(6)
        return f"(fake) poured to {order.item.target_fill_ratio:.0%}"

    if args.planner:
        from hackathon.real.planner import make_order_executor

        queue = OrderQueue(make_order_executor(args.planner)).start()
        mode = f"Gemini planner, {args.planner}"
    else:
        queue = OrderQueue(fake_pour).start()
        mode = "fake robot"
    serve_orders(OrderApp(load_menu(args.menu), queue), args.port)
    print(f"Phone ordering on http://127.0.0.1:{args.port}/order ({mode})")
    if args.tunnel:
        proc, url = start_tunnel(args.port)
        import segno

        print(f"Public: {url}/order")
        segno.make(f"{url}/order", error="m").terminal(compact=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
