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
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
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


def make_web_app(app: OrderApp) -> web.Application:
    async def page(_req: web.Request) -> web.Response:
        return web.Response(text=PHONE_HTML, content_type="text/html", headers={"Cache-Control": "no-store"})

    async def menu(_req: web.Request) -> web.Response:
        return web.json_response({"items": [i.public() for i in app.menu.items],
                                  "live": live_available()})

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

    async def not_found(_req: web.Request) -> web.Response:
        return web.json_response({"error": "not_found"}, status=404)

    wa = web.Application(client_max_size=MAX_AUDIO_BYTES)
    wa.add_routes([
        web.get("/", page), web.get("/order", page),
        web.get("/api/menu", menu),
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
    import segno

    return segno.make(url, error="m").svg_inline(scale=8, dark="#0d1117", light="#ffffff")


PHONE_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Robot Kopitiam</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Geist:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
/* Tokens from Kaki (web/src/ui/tokens.css): cool pearl and glass, teal = live, orange = action. */
:root {
  color-scheme: light;
  --color-bg: #e9ecf2; --bg-glow-a: rgba(0,190,170,.22); --bg-glow-b: rgba(255,90,31,.16);
  --panel: rgba(255,255,255,.72); --color-surface: #fff; --color-text: #0d1117; --color-muted: #5a6472;
  --color-faint: #8d96a4; --color-border: rgba(13,17,23,.09); --color-border-strong: rgba(13,17,23,.18);
  --color-ink: #0d1117; --color-accent: #00a58e; --color-accent-strong: #007f6d; --color-accent-soft: rgba(0,165,142,.12);
  --color-host: #ff5a1f; --color-host-text: #d9440c; --color-host-soft: rgba(255,90,31,.12);
  --color-info: #3b4cd6; --color-info-soft: rgba(88,101,255,.12); --color-danger: #e5334b; --color-danger-soft: rgba(229,51,75,.1);
  --on-accent: #fff; --tea: #a8642a; --kopi: #4a2c1a; --milk: #e9d3b4;
  --shadow-card: 0 1px 0 rgba(255,255,255,.8) inset, 0 20px 50px -22px rgba(30,40,70,.28);
  --font-sans: "Geist", "Inter", system-ui, -apple-system, sans-serif;
  --radius-lg: 1.2rem; --radius-pill: 999px; --tap-target: 44px;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --color-bg: #0c0f14; --bg-glow-a: rgba(0,190,170,.16); --bg-glow-b: rgba(255,90,31,.14);
    --panel: rgba(255,255,255,.055); --color-surface: #151a22; --color-text: #f1f4f9; --color-muted: #98a2b3;
    --color-faint: #667085; --color-border: rgba(255,255,255,.09); --color-border-strong: rgba(255,255,255,.2);
    --color-ink: #f1f4f9; --color-accent: #2fe0c4; --color-accent-strong: #7ff0dc; --color-accent-soft: rgba(47,224,196,.14);
    --color-host-text: #ff8a5c; --color-host-soft: rgba(255,90,31,.18); --color-info: #aab3ff; --color-info-soft: rgba(139,149,255,.16);
    --color-danger: #ff6b7e; --color-danger-soft: rgba(255,107,126,.14); --on-accent: #06201b;
    --shadow-card: 0 1px 0 rgba(255,255,255,.06) inset, 0 24px 60px -24px rgba(0,0,0,.7);
  }
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; }
body {
  margin: 0; min-height: 100vh; font-family: var(--font-sans); color: var(--color-text); line-height: 1.5;
  background:
    radial-gradient(60rem 40rem at 0% 0%, var(--bg-glow-a), transparent 60%),
    radial-gradient(50rem 40rem at 100% 10%, var(--bg-glow-b), transparent 60%),
    var(--color-bg);
  -webkit-font-smoothing: antialiased; overflow-x: hidden;
}
.page { max-width: 30rem; margin: 0 auto; padding: max(24px, env(safe-area-inset-top)) 16px 40px; display: flex; flex-direction: column; gap: 16px; }
.eyebrow { margin: 0; font-size: .75rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: var(--color-accent); }
h1 { margin: 4px 0 6px; font-size: clamp(32px, 9vw, 44px); line-height: 1; letter-spacing: -.04em; }
.sub { margin: 0; color: var(--color-muted); font-size: 15px; }
.card { background: var(--panel); border: 1px solid var(--color-border); border-radius: 20px; box-shadow: var(--shadow-card);
  padding: 18px; -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px); }
.card h2 { margin: 0 0 4px; font-size: 18px; letter-spacing: -.02em; }
.menu { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 12px; }
.drink { display: flex; flex-direction: column; gap: 10px; padding: 14px; border-radius: 16px; text-align: left;
  background: var(--color-surface); border: 1px solid var(--color-border); color: inherit; font: inherit; cursor: pointer;
  min-height: var(--tap-target); transition: transform 140ms ease, border-color 140ms ease; }
.drink:active { transform: scale(.98); border-color: var(--color-accent); }
.drink .name { font-weight: 700; font-size: 16px; letter-spacing: -.01em; }
.drink .desc { color: var(--color-muted); font-size: 13px; line-height: 1.35; }
.cup { position: relative; height: 54px; width: 40px; border: 2px solid var(--color-border-strong); border-top: none;
  border-radius: 0 0 9px 9px; overflow: hidden; }
.cup .tea { position: absolute; left: 0; right: 0; bottom: 0; height: 38%; background: var(--tea); }
.cup .tea.kopi { background: var(--kopi); }
.cup .milk { position: absolute; left: 0; right: 0; background: var(--milk); }
.voice { display: flex; flex-direction: column; align-items: center; gap: 12px; text-align: center; }
.mic { width: 112px; height: 112px; border-radius: 50%; border: none; cursor: pointer; font: inherit; font-weight: 700;
  color: var(--on-accent); background: var(--color-accent); box-shadow: 0 14px 30px -12px var(--color-accent);
  touch-action: none; user-select: none; -webkit-user-select: none; -webkit-touch-callout: none; transition: transform 120ms ease; }
.mic.rec { background: var(--color-host); box-shadow: 0 0 0 10px var(--color-host-soft); transform: scale(1.06); }
.mic:disabled { opacity: .5; }
.hint { color: var(--color-muted); font-size: 14px; margin: 0; min-height: 21px; }
.btn { font: inherit; font-weight: 600; border-radius: var(--radius-pill); padding: 11px 18px; min-height: var(--tap-target);
  border: 1px solid transparent; cursor: pointer; }
.btn-primary { background: var(--color-ink); color: var(--color-bg); }
.btn-ghost { background: var(--color-surface); color: var(--color-text); border-color: var(--color-border-strong); }
.row { display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; }
.heard { font-size: 15px; color: var(--color-muted); margin: 0; }
.heard q { color: var(--color-text); }
.pick { font-size: 22px; font-weight: 700; letter-spacing: -.02em; margin: 2px 0 0; }
.pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: var(--radius-pill);
  font-size: 12px; font-weight: 600; letter-spacing: .02em; background: var(--color-info-soft); color: var(--color-info); }
.pill[data-status="making"] { background: var(--color-host-soft); color: var(--color-host-text); }
.pill[data-status="done"] { background: var(--color-accent-soft); color: var(--color-accent-strong); }
.pill[data-status="failed"] { background: var(--color-danger-soft); color: var(--color-danger); }
.ticket { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.ticket .num { font-size: 40px; font-weight: 800; letter-spacing: -.04em; line-height: 1; }
.ticket .what { font-weight: 600; }
.ticket .when { color: var(--color-muted); font-size: 13px; }
.choices { display: flex; flex-direction: column; gap: 10px; margin-top: 12px; }
.choice { display: flex; align-items: center; gap: 12px; width: 100%; padding: 12px 14px; border-radius: 16px; text-align: left;
  background: var(--color-surface); border: 1px solid var(--color-border-strong); color: inherit; font: inherit; cursor: pointer; min-height: var(--tap-target); }
.choice:first-child { border-color: var(--color-accent); box-shadow: 0 0 0 3px var(--color-accent-soft); }
.choice .name { font-weight: 700; } .choice .desc { color: var(--color-muted); font-size: 13px; }
.choice .go { margin-left: auto; font-weight: 600; color: var(--color-accent-strong); white-space: nowrap; }
.hidden { display: none !important; }
.foot { text-align: center; color: var(--color-faint); font-size: 12px; }
</style>
</head>
<body>
<main class="page">
  <header>
    <p class="eyebrow">Robot kopitiam</p>
    <h1>Teh or kopi, uncle?</h1>
    <p class="sub">Tap a drink, or hold the button and order like at the kopitiam. The robot arm makes it.</p>
  </header>

  <section id="tickets" class="hidden" aria-live="polite"></section>

  <section class="card voice" id="voiceCard">
    <button class="mic" id="mic" aria-label="Hold to talk">Hold<br>to talk</button>
    <p class="hint" id="hint">Try “Uncle, one Kopi C!” or “Teh O, thanks”</p>
    <div id="confirm" class="hidden" style="width:100%">
      <p class="heard">Heard <q id="heardText"></q></p>
      <p class="pick" id="askText"></p>
      <div class="choices" id="choices"></div>
      <div class="row" style="margin-top:12px">
        <button class="btn btn-ghost" id="no">None of these, say again</button>
      </div>
    </div>
  </section>

  <section class="card">
    <h2>Menu</h2>
    <p class="sub" style="font-size:13px;margin-bottom:12px">Teh is tea, Kopi is coffee. O = no milk, C = with milk.</p>
    <div class="menu" id="menu"></div>
  </section>

  <p class="foot">SO-101 arm · RUA · Seed</p>
</main>

<script>
const $ = (id) => document.getElementById(id);
let menu = [], mine = [];

function cupSvg(item) {
  // tea/coffee base at the bottom, milk layer on top up to the final level; O drinks have no milk
  const base = item.milk === 'none' ? 70 : (item.base === 'coffee' ? 40 : 45);
  const fill = item.milk === 'none' ? 70 : Math.round((item.target_fill_ratio || 0.7) * 100);
  return `<div class="cup" aria-hidden="true"><div class="milk" style="bottom:${base}%;height:${Math.max(0, fill - base)}%"></div><div class="tea ${item.base === 'coffee' ? 'kopi' : ''}" style="height:${base}%"></div></div>`;
}

let liveOK = false;
async function loadMenu() {
  const r = await fetch('/api/menu'); const d = await r.json(); menu = d.items; liveOK = !!d.live;
  $('menu').innerHTML = menu.map(m => `
    <button class="drink" data-id="${m.id}">
      ${cupSvg(m)}
      <span class="name">${m.name}</span><span class="desc">${m.description}</span>
    </button>`).join('');
  document.querySelectorAll('.drink').forEach(b => b.addEventListener('click', () => order('/api/menu-order', {menu_id: b.dataset.id})));
}

async function order(url, body) {
  const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  if (!r.ok) { $('hint').textContent = 'Could not place the order, please try again.'; return; }
  const o = await r.json(); showOrder(o); resetVoice();
}

const statusText = (o) => o.status === 'queued' ? (o.position === 0 ? 'Next up' : `${o.position} ahead`)
  : o.status === 'making' ? 'Pouring now' : o.status === 'done' ? 'Ready, enjoy!' : 'Something went wrong';

function showOrder(o) { mine.unshift(o.order_id); render(o); if (navigator.vibrate) navigator.vibrate(30); }

const tickets = {};
function render(o) {
  tickets[o.order_id] = o;
  $('tickets').classList.remove('hidden');
  $('tickets').innerHTML = mine.slice(0, 3).map(id => tickets[id]).filter(Boolean).map(t => `
    <div class="card ticket">
      <div><div class="when">Order</div><div class="num">#${t.order_id}</div></div>
      <div style="text-align:right"><div class="what">${t.item.name}</div><span class="pill" data-status="${t.status}">${statusText(t)}</span></div>
    </div>`).join('<div style="height:10px"></div>');
}

setInterval(async () => {
  for (const id of mine.slice(0, 3)) {
    const t = tickets[id]; if (t && (t.status === 'done' || t.status === 'failed')) continue;
    try { const r = await fetch(`/api/order/${id}`); if (r.ok) render(await r.json()); } catch (e) {}
  }
}, 1000);

/* ---- voice: hold to record, release to send ---- */
let stream = null, rec = null, chunks = [], startedAt = 0, stopTimer = null;
const mic = $('mic');
const canRecord = !!(navigator.mediaDevices && window.MediaRecorder && window.isSecureContext);
if (!canRecord) { mic.disabled = true; $('hint').textContent = 'Voice needs the https link. Tap a drink below instead.'; }

function pickMime() {
  for (const t of ['audio/mp4', 'audio/webm;codecs=opus', 'audio/webm', 'audio/ogg']) if (MediaRecorder.isTypeSupported(t)) return t;
  return '';
}

async function ensureMic() {
  if (stream) return true;
  try { stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true}}); return true; }
  catch (e) { $('hint').textContent = 'Microphone blocked. Tap a drink below instead.'; return false; }
}

async function startRec(ev) {
  ev.preventDefault();
  if (rec || mic.disabled) return;
  const hadStream = !!stream;
  if (!(await ensureMic())) return;
  if (!hadStream) { $('hint').textContent = 'Mic ready. Now hold the button and speak.'; return; }  // permission prompt broke the hold
  chunks = []; const mime = pickMime();
  rec = new MediaRecorder(stream, mime ? {mimeType: mime} : undefined);
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  rec.onstop = send;
  rec.start(); startedAt = Date.now();
  mic.classList.add('rec'); mic.innerHTML = 'Listening…'; $('hint').textContent = 'Release when you are done.';
  stopTimer = setTimeout(stopRec, 8000);
}

function stopRec() {
  clearTimeout(stopTimer);
  if (!rec) return;
  if (rec.state !== 'inactive') rec.stop();
  mic.classList.remove('rec'); mic.innerHTML = 'Hold<br>to talk';
}

async function send() {
  const r0 = rec; rec = null;
  if (Date.now() - startedAt < 500) { $('hint').textContent = 'Hold a bit longer while you speak.'; return; }
  const blob = new Blob(chunks, {type: r0.mimeType || 'audio/mp4'});
  mic.disabled = true; $('hint').textContent = 'Listening to that…';
  try {
    const r = await fetch('/api/voice-parse', {method: 'POST', headers: {'Content-Type': blob.type}, body: blob});
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || 'failed');
    showConfirm(d);
  } catch (e) { $('hint').textContent = 'Sorry, that did not go through. Try again or tap a drink.'; }
  finally { mic.disabled = false; }
}

function showConfirm(d) {
  const cands = d.candidates || [];
  $('heardText').textContent = d.heard || '…';
  if (!cands.length) {
    $('confirm').classList.add('hidden');
    $('hint').textContent = `Heard “${d.heard || 'nothing'}”, but that is not on the menu. Say it again or tap a drink.`;
    return;
  }
  $('askText').textContent = cands.length === 1 ? 'Is this your order?' : 'Which one did you mean?';
  $('choices').innerHTML = cands.map(c => `
    <button class="choice" data-id="${c.id}">
      ${cupSvg(c)}
      <span><span class="name">${c.name}</span><br><span class="desc">${c.description}</span></span>
      <span class="go">Order</span>
    </button>`).join('');
  document.querySelectorAll('.choice').forEach(b => b.addEventListener('click',
    () => order('/api/confirm', {menu_id: b.dataset.id, heard: d.heard})));
  $('confirm').classList.remove('hidden'); mic.classList.add('hidden'); $('hint').classList.add('hidden');
}

function resetVoice() { $('confirm').classList.add('hidden'); mic.classList.remove('hidden'); $('hint').classList.remove('hidden');
  if (canRecord) $('hint').textContent = 'Try “Uncle, one Kopi C!” or “Teh O, thanks”'; }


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
  if (m.type === 'speaking') { $('hint').textContent = 'Uncle is answering…'; }
  else if (m.type === 'reply' && m.text) { $('hint').textContent = `Uncle: “${m.text}”`; }
  else if (m.type === 'cancel') { stopPlayback(); }
  else if (m.type === 'order') { showOrder(m.order); $('hint').textContent = `Got it! Order #${m.order.order_id}: ${m.order.item.name}. Hold to order another.`; }
  else if (m.type === 'error') { liveOK = false; $('hint').textContent = 'Live voice is unavailable, hold to record instead or tap a drink.'; }
}

async function liveStart(ev) {
  ev.preventDefault();
  if (live.holding || mic.disabled) return;
  const hadMic = !!stream;
  if (!(await liveAudio())) return;
  if (!hadMic) { $('hint').textContent = 'Mic ready. Now hold the button and speak.'; return; }  // permission prompt broke the hold
  if (!(await liveConnect())) { liveOK = false; return startRec(ev); }
  stopPlayback();
  live.holding = true;
  mic.classList.add('rec'); mic.innerHTML = 'Listening…'; $('hint').textContent = 'Release when you are done.';
}

function liveStop() {
  if (!live.holding) return;
  live.holding = false;
  mic.classList.remove('rec'); mic.innerHTML = 'Hold<br>to talk';
  live.flushing = true; live.node.port.postMessage('flush');
  setTimeout(() => { if (live.ws && live.ws.readyState === 1) live.ws.send(JSON.stringify({type: 'commit'})); }, 60);
  $('hint').textContent = 'Uncle is listening…';
}

$('no').addEventListener('click', resetVoice);
mic.addEventListener('pointerdown', (ev) => (liveOK ? liveStart(ev) : startRec(ev)));
['pointerup', 'pointercancel', 'pointerleave'].forEach(t => mic.addEventListener(t, () => (live.holding ? liveStop() : stopRec())));
mic.addEventListener('contextmenu', (e) => e.preventDefault());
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
    ap.add_argument("--tunnel", action="store_true", help="Open a Cloudflare quick tunnel and print a QR code.")
    args = ap.parse_args()
    if not args.fake_robot:
        raise SystemExit("Standalone mode only supports --fake-robot; for the real arm run hackathon.hud_server --order-port.")

    def fake_pour(order) -> str:
        time.sleep(6)
        return f"(fake) poured to {order.item.target_fill_ratio:.0%}"

    queue = OrderQueue(fake_pour).start()
    serve_orders(OrderApp(load_menu(args.menu), queue), args.port)
    print(f"Phone ordering on http://127.0.0.1:{args.port}/order (fake robot)")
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
