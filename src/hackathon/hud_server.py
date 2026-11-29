"""Zero-dependency Web Ordering + Live Side-View Liquid HUD Server.

Streams annotated MJPEG frames directly from the local `LiquidLevelMonitor` thread
(never via RUA HTTP snapshots), supports 2-click browser CupROI calibration,
and offers both Gemini natural-language orders and offline 1-click direct pour presets.
"""

from __future__ import annotations

import argparse
import asyncio
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

from dotenv import load_dotenv
from hebbian_rua import RobotToolCall, StationClient
from hebbian_rua.client.contract.station_api import ArmMode

from hackathon.agent import build_liquid_monitor_from_layout, run_agent
from hackathon.skills import DEFAULT_LAYOUT_PATH, HackathonRobotTools
from hackathon.menu import load_menu
from hackathon.order_server import OrderApp, qr_svg, serve_orders, start_tunnel
from hackathon.orders import Order, OrderQueue
from hackathon.vision import CupROI, LiquidLevelMonitor

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AI Barista — Live Liquid Control HUD</title>
<style>
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #11161d; color: #eef2f6; display: grid; grid-template-columns: 360px 1fr; height: 100vh; }
  .panel { padding: 20px; border-right: 1px solid #263040; display: flex; flex-direction: column; gap: 14px; overflow-y: auto; }
  h2 { margin: 0 0 4px 0; font-size: 20px; }
  .sub { color: #8fa1b3; font-size: 13px; }
  button { padding: 12px 14px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #fff; font-size: 15px; font-weight: 600; cursor: pointer; text-align: left; }
  button:hover { background: #2b3b54; }
  button.primary { background: #2563eb; border-color: #3b82f6; text-align: center; }
  textarea { width: 100%; box-sizing: border-box; border-radius: 8px; border: 1px solid #334155; background: #0f172a; color: #fff; padding: 10px; font-size: 14px; resize: vertical; }
  .gauge { background: #0f172a; border: 1px solid #263040; border-radius: 10px; padding: 14px; }
  .bar-bg { height: 22px; background: #1e293b; border-radius: 6px; overflow: hidden; margin-top: 8px; }
  .bar-fill { height: 100%; background: #10b981; width: 0%; transition: width 0.08s linear; }
  .hud { display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 16px; position: relative; }
  #cam { max-width: 100%; max-height: 82vh; border-radius: 10px; border: 1px solid #334155; cursor: crosshair; }
  .status { font-family: ui-monospace, monospace; font-size: 13px; color: #93c5fd; white-space: pre-wrap; background: #0b0f17; padding: 10px; border-radius: 8px; border: 1px solid #1e293b; min-height: 64px; }
</style>
</head>
<body>
  <div class="panel">
    <div>
      <h2>AI Barista Control</h2>
      <div class="sub">SO-101 + Gemini + RUA Real-Time Meniscus Stop</div>
    </div>

    <div class="gauge">
      <div style="display:flex;justify-content:space-between;font-weight:700;">
        <span>Measured Fill</span><span id="fillText">-- %</span>
      </div>
      <div class="bar-bg"><div class="bar-fill" id="fillBar"></div></div>
      <div class="sub" id="modeText" style="margin-top:6px;">Mode: --</div>
    </div>

    <div class="sub">1-Click Presets (Gemini / Direct Offline Fallback):</div>
    <button onclick="sendPreset(0.55, 'Make a Teh C Light (55% fill)')">Teh C Light — 55%</button>
    <button onclick="sendPreset(0.70, 'Make a Teh C Regular (70% fill)')">Teh C Regular — 70%</button>
    <button onclick="sendPreset(0.85, 'Make a Teh C Extra Creamy (85% fill)')">Teh C Extra Creamy — 85%</button>

    <label class="sub"><input type="checkbox" id="offlineDirect"> Offline Direct Pour (bypass LLM API)</label>

    <textarea id="promptBox" rows="3" placeholder="Custom Gemini order, e.g.: Make a rich milk tea around 80% full"></textarea>
    <button class="primary" onclick="sendCustom()">Send Order to Gemini</button>

    <div style="display:flex;gap:8px;">
      <button style="flex:1;text-align:center;" onclick="captureRef()">Snap Ref Frame</button>
      <button style="flex:1;text-align:center;background:#991b1b;border-color:#dc2626;" onclick="emergencyStop()">STOP ARM</button>
    </div>

    <div class="sub">Tip: Click Top-Left Cup Rim then Bottom-Right Cup Base on video to update CupROI.</div>
    <div class="status" id="statusBox">Idle.</div>

    <div class="gauge" id="cupPanel" style="display:none;border-color:#f59e0b;">
      <div class="sub">Next drink</div>
      <div id="cupText" style="font-size:22px;font-weight:800;margin:6px 0 10px;"></div>
      <button class="primary" style="width:100%;background:#16a34a;border-color:#22c55e;" onclick="fetch('/api/cup-ready',{method:'POST'})">Cup ready, make it</button>
    </div>

    <div class="gauge" id="orderPanel" style="display:none">
      <div style="font-weight:700;margin-bottom:8px;">Scan to order</div>
      <img id="qr" alt="Order QR code" style="width:100%;background:#fff;border-radius:8px;">
      <div class="sub" id="orderUrl" style="word-break:break-all;margin-top:6px;"></div>
      <div class="status" id="queueBox" style="margin-top:10px;">No orders yet.</div>
    </div>
  </div>

  <div class="hud">
    <img id="cam" src="/stream.mjpg" alt="Side-View Liquid Camera">
  </div>

<script>
let clickPt = null;
document.getElementById('cam').addEventListener('click', async (ev) => {
  const img = ev.target;
  const scaleX = img.naturalWidth / img.clientWidth;
  const scaleY = img.naturalHeight / img.clientHeight;
  const x = Math.round(ev.offsetX * scaleX);
  const y = Math.round(ev.offsetY * scaleY);
  if (!clickPt) {
    clickPt = {x, y};
    document.getElementById('statusBox').textContent = `Cup Rim top-left marked at (${x}, ${y}). Now click Bottom-Right of cup interior...`;
  } else {
    const roi = {x_left: Math.min(clickPt.x, x), y_rim: Math.min(clickPt.y, y), x_right: Math.max(clickPt.x, x), y_bottom: Math.max(clickPt.y, y)};
    clickPt = null;
    const r = await fetch('/api/roi', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(roi)});
    const d = await r.json();
    document.getElementById('statusBox').textContent = 'Updated CupROI: ' + JSON.stringify(d.cup_roi);
  }
});

async function sendPreset(ratio, text) {
  const direct = document.getElementById('offlineDirect').checked;
  await fetch('/api/order', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({prompt: text, direct_ratio: direct ? ratio : null})});
}
async function sendCustom() {
  const text = document.getElementById('promptBox').value.trim();
  if (!text) return;
  await fetch('/api/order', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({prompt: text, direct_ratio: null})});
}
async function captureRef() {
  await fetch('/api/ref', {method:'POST'});
}
async function emergencyStop() {
  await fetch('/api/stop', {method:'POST'});
}

setInterval(async () => {
  try {
    const r = await fetch('/api/state');
    const s = await r.json();
    const pct = s.fill_ratio !== null ? (s.fill_ratio * 100).toFixed(1) : '--';
    document.getElementById('fillText').textContent = pct + ' %';
    document.getElementById('fillBar').style.width = (s.fill_ratio ? Math.min(100, s.fill_ratio * 100) : 0) + '%';
    document.getElementById('modeText').textContent = `Mode: ${s.active_mode} | ${s.fps.toFixed(0)} FPS | valid=${s.valid}`;
    document.getElementById('statusBox').textContent = s.job_status;
    const cp = document.getElementById('cupPanel');
    if (s.next_cup) {
      cp.style.display = '';
      document.getElementById('cupText').textContent =
        `#${s.next_cup.order_id} ${s.next_cup.drink}: put ${s.next_cup.cup === 'water' ? 'a WATER cup' : 'an EMPTY cup'}`;
    } else { cp.style.display = 'none'; }
    if (s.order_url) {
      const panel = document.getElementById('orderPanel');
      if (panel.style.display === 'none' || document.getElementById('orderUrl').textContent !== s.order_url) {
        panel.style.display = '';
        document.getElementById('qr').src = '/qr.svg?u=' + encodeURIComponent(s.order_url);
        document.getElementById('orderUrl').textContent = s.order_url;
      }
      const q = s.orders || {};
      const lines = [];
      if (q.making) lines.push(`Making  #${q.making.order_id} ${q.making.item.name}`);
      (q.queued || []).forEach(o => lines.push(`Queued  #${o.order_id} ${o.item.name}`));
      document.getElementById('queueBox').textContent = lines.length ? lines.join('\\n') : 'No orders waiting.';
    }
  } catch (e) {}
}, 150);
</script>
</body>
</html>
"""


class BaristaHUDApp:
    def __init__(
        self,
        monitor: LiquidLevelMonitor,
        *,
        station_url: str | None,
        model: str,
        layout_path: Path = DEFAULT_LAYOUT_PATH,
    ) -> None:
        self.monitor = monitor
        self.station_url = station_url
        self.model = model
        self.layout_path = layout_path
        self._lock = threading.Lock()
        self.job_status = "Ready."
        self._busy = False
        self.orders: OrderQueue | None = None
        self.order_url: str | None = None
        self.cup_ready = threading.Event()  # operator presses "Cup ready" after setting out the right cup
        self.next_cup: dict | None = None

    def pour_for_order(self, order: Order) -> str:
        """Order-queue executor: ask the operator for the right cup, wait for "Cup ready",
        then run the item's steps (e.g. steep_tea_bag → pour_milk_until) under one lease."""
        item = order.item
        cup = "a cup of PLAIN WATER" if item.cup == "water" else "an EMPTY cup"
        with self._lock:
            self.next_cup = {"order_id": order.id, "drink": item.name, "cup": item.cup}
            self.job_status = f"Order #{order.id} {item.name}: put {cup} in place, then press Cup ready."
        self.cup_ready.clear()
        self.cup_ready.wait()
        while True:
            with self._lock:
                if not self._busy:
                    self._busy = True
                    self.next_cup = None
                    self.job_status = f"Making order #{order.id}: {item.name}"
                    break
            time.sleep(0.2)
        try:
            text, is_error = asyncio.run(self._run_steps(list(item.steps), label=f"order_{order.id}"))
            with self._lock:
                self.job_status = f"Order #{order.id} {'FAILED' if is_error else 'done'}: {text}"
            if is_error:
                raise RuntimeError(text)
            return text
        finally:
            with self._lock:
                self._busy = False

    def trigger_order(self, prompt: str, direct_ratio: float | None) -> bool:
        with self._lock:
            if self._busy:
                return False
            self._busy = True
            self.job_status = f"Running: {prompt}"

        def _worker() -> None:
            try:
                if direct_ratio is not None:
                    res, _ = asyncio.run(self._run_direct_pour(direct_ratio))
                else:
                    res = asyncio.run(
                        run_agent(
                            task=prompt,
                            model=self.model,
                            cameras=[],
                            server=self.station_url,
                            liquid_monitor=self.monitor,
                            layout_path=self.layout_path,
                        )
                    )
                with self._lock:
                    self.job_status = f"Done: {res}"
            except Exception as exc:
                with self._lock:
                    self.job_status = f"Error: {exc}"
            finally:
                with self._lock:
                    self._busy = False

        threading.Thread(target=_worker, daemon=True).start()
        return True

    async def _run_direct_pour(self, ratio: float) -> tuple[str, bool]:
        return await self._run_steps(
            [{"tool": "pour_milk_until", "args": {"target_fill_ratio": ratio}}], label=f"direct_pour_{ratio}"
        )

    async def _run_steps(self, steps: list[dict], *, label: str) -> tuple[str, bool]:
        """Run menu steps one by one under a single lease; stop at the first failed step."""
        async with StationClient(self.station_url) as station:
            arm_name = await station.resolve_arm_name(None)
            arm = station.arm(arm_name)
            async with station.holding_lease(label, required_cameras=[]) as lease:
                if (await arm.state()).mode != ArmMode.holding:
                    await arm.enable()
                tools = HackathonRobotTools(
                    station,
                    lease,
                    arm_name,
                    liquid_monitor=self.monitor,
                    layout_path=self.layout_path,
                )
                done: list[str] = []
                for i, step in enumerate(steps, 1):
                    out = await tools.execute(
                        [RobotToolCall(call_id=f"{label}-{i}", name=step["tool"], arguments=dict(step.get("args", {})))]
                    )
                    done.append(out[0].text)
                    if out[0].is_error:
                        return f"step {i}/{len(steps)} {step['tool']} failed: " + " | ".join(done), True
                return " | ".join(done), False

    def emergency_stop(self) -> None:
        async def _stop() -> None:
            async with StationClient(self.station_url) as station:
                arm_name = await station.resolve_arm_name(None)
                await station.arm(arm_name).stop()

        threading.Thread(target=lambda: asyncio.run(_stop()), daemon=True).start()
        with self._lock:
            self.job_status = "Emergency STOP sent!"

    def update_roi(self, data: dict[str, Any]) -> dict[str, Any]:
        roi = CupROI(
            x_left=int(data["x_left"]),
            y_rim=int(data["y_rim"]),
            x_right=int(data["x_right"]),
            y_bottom=int(data["y_bottom"]),
            center_width_ratio=self.monitor.analyzer.roi.center_width_ratio,
        )
        self.monitor.analyzer.roi = roi
        layout = json.loads(self.layout_path.read_text()) if self.layout_path.is_file() else {}
        layout["cup_roi"] = {
            "x_left": roi.x_left,
            "y_rim": roi.y_rim,
            "x_right": roi.x_right,
            "y_bottom": roi.y_bottom,
            "center_width_ratio": roi.center_width_ratio,
        }
        self.layout_path.write_text(json.dumps(layout, indent=2) + "\n")
        self.monitor.request_reference_capture(
            baseline_ratio=self.monitor.analyzer.initial_baseline_ratio
        )
        return layout


def make_handler(app: BaristaHUDApp) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = 200) -> None:
            raw = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/":
                raw = INDEX_HTML.encode()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path.startswith("/qr.svg"):
                if not app.order_url:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                raw = qr_svg(app.order_url).encode()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/svg+xml")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/api/state":
                r = app.monitor.latest()
                self._send_json(
                    {
                        "fill_ratio": r.filtered_ratio,
                        "valid": r.valid,
                        "active_mode": r.active_mode,
                        "fps": r.fps,
                        "job_status": app.job_status,
                        "order_url": app.order_url,
                        "next_cup": app.next_cup,
                        "orders": app.orders.snapshot() if app.orders else None,
                    }
                )
            elif self.path == "/stream.mjpg":
                self.send_response(HTTPStatus.OK)
                self.send_header(
                    "Content-Type", "multipart/x-mixed-replace; boundary=frame"
                )
                self.end_headers()
                try:
                    while True:
                        jpg = app.monitor.latest_annotated_jpeg()
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n")
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                        time.sleep(0.04)
                except (BrokenPipeError, ConnectionResetError):
                    return
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode()) if length > 0 else {}
            if self.path == "/api/order":
                ok = app.trigger_order(body.get("prompt", ""), body.get("direct_ratio"))
                self._send_json({"accepted": ok})
            elif self.path == "/api/ref":
                app.monitor.request_reference_capture(
                    baseline_ratio=app.monitor.analyzer.initial_baseline_ratio
                )
                self._send_json({"ok": True})
            elif self.path == "/api/cup-ready":
                app.cup_ready.set()
                self._send_json({"ok": True})
            elif self.path == "/api/stop":
                app.emergency_stop()
                self._send_json({"ok": True})
            elif self.path == "/api/roi":
                updated = app.update_roi(body)
                self._send_json(updated)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--level-camera",
        default="0",
        help="macOS camera name (preferred; indices shift on replug), OpenCV index, or video path.",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--server", default=None, help="RUA station URL override.")
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-4-neon"))
    parser.add_argument(
        "--order-port",
        type=int,
        default=8090,
        help="Phone ordering server port (separate from this HUD so a tunnel never exposes /api/stop). 0 disables.",
    )
    parser.add_argument("--tunnel", action="store_true", help="Open a Cloudflare quick tunnel to the order port.")
    parser.add_argument("--public-url", default=None, help="Use this URL in the QR code instead of a tunnel.")
    args = parser.parse_args()

    cam_src: int | str = int(args.level_camera) if str(args.level_camera).isdigit() else args.level_camera
    monitor = build_liquid_monitor_from_layout(cam_src)
    monitor.start()

    app = BaristaHUDApp(monitor, station_url=args.server, model=args.model)
    tunnel = None
    if args.order_port:
        app.orders = OrderQueue(app.pour_for_order).start()
        serve_orders(OrderApp(load_menu(), app.orders), args.order_port)
        base = args.public_url or f"http://127.0.0.1:{args.order_port}"
        if args.tunnel:
            tunnel, base = start_tunnel(args.order_port)
        app.order_url = base.rstrip("/") + "/order"
        print(f"Phone ordering at {app.order_url}")
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    print(f"Barista HUD running at http://127.0.0.1:{args.port} (camera={cam_src})")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        monitor.stop()
        if tunnel is not None:
            tunnel.terminate()


if __name__ == "__main__":
    main()
