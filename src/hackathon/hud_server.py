"""Zero-dependency Web Ordering + Live Side-View Liquid HUD Server.

Streams annotated MJPEG frames directly from the local `LiquidLevelMonitor` thread
(never via RUA HTTP snapshots), supports 2-click browser CupROI calibration,
and offers both Gemini natural-language orders and offline 1-click full drink (steep + pour) presets.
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
from hackathon.orders import Order, OrderQueue
from hackathon.vision import CupROI, LiquidLevelMonitor

MASCOT_PNG_PATH = Path(__file__).resolve().parent / "assets" / "ah_huat_mascot.png"

INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ah Huat Barista — Operator Console</title>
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
    --danger: #B42318;
    --danger-soft: #FEE4E2;
    --display: 'Fraunces', Georgia, 'Times New Roman', serif;
    --body: 'Plus Jakarta Sans', -apple-system, 'Segoe UI', sans-serif;
    --mono: 'IBM Plex Mono', ui-monospace, Menlo, monospace;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background-color: var(--paper);
    background-image: radial-gradient(rgba(34, 24, 19, 0.06) 1px, transparent 1px);
    background-size: 20px 20px;
    color: var(--ink);
    font-family: var(--body);
    display: grid;
    grid-template-columns: 410px minmax(0, 1fr);
    height: 100vh;
    overflow: hidden;
  }

  .panel {
    padding: 16px;
    border-right: 3px solid var(--ink);
    background: rgba(245, 239, 226, 0.92);
    display: flex;
    flex-direction: column;
    gap: 12px;
    overflow-y: auto;
  }

  /* Header with Auntie emblem & always-visible Emergency STOP */
  .brand-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    background: var(--card);
    border: 2.5px solid var(--ink);
    border-radius: 16px;
    box-shadow: 0 5px 0 var(--ink);
    padding: 10px 12px;
  }
  .brand-left {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
  }
  .brand-avatar {
    width: 44px;
    height: 44px;
    border-radius: 50%;
    border: 2.5px solid var(--ink);
    overflow: hidden;
    flex-shrink: 0;
    background: var(--butter);
  }
  .brand-avatar img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .brand-title {
    font-family: var(--display);
    font-size: 18px;
    font-weight: 800;
    line-height: 1.1;
  }
  .brand-title span { color: var(--kaya); }
  .brand-sub {
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--muted);
    margin-top: 2px;
  }

  .card {
    background: var(--card);
    border: 2.5px solid var(--ink);
    border-radius: 16px;
    box-shadow: 0 5px 0 var(--ink);
    padding: 13px 14px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .card.alert-stop { background: var(--danger-soft); border-color: var(--danger); box-shadow: 0 5px 0 var(--danger); }
  .card.alert-cup { background: var(--butter-soft); }
  .card.qr-card { background: var(--pandan-soft); }

  .sec-label {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: var(--muted);
    text-transform: uppercase;
  }
  .sub { color: var(--muted); font-size: 12.5px; line-height: 1.4; }

  button {
    font-family: var(--body);
    padding: 9px 12px;
    border-radius: 12px;
    border: 2px solid var(--ink);
    background: var(--paper);
    color: var(--ink);
    font-size: 13.5px;
    font-weight: 700;
    cursor: pointer;
    text-align: left;
    box-shadow: 0 3px 0 var(--ink);
    transition: transform 80ms ease, box-shadow 80ms ease, background 120ms ease;
  }
  button:hover { background: var(--card); }
  button:active { transform: translateY(2px); box-shadow: 0 1px 0 var(--ink); }
  button.primary {
    background: var(--pandan);
    color: #fff;
    text-align: center;
  }
  button.primary:hover { background: #16493b; }
  button.stop-btn {
    background: var(--danger);
    color: #fff;
    border-color: var(--ink);
    text-align: center;
    font-family: var(--mono);
    font-size: 12px;
    padding: 8px 12px;
    white-space: nowrap;
  }
  button.stop-btn:hover { background: #912018; }
  button.butter-btn {
    background: var(--butter);
    color: var(--ink);
    text-align: center;
  }

  textarea {
    width: 100%;
    border-radius: 12px;
    border: 2px solid var(--ink);
    background: var(--paper);
    color: var(--ink);
    padding: 9px 11px;
    font-family: var(--body);
    font-size: 13.5px;
    resize: vertical;
  }
  textarea:focus { outline: 2.5px solid var(--kaya); outline-offset: 1px; background: var(--card); }

  .gauge-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-weight: 700;
  }
  .fill-num {
    font-family: var(--display);
    font-size: 24px;
    font-weight: 800;
    color: var(--kaya);
    font-variant-numeric: tabular-nums;
  }
  .bar-bg {
    height: 16px;
    background: var(--track);
    border: 2px solid var(--ink);
    border-radius: 999px;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--kaya), var(--butter));
    width: 0%;
    border-radius: 999px;
    transition: width 0.08s linear;
  }

  .status {
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.45;
    color: var(--ink);
    white-space: pre-wrap;
    background: var(--paper);
    padding: 9px 11px;
    border-radius: 10px;
    border: 2px solid var(--ink);
    min-height: 46px;
  }

  .row { display: flex; gap: 8px; }
  .row button { flex: 1; text-align: center; font-size: 12.5px; padding: 8px; }

  .qr-frame {
    background: #fff;
    border: 2.5px solid var(--ink);
    border-radius: 12px;
    padding: 10px;
    display: flex;
    justify-content: center;
  }
  .qr-frame img { width: 100%; max-width: 240px; height: auto; display: block; }

  .check-row {
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
    color: var(--muted);
    cursor: pointer;
  }
  .check-row input { width: 16px; height: 16px; accent-color: var(--pandan); }

  /* Right stage: Live Side-View Liquid Camera */
  .hud {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 20px;
    gap: 12px;
    overflow: hidden;
  }
  .cam-shell {
    background: var(--card);
    border: 3px solid var(--ink);
    border-radius: 20px;
    box-shadow: 0 8px 0 var(--ink);
    padding: 12px;
    display: flex;
    flex-direction: column;
    gap: 10px;
    max-width: 100%;
    max-height: 92vh;
  }
  .cam-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    font-family: var(--mono);
    font-size: 12px;
    color: var(--muted);
  }
  .cam-bar strong { color: var(--ink); }
  #cam {
    max-width: 100%;
    max-height: 78vh;
    border-radius: 12px;
    border: 2.5px solid var(--ink);
    background: var(--ink);
    cursor: crosshair;
    display: block;
  }

  @media (max-width: 900px) {
    body { grid-template-columns: 1fr; height: auto; overflow: auto; }
    .panel { border-right: 0; border-bottom: 3px solid var(--ink); }
  }
</style>
</head>
<body>
  <div class="panel">
    <div class="brand-bar">
      <div class="brand-left">
        <div class="brand-avatar"><img src="/assets/ah-huat.png" alt="Ah Huat Barista"></div>
        <div>
          <div class="brand-title">Ah Huat <span>Console</span></div>
          <div class="brand-sub">SO-101 · Liquid HUD</div>
        </div>
      </div>
      <button class="stop-btn" onclick="emergencyStop()">STOP ARM</button>
    </div>

    <div class="card alert-stop" id="pausedPanel" style="display:none;">
      <div style="font-weight:800;color:var(--danger);font-size:14px;">STOPPED — nothing runs until resumed</div>
      <div class="sub" id="pausedText" style="word-break:break-word;color:var(--ink);"></div>
      <button class="primary" style="width:100%;" onclick="fetch('/api/resume',{method:'POST'})">Arm checked, resume</button>
    </div>

    <div class="card alert-cup" id="cupPanel" style="display:none;">
      <div class="sec-label">Next customer drink</div>
      <div id="cupText" style="font-family:var(--display);font-size:21px;font-weight:800;line-height:1.2;"></div>
      <button class="primary" style="width:100%;" onclick="fetch('/api/cup-ready',{method:'POST'})">Cup ready, make it</button>
    </div>

    <div class="card">
      <div class="gauge-head">
        <span class="sec-label">Measured Fill</span>
        <span class="fill-num" id="fillText">-- %</span>
      </div>
      <div class="bar-bg"><div class="bar-fill" id="fillBar"></div></div>
      <div class="sub" id="modeText" style="font-family:var(--mono);font-size:11.5px;">Mode: --</div>
      <div class="status" id="statusBox">Idle.</div>
      <button class="butter-btn" onclick="captureRef()">Snap Reference Frame</button>
    </div>

    <div class="card qr-card" id="orderPanel" style="display:none;">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span style="font-family:var(--display);font-size:18px;font-weight:800;">Scan to Order</span>
        <span class="sec-label" style="color:var(--pandan);">Ah Huat Barista</span>
      </div>
      <div class="qr-frame">
        <img id="qr" alt="Order QR code">
      </div>
      <div class="sub" id="orderUrl" style="font-family:var(--mono);font-size:11px;word-break:break-all;"></div>
      <div class="status" id="queueBox">No orders yet.</div>
    </div>

    <div class="card">
      <div class="sec-label">1-Click Full Drinks (Steep + Pour)</div>
      <button onclick="sendDrink('coffee', 2, 0.70, 'Make a Kopi C Regular (steep coffee bag 2 dips, then pour milk to 70% fill)')">☕ Kopi C Regular — 70%</button>
      <button onclick="sendDrink('tea', 2, 0.70, 'Make a Teh C Regular (steep tea bag 2 dips, then pour milk to 70% fill)')">🍵 Teh C Regular — 70%</button>
      <button onclick="sendDrink('tea', 3, 0.82, 'Make a Teh C Extra Creamy (steep tea bag 3 dips, then pour milk to 82% fill)')">🍵 Teh C Extra Creamy — 82%</button>

      <div class="sec-label" style="margin-top:4px;">Single-Skill Quick Test</div>
      <div class="row">
        <button onclick="sendDrink('coffee', 2, null, 'Steep coffee bag 2 dips only')">Steep Kopi</button>
        <button onclick="sendDrink('tea', 2, null, 'Steep tea bag 2 dips only')">Steep Teh</button>
        <button onclick="sendDrink(null, 0, 0.70, 'Pour milk to 70% fill only')">Pour 70%</button>
      </div>

      <label class="check-row"><input type="checkbox" id="offlineDirect" __DEFAULT_DIRECT__> Direct Skill Execution (skip LLM API)</label>
    </div>

    <div class="card">
      <div class="sec-label">Custom Gemini Order</div>
      <textarea id="promptBox" rows="2" placeholder="e.g. Make a strong Kopi C around 75% full"></textarea>
      <button class="primary" onclick="sendCustom()">Send to Gemini</button>
    </div>
  </div>

  <div class="hud">
    <div class="cam-shell">
      <div class="cam-bar">
        <strong>Side-View Liquid Camera</strong>
        <span>2-click CupROI: Top-Left Rim → Bottom-Right Base</span>
      </div>
      <img id="cam" src="/stream.mjpg" alt="Side-View Liquid Camera">
    </div>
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

async function sendDrink(beverage, dips, ratio, text) {
  const direct = document.getElementById('offlineDirect').checked;
  await fetch('/api/order', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      prompt: text,
      direct_plan: direct ? {beverage: beverage, dips: dips, ratio: ratio} : null
    })
  });
}
async function sendCustom() {
  const text = document.getElementById('promptBox').value.trim();
  if (!text) return;
  await fetch('/api/order', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({prompt: text, direct_plan: null})});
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
    const why = (s.orders && s.orders.paused) || (s.halted ? 'emergency stop' : null);
    document.getElementById('pausedPanel').style.display = why ? '' : 'none';
    if (why) document.getElementById('pausedText').textContent = why;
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
        default_direct: bool | None = None,
    ) -> None:
        self.monitor = monitor
        self.station_url = station_url
        self.model = model
        self.layout_path = layout_path
        self.default_direct = (
            (not bool(os.environ.get("GEMINI_API_KEY")))
            if default_direct is None
            else default_direct
        )
        self._lock = threading.Lock()
        self.job_status = "Ready. Click a Kopi C / Teh C button to start!"
        self._busy = False
        self.orders: OrderQueue | None = None
        self.order_url: str | None = None
        self.cup_ready = threading.Event()  # operator presses "Cup ready" after setting out the right cup
        self.next_cup: dict | None = None
        # Set by STOP: the running order stops before its next step and nothing new starts until resume().
        self.halted = False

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

    def trigger_order(
        self,
        prompt: str,
        direct_plan: dict[str, Any] | None = None,
        direct_ratio: float | None = None,
    ) -> bool:
        with self._lock:
            if self._busy or self.halted:
                return False
            self._busy = True
            self.job_status = f"Running: {prompt}"

        if direct_plan is None and direct_ratio is not None:
            direct_plan = {"beverage": None, "dips": 0, "ratio": direct_ratio}

        def _worker() -> None:
            try:
                if direct_plan is not None:
                    res = asyncio.run(self._run_direct_plan(direct_plan))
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

    async def _run_direct_plan(self, plan: dict[str, Any]) -> str:
        beverage = plan.get("beverage")
        dips = int(plan.get("dips") or 2)
        ratio = plan.get("ratio")
        async with StationClient(self.station_url) as station:
            await station.connect()
            arm_name = await station.resolve_arm_name(None)
            arm = station.arm(arm_name)
            async with station.holding_lease("hud_direct_plan", required_cameras=[]) as lease:
                if (await arm.state()).mode != ArmMode.holding:
                    await arm.enable()
                tools = HackathonRobotTools(
                    station,
                    lease,
                    arm_name,
                    liquid_monitor=self.monitor,
                    reading_provider=self.monitor.latest,
                    wrist_frame_provider=getattr(self.monitor, "request_wrist_frame", None),
                    layout_path=self.layout_path,
                )
                summaries: list[str] = []
                if beverage in ("coffee", "tea"):
                    with self._lock:
                        self.job_status = f"Step 1: Steeping {beverage} bag ({dips} dips)..."
                    out_steep = await tools.execute(
                        [
                            RobotToolCall(
                                call_id="direct-steep",
                                name="steep_tea_bag",
                                arguments={"beverage": beverage, "dips": dips},
                            )
                        ]
                    )
                    summaries.append(out_steep[0].text)
                    if out_steep[0].is_error:
                        return " | ".join(summaries)
                if ratio is not None:
                    with self._lock:
                        self.job_status = f"Step 2: Picking 70ml scoop & pouring milk to {float(ratio)*100:.0f}%..."
                    out_pour = await tools.execute(
                        [
                            RobotToolCall(
                                call_id="direct-pour",
                                name="pour_milk_until",
                                arguments={"target_fill_ratio": float(ratio)},
                            )
                        ]
                    )
                    summaries.append(out_pour[0].text)
                return " | ".join(summaries)

    async def _run_steps(self, steps: list[dict], *, label: str) -> tuple[str, bool]:
        """Order queue: run a menu item's steps under one lease; stop at the first failed step."""
        async with StationClient(self.station_url) as station:
            await station.connect()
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
                    reading_provider=self.monitor.latest,
                    wrist_frame_provider=getattr(self.monitor, "request_wrist_frame", None),
                    layout_path=self.layout_path,
                )
                done: list[str] = []
                for i, step in enumerate(steps, 1):
                    with self._lock:
                        if self.halted:
                            done.append(f"halted by emergency stop before step {i} {step['tool']}")
                            return f"step {i}/{len(steps)} {step['tool']} not run: " + " | ".join(done), True
                        self.job_status = f"{label} step {i}/{len(steps)}: {step['tool']}"
                    out = await tools.execute(
                        [RobotToolCall(call_id=f"{label}-{i}", name=step["tool"], arguments=dict(step.get("args", {})))]
                    )
                    done.append(out[0].text)
                    if out[0].is_error:
                        return f"step {i}/{len(steps)} {step['tool']} failed: " + " | ".join(done), True
                return " | ".join(done), False

    def emergency_stop_local(self) -> None:
        """Halt this process: no further steps or orders until resume()."""
        with self._lock:
            self.halted = True
            self.job_status = "Emergency STOP sent! Check the arm, then press Resume."
        if self.orders is not None:
            self.orders.pause("emergency stop")

    def resume(self) -> None:
        """Operator has checked the arm (and what it holds) after a failure or STOP."""
        with self._lock:
            self.halted = False
            self.job_status = "Resumed."
        if self.orders is not None:
            self.orders.resume()

    def emergency_stop(self) -> None:
        self.emergency_stop_local()

        async def _stop() -> None:
            async with StationClient(self.station_url) as station:
                arm_name = await station.resolve_arm_name(None)
                await station.arm(arm_name).stop()

        threading.Thread(target=lambda: asyncio.run(_stop()), daemon=True).start()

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
                html = INDEX_HTML.replace(
                    "__DEFAULT_DIRECT__", "checked" if app.default_direct else ""
                )
                raw = html.encode()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path == "/assets/ah-huat.png":
                if not MASCOT_PNG_PATH.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                raw = MASCOT_PNG_PATH.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "public, max-age=86400")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            elif self.path.startswith("/qr.svg"):
                if not app.order_url:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                from hackathon.order_server import qr_svg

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
                        "halted": app.halted,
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
                ok = app.trigger_order(
                    body.get("prompt", ""),
                    direct_plan=body.get("direct_plan"),
                    direct_ratio=body.get("direct_ratio"),
                )
                self._send_json({"accepted": ok})
            elif self.path == "/api/ref":
                app.monitor.request_reference_capture(
                    baseline_ratio=app.monitor.analyzer.initial_baseline_ratio
                )
                self._send_json({"ok": True})
            elif self.path == "/api/cup-ready":
                app.cup_ready.set()
                self._send_json({"ok": True})
            elif self.path == "/api/resume":
                app.resume()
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
        help="macOS camera name (preferred; indices shift on replug), OpenCV index, video path, or the "
        "http://<ip>:8082 URL of a Mac running scripts/milk_level_live.py (camera on another machine).",
    )
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--server", default=None, help="RUA station URL override.")
    parser.add_argument("--model", default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"))
    parser.add_argument(
        "--order-port",
        type=int,
        default=0,
        help="Start phone ordering on this port, e.g. 8090 (separate from this HUD so a tunnel never exposes "
        "/api/stop). Off by default; needs the 'order' extra.",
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
        from hackathon.order_server import OrderApp, serve_orders, start_tunnel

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
