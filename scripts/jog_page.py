"""Manual JOG control page for the real SO-101 (gripper-frame jogs, wrist yaw, gripper, STOP, ground-truth capture, teach-pose save).

Start (from the repo root):
  uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
      python -I scripts/jog_page.py [--dry-run] [--port 8095]
Then open http://127.0.0.1:8095/

* Every arm command goes through `run_cli`, which runs `uvx --from hebbian-rua==0.1.11 hebbian-rua ...`
  (cwd ~/tools/rua-0.1.11) and logs the exact command line and its outcome to the page's command log.
* --dry-run: only read-only commands (`state`, `camera snapshot`) are executed; motion/gripper/stop are logged
  as DRY-RUN and NOT executed.
* Safety: workspace box x 200..380, y -120..150, z 60..220 mm; jog step <= 10 mm; one motion at a time
  (STOP bypasses); never sends disable/enable/clear-fault/rehome/--take-lease/lease; binds 127.0.0.1.
* Page polling (state panel, wrist image) uses plain GETs on the station HTTP API, like arm_status_page.py.
  The overview frame comes from one long-lived LiveKit subscriber thread (room station-d57093ff42f6,
  participant overview-2); credentials are read from .livekit.env and never printed.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import http.server
import json
import math
import os
import re
import shlex
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUA = Path.home() / "tools/rua-0.1.11"
UVX = ["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua"]
ROOM, WHO = "station-d57093ff42f6", "overview-2"
PAN_AXIS = (38.8, 0.0)
BOX = {"x": (200.0, 380.0), "y": (-120.0, 150.0), "z": (60.0, 220.0)}
MAX_STEP = 10.0
STEPS = (1.0, 3.0, 5.0, 10.0)
SPEEDS = (5.0, 10.0, 15.0)
CORRECT_TOL = 1.5
CORRECT_MAX = 2
FORBIDDEN = {"disable", "enable", "clear-fault", "rehome", "--take-lease", "lease", "approve-recovery"}
READ_ONLY = {"state", "camera"}

ARGS = None
LOG: collections.deque = collections.deque(maxlen=300)
LOG_LOCK = threading.Lock()
MOTION = threading.Lock()
ABORT = threading.Event()
LAST = {"lease_error": None, "busy_with": None}


def log(kind: str, text: str, **extra) -> dict:
    e = {"t": time.strftime("%H:%M:%S"), "kind": kind, "text": text, **extra}
    with LOG_LOCK:
        LOG.append(e)
    print(f"[{e['t']}] {kind}: {text}", flush=True)
    return e


# ------------------------------------------------------------------ the single hebbian-rua choke point
def run_cli(*args: str, timeout: float = 90.0) -> dict:
    """Run one hebbian-rua command (or log it in dry-run). Returns parsed JSON plus _exit / _dry."""
    args = tuple(str(a) for a in args)
    if FORBIDDEN & set(args):
        log("REFUSED", "hebbian-rua " + shlex.join(args) + "  (forbidden command)")
        return {"_exit": -1, "error": {"kind": "forbidden", "detail": "command not allowed from jog page"}}
    line = "hebbian-rua " + shlex.join(args)
    if ARGS.dry_run and args[0] not in READ_ONLY:
        log("DRY-RUN", line)
        return {"_exit": 0, "_dry": True}
    t0 = time.time()
    try:
        p = subprocess.run([*UVX, *args], cwd=RUA, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        log("TIMEOUT", f"{line}  (>{timeout:.0f}s)")
        if args[0] in ("move-pose", "move-joints", "gripper"):
            stop_arm("timeout")
        return {"_exit": 3, "error": {"kind": "timeout"}}
    out = p.stdout.strip()
    try:
        d = json.loads(out) if out else {}
    except json.JSONDecodeError:
        d = {"raw": out[:400]}
    if not isinstance(d, dict):
        d = {"value": d}
    if p.returncode != 0:
        try:
            err = json.loads(p.stderr.strip())
            d.setdefault("error", err.get("error", err))
        except (json.JSONDecodeError, AttributeError):
            d.setdefault("error", {"detail": p.stderr.strip()[:300]})
    d["_exit"] = p.returncode
    dt = time.time() - t0
    outcome = {0: "ok", 1: "NOT COMPLETED / refused", 2: "usage error", 3: "connection failure", 4: "LEASE HELD ELSEWHERE"}
    msg = f"exit {p.returncode} ({outcome.get(p.returncode, '?')}) {dt:.1f}s"
    c = d.get("completion") or {}
    if c:
        msg += f" outcome={c.get('outcome')}" + "".join(f" {k}" for k in ("was_limited", "stopped_short") if c.get(k))
    if d.get("pose_limited"):
        msg += " pose_limited"
    if p.returncode != 0 and d.get("error"):
        msg += " error=" + json.dumps(d["error"])[:300]
    if p.returncode == 4:
        LAST["lease_error"] = {"t": time.strftime("%H:%M:%S"), "error": d.get("error")}
    elif p.returncode == 0 and args[0] not in READ_ONLY:
        LAST["lease_error"] = None
    if args[0] != "state":  # jog's fresh state reads are logged compactly
        log("CMD", line, result=msg, exit=p.returncode)
    else:
        log("CMD", line, result=msg, exit=p.returncode, quiet=True)
    return d


def stop_arm(why: str) -> dict:
    ABORT.set()
    log("STOP", f"STOP requested ({why})")
    return run_cli("stop", "arm", timeout=10)


# ------------------------------------------------------------------ geometry / safety
def radial(p) -> tuple[float, float]:
    dx, dy = p[0] - PAN_AXIS[0], p[1] - PAN_AXIS[1]
    n = math.hypot(dx, dy)
    if n < 1e-6:
        raise ValueError("tool on the pan axis")
    return dx / n, dy / n


def box_check(q) -> str | None:
    for k, ax in enumerate("xyz"):
        lo, hi = BOX[ax]
        if not lo <= q[k] <= hi:
            return f"target {ax}={q[k]:.1f} mm outside workspace box {lo:g}..{hi:g}"
    return None


def fresh_state() -> dict:
    d = run_cli("state", timeout=15)
    if d.get("_exit") != 0 or not d.get("arms"):
        raise RuntimeError(f"state failed: {d.get('error')}")
    a = d["arms"][0]
    if a.get("fault") or a.get("interlocks") or a.get("mode") not in ("holding", "moving"):
        raise RuntimeError(f"arm not ready: mode={a.get('mode')} fault={a.get('fault')} interlocks={a.get('interlocks')}")
    return a


def move_pose(q, yaw: float, speed: float, rev) -> dict:
    err = box_check(q)
    if err:
        raise ValueError(err)
    ux, uy = radial(q)
    return run_cli("move-pose", "arm", "--position-mm", ",".join(f"{v:.1f}" for v in q),
                   "--approach", f"{ux:.4f},{uy:.4f},0", "--jaw-yaw-degrees", f"{yaw:.1f}",
                   "--speed-degrees-per-second", f"{speed:g}", "--expected-revision", f"arm={rev}")


def motion_result(d: dict, target, st_after: dict | None) -> dict:
    r = {"exit": d.get("_exit"), "dry_run": bool(d.get("_dry")), "target_mm": [round(v, 1) for v in target]}
    if d.get("error"):
        r["error"] = d["error"]
    c = d.get("completion") or {}
    r["outcome"] = c.get("outcome")
    for k in ("was_limited", "stopped_short"):
        if c.get(k):
            r[k] = True
    if st_after:
        m = st_after["tool"]["position_mm"]
        r["measured_mm"] = m
        e = [m[i] - target[i] for i in range(3)]
        r["error_mm"] = [round(v, 1) for v in e]
        r["error_norm_mm"] = round(math.sqrt(sum(v * v for v in e)), 2)
        r["jaw_yaw_deg"] = round(st_after["tool"]["orientation"]["jaw_yaw_degrees"], 1)
    return r


def do_pose(target, yaw: float, speed: float, correct: bool, st: dict) -> dict:
    """Command target (keeping yaw); optionally re-command up to CORRECT_MAX times until within CORRECT_TOL."""
    ABORT.clear()
    d = move_pose(target, yaw, speed, st.get("revision", 0))
    if d.get("_dry"):
        return motion_result(d, target, st) | {"note": "dry-run: measured = unchanged current position"}
    st2 = fresh_state() if d.get("_exit") in (0, 1) else None
    res = motion_result(d, target, st2)
    res["attempts"] = [dict(res)]
    if correct and d.get("_exit") == 0 and st2:
        for _ in range(CORRECT_MAX):
            if ABORT.is_set() or res.get("error_norm_mm", 0) <= CORRECT_TOL:
                break
            m = st2["tool"]["position_mm"]
            # re-command the intended target plus the residual error (sag compensation), capped and box-checked
            cmd = [target[i] - max(-5.0, min(5.0, m[i] - target[i])) for i in range(3)]
            d = move_pose(cmd, yaw, speed, st2.get("revision", 0))
            if d.get("_exit") != 0:
                res = motion_result(d, target, None) | {"attempts": res["attempts"]}
                break
            st2 = fresh_state()
            att = motion_result(d, target, st2) | {"commanded_mm": [round(v, 1) for v in cmd]}
            res = att | {"attempts": res["attempts"] + [att]}
    if res.get("error_norm_mm") is not None:
        res["within_tol"] = res["error_norm_mm"] <= CORRECT_TOL
    return res


# ------------------------------------------------------------------ actions (all under the motion lock)
def act_jog(p: dict) -> dict:
    axis, sign = p.get("axis"), float(p.get("sign", 0))
    step, speed = float(p.get("step", 3)), float(p.get("speed", 10))
    if axis not in ("fwd", "left", "up") or sign not in (-1.0, 1.0):
        raise ValueError("bad axis/sign")
    if step > MAX_STEP or step <= 0:
        raise ValueError(f"step {step} mm refused (max {MAX_STEP:g} mm)")
    if speed not in SPEEDS:
        raise ValueError(f"speed {speed} not in {SPEEDS}")
    st = fresh_state()
    m = st["tool"]["position_mm"]
    yaw = st["tool"]["orientation"]["jaw_yaw_degrees"]
    ux, uy = radial(m)
    s = sign * step
    dv = {"fwd": (ux * s, uy * s, 0.0), "left": (-uy * s, ux * s, 0.0), "up": (0.0, 0.0, s)}[axis]
    target = [m[i] + dv[i] for i in range(3)]
    res = do_pose(target, yaw, speed, bool(p.get("correct")), st)
    return res | {"action": f"jog {axis} {s:+g} mm", "start_mm": m, "yaw_kept_deg": round(yaw, 1)}


def act_yaw(p: dict) -> dict:
    speed = float(p.get("speed", 10))
    if speed not in SPEEDS:
        raise ValueError(f"speed {speed} not in {SPEEDS}")
    st = fresh_state()
    m = st["tool"]["position_mm"]
    cur = st["tool"]["orientation"]["jaw_yaw_degrees"]
    if "abs" in p:
        yaw = float(p["abs"])
        if yaw not in (0.0, 92.0):
            raise ValueError("yaw preset must be 0 or 92")
    else:
        dy = float(p.get("delta", 0))
        if abs(dy) > 5:
            raise ValueError("yaw delta max 5 deg")
        yaw = cur + dy
    res = do_pose(list(m), yaw, speed, False, st)
    return res | {"action": f"yaw {cur:.1f} -> {yaw:.1f} deg"}


def act_gripper(p: dict) -> dict:
    x = float(p["opening"])
    if not 0.0 <= x <= 1.0:
        raise ValueError("opening must be 0..1")
    st = fresh_state()
    cur = st.get("gripper_opening", 1.0)
    if x < cur - 0.02 and not p.get("confirm"):
        return {"needs_confirm": True, "current": cur, "target": x}
    ABORT.clear()
    d = run_cli("gripper", "arm", f"{x:g}", "--expected-revision", f"arm={st.get('revision', 0)}")
    r = {"action": f"gripper {cur:.3f} -> {x:g}", "exit": d.get("_exit"), "dry_run": bool(d.get("_dry")),
         "outcome": (d.get("completion") or {}).get("outcome"), "error": d.get("error")}
    if not d.get("_dry") and d.get("_exit") in (0, 1):
        r["measured_opening"] = fresh_state().get("gripper_opening")
    return r


def act_capture(p: dict) -> dict:
    name = str(p.get("name", "")).strip()
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,40}", name):
        raise ValueError("name must be 1-40 chars of A-Z a-z 0-9 _ -")
    env = dict(os.environ)
    env.update(read_lk_env())
    cmd = ["uv", "run", "-q", "--with", "livekit", "--with", "livekit-api", "--with", "opencv-python-headless",
           "--with", "numpy", "python", "-I", "scripts/capture_truth.py", name]
    log("CAPTURE", "$ " + shlex.join(cmd))
    try:
        pr = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        log("CAPTURE", "timeout after 90 s")
        return {"error": "capture timeout"}
    for ln in pr.stdout.splitlines():
        if ln.startswith("$ hebbian-rua"):
            log("CMD", ln[2:], result="(run by capture_truth.py)")
    out = ROOT / "motions/truth" / name
    res = {"exit": pr.returncode, "dir": str(out)}
    tj = out / "truth.json"
    if pr.returncode == 0 and tj.exists():
        res["truth"] = json.loads(tj.read_text())
        res["files"] = [str(out / f) for f in ("truth.json", "state.json", "wrist.jpg", "overview.jpg") if (out / f).exists()]
    else:
        # last stderr line only (no env / URL echo)
        tail = [ln for ln in pr.stderr.strip().splitlines() if ln.strip()][-1:] or ["?"]
        res["error"] = re.sub(r"wss?://\S+", "<url>", tail[0])[:300]
    log("CAPTURE", f"exit {pr.returncode} -> {out}")
    return res


def act_teach(p: dict) -> dict:
    """Teach: save the current pose as NAME into set SET (scripts/teach_poses.py --capture, read-only)."""
    pat = r"[A-Za-z0-9_\-]{1,40}"
    name, tset = str(p.get("name", "")).strip(), str(p.get("set", "")).strip()
    if not (re.fullmatch(pat, name) and re.fullmatch(pat, tset)):
        raise ValueError("set and pose name must be 1-40 chars of A-Z a-z 0-9 _ -")
    env = dict(os.environ)
    env.update(read_lk_env())
    cmd = ["uv", "run", "-q", "--with", "livekit", "--with", "livekit-api", "python", "-I", "scripts/teach_poses.py",
           tset, "--capture", name] + (["--no-gemini"] if p.get("no_gemini") else [])
    log("TEACH", "$ " + shlex.join(cmd))
    try:
        pr = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    except subprocess.TimeoutExpired:
        log("TEACH", "timeout after 120 s")
        return {"error": "teach capture timeout"}
    for ln in pr.stdout.splitlines():
        if ln.startswith("$ hebbian-rua"):
            log("CMD", ln[2:], result="(run by teach_poses.py)")
    out = ROOT / "motions/teach" / tset / name
    res = {"exit": pr.returncode, "dir": str(out)}
    rj = out / "record.json"
    if pr.returncode == 0 and rj.exists():
        rec = json.loads(rj.read_text())
        res["record"] = {k: rec.get(k) for k in ("pose", "time", "tool", "joints_deg", "gripper_opening", "overview_px")}
        res["gemini_points"] = (rec.get("gemini") or {}).get("points")
        res["files"] = sorted(str(f) for f in out.iterdir())
    else:
        tail = [ln for ln in pr.stderr.strip().splitlines() if ln.strip() and "libwebrtc" not in ln][-1:] or ["?"]
        res["error"] = re.sub(r"wss?://\S+", "<url>", tail[0])[:300]
    log("TEACH", f"exit {pr.returncode} -> {out}")
    return res


ACTIONS = {"jog": act_jog, "yaw": act_yaw, "gripper": act_gripper, "capture": act_capture, "teach": act_teach}


def run_action(name: str, p: dict) -> tuple[int, dict]:
    if not MOTION.acquire(blocking=False):
        return 409, {"error": f"busy: '{LAST['busy_with']}' still running - wait or press STOP"}
    LAST["busy_with"] = name
    try:
        return 200, ACTIONS[name](p)
    except (ValueError, KeyError, RuntimeError) as e:
        log("REFUSED", f"{name}: {e}")
        return 400, {"error": str(e)}
    finally:
        LAST["busy_with"] = None
        MOTION.release()


# ------------------------------------------------------------------ overview (LiveKit) subscriber thread
OV = {"frame": None, "t": 0.0, "status": "not started", "jpg": None, "jpg_t": 0.0}
OV_LOCK = threading.Lock()


def read_lk_env() -> dict:
    env = {}
    f = ROOT / ".livekit.env"
    if f.exists():
        for ln in f.read_text().splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                env[k.removeprefix("export ").strip()] = v.strip().strip('"').strip("'")
    return env


def overview_thread() -> None:
    try:
        from livekit import api, rtc
    except ImportError:
        OV["status"] = "livekit not installed (start with uv run --with livekit ...)"
        return
    env = {**read_lk_env(), **{k: v for k, v in os.environ.items() if k.startswith("LIVEKIT_")}}
    if not all(k in env for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")):
        OV["status"] = "missing LIVEKIT_* in .livekit.env"
        return

    async def session():
        tok = (api.AccessToken(env["LIVEKIT_API_KEY"], env["LIVEKIT_API_SECRET"])
               .with_identity(f"cc-jog-{int(time.time())}")
               .with_grants(api.VideoGrants(room_join=True, room=ROOM, can_publish=False, can_subscribe=True)).to_jwt())
        room, gone = rtc.Room(), asyncio.Event()

        @room.on("track_subscribed")
        def on_track(track, pub, part):
            if part.identity != WHO or track.kind != rtc.TrackKind.KIND_VIDEO:
                return

            async def pump():
                async for ev in rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA):
                    OV["frame"], OV["t"] = ev.frame, time.time()
                    OV["status"] = "streaming"
            asyncio.ensure_future(pump())

        @room.on("disconnected")
        def on_disc(*_):
            gone.set()

        await room.connect(env["LIVEKIT_URL"], tok)
        OV["status"] = f"connected, waiting for {WHO}"
        try:
            while not gone.is_set():
                await asyncio.sleep(2)
                if OV["t"] and time.time() - OV["t"] > 15:
                    OV["status"] = "no frames for 15 s, reconnecting"
                    break
        finally:
            await room.disconnect()

    while True:
        try:
            asyncio.run(session())
        except Exception as e:  # noqa: BLE001 - keep the page alive; never print credentials
            OV["status"] = f"livekit error: {type(e).__name__}; retrying"
        time.sleep(3)


def overview_jpeg() -> bytes | None:
    import cv2
    import numpy as np
    with OV_LOCK:
        f = OV["frame"]
        if f is None:
            return None
        if OV["jpg"] is not None and OV["jpg_t"] == OV["t"]:
            return OV["jpg"]
        t = OV["t"]
        im = cv2.cvtColor(np.frombuffer(f.data, np.uint8).reshape(f.height, f.width, 4), cv2.COLOR_RGBA2BGR)
        if im.shape[1] > 960:
            im = cv2.resize(im, (960, int(im.shape[0] * 960 / im.shape[1])))
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 80])
        OV["jpg"], OV["jpg_t"] = buf.tobytes(), t
        return OV["jpg"]


# ------------------------------------------------------------------ page
PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>SO-101 JOG</title>
<style>body{font:14px -apple-system,monospace;background:#111;color:#ddd;margin:12px}
.banner{font-size:20px;font-weight:bold;padding:6px 12px;border-radius:6px;display:inline-block}
.dry{background:#7a6a00}.live{background:#8b1d1d}.row{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
img{width:560px;border:1px solid #333;background:#222;min-height:200px}button{font:15px monospace;padding:8px 12px;margin:2px;background:#333;color:#eee;border:1px solid #666;border-radius:5px;cursor:pointer}
button:disabled{opacity:.4}button.sel{background:#1d4f8b}#stop{background:#d00;color:#fff;font-size:30px;font-weight:bold;padding:18px 40px;border:3px solid #fff}
.box{border:1px solid #333;padding:8px;border-radius:6px;margin:6px 0}table td{padding:2px 8px}#lease{color:#fff;background:#8b1d1d;padding:6px;display:none;font-weight:bold}
#log{height:260px;overflow:auto;background:#000;padding:6px;font-size:12px;white-space:pre-wrap}.CMD{color:#9f9}.DRY-RUN{color:#fd5}.REFUSED,.TIMEOUT,.STOP{color:#f77}.CAPTURE{color:#7cf}
#res{white-space:pre-wrap;font-size:12px;max-height:260px;overflow:auto;background:#000;padding:6px}.age{color:#888}.old{color:#f66}.grid td{text-align:center}</style></head><body>
<div><span id="banner" class="banner">…</span> &nbsp; <button id="stop" onclick="doStop()">STOP</button> &nbsp; <span id="busy"></span></div>
<div id="lease"></div>
<div class="row">
 <div><div>wrist <span id="wage" class="age"></span></div><img id="wrist"></div>
 <div><div>overview (overview-2) <span id="oage" class="age"></span></div><img id="ov"></div>
</div>
<div class="row">
<div class="box"><b>State</b><table id="st"></table></div>
<div class="box"><b>Jog (gripper frame)</b> keys W/S A/D R/F, Space=STOP<br>
 step mm: <span id="steps"></span><br>speed °/s: <span id="speeds"></span><br>
 <label><input type="checkbox" id="correct"> correct to target (≤2 re-commands, tol 1.5 mm)</label>
 <table class="grid"><tr><td></td><td><button class="mv" onclick="jog('fwd',1)">W fwd</button></td><td></td><td><button class="mv" onclick="jog('up',1)">R up</button></td></tr>
 <tr><td><button class="mv" onclick="jog('left',1)">A left</button></td><td></td><td><button class="mv" onclick="jog('left',-1)">D right</button></td><td></td></tr>
 <tr><td></td><td><button class="mv" onclick="jog('fwd',-1)">S back</button></td><td></td><td><button class="mv" onclick="jog('up',-1)">F down</button></td></tr></table>
 <b>Wrist yaw</b> (at current position)<br>
 <button class="mv" onclick="post('yaw',{abs:0,speed:speed})">Upright (0)</button><button class="mv" onclick="post('yaw',{abs:92,speed:speed})">Rolled (92)</button>
 <button class="mv" onclick="post('yaw',{delta:-5,speed:speed})">yaw −5°</button><button class="mv" onclick="post('yaw',{delta:5,speed:speed})">yaw +5°</button><br>
 <b>Gripper</b><br><span id="grips"></span><input id="gnum" type="number" min="0" max="1" step="0.05" value="0.5" style="width:60px"><button class="mv" onclick="grip(parseFloat(gnum.value))">set</button>
</div>
<div class="box"><b>Capture ground truth</b><br>name <input id="tname" value="truth1"> <button class="mv" onclick="capture()">Capture</button>
 <br><b>Teach: save pose as</b> set <input id="tset" value="teach1" size="8"> name <input id="tpose" list="tposes" value="cup_grasp" size="12">
 <datalist id="tposes"><option>cup_grasp<option>cup_on_plate<option>bag_grasp<option>cup_standoff<option>pour_0<option>pour_90<option>place_box<option>bag_drop</datalist>
 <label><input type="checkbox" id="tnogem">no Gemini</label> <button class="mv" onclick="teachSave()">Save pose</button>
 <div><b>Last result</b></div><div id="res" style="width:520px"></div></div>
</div>
<div class="box"><b>Command log</b> (every hebbian-rua command line; state reads for jogs shown dim)<div id="log"></div></div>
<script>
let step=3,speed=10,busy=false,curGrip=null;
const $=id=>document.getElementById(id);
function sel(id,vals,cur,set){$(id).innerHTML=vals.map(v=>`<button data-v="${v}" class="${v==cur?'sel':''}">${v}</button>`).join('');
 $(id).querySelectorAll('button').forEach(b=>b.onclick=()=>{set(+b.dataset.v);$(id).querySelectorAll('button').forEach(x=>x.classList.toggle('sel',x==b));b.blur()})}
sel('steps',[1,3,5,10],3,v=>step=v);sel('speeds',[5,10,15],10,v=>speed=v);
$('grips').innerHTML=[0,0.3,0.5,0.7,1].map(v=>`<button class="mv" onclick="grip(${v})">${v}</button>`).join('');
function setBusy(b,what){busy=b;document.querySelectorAll('button.mv').forEach(x=>x.disabled=b);$('busy').textContent=b?('running: '+what+' …'):''}
async function post(path,body){if(busy)return;document.activeElement&&document.activeElement.blur();setBusy(true,path);
 try{const r=await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 const j=await r.json();$('res').textContent=JSON.stringify(j,null,1);return j}catch(e){$('res').textContent='request failed: '+e}finally{setBusy(false)}}
function jog(axis,sign){return post('jog',{axis,sign,step,speed,correct:$('correct').checked})}
async function grip(x){if(isNaN(x)||x<0||x>1){alert('opening 0..1');return}
 let confirm_=false;if(curGrip!=null&&x<curGrip-0.02){if(!confirm(`CLOSE gripper ${curGrip.toFixed(2)} -> ${x}?`))return;confirm_=true}
 const j=await post('gripper',{opening:x,confirm:confirm_});
 if(j&&j.needs_confirm&&confirm(`CLOSE gripper ${j.current.toFixed(2)} -> ${x}? (confirm)`))post('gripper',{opening:x,confirm:true})}
function capture(){post('capture',{name:$('tname').value})}
function teachSave(){post('teach',{set:$('tset').value,name:$('tpose').value,no_gemini:$('tnogem').checked})}
async function doStop(){$('stop').blur();try{const r=await fetch('/api/stop',{method:'POST'});$('res').textContent='STOP: '+JSON.stringify(await r.json())}catch(e){$('res').textContent='STOP request failed: '+e}}
const keys={w:['fwd',1],s:['fwd',-1],a:['left',1],d:['left',-1],r:['up',1],f:['up',-1]};
document.addEventListener('keydown',e=>{if(e.code==='Space'){e.preventDefault();if(!e.repeat)doStop();return}
 if(e.metaKey||e.ctrlKey||e.altKey||e.repeat)return;const t=e.target.tagName;if(t==='INPUT'||t==='TEXTAREA'||t==='SELECT')return;
 const k=keys[e.key.toLowerCase()];if(k){e.preventDefault();jog(...k)}},true);
document.addEventListener('keyup',e=>{if(e.code==='Space')e.preventDefault()},true);
const D=r=>(r*180/Math.PI).toFixed(1),names=["pan","lift","elbow","wflex","wroll"];
async function tick(){try{const s=await (await fetch('/api/state',{cache:'no-store'})).json();
 $('banner').textContent=s.dry_run?'DRY-RUN (motion commands NOT executed)':'LIVE — commands move the real arm';$('banner').className='banner '+(s.dry_run?'dry':'live');
 const a=s.station.arms[0],p=a.tool.position.map(v=>(v*1000).toFixed(1)),o=a.tool.orientation;curGrip=a.gripper_opening;
 const L=s.station.lease,le=s.lease_error;$('lease').style.display=(L||le)?'block':'none';
 $('lease').textContent=(L?'LEASE HELD BY: '+JSON.stringify(L)+'  ':'')+(le?`last command refused (exit 4, lease held elsewhere) at ${le.t}: ${JSON.stringify(le.error)}`:'');
 if(s.busy_with&&!busy)$('busy').textContent='server busy: '+s.busy_with;else if(!busy)$('busy').textContent='';
 $('st').innerHTML=[['mode',a.mode],['tool mm',p.join(', ')],['jaw yaw °',(o.jaw_yaw_radians*180/Math.PI).toFixed(1)],['gripper',a.gripper_opening!=null?a.gripper_opening.toFixed(3):'-'],
  ['joints °',(a.measured_joints||[]).map((v,i)=>names[i]+' '+D(v)).join('  ')],['interlocks',JSON.stringify(a.interlocks)],['fault',JSON.stringify(a.fault)],
  ['lease',JSON.stringify(L)],['revision',a.revision],['overview',s.overview_status]].map(r=>`<tr><td>${r[0]}</td><td>${r[1]}</td></tr>`).join('');
 const lg=s.log;$('log').innerHTML=lg.map(e=>`<div class="${e.kind}" style="${e.quiet?'opacity:.45':''}">[${e.t}] ${e.kind}: ${e.text.replace(/</g,'&lt;')}${e.result?'  => '+e.result.replace(/</g,'&lt;'):''}</div>`).join('');
 if(lg.length!==window._n){window._n=lg.length;$('log').scrollTop=1e9}
 const oa=s.overview_age;$('oage').textContent=oa==null?'(no frame)':`age ${oa.toFixed(1)} s`;$('oage').className=oa==null||oa>3?'old':'age';
}catch(e){$('banner').textContent='server/station unreachable: '+e;$('banner').className='banner live'}}
function img(id,url,ageId){const im=new Image(),t0=Date.now();im.onload=()=>{$(id).src=im.src;if(ageId){$(ageId).textContent='updated '+new Date().toLocaleTimeString();$(ageId).className='age'}};
 im.onerror=()=>{if(ageId){$(ageId).textContent='FAILED '+new Date().toLocaleTimeString();$(ageId).className='old'}};im.src=url+'?'+t0}
setInterval(tick,1000);tick();
setInterval(()=>{img('wrist','/api/camera/wrist','wage');img('ov','/api/camera/overview',null)},1000);
</script></body></html>"""


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, "application/json", json.dumps(obj).encode())

    def do_GET(self):
        path = self.path.split("?")[0]
        try:
            if path == "/":
                return self._send(200, "text/html; charset=utf-8", PAGE.encode())
            if path == "/api/state":
                with urllib.request.urlopen(f"{ARGS.station}/state", timeout=2) as r:
                    st = json.loads(r.read())
                st.pop("description", None)
                with LOG_LOCK:
                    lg = list(LOG)[-150:]
                return self._json(200, {"station": st, "dry_run": ARGS.dry_run, "log": lg,
                                        "busy_with": LAST["busy_with"], "lease_error": LAST["lease_error"],
                                        "overview_status": OV["status"],
                                        "overview_age": (time.time() - OV["t"]) if OV["t"] else None})
            if path == "/api/camera/wrist":
                with urllib.request.urlopen(f"{ARGS.station}/cameras/wrist", timeout=3) as r:
                    return self._send(200, r.headers.get("Content-Type", "image/jpeg"), r.read())
            if path == "/api/camera/overview":
                j = overview_jpeg()
                return self._send(200, "image/jpeg", j) if j else self._send(503, "text/plain", OV["status"].encode())
            self._send(404, "text/plain", b"not found")
        except Exception as e:  # station down / camera missing
            self._send(502, "text/plain", str(e).encode())

    def do_POST(self):
        path = self.path.split("?")[0]
        if self.headers.get("Origin") not in (None, f"http://127.0.0.1:{ARGS.port}", f"http://localhost:{ARGS.port}"):
            return self._json(403, {"error": "cross-origin request refused"})
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
        except json.JSONDecodeError:
            return self._json(400, {"error": "bad json"})
        if path == "/api/stop":  # never blocked by the motion lock
            d = stop_arm("button")
            return self._json(200, {"exit": d.get("_exit"), "dry_run": bool(d.get("_dry")), "error": d.get("error")})
        name = path.removeprefix("/api/")
        if name in ACTIONS:
            code, res = run_action(name, body)
            return self._json(code, res)
        self._json(404, {"error": "not found"})


def main() -> None:
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--station", default="http://127.0.0.1:8792")
    ap.add_argument("--dry-run", action="store_true", help="log motion/gripper/stop commands without executing them")
    ap.add_argument("--no-overview", action="store_true")
    ARGS = ap.parse_args()
    if not ARGS.no_overview:
        threading.Thread(target=overview_thread, daemon=True).start()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", ARGS.port), H)
    log("INFO", f"jog page on http://127.0.0.1:{ARGS.port}/  dry_run={ARGS.dry_run}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
