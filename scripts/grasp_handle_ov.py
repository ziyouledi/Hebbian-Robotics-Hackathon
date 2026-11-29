"""Grasp the cup HANDLE using the fixed overview camera (LiveKit participant overview-2) + encoder-measured poses.

Basis (plans/grasp_green_cup.md, "Overview camera + spatial calibration"):
  * the encoder-MEASURED tool position agrees with the overview camera to ~1 mm; COMMANDED positions sag 4-10 mm,
    so every move is "command, read achieved, re-command with the error" and the residual is carried as feed-forward;
  * homography motions/ovcal/homography_z105_yaw92_orange.json maps measured tool XY (rolled, yaw 92) -> orange
    fingertip marker px; target = H^-1(green strip centre) + (-3.2, +3.6) mm (the user's demo clamp offset);
  * grasp height is a scene constant: pre z 102.4 -> grasp z 95.6 (measured).

Phases: standoff (rolled, 40 mm radially behind, z 110) -> perception check -> pre (advance at z ~103, XY on the
encoder, overview marker gate) -> grasp (lower vertically, gate, close) -> verify (lift 20) -> putback -> retreat.
  --until pre   dry run: advance to pre height over the handle, evaluate gates, retreat. No lowering/closing.
Frames + log: /tmp/rua-agent/iter/<n>/

Run (cwd = repo root):
  set -a; source .livekit.env; set +a
  uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
      python -I scripts/grasp_handle_ov.py --run 1 [--until pre] 2>/tmp/rua-agent/iter/lk_stderr.log
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from livekit import api, rtc

ROOT = Path(__file__).resolve().parents[1]
RUA = Path.home() / "tools/rua-0.1.11"
ROOM, WHO = "station-d57093ff42f6", "overview-2"
HOMOG = ROOT / "motions/ovcal/homography_z105_yaw92_orange.json"
PAN_AXIS = (38.8, 0.0)
YAW = 92.0
DEMO_OFFSET = (-3.2, 3.6)          # demo clamp tool XY - H^-1(strip centre)
Z_PRE, Z_GRASP = 103.0, 95.6
Z_STANDOFF = 110.0
STANDOFF_BACK = 40.0
LIMITS = {"x": (240.0, 375.0), "y": (-40.0, 90.0), "z": (88.0, 160.0)}
ORANGE = ((5, 120, 150), (30, 255, 255))
GREEN = ((40, 60, 60), (86, 255, 255))
ROI = (450, 950, 300, 660)          # u0,u1,v0,v1
EFFORT_MAX = 20.0
# the overview camera is oblique: lowering the tool shifts the orange marker in the image. Measured in run 1
# (pre z 103.8 -> grasp z 94.4, encoder XY moved 0.4 mm): marker px shift per mm of z above the homography plane.
Z_REF = 101.0
ZCOMP = (-0.36, -0.65)

OUT: Path = Path("/tmp/rua-agent/iter/0")
LOGF = None


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOGF:
        LOGF.write(line + "\n"); LOGF.flush()


class Abort(Exception):
    pass


# ---------------------------------------------------------------- hebbian-rua
def H(*args: str, quiet: bool = False) -> dict:
    if not quiet:
        log("$ hebbian-rua " + " ".join(args))
    p = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", *args],
                       cwd=RUA, capture_output=True, text=True, timeout=120)
    out = p.stdout.strip()
    try:
        d = json.loads(out) if out else {}
    except json.JSONDecodeError:
        d = {"raw": out[:400]}
    if d is None:
        d = {}
    if p.returncode != 0 and not d:
        try:
            d = json.loads(p.stderr.strip())
        except json.JSONDecodeError:
            d = {"error": p.stderr.strip()[:400]}
    d["_exit"] = p.returncode
    return d


def raw_state() -> dict:
    return H("state", "--raw", quiet=True)["arms"][0]


def state() -> dict:
    return H("state", quiet=True)["arms"][0]


def check_health(tag: str) -> dict:
    r = raw_state()
    eff = r.get("measured_joint_efforts") or []
    if r.get("fault") or r.get("interlocks") or r.get("mode") != "holding":
        raise Abort(f"{tag}: fault/interlock/mode {r.get('fault')} {r.get('interlocks')} {r.get('mode')}")
    if eff and max(abs(e) for e in eff) > EFFORT_MAX:
        log(f"  WARNING {tag}: efforts {eff}")
    return r


def radial(p) -> tuple[float, float]:
    dx, dy = p[0] - PAN_AXIS[0], p[1] - PAN_AXIS[1]
    n = math.hypot(dx, dy)
    return dx / n, dy / n


def move_pose(cmd, speed=10.0, yaw=YAW, approach_at=None) -> list[float]:
    for k, ax in enumerate("xyz"):
        lo, hi = LIMITS[ax]
        if not lo <= cmd[k] <= hi:
            raise Abort(f"{ax}={cmd[k]:.1f} outside safety box {LIMITS[ax]}")
    ux, uy = radial(cmd)
    d = H("move-pose", "arm", "--position-mm", ",".join(f"{v:.1f}" for v in cmd),
          "--approach", f"{ux:.4f},{uy:.4f},0", "--jaw-yaw-degrees", f"{yaw:g}",
          "--speed-degrees-per-second", f"{speed:g}", "--expected-revision", "arm=0")
    c = d.get("completion", {}) or {}
    got = (d.get("achieved") or {}).get("position_mm")
    extra = {k: c.get(k) for k in ("was_limited", "stopped_short") if c.get(k)}
    log(f"  -> {c.get('outcome')} measured {got} {extra if extra else ''}")
    if c.get("outcome") != "completed" or got is None:
        raise Abort(f"move-pose not completed: {d.get('error') or c}")
    if c.get("stopped_short"):
        raise Abort(f"unexpected stopped_short during move: {c}")
    time.sleep(0.3)
    return list(got)


def gripper(x: float) -> dict:
    d = H("gripper", "arm", f"{x:g}", "--expected-revision", "arm=0")
    c = d.get("completion", {}) or {}
    g = c.get("gripper", {}) or {}
    log(f"  -> {c.get('outcome')} gripper {g}")
    return g


class Reacher:
    """Hit MEASURED targets despite sag + backlash.

    ff = commanded - measured. Joint backlash makes z sag ~4 mm when the last motion went UP and ~8 mm when it
    went DOWN, so z is always finished with a descending move and ff_z is only learned from descending moves.
    The approach is always radial at the commanded point (the tool lies in the shoulder_pan plane; forcing another
    approach makes the solver ignore y).
    """

    def __init__(self, ff=(0.0, 0.0, 8.0)):
        self.ff = list(ff)
        self.last_cmd_z = None

    def _move(self, cmd, speed, yaw):
        got = move_pose(cmd, speed=speed, yaw=yaw)
        desc = self.last_cmd_z is not None and cmd[2] < self.last_cmd_z - 0.5
        self.ff[0] = max(-8.0, min(8.0, cmd[0] - got[0]))
        self.ff[1] = max(-8.0, min(8.0, cmd[1] - got[1]))
        if desc:
            self.ff[2] = max(2.0, min(14.0, cmd[2] - got[2]))
        self.last_cmd_z = cmd[2]
        return got

    def go(self, target, speed=10.0, tol_xy=1.5, tol_z=(-0.6, 1.5), tries=3, z_floor=None, yaw=YAW, lead=3.0,
           approach_at=None):
        got = None
        for i in range(tries):
            ld = lead if i == 0 else 0.0
            cmd = [target[0] + self.ff[0], target[1] + self.ff[1], target[2] + self.ff[2] + ld]
            got = self._move(cmd, speed, yaw)
            err = [t - g for t, g in zip(target, got)]
            log(f"     target {fmt(target)} err {fmt(err)} ff->{fmt(self.ff)}")
            if z_floor is not None and got[2] < z_floor:
                raise Abort(f"measured z {got[2]:.1f} below floor {z_floor}")
            if math.hypot(err[0], err[1]) < tol_xy and tol_z[0] <= -err[2] <= tol_z[1]:
                break
        return got


def go_flat(R: "Reacher", xy, zcmd, z_floor, speed=8.0, tries=3, tol_xy=1.5):
    """Near the handle: commanded z is CONSTANT (feed-forward from the standoff); only XY is corrected.
    If the measured z is below z_floor, correct UPWARD only. Never issues a z-decreasing command."""
    got = None
    for _ in range(tries):
        cmd = [xy[0] + R.ff[0], xy[1] + R.ff[1], zcmd]
        got = move_pose(cmd, speed=speed)
        R.ff[0] = max(-8.0, min(8.0, cmd[0] - got[0]))
        R.ff[1] = max(-8.0, min(8.0, cmd[1] - got[1]))
        log(f"     flat xy {fmt(xy)} zcmd {zcmd:.1f} measured {fmt(got)}")
        if got[2] < z_floor:
            zcmd += min(4.0, z_floor - got[2] + 0.5)
            log(f"     z below floor -> raise zcmd to {zcmd:.1f}")
            continue
        if math.hypot(xy[0] - got[0], xy[1] - got[1]) < tol_xy:
            break
    return got, zcmd


def fmt(v):
    return "(" + ", ".join(f"{x:.1f}" for x in v) + ")"


# ---------------------------------------------------------------- overview camera
class Overview:
    def __init__(self):
        self.im = None
        self.t = 0.0
        self.loop = asyncio.new_event_loop()
        self.room = None
        self.ready = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()
        if not self.ready.wait(30):
            raise Abort("overview: no frame within 30 s")

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._connect())
        self.loop.run_forever()

    async def _connect(self):
        tok = (api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
               .with_identity(f"cc-grasp-ov-{int(time.time())}").with_name("cc-grasp-ov")
               .with_grants(api.VideoGrants(room_join=True, room=ROOM, can_publish=False, can_subscribe=True)).to_jwt())
        self.room = rtc.Room()

        @self.room.on("track_subscribed")
        def on_track(track, pub, part):
            if part.identity != WHO or track.kind != rtc.TrackKind.KIND_VIDEO:
                return

            async def pump():
                async for ev in rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA):
                    f = ev.frame
                    a = np.frombuffer(f.data, np.uint8).reshape(f.height, f.width, 4)
                    self.im = cv2.cvtColor(a, cv2.COLOR_RGBA2BGR)
                    self.t = time.time()
                    self.ready.set()
            asyncio.ensure_future(pump())

        await self.room.connect(os.environ["LIVEKIT_URL"], tok)

    def frames(self, n=3, settle=1.0, timeout=6.0):
        t0 = time.time() + settle
        out = []
        while len(out) < n:
            if time.time() - t0 > timeout:
                raise Abort("overview: stale frames (no new frame)")
            if self.t > t0 and (not out or self.t > out[-1][0] + 0.15):
                out.append((self.t, self.im.copy()))
            time.sleep(0.05)
        return [im for _, im in out]

    def close(self):
        if self.room is not None:
            fut = asyncio.run_coroutine_threadsafe(self.room.disconnect(), self.loop)
            try:
                fut.result(10)
            except Exception as e:  # noqa: BLE001
                log(f"overview disconnect: {e}")
        self.loop.call_soon_threadsafe(self.loop.stop)


def blob(im, lo, hi, min_area, largest=True, near=None):
    u0, u1, v0, v1 = ROI
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(cv2.inRange(hsv, np.array(lo), np.array(hi)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, s, c = cv2.connectedComponentsWithStats(m)
    cs = [i for i in range(1, n) if s[i, 4] >= min_area and u0 < c[i][0] < u1 and v0 < c[i][1] < v1]
    if not cs:
        return None
    if near is not None:
        i = min(cs, key=lambda k: math.hypot(c[k][0] - near[0], c[k][1] - near[1]))
    else:
        i = max(cs, key=lambda k: s[k, 4])
    return [float(c[i][0]), float(c[i][1]), int(s[i, 4]), [int(v) for v in s[i, :4]]]


def strip_far_end(im, geo, ref_xy, n=None):
    """Tool-XY of the strip's FAR end (cup side, radially outward). The gripper advances from the base side and
    occludes the near end first, so the far end stays visible: use it to detect the cup being pushed."""
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(cv2.inRange(hsv, np.array(GREEN[0]), np.array(GREEN[1])), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    p0 = np.array(geo.px(ref_xy))
    ur = radial(ref_xy)
    d = np.array(geo.px([ref_xy[0] + 10 * ur[0], ref_xy[1] + 10 * ur[1]])) - p0
    d /= np.linalg.norm(d)
    ys, xs = np.nonzero(m)
    keep = np.hypot(xs - p0[0], ys - p0[1]) < 120
    if keep.sum() < 150:
        return None
    pts = np.c_[xs[keep], ys[keep]].astype(float)
    pr = (pts - p0) @ d
    far = pts[pr >= pr.max() - 12.0]
    if len(far) < 30:
        return None
    return geo.mm(far.mean(0).tolist())


def med(dets):
    dets = [d for d in dets if d]
    if not dets:
        return None
    return [float(np.median([d[0] for d in dets])), float(np.median([d[1] for d in dets])), int(np.median([d[2] for d in dets])), dets[-1][3]]


class Geo:
    def __init__(self):
        self.Hm = np.array(json.loads(HOMOG.read_text())["H_tool_to_px"], np.float64)
        self.Hi = np.linalg.inv(self.Hm)

    def px(self, xy):
        return cv2.perspectiveTransform(np.array([[xy[:2]]], np.float64), self.Hm)[0, 0].tolist()

    def mm(self, uv):
        return cv2.perspectiveTransform(np.array([[uv[:2]]], np.float64), self.Hi)[0, 0].tolist()


MARKER_ROI_PX = 60.0


def zcomp(o, z):
    if o is None or z is None:
        return o
    return [o[0] - ZCOMP[0] * (z - Z_REF), o[1] - ZCOMP[1] * (z - Z_REF)] + list(o[2:])


def ov_measure(ov: Overview, geo: Geo, tag: str, tool=None, target=None, strip_ref=None):
    ims = ov.frames(3)
    oranges = [blob(im, *ORANGE, 60) for im in ims]
    greens = [blob(im, *GREEN, 150, near=strip_ref) for im in ims]
    o, g = med(oranges), med(greens)
    if o and tool is not None:
        pp = geo.px(tool)
        if math.hypot(o[0] - pp[0], o[1] - pp[1]) > MARKER_ROI_PX:   # pour2: locked onto another orange blob
            log(f"  [ov {tag}] orange blob at {fmt(o[:2])} is {math.hypot(o[0]-pp[0], o[1]-pp[1]):.0f} px from the "
                f"predicted marker {fmt(pp)} (> {MARKER_ROI_PX}): marker treated as MISSING")
            o = None
    im = ims[-1].copy()
    res = {"orange_px": o[:3] if o else None, "strip_px": g[:3] if g else None}
    if g:
        x, y, w, h = g[3]
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 0), 2)
    if o:
        x, y, w, h = o[3]
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 0, 255), 2)
        res["orange_mm"] = geo.mm(zcomp(o, tool[2] if tool is not None else None))
    if tool is not None:
        p = geo.px(tool)
        res["pred_px"] = p
        cv2.drawMarker(im, (int(p[0]), int(p[1])), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
        if o:
            res["pred_err_px"] = math.hypot(o[0] - p[0], o[1] - p[1])
            res["d_ov_minus_enc_mm"] = [res["orange_mm"][0] - tool[0], res["orange_mm"][1] - tool[1]]
    if target is not None:
        p = geo.px(target)
        cv2.drawMarker(im, (int(p[0]), int(p[1])), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 24, 2)
        if o:
            res["marker_to_target_mm"] = math.hypot(res["orange_mm"][0] - target[0], res["orange_mm"][1] - target[1])
    cv2.putText(im, tag, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(str(OUT / f"ov_{tag}.jpg"), im)
    log(f"  [ov {tag}] " + json.dumps({k: (np.round(v, 1).tolist() if isinstance(v, list) else round(v, 2))
                                        for k, v in res.items() if v is not None}))
    return res


def wrist(tag: str):
    p = OUT / f"wrist_{tag}.jpg"
    H("camera", "snapshot", "wrist", "--out", str(p), quiet=True)
    return cv2.imread(str(p))


HOLD_CUP_W = 227  # wrist-cam dark-blob width of the cup in the demo HOLD view (/tmp/rua-agent/resume_now.jpg)


def cup_width(im):
    """Width (px) of the largest dark blob (the black cup) in a rolled wrist frame; ~1/distance to the cup."""
    if im is None:
        return None
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx((hsv[..., 2] < 70).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, _, s, c = cv2.connectedComponentsWithStats(m)
    cs = [i for i in range(1, n) if s[i, 4] > 5000 and 250 < c[i][0] < 900 and 150 < c[i][1] < 600]
    if not cs:
        return None
    return int(s[max(cs, key=lambda k: s[k, 4]), 2])


# rolled wrist view, gripper 0.5: inner edge of the fixed (lower, pink) finger and of the moving (upper) finger along
# image x (the closing axis; image +x = world up). Measured from iter/2-4 open frames.
FIX_X, MOV_X = 575.0, 1100.0
BAND_Y = (400, 680)


def handle_pos(im):
    """Green handle-top position along the closing axis as a fraction of the finger gap (0 = fixed finger, 1 = moving)."""
    if im is None:
        return None
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(GREEN[0]), np.array(GREEN[1]))
    m[:BAND_Y[0]] = 0; m[BAND_Y[1]:] = 0; m[:, :int(FIX_X)] = 0; m[:, int(MOV_X):] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) < 150:
        return None
    x = float(np.median(xs))
    return {"x": x, "frac": (x - FIX_X) / (MOV_X - FIX_X), "n": int(len(xs))}


def wrist_similarity(a, b):
    """NCC of the centre crop (gray, blurred). ~1 = scene rigid w.r.t. the camera."""
    if a is None or b is None:
        return None
    def prep(im):
        g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (9, 9), 0).astype(np.float32)
        h, w = g.shape
        return g[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    x, y = prep(a), prep(b)
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-6))


# ---------------------------------------------------------------- place
def place(held_cmd, target_xy_cmd, release_z_cmd, obj, carry_z_cmd=None, speed=5.0):
    """Lift -> carry at a safe height -> lower vertically -> open -> retreat UP.

    All arguments are COMMANDED values (the cup's load changes the sag, so no measured-z convergence while holding).
    held_cmd: the commanded pose the cup is currently held at. With target_xy_cmd == grasp XY and
    release_z_cmd == grasp z + 1 this reproduces the tested put-back (iter/5, iter/7).
    Moving to a new spot: pass carry_z_cmd (>= obj['place']['carry_z_min'] measured) and a release z above
    obj['place']['z_never_below'] - not exercised on the real arm yet.
    """
    zmin = obj["place"]["z_never_below"]
    if release_z_cmd < zmin:
        raise Abort(f"release z {release_z_cmd:.1f} below {zmin}")
    same_xy = math.hypot(target_xy_cmd[0] - held_cmd[0], target_xy_cmd[1] - held_cmd[1]) < 3.0
    if not same_xy:
        if carry_z_cmd is None:
            raise Abort("lateral place requires carry_z_cmd")
        move_pose([held_cmd[0], held_cmd[1], carry_z_cmd], speed=speed)                       # lift first
        move_pose([target_xy_cmd[0], target_xy_cmd[1], carry_z_cmd], speed=min(speed, obj["place"]["carry_speed"]))
    move_pose([target_xy_cmd[0], target_xy_cmd[1], release_z_cmd], speed=speed)               # lower vertically
    gripper(obj["gripper_open"])
    wrist("70_released")
    move_pose([target_xy_cmd[0], target_xy_cmd[1], release_z_cmd + 10.0], speed=speed)        # retreat UP first


def place_on_surface(ov, geo, held_cmd, held_meas, dest_xy, obj, res):
    """Carry the held cup to dest_xy (tool XY, commanded) and set it down by stepwise lowering with contact detection.

    carry at measured z ~carry_z_min; lower in z_step steps from expected_release+10; contact = shoulder_lift effort
    drops below 60% of the holding effort, or measured z stops following (<1 mm for a 3 mm step). Then open,
    back off radially 50 mm (the fixed finger is under the handle), raise 40 mm, return to the standoff at carry z.
    """
    P = obj["place"]
    eff_hold = raw_state().get("measured_joint_efforts")
    sag = held_cmd[2] - held_meas[2]
    zc = P["carry_z_min"] + sag
    log(f"PLACE: holding efforts {eff_hold}, sag {sag:.1f}; carry cmd z {zc:.1f}")
    g = move_pose([held_cmd[0], held_cmd[1], zc], speed=6)
    if state()["gripper_opening"] < 0.02:
        raise Abort("cup slipped (opening < 0.02) after raising to carry height")
    mid = [0.5 * (held_cmd[0] + dest_xy[0]), 0.5 * (held_cmd[1] + dest_xy[1])]
    n = math.hypot(mid[0] - PAN_AXIS[0], mid[1] - PAN_AXIS[1])
    r = 0.5 * (math.hypot(held_cmd[0] - PAN_AXIS[0], held_cmd[1] - PAN_AXIS[1]) + math.hypot(dest_xy[0] - PAN_AXIS[0], dest_xy[1] - PAN_AXIS[1]))
    mid = [PAN_AXIS[0] + (mid[0] - PAN_AXIS[0]) * r / n, PAN_AXIS[1] + (mid[1] - PAN_AXIS[1]) * r / n]   # arc, constant radius
    for wp in (mid, dest_xy):
        g = move_pose([wp[0], wp[1], zc], speed=P["carry_speed"])
        r1 = check_health("carry")
        o = state()["gripper_opening"]
        log(f"  carry wp {fmt(wp)} measured {fmt(g)} opening {o:.3f} efforts {r1.get('measured_joint_efforts')}")
        if o < 0.02:
            raise Abort("cup slipped during carry")
    res["place_hover"] = g
    ov_measure(ov, geo, "90_hover", tool=g)
    wrist("90_hover")
    z_exp = P["release_z_expected"]
    zcmd = zc - (g[2] - (z_exp + P.get("start_above_mm", 10.0)))
    got = move_pose([dest_xy[0], dest_xy[1], zcmd], speed=5)
    e1 = raw_state().get("measured_joint_efforts")
    log(f"  above contact: measured {fmt(got)} efforts {e1}")
    contact = False
    for k in range(12):
        prev = got
        zcmd -= P["z_step"]
        got = move_pose([dest_xy[0], dest_xy[1], zcmd], speed=P.get("lower_speed", 4))
        e = raw_state().get("measured_joint_efforts")
        follow = prev[2] - got[2]
        log(f"  lower step {k}: cmd z {zcmd:.1f} measured z {got[2]:.1f} (moved {follow:.1f}) efforts {e}")
        if got[2] < z_exp - 5.0:
            raise Abort(f"measured z {got[2]:.1f} more than 5 mm below expected release; holding")
        # iter8: shoulder_lift effort reads ~0 on ANY downward move while holding (direction-dependent), so an
        # effort drop alone released the cup 15 mm early. Only accept contact near the expected height.
        near = abs(got[2] - z_exp) <= 4.0
        if near and ((eff_hold and e and abs(e[1]) < 0.6 * abs(eff_hold[1]) and abs(eff_hold[1]) > 6) or follow < 1.0):
            contact = True
            break
    res["place_contact"] = {"measured": got, "cmd_z": zcmd, "contact": contact}
    if not contact:
        raise Abort("no contact detected within the lowering window; holding")
    wrist("91_contact")
    gripper(obj["gripper_open"])
    time.sleep(0.5)
    wrist("92_released")
    ur = radial(dest_xy)
    back = [dest_xy[0] - 50 * ur[0], dest_xy[1] - 50 * ur[1]]
    move_pose([back[0], back[1], zcmd + 2.0], speed=5)            # slide the open jaws off the handle
    move_pose([back[0], back[1], min(zcmd + 42.0, LIMITS["z"][1] - 2.0)], speed=8)   # then up (within limits)
    res["place_after"] = ov_measure(ov, geo, "95_after_place", strip_ref=None)


# ---------------------------------------------------------------- config
def load_configs(obj_path, rig_path):
    """Object JSON + rig JSON -> module constants (CLI flags still override)."""
    g = globals()
    rig = json.loads((ROOT / rig_path).read_text())
    ptr = ROOT / "motions/ovcal/current.json"   # written by scripts/auto_calib.py --run (overrides the rig values)
    if ptr.exists():
        cur = json.loads(ptr.read_text())
        rig.update(homography=cur["homography"], homography_z_ref=cur["z_plane_mm"],
                   parallax_kz_px_per_mm=cur["parallax_kz_px_per_mm"], overview_roi=cur["blob_roi"])
        g.update(ZCOMP=tuple(cur["parallax_kz_px_per_mm"]))
    g.update(ROOM=rig["room"], WHO=rig["overview_participant"], HOMOG=ROOT / rig["homography"],
             Z_REF=rig["homography_z_ref"], ROI=tuple(rig["overview_roi"]), PAN_AXIS=tuple(rig["pan_axis_mm"]),
             LIMITS={k: tuple(v) for k, v in rig["limits_mm"].items()}, EFFORT_MAX=rig["effort_warn"])
    obj = json.loads((ROOT / obj_path).read_text())
    g.update(YAW=obj["jaw_yaw_deg"], GREEN=tuple(map(tuple, obj["target_hsv"])), ORANGE=tuple(map(tuple, obj["marker_hsv"])),
             HOLD_CUP_W=obj["hold_cup_width_px"], FIX_X=obj["wrist_fixed_finger_x"], MOV_X=obj["wrist_moving_finger_x"],
             STANDOFF_BACK=obj["standoff_back_mm"])
    return obj, rig


# ---------------------------------------------------------------- main
def main() -> None:
    global OUT, LOGF
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--object", default="configs/objects/cup_handle.json")
    pre.add_argument("--rig", default="configs/rig.json")
    pa, _ = pre.parse_known_args()
    OBJ, RIG = load_configs(pa.object, pa.rig)
    ap = argparse.ArgumentParser(parents=[pre])
    ap.add_argument("--run", required=True)
    ap.add_argument("--until", choices=["check", "pre", "all"], default="all")
    ap.add_argument("--gate-mm", type=float, default=OBJ["gate_mm"])
    ap.add_argument("--gate-z", type=float, default=2.5)
    ap.add_argument("--upright", action="store_true", help="roll the wrist upright at the end")
    ap.add_argument("--ov-corr", type=float, default=0.0, help="max overview-based XY correction (mm); 0 = encoder only")
    ap.add_argument("--deep", type=float, default=OBJ["deep_mm"],
                    help="target = strip centre + DEEP mm radially (ignores the demo offset)")
    ap.add_argument("--cup-w-min", type=float, default=OBJ["cup_w_min_ratio"], help="wrist gate: cup width / demo hold width")
    ap.add_argument("--lat", type=float, default=OBJ["lat_right_mm"], help="shift target to the gripper's RIGHT (mm, perpendicular to radial)")
    ap.add_argument("--zpre", type=float, default=OBJ["z_pre"])
    ap.add_argument("--zgrasp", type=float, default=None, help="legacy: lower to this z before closing (default: close at pre height)")
    ap.add_argument("--probe", default=None, help="comma list of z (descending) to visit at the target XY with wrist frames; no closing")
    ap.add_argument("--parallax-h", type=float, default=OBJ["parallax_h_mm"],
                    help="height (mm) of the marker plane above the strip; corrects H^-1(strip) with the measured px/mm-of-z")
    ap.add_argument("--kz", default=",".join(str(v) for v in RIG["parallax_kz_px_per_mm"]), help="px shift per mm of z 'ku,kv' (skip the measurement)")
    ap.add_argument("--place-to", default=None, help="tool X,Y (mm) to carry the cup to and set it down (e.g. MacBook box)")
    ap.add_argument("--dx", type=float, default=0.0, help="extra target offset (mm, world X)")
    ap.add_argument("--dy", type=float, default=0.0)
    ap.add_argument("--frac-min", type=float, default=0.3, help="handle fraction gate low edge (lateral re-centre below)")
    ap.add_argument("--lat-step", type=float, default=2.5, help="lateral re-centre step (mm)")
    ap.add_argument("--max-open-drop", type=float, default=0.004, help="post-lift opening drop -> put back")
    ap.add_argument("--strip-move-mm", type=float, default=3.0, help="abort the advance if the strip far end moves more")
    ap.add_argument("--expect-xy", default="350,40", help="abort if the target is > 25 mm from here (scene check)")
    ap.add_argument("--transit-z", type=float, default=None, help="first move straight to the standoff XY at this commanded z")
    ap.add_argument("--pour-at", default=None, help="x,y,zcmd: after the lift carry the cup here, roll through --pour-yaws, back")
    ap.add_argument("--pour-yaws", default="137,182")
    ap.add_argument("--pour-speed", type=float, default=10.0)
    ap.add_argument("--pour-hold", type=float, default=2.0)
    ap.add_argument("--skip-cam-check", action="store_true", help="do not run scripts/auto_calib.py --check first")
    a = ap.parse_args()
    globals().update(Z_PRE=a.zpre)
    if not a.skip_cam_check:
        rc = subprocess.run([sys.executable, "-I", str(ROOT / "scripts/auto_calib.py"), "--check"], capture_output=True, text=True)
        print((rc.stdout or "").strip().splitlines()[-1:] or rc.stderr[-300:], flush=True)
        if rc.returncode != 0:
            sys.exit("REFUSING: overview camera moved since the last calibration (or no calibration). "
                     "Run: scripts/auto_calib.py --run (or --auto), then retry.")
    OUT = Path(f"/tmp/rua-agent/iter/{a.run}")
    OUT.mkdir(parents=True, exist_ok=True)
    LOGF = open(OUT / "log.txt", "a")
    res: dict = {"run": a.run, "until": a.until}
    geo = Geo()
    ov = None
    R = Reacher()
    S = T = None
    phase = "init"
    try:
        r = check_health("start")
        st = state()
        log(f"start: tool {st['tool']['position_mm']} yaw {st['tool']['orientation']['jaw_yaw_degrees']:.1f} "
            f"grip {st['gripper_opening']:.3f} efforts {r.get('measured_joint_efforts')}")
        ov = Overview()

        # --- target from the strip (measured before the arm is near it)
        phase = "target"
        m0 = ov_measure(ov, geo, "00_scene", tool=st["tool"]["position_mm"])
        if not m0["strip_px"]:
            raise Abort("green strip not found in overview")
        sxy = geo.mm(m0["strip_px"])
        if True:
            ur = radial(sxy)
            T = [sxy[0] + a.deep * ur[0] + a.lat * ur[1] + a.dx, sxy[1] + a.deep * ur[1] - a.lat * ur[0] + a.dy]
        else:
            T = [sxy[0] + DEMO_OFFSET[0] + a.dx, sxy[1] + DEMO_OFFSET[1] + a.dy]
        res["strip_px"], res["strip_mm"], res["target_xy"] = m0["strip_px"], sxy, T
        log(f"strip px {fmt(m0['strip_px'][:2])} -> {fmt(sxy)} mm; TARGET {fmt(T)} (demo clamp was 347.0, 40.8)")
        ex = [float(v) for v in a.expect_xy.split(",")]
        if math.hypot(T[0] - ex[0], T[1] - ex[1]) > 25 or T[0] > 384:
            raise Abort("target > 25 mm from the demo clamp area: scene changed, check manually")
        ux, uy = radial(T)
        back = max(STANDOFF_BACK, (T[0] - 307.0) / ux)
        S = [T[0] - back * ux, T[1] - back * uy]
        if S[0] > 312:
            raise Abort(f"standoff x {S[0]:.1f} too close to the box")

        # --- standoff
        phase = "standoff"
        if st["gripper_opening"] < 0.45 or st["gripper_opening"] > 0.55:
            gripper(0.5)
        cur = st["tool"]["position_mm"]
        if a.transit_z:
            log(f"transit to standoff XY at cmd z {a.transit_z}")
            move_pose([S[0], S[1], a.transit_z], speed=12, approach_at=T)
            check_health("transit")
            cur = state()["tool"]["position_mm"]
        if cur[2] < Z_STANDOFF - 3:
            R.go([cur[0], cur[1], Z_STANDOFF], speed=15, approach_at=T, tol_xy=5, lead=0, tries=1)
        got = R.go([S[0], S[1], Z_STANDOFF], speed=15, approach_at=T, tol_xy=1.5, tol_z=(-1.5, 2.0))
        got = R.go([S[0], S[1], Z_PRE], speed=10, approach_at=T, tries=4)
        res["standoff_measured"] = got
        res["ff_standoff"] = list(R.ff)
        check_health("standoff")

        # --- parallax: orange px shift per mm of tool z (oblique camera), measured at the standoff
        if a.parallax_h:
            if a.kz:
                kz = [float(v) for v in a.kz.split(",")]
            else:
                m1 = ov_measure(ov, geo, "05_par_lo", tool=got)
                up = move_pose([got[0] + R.ff[0], got[1] + R.ff[1], got[2] + R.ff[2] + 20.0], speed=10)
                m2 = ov_measure(ov, geo, "06_par_hi", tool=up)
                dz = up[2] - got[2]
                p1, p2 = geo.px(got), geo.px(up)   # remove the XY part of the motion
                kz = [((m2["orange_px"][0] - p2[0]) - (m1["orange_px"][0] - p1[0])) / dz,
                      ((m2["orange_px"][1] - p2[1]) - (m1["orange_px"][1] - p1[1])) / dz]
                got = R.go([S[0], S[1], Z_PRE], speed=10, tries=3)
            res["kz_px_per_mm"] = kz
            sp = res["strip_px"]
            # strip lies parallax_h BELOW the marker plane -> it appears shifted by -kz*h; move it back up to the marker plane
            sp_c = [sp[0] + kz[0] * a.parallax_h, sp[1] + kz[1] * a.parallax_h]
            sxy2 = geo.mm(sp_c)
            shift = [sxy2[0] - sxy[0], sxy2[1] - sxy[1]]
            T = [T[0] + shift[0], T[1] + shift[1]]
            res["parallax_shift_mm"], res["target_xy"] = shift, T
            log(f"PARALLAX kz {fmt(kz)} px/mm, h {a.parallax_h} -> strip shift {fmt(shift)} mm; TARGET now {fmt(T)}")
            if math.hypot(*shift) > 20 or T[0] > 384:
                raise Abort("parallax correction implausible / target out of range")

        # --- perception check (no contact)
        phase = "check"
        mc = ov_measure(ov, geo, "10_standoff", tool=got, target=T, strip_ref=m0["strip_px"])
        res["check"] = mc
        wrist("10_standoff")
        if mc.get("strip_px"):
            s2 = geo.mm(mc["strip_px"])
            log(f"strip re-measured at standoff: {fmt(s2)} (start {fmt(sxy)}, diff {math.hypot(s2[0]-sxy[0], s2[1]-sxy[1]):.1f} mm)")
        if a.until == "check":
            raise StopIteration

        # --- advance at pre height to over the handle
        phase = "advance"
        zc = Z_PRE + R.ff[2]   # constant commanded z from here on (settled at the standoff with a downward move)
        trend = [(got[0], *mc["d_ov_minus_enc_mm"])] if mc.get("d_ov_minus_enc_mm") else []
        L = math.hypot(T[0] - S[0], T[1] - S[1])
        # slow final advance: 10 mm steps until the last 30 mm, then <= 5 mm steps; strip far-end watch each step
        dists = []
        dd = 0.0
        while dd < L - 1e-6:
            dd = min(L, dd + (10.0 if L - dd > 30.0 else 5.0))
            dists.append(dd)
        far_ref = [strip_far_end(im, geo, sxy) for im in ov.frames(3)]
        far_ref = [e for e in far_ref if e]
        far_ref = np.median(np.array(far_ref), 0).tolist() if far_ref else None
        log(f"advance: {len(dists)} steps {[round(v) for v in dists]}; strip far-end ref {None if far_ref is None else fmt(far_ref)}")
        res["far_ref"] = far_ref
        for k, dd in enumerate(dists, 1):
            f = dd / L
            p = [S[0] + f * (T[0] - S[0]), S[1] + f * (T[1] - S[1]), Z_PRE]
            got, zc = go_flat(R, p, zc, Z_PRE - 2.0, speed=6 if L - dd < 30.0 else 10, tries=2, tol_xy=2.0)
            mk = ov_measure(ov, geo, f"2{k}_adv", tool=got, target=T, strip_ref=m0["strip_px"])
            if far_ref is not None:
                fe = [e for e in (strip_far_end(im, geo, sxy) for im in ov.frames(3)) if e]
                if fe:
                    fe = np.median(np.array(fe), 0).tolist()
                    mv = math.hypot(fe[0] - far_ref[0], fe[1] - far_ref[1])
                    log(f"     strip far-end {fmt(fe)} moved {mv:.1f} mm (limit {a.strip_move_mm})")
                    if mv > a.strip_move_mm:
                        raise Abort(f"strip moved {mv:.1f} mm during the advance: cup pushed, backing out")
                else:
                    log("     strip far-end not visible")
            if mk.get("d_ov_minus_enc_mm"):
                trend.append((got[0], *mk["d_ov_minus_enc_mm"]))
            check_health(f"adv{k}")
        # converge XY over the handle (encoder), with overview discrepancy as a clipped correction
        d = mk.get("d_ov_minus_enc_mm") or [0.0, 0.0]
        corr = [max(-a.ov_corr, min(a.ov_corr, -v)) for v in d]
        log(f"overview-encoder discrepancy {fmt(d)} -> encoder target correction {fmt(corr)}")
        Tp = [T[0] + corr[0], T[1] + corr[1], Z_PRE]
        got, zc = go_flat(R, Tp, zc, Z_PRE - 2.0, speed=8, tries=3, tol_xy=1.0)
        mp = ov_measure(ov, geo, "30_pre", tool=got, target=T, strip_ref=m0["strip_px"])
        cw = cup_width(wrist("30_pre"))
        res["pre_cup_w"] = cw
        log(f"WRIST gate: cup width {cw} px vs hold {HOLD_CUP_W} (ratio {None if cw is None else round(cw / HOLD_CUP_W, 3)})")
        res["pre_measured"], res["pre_ov"], res["ff_pre"] = got, mp, list(R.ff)
        log(f"PRE gate: marker->target {mp.get('marker_to_target_mm')} mm, encoder->target "
            f"{math.hypot(got[0]-T[0], got[1]-T[1]):.1f} mm, z {got[2]:.1f}")
        if a.probe:
            for zp in [float(v) for v in a.probe.split(",")]:
                cmd = [got[0] + R.ff[0], got[1] + R.ff[1], zp + R.ff[2]]
                gz = move_pose(cmd, speed=6)
                im = wrist(f"35_probe_z{zp:.0f}")
                ov_measure(ov, geo, f"35_probe_z{zp:.0f}", tool=gz, target=T)
                log(f"PROBE z target {zp} measured {fmt(gz)} cup_w {cup_width(im)} handle {handle_pos(im)}")
                check_health("probe")
            raise StopIteration
        if a.until == "pre":
            raise StopIteration
        # the homography was fit at x 262-300; beyond that the overview-encoder discrepancy grows linearly with x
        # (extrapolation). Fit that trend on the advance path and gate the RESIDUAL (sudden deviations).
        resid = None
        if mp.get("d_ov_minus_enc_mm") and len(trend) >= 4:
            tr = np.array(trend)
            px_, py_ = np.polyfit(tr[:, 0], tr[:, 1], 1), np.polyfit(tr[:, 0], tr[:, 2], 1)
            bias = [float(np.polyval(px_, got[0])), float(np.polyval(py_, got[0]))]
            om = mp["orange_mm"]
            resid = math.hypot(om[0] - bias[0] - T[0], om[1] - bias[1] - T[1])
            res["ov_bias_at_pre"], res["ov_trend_slope"] = bias, [float(px_[0]), float(py_[0])]
            log(f"overview extrapolation bias at pre {fmt(bias)} (slope {px_[0]:+.3f},{py_[0]:+.3f} mm/mm) -> "
                f"bias-corrected marker->target {resid:.1f} mm")
        res["pre_gate_resid_mm"] = resid
        marker_missing = mp.get("orange_px") is None
        res["marker_missing_at_pre"] = marker_missing
        if marker_missing:
            if math.hypot(got[0] - T[0], got[1] - T[1]) > a.gate_mm:
                raise Abort("pre gate (encoder-only, marker missing): encoder not at the target")
            log("WARNING: overview marker not visible at pre: ENCODER-ONLY gate (wrist gates stay strict)")
        elif mp.get("marker_to_target_mm") is None or mp["marker_to_target_mm"] > 8.0 or resid is None or resid > a.gate_mm:
            raise Abort("pre gate: overview marker not over the target")
        if cw is None or cw < a.cup_w_min * HOLD_CUP_W:
            raise Abort("wrist gate: cup too far (gripper short of the handle)")

        # --- close at the pre height: wrist-view centring gate (handle within the central band of the finger gap)
        phase = "lower"
        band, zstep = OBJ["wrist_centre_band"], OBJ["wrist_z_step_mm"]
        cmd = [Tp[0] + R.ff[0], Tp[1] + R.ff[1], zc]
        hp = handle_pos(wrist("38_centre_0"))
        band = [max(band[0], a.frac_min), band[1]]
        ur_t = radial(T)
        left = [-ur_t[1], ur_t[0]]          # gripper's LEFT (right = (uy, -ux)); pour3: +5 mm right -> frac 0.23 -> 0.18
        lat_sign, prev_frac = 1.0, None
        for k in range(6):
            log(f"WRIST centre check {k}: z {got[2]:.1f} handle {hp}")
            if hp is not None and band[0] <= hp["frac"] <= band[1]:
                break
            if hp is None:
                raise Abort("wrist: handle not visible between the fingers")
            if hp["frac"] < band[0]:
                # handle near the fixed finger: re-centre LATERALLY (no z change), learn the sign from the first step
                if prev_frac is not None and hp["frac"] < prev_frac - 0.01:
                    if lat_sign < 0:
                        raise Abort("lateral re-centre: frac decreasing in both directions")
                    lat_sign = -1.0
                    log("  lateral step made frac WORSE: reversing direction")
                step = a.lat_step * lat_sign * (2.0 if (lat_sign < 0 and prev_frac is not None and k > 0 and hp["frac"] < prev_frac) else 1.0)
                prev_frac = hp["frac"]
                cmd = [cmd[0] + step * left[0], cmd[1] + step * left[1], cmd[2]]
                log(f"  frac {hp['frac']:.2f} < {band[0]}: lateral {step:+.1f} mm toward gripper-left -> cmd {fmt(cmd)}")
                got = move_pose(cmd, speed=4)
                check_health("recentre")
                if far_ref is not None:
                    fe = [e for e in (strip_far_end(im, geo, sxy) for im in ov.frames(3)) if e]
                    if fe:
                        fe = np.median(np.array(fe), 0).tolist()
                        mv = math.hypot(fe[0] - far_ref[0], fe[1] - far_ref[1])
                        log(f"     strip far-end moved {mv:.1f} mm")
                        if mv > a.strip_move_mm:
                            raise Abort(f"strip moved {mv:.1f} mm during the re-centre: backing out")
                hp = handle_pos(wrist(f"38_centre_{k + 1}"))
                continue
            dz = zstep   # handle near the moving finger -> raise the gripper
            cmd = [cmd[0], cmd[1], cmd[2] + dz]
            got = move_pose(cmd, speed=5)
            check_health("centre")
            hp = handle_pos(wrist(f"38_centre_{k + 1}"))
        else:
            hp = hp
        if hp is None or not band[0] <= hp["frac"] <= band[1]:
            res["result"] = "ABORT_WRIST"
            raise Abort(f"wrist centring gate failed: {hp}")
        grasp_cmd = cmd
        mg = ov_measure(ov, geo, "40_grasp", tool=got, target=T, strip_ref=m0["strip_px"])
        res["grasp_cup_w"] = cup_width(wrist("40_grasp_open"))
        gate_xy = None
        if mg.get("orange_mm") and mp.get("orange_mm"):
            gate_xy = math.hypot(mg["orange_mm"][0] - mp["orange_mm"][0], mg["orange_mm"][1] - mp["orange_mm"][1])
        enc_xy = math.hypot(got[0] - T[0], got[1] - T[1])
        res.update(grasp_measured=got, grasp_cmd=grasp_cmd, grasp_ov=mg,
                   gate={"marker_drift_pre_to_grasp_mm": gate_xy, "encoder_to_target_mm": enc_xy,
                         "wrist_handle_frac": hp["frac"], "pre_resid_mm": res.get("pre_gate_resid_mm")})
        log(f"GATE: drift {gate_xy} mm, encoder->target {enc_xy:.1f} mm, z {got[2]:.1f}, handle frac {hp['frac']:.2f}")
        if gate_xy is None and res.get("marker_missing_at_pre") and enc_xy <= a.gate_mm:
            log("WARNING: marker missing: drift gate skipped (encoder-only)")
        elif gate_xy is None or gate_xy > OBJ["gate_drift_mm"] or enc_xy > a.gate_mm:
            res["result"] = "ABORT_GATE"
            raise Abort("pre-close gate failed: not closing")
        r0 = raw_state()
        z_before, eff_before = got[2], r0.get("measured_joint_efforts")

        # --- close
        phase = "close"
        g = gripper(0.0)
        time.sleep(0.5)
        st1 = state(); r1 = raw_state()
        o1 = st1["gripper_opening"]
        z_after = st1["tool"]["position_mm"][2]
        res["close"] = {"kind": g.get("kind"), "gripper": g, "opening": o1, "z_before": z_before, "z_after": z_after,
                        "efforts_before": eff_before, "efforts_after": r1.get("measured_joint_efforts")}
        log(f"CLOSE: kind {g.get('kind')} opening {o1:.3f} z {z_before:.1f} -> {z_after:.1f} "
            f"efforts {eff_before} -> {r1.get('measured_joint_efforts')}")
        if z_before - z_after > OBJ["max_z_drop_on_close_mm"]:
            log("WARNING: z dropped > 5 mm on closing")
        w1 = wrist("50_closed")
        if g.get("kind") != "stopped_short" or o1 < 0.02:
            res["result"] = "FAIL_EMPTY_CLOSE"
            log(f"close kind={g.get('kind')} opening {o1:.3f}: nothing held")
            raise Abort("close did not stop on the handle")

        # --- lift 20 mm (single command, no convergence under load)
        phase = "lift"
        lift_cmd = [grasp_cmd[0], grasp_cmd[1], grasp_cmd[2] + OBJ["lift_mm"]]
        gl = move_pose(lift_cmd, speed=6, approach_at=T)
        time.sleep(1.0)
        rl = check_health("lifted")
        o2 = state()["gripper_opening"]
        w2 = wrist("60_lifted")
        ml = ov_measure(ov, geo, "60_lifted", tool=gl, target=T, strip_ref=m0["strip_px"])
        sim = wrist_similarity(w1, w2)
        drop = o1 - o2
        res["lift_opening_drop"] = drop
        if drop > a.max_open_drop:
            log(f"LIFT: opening dropped {drop:.4f} (> {a.max_open_drop}): handle slipping -> lower back and release")
            phase = "putback"
            move_pose(grasp_cmd, speed=4, approach_at=T)
            gripper(OBJ["gripper_open"])
            time.sleep(0.5)
            res["result"] = "ABORT_SLIP_PUTBACK"
            raise Abort("grip slipping after the lift: put back and released")
        ok = o2 > 0.02 and (gl[2] - got[2]) > 0.5 * OBJ["lift_mm"]
        res["lift"] = {"measured": gl, "dz": gl[2] - got[2], "opening": o2, "wrist_ncc": sim,
                       "efforts": rl.get("measured_joint_efforts")}
        res["result"] = "SUCCESS?" if ok else "FAIL_LIFT"
        log(f"LIFT: dz {gl[2]-got[2]:.1f} opening {o2:.3f} wrist NCC {sim} efforts {rl.get('measured_joint_efforts')} -> {res['result']}")

        held_cmd, held_meas = lift_cmd, gl
        if a.pour_at and res["result"] == "SUCCESS?":
            phase = "pour"
            px, py, pz = [float(v) for v in a.pour_at.split(",")]
            hi = [grasp_cmd[0], grasp_cmd[1], pz]
            log("== POUR: raise")
            g = move_pose(hi, speed=6)
            r_ = 0.5 * (math.hypot(hi[0] - PAN_AXIS[0], hi[1] - PAN_AXIS[1]) + math.hypot(px - PAN_AXIS[0], py - PAN_AXIS[1]))
            a1, a2 = math.atan2(hi[1] - PAN_AXIS[1], hi[0] - PAN_AXIS[0]), math.atan2(py - PAN_AXIS[1], px - PAN_AXIS[0])
            mid = [PAN_AXIS[0] + r_ * math.cos(0.5 * (a1 + a2)), PAN_AXIS[1] + r_ * math.sin(0.5 * (a1 + a2))]
            for wp in (mid, [px, py]):
                g = move_pose([wp[0], wp[1], pz], speed=8)
                check_health("pour-carry")
                o = state()["gripper_opening"]
                log(f"  carry {fmt(wp)} measured {fmt(g)} opening {o:.3f}")
                if o < 0.02:
                    raise Abort("cup slipped during carry")
            res["pour_over"] = g
            ov_measure(ov, geo, "70_over_cup", tool=g)
            wrist("70_over_cup")
            yaws = [float(v) for v in a.pour_yaws.split(",")]
            for y in yaws:
                log(f"  tilt: jaw yaw {y}")
                g = move_pose([px, py, pz], speed=a.pour_speed, yaw=y)
                check_health("pour-tilt")
            ov_measure(ov, geo, "71_poured", tool=g)
            wrist("71_poured")
            time.sleep(a.pour_hold)
            for y in list(reversed(yaws[:-1])) + [YAW]:
                log(f"  untilt: jaw yaw {y}")
                g = move_pose([px, py, pz], speed=a.pour_speed, yaw=y)
                check_health("pour-untilt")
            o = state()["gripper_opening"]
            log(f"POUR done; opening {o:.3f}")
            if o < 0.02:
                raise Abort("cup lost after pour")
            for wp in (mid, hi[:2]):
                g = move_pose([wp[0], wp[1], pz], speed=8)
                check_health("pour-return")
            held_cmd, held_meas = hi, g
            res["result"] = "POURED"
            if not a.place_to:
                a.place_to = f"{grasp_cmd[0]},{grasp_cmd[1]}"
        if a.place_to and res["result"] in ("SUCCESS?", "POURED"):
            phase = "place"
            dxy = [float(v) for v in a.place_to.split(",")]
            place_on_surface(ov, geo, held_cmd, held_meas, dxy, OBJ, res)
            res["result"] = "PLACED"
            # return to the standoff at carry height, then let the RETREAT block finish
            move_pose([S[0], S[1], OBJ["place"]["carry_z_min"] + R.ff[2]], speed=10)
            raise StopIteration
        # --- put back (default: same commanded grasp pose = tested behaviour)
        phase = "putback"
        place(lift_cmd, [grasp_cmd[0], grasp_cmd[1]], grasp_cmd[2] + 1.0, OBJ)
    except StopIteration:
        pass
    except Abort as e:
        res.setdefault("result", f"ABORT@{phase}")
        res["abort"] = str(e)
        log(f"ABORT at {phase}: {e}")
        if phase in ("lift", "place", "pour"):
            log(f"arm left HOLDING (abort during {phase})")
            S = None
        elif phase in ("lower", "close", "advance") and S is not None:
            try:
                r = raw_state()
                if not r.get("fault"):
                    cur = state()["tool"]["position_mm"]
                    if phase == "close":
                        gripper(0.5)
                    move_pose([cur[0], cur[1], cur[2] + 8.0 + R.ff[2]], speed=6, approach_at=T)
            except Abort as e2:
                log(f"raise failed: {e2}"); S = None
    finally:
        try:
            if S is not None and phase not in ("init", "target", "standoff"):
                log("== RETREAT")
                R.go([S[0], S[1], Z_PRE + 2], speed=8, approach_at=T, tries=2, tol_xy=3, tol_z=(-3, 3))
                R.go([S[0], S[1], Z_STANDOFF], speed=10, approach_at=T, tries=1)
                if a.upright:
                    move_pose([S[0], S[1], Z_STANDOFF + R.ff[2]], speed=15, yaw=0.0, approach_at=T)
                if ov:
                    res["after_ov"] = ov_measure(ov, geo, "80_after", strip_ref=res.get("strip_px"))
                    if res["after_ov"].get("strip_px"):
                        s3 = geo.mm(res["after_ov"]["strip_px"])
                        res["strip_after_mm"] = s3
                        log(f"strip after: {fmt(s3)} (moved {math.hypot(s3[0]-res['strip_mm'][0], s3[1]-res['strip_mm'][1]):.1f} mm)")
        except Abort as e:
            log(f"retreat aborted: {e}")
        finally:
            if ov:
                ov.close()
            (OUT / "result.json").write_text(json.dumps(res, indent=1, default=str))
            log(f"RESULT {res.get('result')}  files: {OUT}")


if __name__ == "__main__":
    main()
