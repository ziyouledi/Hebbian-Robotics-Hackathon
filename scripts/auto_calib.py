"""One-command overview-camera calibration (tool XY -> overview px homography) + camera-moved check.

  --check : one overview frame vs the reference frame saved at the last calibration (ORB + RANSAC similarity,
            static scene only: the arm region is masked). Prints the shift in px; exit 1 if > check_max_shift_px.
  --run   : preview + visit the fixed pose set in configs/calib_poses.json (12 deg/s), detect the fixed-jaw pink
            sticker per pose, fit the homography, validate on held-out poses (<= 3 mm), measure parallax kz at
            two extra heights, then save motions/ovcal/homography_<ts>.json + ref_<ts>.jpg and update the pointer
            motions/ovcal/current.json (read by the grasp scripts). Validation failure keeps the old pointer.
  --auto  : --check, then --run only if the camera moved.

Run (cwd = repo root):
  set -a; source .livekit.env; set +a
  uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
      python -I scripts/auto_calib.py --run 2>/tmp/rua-agent/ovcal/lk_stderr.log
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

ROOT = Path(__file__).resolve().parents[1]
RUA = Path.home() / "tools/rua-0.1.11"
POINTER = ROOT / "motions/ovcal/current.json"
CFG = json.loads((ROOT / "configs/calib_poses.json").read_text())
RIG = json.loads((ROOT / "configs/rig.json").read_text())
PAN = RIG["pan_axis_mm"]
TMP = Path("/tmp/rua-agent/ovcal")
TMP.mkdir(parents=True, exist_ok=True)


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def H(*a):
    log("$ hebbian-rua " + " ".join(a))
    p = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", *a], cwd=RUA, capture_output=True, text=True)
    try:
        return json.loads(p.stdout)
    except Exception:  # noqa: BLE001
        return {"error": (p.stderr or p.stdout)[:300]}


class Overview:
    """Persistent LiveKit subscriber to the overview phone (disconnects on close())."""

    def __init__(self):
        from livekit import api, rtc
        self.rtc, self.api = rtc, api
        self.im, self.t = None, 0.0
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()
        if not self.ready.wait(30):
            raise SystemExit("overview: no frame within 30 s")

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._connect())
        self.loop.run_forever()

    async def _connect(self):
        rtc, api = self.rtc, self.api
        tok = (api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
               .with_identity(f"cc-autocal-{int(time.time())}")
               .with_grants(api.VideoGrants(room_join=True, room=RIG["room"], can_publish=False, can_subscribe=True)).to_jwt())
        self.room = rtc.Room()

        @self.room.on("track_subscribed")
        def on_track(track, pub, part):
            if part.identity != RIG["overview_participant"] or track.kind != rtc.TrackKind.KIND_VIDEO:
                return

            async def pump():
                async for ev in rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA):
                    f = ev.frame
                    a = np.frombuffer(f.data, np.uint8).reshape(f.height, f.width, 4)
                    self.im, self.t = cv2.cvtColor(a, cv2.COLOR_RGBA2BGR), time.time()
                    self.ready.set()
            asyncio.ensure_future(pump())
        await self.room.connect(os.environ["LIVEKIT_URL"], tok)

    def frames(self, n=3, settle=1.0):
        t0, out = time.time() + settle, []
        while len(out) < n:
            if time.time() - t0 > 8:
                raise SystemExit("overview: stale frames")
            if self.t > t0 and (not out or self.t > out[-1][0] + 0.15):
                out.append((self.t, self.im.copy()))
            time.sleep(0.05)
        return [im for _, im in out]

    def close(self):
        fut = asyncio.run_coroutine_threadsafe(self.room.disconnect(), self.loop)
        try:
            fut.result(10)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
        log("overview disconnected")


# ------------------------------------------------------------------ camera-moved check
def static_mask(im):
    """Mask out the arm (white/servo region bottom-right) and the image border; keep static scene."""
    h, w = im.shape[:2]
    m = np.full((h, w), 255, np.uint8)
    m[int(0.35 * h):, int(0.55 * w):] = 0       # robot base + arm (bottom right in the near-top-down view)
    m[:8], m[-8:], m[:, :8], m[:, -8:] = 0, 0, 0, 0
    return m


def camera_shift(ref, im):
    """Median displacement (px) of static ORB features between the reference frame and now (RANSAC similarity)."""
    g0, g1 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(3000)
    k0, d0 = orb.detectAndCompute(g0, static_mask(ref))
    k1, d1 = orb.detectAndCompute(g1, static_mask(im))
    if d0 is None or d1 is None:
        return None, 0
    ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d0, d1)
    if len(ms) < 20:
        return None, len(ms)
    p0 = np.float32([k0[m.queryIdx].pt for m in ms])
    p1 = np.float32([k1[m.trainIdx].pt for m in ms])
    A, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if A is None:
        return None, len(ms)
    h, w = g0.shape
    pts = np.float32([[0, 0], [w, 0], [0, h], [w, h], [w / 2, h / 2]])
    moved = pts @ A[:, :2].T + A[:, 2] - pts
    return float(np.max(np.linalg.norm(moved, axis=1))), int(inl.sum())


def do_check(ov=None) -> int:
    if not POINTER.exists():
        log("CHECK: no calibration pointer (motions/ovcal/current.json): camera state unknown -> treat as MOVED")
        return 1
    cur = json.loads(POINTER.read_text())
    ref = cv2.imread(str(ROOT / cur["reference_frame"]))
    own = ov is None
    ov = ov or Overview()
    try:
        im = ov.frames(1)[0]
    finally:
        if own:
            ov.close()
    cv2.imwrite(str(TMP / "check_now.jpg"), im)
    s, n = camera_shift(ref, im)
    lim = CFG["check_max_shift_px"]
    if s is None:
        log(f"CHECK: could not match the reference frame ({n} matches) -> treat as MOVED")
        return 1
    log(f"CHECK: camera shift {s:.1f} px ({n} inliers) vs reference {cur['reference_frame']} (limit {lim}) -> "
        f"{'MOVED' if s > lim else 'OK'}")
    return 1 if s > lim else 0


# ------------------------------------------------------------------ calibration run
def marker_px(im):
    mk = CFG["marker"]
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(mk["hsv_lo"]), np.array(mk["hsv_hi"]))
    if mk.get("exclude_largest"):            # the pink plate
        n, l, s, c = cv2.connectedComponentsWithStats(m)
        if n > 1:
            big = 1 + int(np.argmax(s[1:, 4]))
            if s[big, 4] > mk["max_area"]:
                m = cv2.bitwise_and(m, cv2.bitwise_not(cv2.dilate(((l == big) * 255).astype(np.uint8), np.ones((mk.get("exclude_dilate_px", 31),) * 2, np.uint8))))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, l, s, c = cv2.connectedComponentsWithStats(m)
    cs = [i for i in range(1, n) if mk["min_area"] <= s[i, 4] <= mk["max_area"]]
    return sorted([[float(c[i][0]), float(c[i][1]), int(s[i, 4])] for i in cs], key=lambda q: -q[2])


def pick_moving(cands_per_pose):
    """Drop candidates that sit at the same px in >= 3 poses (static pink things); keep the largest remaining."""
    allc = [q for cs in cands_per_pose for q in (cs or [])]
    def static(q):
        return sum(1 for cs in cands_per_pose if any(math.hypot(q[0] - r[0], q[1] - r[1]) < 6 for r in (cs or []))) >= 3
    return [next((q for q in (cs or []) if not static(q)), None) for cs in cands_per_pose]


def radial(x, y):
    dx, dy = x - PAN[0], y - PAN[1]
    n = math.hypot(dx, dy)
    return dx / n, dy / n


def pose_args(x, y, z):
    ux, uy = radial(x, y)
    return ["--position-mm", f"{x:.1f},{y:.1f},{z:.1f}", "--approach", f"{ux:.4f},{uy:.4f},0",
            "--jaw-yaw-degrees", f"{CFG['jaw_yaw_deg']:g}"]


def preview_ok(x, y, z):
    d = H("preview-pose", "arm", *pose_args(x, y, z))
    try:
        e = d["outcome"]["pose"]["position_error_mm"]
    except Exception:  # noqa: BLE001
        return False, None
    return e <= CFG["max_preview_err_mm"], e


def move(x, y, z):
    d = H("move-pose", "arm", *pose_args(x, y, z), "--speed-degrees-per-second", str(CFG["speed_deg_s"]),
          "--expected-revision", "arm=0")
    c = d.get("completion", {}) or {}
    got = (d.get("achieved") or {}).get("position_mm")
    log(f"  -> {c.get('outcome')} measured {got}")
    if c.get("outcome") != "completed" or got is None or c.get("stopped_short"):
        raise SystemExit(f"move failed: {d.get('error') or c}")
    return got


def state():
    d = H("state")
    a = d["arms"][0]
    if a.get("interlocks") or a.get("mode") != "holding":
        raise SystemExit(f"arm not holding / interlocks: {a.get('mode')} {a.get('interlocks')}")
    return a


def sample(ov, tag):
    ims = ov.frames(3)
    cv2.imwrite(str(TMP / f"autocal_{tag}.jpg"), ims[-1])
    return marker_px(ims[-1]), ims[-1]      # all candidate blobs; resolved with pick_moving() after the run


def do_run(ov) -> int:
    ts = time.strftime("%Y%m%d_%H%M%S")
    Z, TZ = CFG["z_mm"], CFG["transit_z_mm"]
    allp = [("fit", p) for p in CFG["fit_xy_mm"]] + [("hold", p) for p in CFG["holdout_xy_mm"]]
    log(f"previewing {len(allp)} poses at z {Z}, yaw {CFG['jaw_yaw_deg']}")
    for kind, (x, y) in allp:
        ok, e = preview_ok(x, y, Z)
        log(f"  preview {kind} ({x}, {y}, {Z}): err {e} -> {'OK' if ok else 'UNREACHABLE'}")
        if not ok:
            raise SystemExit("a calibration pose is unreachable: fix configs/calib_poses.json")
    st = state()
    cur = st["tool"]["position_mm"]
    log(f"start {cur}; transit up to z {TZ}")
    move(cur[0], cur[1], max(TZ, cur[2]))
    g = H("gripper", "arm", f"{CFG['gripper']:g}", "--expected-revision", "arm=0")
    log(f"  gripper -> {(g.get('completion') or {}).get('outcome')}")
    rows = []
    try:
        for kind, (x, y) in allp:
            move(x, y, TZ)               # over the pose at transit height, then straight down
            got = move(x, y, Z)
            px, _ = sample(ov, f"{ts}_{kind}_{x}_{y}")
            log(f"  {kind} ({x}, {y}) measured {got} marker {px}")
            rows.append({"kind": kind, "tool": got, "px": px})
        # parallax at the held-out XY: marker px shift per mm of tool z
        hx, hy = CFG["holdout_xy_mm"][0]
        kz_rows = [r for r in rows if r["kind"] == "hold"][:1]
        for zz in CFG["kz_heights_mm"]:
            got = move(hx, hy, zz)
            px, _ = sample(ov, f"{ts}_kz_{zz:.0f}")
            log(f"  kz z {zz} measured {got} marker {px}")
            kz_rows.append({"kind": "kz", "tool": got, "px": px})
        move(hx, hy, TZ)
    finally:
        H("gripper", "arm", "0.5", "--expected-revision", "arm=0")
    allrows = rows + kz_rows[1:] if kz_rows else rows
    picked = pick_moving([r["px"] for r in allrows])
    for r, q in zip(allrows, picked):
        r["cands"], r["px"] = r["px"], q
        log(f"  marker {r.get('kind', 'kz')} tool {r['tool']} -> {q}")
    fit = [r for r in rows if r["kind"] == "fit" and r["px"]]
    hold = [r for r in rows if r["kind"] == "hold" and r["px"]]
    json.dump(rows, open(TMP / f"autocal_rows_{ts}.json", "w"), indent=1)
    if len(fit) < 4 or not hold:
        log(f"FAIL: marker seen at {len(fit)} fit / {len(hold)} held-out poses; pointer unchanged")
        return 2
    src = np.array([r["tool"][:2] for r in fit], np.float64)
    dst = np.array([r["px"][:2] for r in fit], np.float64)
    Hm, _ = cv2.findHomography(src, dst, 0)
    Hi = np.linalg.inv(Hm)
    fit_err = np.linalg.norm(cv2.perspectiveTransform(dst[None], Hi)[0] - src, axis=1)
    hres = [float(np.linalg.norm(cv2.perspectiveTransform(np.array([[r["px"][:2]]], np.float64), Hi)[0, 0] - np.array(r["tool"][:2])))
            for r in hold]
    log(f"fit back-projection mm {np.round(fit_err, 1).tolist()}; HELD-OUT residual mm {[round(v, 1) for v in hres]}")
    kz = None
    kz_rows = [r for r in kz_rows if r["px"]]
    if len(kz_rows) >= 2:
        zs = np.array([r["tool"][2] for r in kz_rows])
        us = np.array([r["px"][0] for r in kz_rows]) - np.array([cv2.perspectiveTransform(np.array([[r["tool"][:2]]], np.float64), Hm)[0, 0][0] for r in kz_rows])
        vs = np.array([r["px"][1] for r in kz_rows]) - np.array([cv2.perspectiveTransform(np.array([[r["tool"][:2]]], np.float64), Hm)[0, 0][1] for r in kz_rows])
        kz = [float(np.polyfit(zs, us, 1)[0]), float(np.polyfit(zs, vs, 1)[0])]
        log(f"parallax kz {np.round(kz, 3).tolist()} px/mm from z {np.round(zs, 1).tolist()}")
    zp = float(np.mean([r["tool"][2] for r in fit]))
    out = {"H_tool_to_px": Hm.tolist(), "marker": "pink_fixed_jaw", "yaw": CFG["jaw_yaw_deg"], "gripper": CFG["gripper"],
           "z_plane_mm": zp, "fit_backproj_mm": fit_err.tolist(), "holdout_residual_mm": hres,
           "parallax_kz_px_per_mm": kz, "created": ts, "rows": rows}
    hp = ROOT / f"motions/ovcal/homography_{ts}.json"
    hp.write_text(json.dumps(out, indent=1))
    if max(hres) > CFG["max_holdout_residual_mm"]:
        log(f"FAIL: held-out residual {max(hres):.1f} mm > {CFG['max_holdout_residual_mm']}; saved {hp.name} but pointer unchanged")
        return 3
    ref = ov.frames(1)[0]
    rp = ROOT / f"motions/ovcal/ref_{ts}.jpg"
    cv2.imwrite(str(rp), ref, [cv2.IMWRITE_JPEG_QUALITY, 85])
    ptr = {"homography": str(hp.relative_to(ROOT)), "reference_frame": str(rp.relative_to(ROOT)), "z_plane_mm": zp,
           "parallax_kz_px_per_mm": kz or RIG["parallax_kz_px_per_mm"], "blob_roi": CFG["blob_roi"],
           "holdout_residual_mm": max(hres), "created": ts}
    POINTER.write_text(json.dumps(ptr, indent=1))
    log(f"OK: pointer {POINTER.relative_to(ROOT)} -> {hp.name}, ref {rp.name}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--auto", action="store_true")
    a = ap.parse_args()
    ov = Overview()
    try:
        if a.check:
            rc = do_check(ov)
        elif a.run:
            rc = do_run(ov)
        else:
            rc = do_check(ov)
            if rc:
                log("camera moved -> recalibrating")
                rc = do_run(ov)
    finally:
        ov.close()
    sys.exit(rc)


if __name__ == "__main__":
    main()
