"""Closed-loop grasp of the cup HANDLE (green sticker) with the real SO-101 wrist camera.

Phases (each logs every hebbian-rua command and saves annotated frames to /tmp/rua-agent/grasp/):
  1 SEARCH  go to the look pose (horizontal, camera upright) and sweep shoulder_pan until the sticker is seen
  2 COARSE  ("big line") turn the base to bring the sticker to the image centre column
  3 FINE    servo y/z on the sticker; advance along the approach; parallax depth estimate stops the approach
  4 GRASP   rotate wrist_roll 90 deg, final advance, close, verify contact
  5 VERIFY  lift 30 mm, check the sticker came with the gripper; then put the cup back and back off

  .venv/bin/python scripts/grasp_green.py --until search      # stop after phase 1 (or coarse / fine / grasp)
  .venv/bin/python scripts/grasp_green.py                     # everything
Safety: 10-15 deg/s, <=15 mm per correction, fixed safety box, stops if any move is not completed.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

RUA = Path.home() / "tools/rua-0.1.11"
OUT = Path("/tmp/rua-agent/grasp")
TARGET_U, TARGET_V = 660.0, 420.0
SPEED = 15
PAN_AXIS = (38.8, 0.0)
LIMITS = {"x": (240.0, 420.0), "y": (-150.0, 170.0), "z": (85.0, 230.0)}
STEP_MAX = 15.0
ROLL_RANGE = (-165.0, 171.0)
PHASES = ["search", "coarse", "fine", "grasp", "all"]


def log(msg: str) -> None:
    print(msg, flush=True)


def H(*args: str, check: bool = True) -> dict:
    log("$ hebbian-rua " + " ".join(args))
    p = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", *args],
                       cwd=RUA, capture_output=True, text=True)
    out = p.stdout.strip() or p.stderr.strip()
    try:
        d = json.loads(out)
    except json.JSONDecodeError:
        d = {"raw": out}
    d["_exit"] = p.returncode
    if check and p.returncode != 0:
        sys.exit(f"  FAILED exit={p.returncode}: {out[:400]}")
    return d


def arm_state() -> dict:
    p = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", "state"],
                       cwd=RUA, capture_output=True, text=True, check=True)
    return json.loads(p.stdout)["arms"][0]


def orient(p, yaw: float = 0.0) -> list[str]:
    dx, dy = p[0] - PAN_AXIS[0], p[1] - PAN_AXIS[1]
    n = math.hypot(dx, dy)
    return ["--approach", f"{dx / n:.4f},{dy / n:.4f},0", "--jaw-yaw-degrees", f"{yaw:g}"]


def radial(p) -> tuple[float, float]:
    dx, dy = p[0] - PAN_AXIS[0], p[1] - PAN_AXIS[1]
    n = math.hypot(dx, dy)
    return dx / n, dy / n


def detect(tag: str, rotated: bool = False):
    path = OUT / f"{tag}.jpg"
    H("camera", "snapshot", "wrist", "--out", str(path))
    im = cv2.imread(str(path))
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array((40, 40, 60)), np.array((86, 255, 255)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    cands = [i for i in range(1, n) if st[i, 4] >= 1500]
    det = None
    if cands:
        i = max(cands, key=lambda k: st[k, 4])
        det = {"u": float(cen[i][0]), "v": float(cen[i][1]), "area": int(st[i, 4])}
        cv2.rectangle(im, (int(st[i, 0]), int(st[i, 1])),
                      (int(st[i, 0] + st[i, 2]), int(st[i, 1] + st[i, 3])), (0, 0, 255), 3)
    cv2.drawMarker(im, (int(TARGET_U), int(TARGET_V)), (255, 0, 0), cv2.MARKER_CROSS, 40, 3)
    cv2.imwrite(str(path), cv2.resize(im, (640, 360)))
    log(f"  sticker: {None if det is None else {k: round(v) for k, v in det.items()}}")
    return det


def check_box(p) -> None:
    for k, ax in enumerate("xyz"):
        lo, hi = LIMITS[ax]
        if not lo <= p[k] <= hi:
            sys.exit(f"  REFUSED: {ax}={p[k]:.0f} outside safety box {LIMITS[ax]}")


def move_pose(p, rev, yaw=0.0, speed=SPEED):
    check_box(p)
    d = H("move-pose", "arm", "--position-mm", ",".join(f"{v:.1f}" for v in p), *orient(p, yaw),
          "--speed-degrees-per-second", str(speed), "--expected-revision", f"arm={rev}", check=False)
    c = d.get("completion", {})
    got = d.get("achieved", {}).get("position_mm", p)
    log(f"  -> {c.get('outcome')} at {got}{' (limited)' if d.get('pose_limited') else ''}")
    if c.get("outcome") != "completed":
        sys.exit(f"  move not completed ({c.get('detail')}); stopping, arm holds")
    time.sleep(0.4)
    return list(got)


def move_joints(j, rev, speed=SPEED):
    d = H("move-joints", "arm", "--joints-degrees", ",".join(f"{v:.2f}" for v in j),
          "--speed-degrees-per-second", str(speed), "--expected-revision", f"arm={rev}", check=False)
    c = d.get("completion", {})
    got = d.get("achieved", {})
    log(f"  -> {c.get('outcome')} joints {got.get('joints_degrees')} pos {got.get('position_mm')}")
    if c.get("outcome") != "completed":
        sys.exit(f"  move not completed ({c.get('detail')}); stopping, arm holds")
    time.sleep(0.4)
    return list(got.get("joints_degrees", j)), list(got.get("position_mm", []))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--look", default="300,30,170", help="look pose x,y,z mm (horizontal, camera upright)")
    ap.add_argument("--until", choices=PHASES, default="all")
    ap.add_argument("--grasp-depth-mm", type=float, default=110.0,
                    help="camera-to-sticker distance at which the handle is between the jaws")
    ap.add_argument("--grasp-roll-deg", type=float, default=90.0)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    st = arm_state()
    if st["mode"] != "holding":
        sys.exit(f"arm is {st['mode']}; enable first")
    rev = st["revision"]

    # ---- 1 SEARCH -------------------------------------------------------------------------
    log("== 1 SEARCH")
    look = [float(v) for v in a.look.split(",")]
    H("gripper", "arm", "0.95", "--expected-revision", f"arm={rev}")
    p = move_pose(look, rev)
    j0 = list(arm_state()["measured_joints_degrees"])
    d, j = detect("10_search_0"), j0
    for k, off in enumerate([8, -8, 16, -16, 24, -24]):
        if d is not None:
            break
        j = [j0[0] + off, *j0[1:]]
        j, p = move_joints(j, rev)
        d = detect(f"1{k + 1}_search_{off:+d}")
    if d is None:
        sys.exit("sticker not found in the sweep (pan ±24°); arm holds")
    log(f"FOUND at pan {j[0]:.1f}°: {d}")
    if a.until == "search":
        return

    # ---- 2 COARSE: centre the image column with pan --------------------------------------
    log("== 2 COARSE")
    j1, p1 = move_joints([j[0] + 3, *j[1:]], rev)
    d1 = detect("20_pan_probe")
    if d1 is None:
        sys.exit("lost sticker on pan probe")
    gpan = (d1["u"] - d["u"]) / (j1[0] - j[0])
    log(f"pan gain {gpan:+.1f} px/deg")
    j, d = j1, d1
    for k in range(4):
        eu = d["u"] - TARGET_U
        if abs(eu) < 40:
            break
        dp = max(-10.0, min(10.0, -eu / gpan))
        j, p = move_joints([j[0] + dp, *j[1:]], rev)
        d = detect(f"2{k + 1}_coarse")
        if d is None:
            sys.exit("lost sticker during coarse")
    log(f"coarse done: pan {j[0]:.1f}°, sticker {d}")
    if a.until == "coarse":
        return

    # ---- 3 FINE: y/z servo + parallax depth -----------------------------------------------
    log("== 3 FINE")
    p = list(arm_state()["tool"]["position_mm"])
    ux, uy = radial(p)
    # probe lateral (perpendicular to approach) and vertical gains
    lat = (-uy, ux)
    pa = move_pose([p[0] + 10 * lat[0], p[1] + 10 * lat[1], p[2]], rev)
    da = detect("30_probe_lat")
    pb = move_pose([pa[0], pa[1], pa[2] - 10], rev)
    db = detect("31_probe_down")
    if da is None or db is None:
        sys.exit("lost sticker while probing")
    lat_moved = (pa[0] - p[0]) * lat[0] + (pa[1] - p[1]) * lat[1]
    g_lat = (da["u"] - d["u"]) / lat_moved if abs(lat_moved) > 2 else 0
    g_z = (db["v"] - da["v"]) / (pb[2] - pa[2]) if abs(pb[2] - pa[2]) > 2 else 0
    log(f"gains: du/dlat={g_lat:+.2f} px/mm, dv/dz={g_z:+.2f} px/mm")
    if abs(g_lat) < 0.5 or abs(g_z) < 0.5:
        sys.exit("gains too small/unmeasured; stopping")
    p, d, area_ref = pb, db, db["area"]
    depth = None
    for it in range(20):
        s = math.sqrt(d["area"] / area_ref)
        eu, ev = d["u"] - TARGET_U, d["v"] - TARGET_V
        log(f"iter {it}: err u={eu:+.0f} v={ev:+.0f}px area={d['area']} depth≈{'?' if depth is None else f'{depth:.0f}mm'}")
        if depth is not None and depth <= a.grasp_depth_mm and abs(eu) < 40 and abs(ev) < 50:
            log("handle within grasp depth")
            break
        dl = max(-STEP_MAX, min(STEP_MAX, -eu / (g_lat * s)))
        dz = max(-STEP_MAX, min(STEP_MAX, -ev / (g_z * s)))
        adv = 10.0 if abs(eu) < 50 and abs(ev) < 60 else 0.0
        ux, uy = radial(p)
        q = [p[0] + adv * ux + dl * -uy, p[1] + adv * uy + dl * ux, p[2] + dz]
        prev_area, prev_p = d["area"], p
        p = move_pose(q, rev)
        d = detect(f"3{it + 2:02d}_fine")
        if d is None:
            sys.exit("lost sticker; stopping")
        moved = (p[0] - prev_p[0]) * ux + (p[1] - prev_p[1]) * uy
        if adv and moved > 3 and d["area"] > prev_area * 1.01:
            ratio = math.sqrt(prev_area / d["area"])  # = d_new / d_old
            d_old = moved / (1 - ratio)
            depth = d_old - moved
    else:
        sys.exit("fine phase did not converge in 20 steps")
    if a.until == "fine":
        return

    # ---- 4 GRASP: rotate 90°, final advance, close ----------------------------------------
    log("== 4 GRASP")
    j = list(arm_state()["measured_joints_degrees"])
    roll = j[4] + a.grasp_roll_deg
    if not ROLL_RANGE[0] <= roll <= ROLL_RANGE[1]:
        roll = j[4] - a.grasp_roll_deg
    j, p = move_joints([*j[:4], roll], rev, speed=15)
    detect("40_rotated")
    ux, uy = radial(p)
    jr = list(arm_state()["measured_joints_degrees"])
    _, p = move_joints(jr, rev)  # settle
    q = [p[0] + 15 * ux, p[1] + 15 * uy, p[2]]
    check_box(q)
    # advance keeping the rotated wrist: use pose move with jaw yaw rotated as well
    p = move_pose(q, rev, yaw=a.grasp_roll_deg, speed=10)
    g = H("gripper", "arm", "0.0", "--expected-revision", f"arm={rev}", check=False)
    gk = g.get("completion", {}).get("gripper", {})
    log(f"  gripper: {gk}")
    contact = gk.get("kind") == "stopped_short"
    if a.until == "grasp":
        return

    # ---- 5 VERIFY + put back ----------------------------------------------------------------
    log("== 5 VERIFY")
    up = move_pose([p[0], p[1], p[2] + 30], rev, yaw=a.grasp_roll_deg, speed=10)
    dv = detect("50_lifted")
    lifted = dv is not None and dv["area"] > 10000
    log(f"RESULT: contact={contact} sticker_with_gripper={lifted} -> {'SUCCESS' if contact and lifted else 'FAILED'}")
    move_pose([up[0], up[1], up[2] - 30], rev, yaw=a.grasp_roll_deg, speed=10)
    H("gripper", "arm", "0.95", "--expected-revision", f"arm={rev}")
    ux, uy = radial(p)
    move_pose([p[0] - 50 * ux, p[1] - 50 * uy, p[2] + 20], rev, yaw=a.grasp_roll_deg)
    log(f"frames: {OUT}")


if __name__ == "__main__":
    main()
