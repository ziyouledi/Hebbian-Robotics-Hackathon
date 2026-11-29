"""Grasp the cup HANDLE (green strip) with the real SO-101: visual servo to a taught view, then replay the demo's joint deltas.

Idea: the user's hand demo (motions/handle_grasp.json) clamped the handle. Backing off from that clamp pose
(camera upright, wrist_roll -86.9) gives a REFERENCE view: the strip at pixel (u0, v0) with area A0.
If the camera reproduces that view, the cup is in the same place relative to the arm, so the demo's joint deltas
(roll +92 deg, advance, lower, close) grasp the handle again. Joint deltas do not depend on the arm's
gravity sag, which makes absolute Cartesian poses here 5-9 mm low.

Phases (every hebbian-rua command is printed; frames in /tmp/rua-agent/handle/):
  search  go to --look, sweep shoulder_pan until the strip is seen
  align   Cartesian servo (commanded pose, approach radial from the pan axis) until u,v,area match the reference
  grasp   open, roll the wrist, advance and lower with the demo joint deltas, close
  verify  gripper stopped_short and opening > 0.02; lift; still > 0.02 and the strip stays put in the image (rigid)
  putback lower, open, retreat along the same joints, roll upright

  .venv/bin/python scripts/grasp_handle.py --teach                 # at the reference pose: save motions/handle_ref.json
  .venv/bin/python scripts/grasp_handle.py --from align --until grasp
  .venv/bin/python scripts/grasp_handle.py                         # search .. putback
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
ROOT = Path(__file__).resolve().parents[1]
REF_FILE = ROOT / "motions/handle_ref.json"
OUT = Path("/tmp/rua-agent/handle")
PAN_AXIS = (38.8, 0.0)
LIMITS = {"x": (230.0, 400.0), "y": (-150.0, 170.0), "z": (80.0, 230.0)}
STEP_MAX = 12.0
PHASES = ["search", "align", "grasp", "verify", "putback"]

# from the demo (motions/handle_grasp.json) and the put-back that followed it, all measured joints in degrees
DEMO_REF = [-7.3, -8.5, 73.6, -64.2, -86.9]        # upright view after backing off 40 mm from the clamp
DEMO_PRE = [-7.16, 12.85, 52.45, -68.84, 5.12]      # rolled, just above the clamp height
DEMO_GRASP = [-6.98, 16.19, 52.01, -68.93, 5.12]    # clamp pose (handle between the jaws, cup on the box)
DEMO_LIFT = [-7.3, 11.5, 52.4, -68.9, 5.2]          # cup lifted ~20 mm


def log(msg: str) -> None:
    print(msg, flush=True)


def H(*args: str, quiet: bool = False) -> dict:
    if not quiet:
        log("$ hebbian-rua " + " ".join(args))
    p = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", *args],
                       cwd=RUA, capture_output=True, text=True)
    out = p.stdout.strip()
    try:
        d = json.loads(out) if out else {}
    except json.JSONDecodeError:
        d = {"raw": out}
    if p.returncode != 0 and not d:
        try:
            d = json.loads(p.stderr.strip())
        except json.JSONDecodeError:
            d = {"error": p.stderr.strip()[:400]}
    d["_exit"] = p.returncode
    return d


def arm() -> dict:
    return H("state", quiet=True)["arms"][0]


def stop(msg: str) -> None:
    sys.exit(f"STOP: {msg} (arm holds where it is)")


def detect(tag: str, near: tuple[float, float] | None) -> dict | None:
    """Green strip blob; pick the blob nearest `near` (falls back to the largest)."""
    path = OUT / f"{tag}.jpg"
    H("camera", "snapshot", "wrist", "--out", str(path), quiet=True)
    im = cv2.imread(str(path))
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array((40, 40, 60)), np.array((86, 255, 255)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    cands = [i for i in range(1, n) if st[i, 4] >= 1500]
    det = None
    if cands:
        if near is None:
            i = max(cands, key=lambda k: st[k, 4])
        else:
            i = min(cands, key=lambda k: math.hypot(cen[k][0] - near[0], cen[k][1] - near[1]))
        det = {"u": float(cen[i][0]), "v": float(cen[i][1]), "area": int(st[i, 4]),
               "w": int(st[i, 2]), "h": int(st[i, 3])}
        cv2.rectangle(im, (int(st[i, 0]), int(st[i, 1])),
                      (int(st[i, 0] + st[i, 2]), int(st[i, 1] + st[i, 3])), (0, 0, 255), 3)
    if near is not None:
        cv2.drawMarker(im, (int(near[0]), int(near[1])), (255, 0, 0), cv2.MARKER_CROSS, 40, 3)
    cv2.imwrite(str(path), im)
    log(f"  [{tag}] strip: {None if det is None else {k: round(v) for k, v in det.items()}}")
    return det


def radial(p) -> tuple[float, float]:
    dx, dy = p[0] - PAN_AXIS[0], p[1] - PAN_AXIS[1]
    n = math.hypot(dx, dy)
    return dx / n, dy / n


def move_pose(cmd, speed=10, yaw=0.0) -> list[float]:
    for k, ax in enumerate("xyz"):
        lo, hi = LIMITS[ax]
        if not lo <= cmd[k] <= hi:
            stop(f"{ax}={cmd[k]:.0f} outside safety box {LIMITS[ax]}")
    ux, uy = radial(cmd)
    d = H("move-pose", "arm", "--position-mm", ",".join(f"{v:.1f}" for v in cmd),
          "--approach", f"{ux:.4f},{uy:.4f},0", "--jaw-yaw-degrees", f"{yaw:g}",
          "--speed-degrees-per-second", str(speed), "--expected-revision", "arm=0")
    c = d.get("completion", {})
    got = d.get("achieved", {}).get("position_mm")
    log(f"  -> {c.get('outcome')} measured {got}")
    if c.get("outcome") != "completed":
        stop(f"move-pose not completed: {d.get('error') or c.get('detail')}")
    time.sleep(0.3)
    return got


def move_joints(j, speed=10) -> list[float]:
    d = H("move-joints", "arm", "--joints-degrees", ",".join(f"{v:.2f}" for v in j),
          "--speed-degrees-per-second", str(speed), "--expected-revision", "arm=0")
    c = d.get("completion", {})
    got = d.get("achieved", {})
    log(f"  -> {c.get('outcome')} joints {got.get('joints_degrees')} pos {got.get('position_mm')}")
    if c.get("outcome") != "completed":
        stop(f"move-joints not completed: {d.get('error') or c.get('detail')}")
    time.sleep(0.3)
    return list(got.get("joints_degrees", j))


def gripper(x: float) -> dict:
    d = H("gripper", "arm", f"{x:g}", "--expected-revision", "arm=0")
    g = d.get("completion", {}).get("gripper", {})
    log(f"  -> {d.get('completion', {}).get('outcome')} {g}")
    return g


def add(a, b, s=1.0):
    return [x + s * y for x, y in zip(a, b)]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def reach(target, yaw=0.0, speed=10, tol=2.5, tries=3) -> list[float]:
    """Move so the MEASURED tool position lands on `target` (corrects gravity sag by re-commanding)."""
    cmd = list(target)
    got = None
    for _ in range(tries):
        got = move_pose(cmd, speed=speed, yaw=yaw)
        err = sub(target, got)
        if max(abs(e) for e in err) < tol:
            break
        cmd = [c + max(-12.0, min(12.0, e)) for c, e in zip(cmd, err)]
    return got


def frame(p):
    """(fwd, left) unit vectors of the radial frame at p."""
    ux, uy = radial(p)
    return (ux, uy), (-uy, ux)


def offset(p, o):
    f, l = frame(p)
    return [p[0] + o[0] * f[0] + o[1] * l[0], p[1] + o[0] * f[1] + o[1] * l[1], p[2] + o[2]]


def to_local(p0, p1):
    f, l = frame(p0)
    d = sub(p1, p0)
    return [d[0] * f[0] + d[1] * f[1], d[0] * l[0] + d[1] * l[1], d[2]]


# measured tool positions from the demo session: taught upright view, rolled above clamp, clamp, lifted
DEMO_TOOL_REF = [306.7, 35.1, 105.1]
DEMO_TOOL_PRE = [347.0, 40.3, 102.4]
DEMO_TOOL_GRASP = [347.0, 40.8, 95.6]
GRASP_YAW = 92.0


def teach() -> None:
    st = arm()
    dets = [detect(f"teach_{k}", None) for k in range(3)]
    if any(d is None for d in dets):
        stop("strip not visible at the teach pose")
    ref = {k: float(np.mean([d[k] for d in dets])) for k in ("u", "v", "area")}
    data = {"ref_joints": st["measured_joints_degrees"], "ref_tool_mm": st["tool"]["position_mm"], "ref_px": ref,
            "pre_delta": sub(DEMO_PRE, DEMO_REF), "grasp_delta": sub(DEMO_GRASP, DEMO_REF),
            "lift_delta": sub(DEMO_LIFT, DEMO_GRASP), "open": 0.5, "depth_mm": 103.0,
            "taught_unix": time.time()}
    REF_FILE.write_text(json.dumps(data, indent=1))
    log(f"saved {REF_FILE}: {ref}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teach", action="store_true")
    ap.add_argument("--look", default="290,30,150")
    ap.add_argument("--from", dest="start", choices=PHASES, default="search")
    ap.add_argument("--until", choices=PHASES, default="putback")
    ap.add_argument("--tol-px", type=float, default=25.0)
    ap.add_argument("--tol-area", type=float, default=0.12)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    st = arm()
    if st["mode"] != "holding":
        stop(f"arm is {st['mode']}; enable first")
    if a.teach:
        return teach()
    R = json.loads(REF_FILE.read_text())
    u0, v0, A0 = R["ref_px"]["u"], R["ref_px"]["v"], R["ref_px"]["area"]
    phases = PHASES[PHASES.index(a.start):PHASES.index(a.until) + 1]
    result = {}

    if "search" in phases:
        log("== SEARCH")
        if st["gripper_opening"] < 0.3:
            gripper(R["open"])
        cmd = [float(v) for v in a.look.split(",")]
        move_pose(cmd, speed=20)
        j0 = arm()["measured_joints_degrees"]
        d = detect("10_search", (u0, v0))
        for k, off in enumerate([8, -8, 16, -16, 24, -24]):
            if d is not None:
                break
            move_joints([j0[0] + off, *j0[1:4], R["ref_joints"][4]], speed=20)
            d = detect(f"1{k + 1}_search_{off:+d}", (u0, v0))
        if d is None:
            stop("strip not found in the pan sweep")

    if "align" in phases:
        log("== ALIGN (Cartesian servo on the commanded pose until u, v, area match the taught view)")
        cmd = list(arm()["tool"]["position_mm"])
        cmd[2] += 4.0  # rough sag compensation for the first command
        move_pose(cmd)
        d = detect("20_align_start", (u0, v0))
        if d is None:
            stop("strip not visible at align start")
        f, l = frame(cmd)
        c1 = [cmd[0] + 10 * l[0], cmd[1] + 10 * l[1], cmd[2]]
        move_pose(c1)
        d1 = detect("21_probe_lat", (d["u"], d["v"]))
        c2 = [c1[0], c1[1], c1[2] - 10]
        move_pose(c2)
        d2 = detect("22_probe_z", (d1["u"], d1["v"]) if d1 else None)
        if d1 is None or d2 is None:
            stop("lost strip while probing")
        g_lat, g_z = (d1["u"] - d["u"]) / 10.0, (d2["v"] - d1["v"]) / -10.0
        log(f"gains du/dleft={g_lat:+.2f} px/mm  dv/dz={g_z:+.2f} px/mm")
        if abs(g_lat) < 1.5 or abs(g_z) < 1.5:
            stop("gains too small (did the arm move?)")
        cmd, d = c2, d2
        for it in range(12):
            eu, ev, ra = d["u"] - u0, d["v"] - v0, d["area"] / A0
            log(f"iter {it}: err u={eu:+.0f} v={ev:+.0f} px  area ratio={ra:.2f}")
            if abs(eu) < a.tol_px and abs(ev) < a.tol_px and abs(ra - 1) < a.tol_area:
                log("ALIGNED")
                break
            s_ = math.sqrt(ra)
            dl = max(-STEP_MAX, min(STEP_MAX, -eu / (g_lat * s_)))
            dz = max(-STEP_MAX, min(STEP_MAX, -ev / (g_z * s_)))
            adv = max(-STEP_MAX, min(STEP_MAX, 0.8 * R["depth_mm"] * (1 / s_ - 1)))
            cmd = offset(cmd, [adv, dl, dz])
            move_pose(cmd)
            d = detect(f"3{it:02d}_align", (d["u"], d["v"]))
            if d is None:
                stop("lost strip during align")
        else:
            stop("align did not converge")
        result["aligned_px"] = d
        result["aligned_tool"] = arm()["tool"]["position_mm"]

    if "grasp" in phases:
        log("== GRASP (demo offsets in the radial frame, measured-position targets)")
        Pa = result.get("aligned_tool") or arm()["tool"]["position_mm"]
        o_pre = to_local(DEMO_TOOL_REF, DEMO_TOOL_PRE)
        o_gr = to_local(DEMO_TOOL_REF, DEMO_TOOL_GRASP)
        Ppre, Pgr = offset(Pa, o_pre), offset(Pa, o_gr)
        Pmid = offset(Pa, [o_pre[0] * 0.5, o_pre[1] * 0.5, o_pre[2] * 0.5 + 3])
        log(f"  aligned {Pa}  pre {[round(v, 1) for v in Ppre]}  grasp {[round(v, 1) for v in Pgr]}")
        (OUT / "last_grasp.json").write_text(json.dumps({"Pa": Pa, "Pmid": Pmid, "Ppre": Ppre, "Pgr": Pgr}))
        gripper(R["open"])
        reach(Pa, yaw=GRASP_YAW, speed=20)
        reach(Pmid, yaw=GRASP_YAW)
        reach(Ppre, yaw=GRASP_YAW)
        got = reach(Pgr, yaw=GRASP_YAW, speed=8, tries=2)
        result["grasp_tool"] = got
        g = gripper(0.0)
        result["close"] = g
        log(f"close: kind={g.get('kind')}")

    if "verify" in phases:
        log("== VERIFY")
        o1 = arm()["gripper_opening"]
        d1 = detect("50_closed", None)
        P = json.loads((OUT / "last_grasp.json").read_text())
        up = [P["Pgr"][0], P["Pgr"][1], P["Pgr"][2] + 20]
        reach(up, yaw=GRASP_YAW, speed=8, tries=2)
        time.sleep(0.8)
        o2 = arm()["gripper_opening"]
        d2 = detect("51_lifted", (d1["u"], d1["v"]) if d1 else None)
        rigid = bool(d1 and d2 and math.hypot(d2["u"] - d1["u"], d2["v"] - d1["v"]) < 40
                     and 0.7 < d2["area"] / d1["area"] < 1.4)
        ok = result.get("close", {}).get("kind", "stopped_short") == "stopped_short" and o1 > 0.02 and o2 > 0.02 and rigid
        result.update(opening_closed=o1, opening_lifted=o2, rigid=rigid, success=ok)
        log(f"RESULT: opening closed={o1:.3f} lifted={o2:.3f} rigid={rigid} -> {'SUCCESS' if ok else 'FAILED'}")
        reach(P["Pgr"], yaw=GRASP_YAW, speed=8, tries=2)

    if "putback" in phases:
        log("== PUTBACK")
        P = json.loads((OUT / "last_grasp.json").read_text())
        gripper(R["open"])
        reach(P["Ppre"], yaw=GRASP_YAW)
        reach(P["Pmid"], yaw=GRASP_YAW)
        reach(P["Pa"], yaw=GRASP_YAW)
        reach(P["Pa"], yaw=0.0, speed=20)
        detect("60_after", (u0, v0))

    (OUT / "result.json").write_text(json.dumps(result, indent=1, default=str))
    log(f"frames + result: {OUT}")


if __name__ == "__main__":
    main()
