"""Pick the coffee drip bag (pinch its top edge, tilted near-vertical approach) and drop it into a cup.

Everything object-specific comes from configs/objects/coffee_bag.json (grasp truth pose, hover, lift waypoints,
drop target). All z targets are MEASURED tool z: the arm sags ~5-10 mm under gravity, so the descent commands in
<=5 mm steps, reads the measured z, stops at target+1 mm, never commands below target-12 mm, and corrects only upward.

  .venv/bin/python scripts/grasp_bag.py --dry-run                 # print every command, move nothing
  .venv/bin/python scripts/grasp_bag.py --until grasp             # open, hover, descend, wrist check, close
  .venv/bin/python scripts/grasp_bag.py --until lift
  .venv/bin/python scripts/grasp_bag.py --until all --drop-xy 276,-22
Frames + log: /tmp/rua-agent/bag/run_<n>/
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

ROOT = Path(__file__).resolve().parents[1]
RUA = Path.home() / "tools/rua-0.1.11"
PAN_AXIS = (38.8, 0.0)
DRY = False
OUT = Path("/tmp/rua-agent/bag/run_0")
SIM = {"z": None, "xy": None, "open": 0.0}


class Abort(Exception):
    pass


def log(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(OUT / "log.txt", "a") as f:
        f.write(line + "\n")


def H(*args: str, quiet=False) -> dict:
    if not quiet:
        log("$ hebbian-rua " + " ".join(args))
    if DRY:
        return {}
    p = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", *args],
                       cwd=RUA, capture_output=True, text=True, timeout=120)
    try:
        d = json.loads(p.stdout) if p.stdout.strip() else {}
    except json.JSONDecodeError:
        d = {"raw": p.stdout[:300]}
    d = d or {}
    if p.returncode and not d:
        d = {"error": p.stderr[:300]}
    d["_exit"] = p.returncode
    return d


def state() -> dict:
    if DRY:
        return {"mode": "holding", "interlocks": [], "gripper_opening": SIM["open"],
                "tool": {"position_mm": [*(SIM["xy"] or [0, 0]), SIM["z"] or 0]}}
    return H("state", quiet=True)["arms"][0]


def efforts():
    if DRY:
        return None
    return H("state", "--raw", quiet=True)["arms"][0].get("measured_joint_efforts")


def approach_vec(tilt_deg, az_deg):
    t, a = math.radians(tilt_deg), math.radians(az_deg)
    return [math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)]


def move(xyz, appr, yaw, speed):
    d = H("move-pose", "arm", "--position-mm", ",".join(f"{v:.1f}" for v in xyz),
          "--approach", ",".join(f"{v:.4f}" for v in appr), "--jaw-yaw-degrees", f"{yaw:g}",
          "--speed-degrees-per-second", f"{speed:g}", "--expected-revision", "arm=0")
    if DRY:
        SIM["xy"], SIM["z"] = [xyz[0], xyz[1]], xyz[2] - 5.0   # pretend 5 mm sag
        got = [xyz[0], xyz[1], xyz[2] - 5.0]
    else:
        c = d.get("completion", {}) or {}
        got = (d.get("achieved") or {}).get("position_mm")
        if c.get("outcome") != "completed" or got is None:
            raise Abort(f"move not completed: {d.get('error') or c}")
    log(f"  -> measured {got}")
    return list(got)


def gripper(x):
    d = H("gripper", "arm", f"{x:g}", "--expected-revision", "arm=0")
    if DRY:
        SIM["open"] = x if x > 0 else 0.02
        return {"kind": "stopped_short" if x == 0 else "reached"}
    g = (d.get("completion") or {}).get("gripper") or {}
    log(f"  -> gripper {g}")
    return g


def wrist(tag):
    p = OUT / f"wrist_{tag}.jpg"
    H("camera", "snapshot", "wrist", "--out", str(p), quiet=True)
    return None if DRY else cv2.imread(str(p))


def bag_between_jaws(im, roi):
    """Count grey/silver (low-saturation, mid-value) pixels in the jaw-gap ROI of the down-looking wrist frame."""
    if im is None:
        return None
    x0, y0, x1, y1 = roi
    hsv = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    m = (hsv[..., 1] < 45) & (hsv[..., 2] > 50) & (hsv[..., 2] < 200)
    dark_blue = (hsv[..., 0] > 95) & (hsv[..., 0] < 130) & (hsv[..., 1] > 80)
    return int(m.sum() + dark_blue.sum())


def main():
    global DRY, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="configs/objects/coffee_bag.json")
    ap.add_argument("--run", default=time.strftime("%H%M%S"))
    ap.add_argument("--until", choices=["grasp", "lift", "all"], default="grasp")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--drop-xy", default=None, help="cup rim centre X,Y (mm); overrides config")
    ap.add_argument("--no-wrist-gate", action="store_true")
    a = ap.parse_args()
    DRY = a.dry_run
    OUT = Path(f"/tmp/rua-agent/bag/run_{a.run}")
    OUT.mkdir(parents=True, exist_ok=True)
    C = json.loads((ROOT / a.object).read_text())
    G = C["grasp_pose"]
    tx, ty, tz = G["tool_mm"]
    appr0, yaw = G["approach"], G["jaw_yaw_deg"]
    az = math.degrees(math.atan2(appr0[1], appr0[0]))
    tilt0 = math.degrees(math.acos(-appr0[2]))
    res = {"run": a.run, "until": a.until, "dry": DRY}
    if DRY:
        SIM["xy"], SIM["z"], SIM["open"] = [tx, ty], tz + 30, 0.6
    st = state()
    if st["mode"] != "holding" or st["interlocks"]:
        raise SystemExit(f"arm not holding / interlocks: {st['mode']} {st['interlocks']}")
    log(f"start tool {st['tool']['position_mm']} opening {st['gripper_opening']:.3f}; truth {G['tool_mm']} tilt {tilt0:.1f} az {az:.1f} yaw {yaw}")
    phase = "open"
    try:
        # ---- open, hover (measured z >= target + hover, approach from above)
        if st["gripper_opening"] < 0.55:
            gripper(C["gripper_open"])
        phase = "hover"
        zh = tz + C["hover_dz_mm"]
        cur = st["tool"]["position_mm"]
        ff = [0.0, 0.0, C["sag_ff_mm"]]
        if cur[2] < zh - 2:   # rise first, straight up
            got = move([cur[0], cur[1], zh + ff[2]], appr0, yaw, 6)
        got = move([tx, ty, zh + ff[2]], appr0, yaw, 6)
        ff[0], ff[1] = tx - got[0], ty - got[1]
        if got[2] < zh - 2:
            got = move([tx + ff[0], ty + ff[1], zh + ff[2] + (zh - got[2])], appr0, yaw, 5)
        res["hover"] = got
        wrist("10_hover")

        # ---- measured-z descent
        phase = "descend"
        zc = zh + ff[2] + (got[2] < zh - 2) * (zh - got[2])
        zc = max(zc, got[2] + ff[2])
        zmin_cmd = tz - C["descend"]["never_below_target_mm"]
        for k in range(20):
            if got[2] <= tz + 1.0:
                break
            step = min(C["descend"]["step_mm"], got[2] - tz)
            zc = max(zc - step, zmin_cmd)
            got = move([tx + ff[0], ty + ff[1], zc], appr0, yaw, C["descend"]["speed"])
            log(f"  descend {k}: cmd z {zc:.1f} measured z {got[2]:.1f} (target {tz})  efforts {efforts()}")
            if zc <= zmin_cmd and got[2] > tz + 1.0:
                raise Abort(f"reached command floor {zmin_cmd:.1f} with measured z {got[2]:.1f}: blocked?")
        if got[2] < tz - 1.5:   # overshoot: correct upward only
            zc += (tz - got[2])
            got = move([tx + ff[0], ty + ff[1], zc], appr0, yaw, 4)
            log(f"  upward correction -> measured z {got[2]:.1f}")
        res["grasp_measured"], res["grasp_cmd_z"] = got, zc

        # ---- wrist gate: bag between the jaws
        phase = "check"
        im = wrist("20_pregrasp")
        n = bag_between_jaws(im, C["wrist_jaw_roi"])
        ref = C["wrist_bag_px_min"]
        log(f"WRIST bag pixels in jaw ROI: {n} (min {ref})")
        res["wrist_bag_px"] = n
        if not DRY and C.get("wrist_gate", True) and not a.no_wrist_gate and (n is None or n < ref):
            raise Abort("wrist gate: bag not between the jaws; not closing")

        # ---- close
        phase = "close"
        g = gripper(0.0)
        time.sleep(0.4)
        o = state()["gripper_opening"]
        res["close"] = {"kind": g.get("kind"), "opening": o}
        log(f"CLOSE kind {g.get('kind')} opening {o:.3f}")
        wrist("30_closed")
        if g.get("kind") != "stopped_short" or o < C["min_opening_held"]:
            raise Abort("close did not stop on the bag")
        if a.until == "grasp":
            log("until=grasp: holding the bag at the grasp pose")
            return

        # ---- lift in steps
        phase = "lift"
        for k, L in enumerate(C["lift_poses"]):
            x, y, z = L["tool_mm"][0] + ff[0], L["tool_mm"][1] + ff[1], L["tool_mm"][2]
            got = move([x, y, z + ff[2]], approach_vec(L["tilt_deg"], az), yaw, C["lift_speed"])
            o = state()["gripper_opening"]
            wrist(f"4{k}_lift")
            log(f"  lift {k}: measured {got} opening {o:.3f} efforts {efforts()}")
            if o < C["min_opening_held"]:
                raise Abort("bag slipped (opening dropped)")
        res["lifted"] = got
        if a.until == "lift":
            log("until=lift: holding the bag up")
            return

        # ---- carry + drop
        phase = "drop"
        D = C["drop"]
        dx, dy = [float(v) for v in a.drop_xy.split(",")] if a.drop_xy else D["cup_rim_xy_mm"]
        azc = math.degrees(math.atan2(dy - PAN_AXIS[1], dx - PAN_AXIS[0]))
        appr = approach_vec(D["tilt_deg"], azc)
        zcarry = D["carry_z_mm"]
        # the pinched bag extends along the tilted jaw axis: its bottom is bag_hang*sin(tilt) further along the
        # approach azimuth and bag_hang*cos(tilt) lower. Shift the tool back so the bag sits over the rim centre.
        t = math.radians(D["tilt_deg"])
        off = D.get("bag_offset_mm", D["bag_hang_mm"] * math.sin(t))
        dx, dy = dx - off * math.cos(math.radians(azc)), dy - off * math.sin(math.radians(azc))
        zdrop = D["cup_rim_z_mm"] + D["bag_hang_mm"] * math.cos(t) + D["above_rim_mm"]
        log(f"DROP target rim ({dx},{dy}) z_rim {D['cup_rim_z_mm']} -> pinch z {zdrop:.0f}, carry z {zcarry}")
        got = move([dx, dy, zcarry + ff[2]], appr, yaw, D["carry_speed"])
        o = state()["gripper_opening"]
        if o < C["min_opening_held"]:
            raise Abort("bag slipped during carry")
        got = move([dx, dy, zdrop + ff[2]], appr, yaw, 5)
        wrist("50_over_cup")
        gripper(C["gripper_open"])
        time.sleep(0.5)
        wrist("51_dropped")
        got = move([dx, dy, zdrop + ff[2] + 13.0], appr, yaw, 6)
        res["dropped_at"] = got
        log("DROPPED; rose 13 mm (wrist limit above)")
    except Abort as e:
        res["abort"] = f"{phase}: {e}"
        log(f"ABORT at {phase}: {e} (arm holds where it is)")
    finally:
        (OUT / "result.json").write_text(json.dumps(res, indent=1, default=str))
        log(f"result: {OUT}/result.json")


if __name__ == "__main__":
    main()
