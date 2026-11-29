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


def load_env(*files):
    """KEY=VALUE files -> os.environ (values never printed)."""
    import os
    for f in files:
        fp = ROOT / f
        if not fp.exists():
            continue
        for line in fp.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def px_to_xy(uv, z_mm, C):
    """Overview px -> tool XY with the rolled homography + the parallax model at height z_mm."""
    rig = json.loads((ROOT / "configs/rig.json").read_text())
    hpath, kz, zm = rig["homography"], rig["parallax_kz_px_per_mm"], C["locate"]["marker_plane_z_mm"]
    ptr = ROOT / "motions/ovcal/current.json"   # scripts/auto_calib.py --run
    if ptr.exists():
        cur = json.loads(ptr.read_text())
        hpath, kz, zm = cur["homography"], cur["parallax_kz_px_per_mm"], cur["z_plane_mm"]
    Hm = np.array(json.loads((ROOT / hpath).read_text())["H_tool_to_px"], np.float64)
    q = np.array([[[uv[0] + kz[0] * (zm - z_mm), uv[1] + kz[1] * (zm - z_mm)]]], np.float64)
    return cv2.perspectiveTransform(q, np.linalg.inv(Hm))[0, 0].tolist()


def locate_cup_gemini(C):
    """One fresh overview frame -> Gemini points (cup opening + pink plate) -> robot XY, with sanity gates.
    Returns (xy, info). Falls back to the config XY (with a WARNING) if any gate fails."""
    import os
    L, D = C["locate"], C["drop"]
    fallback = list(D["cup_rim_xy_mm"])
    info = {"fallback_xy": fallback}
    load_env(".env", ".livekit.env")
    img = OUT / "ov_locate.jpg"
    p = subprocess.run(["uv", "run", "-q", "--with", "livekit", "--with", "livekit-api", "--with", "opencv-python-headless",
                        "--with", "numpy", "python", "-I", str(ROOT / "scripts/lk_overview_grab.py"),
                        "station-d57093ff42f6", "overview-2", str(img)], capture_output=True, text=True, timeout=60)
    im = cv2.imread(str(img))
    if im is None:
        log("WARNING: no overview frame; using config cup XY")
        return fallback, info
    h, w = im.shape[:2]
    from google import genai
    from google.genai import types
    prompt = ("Point to (1) the centre of the OPENING of the clear transparent plastic cup standing on the pink plate, "
              "and (2) the centre of the pink plate. Answer ONLY with JSON: "
              '[{"point": [y, x], "label": "cup_opening"}, {"point": [y, x], "label": "pink_plate"}] '
              "with y, x normalised to 0-1000.")
    t0 = time.time()
    try:
        client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        r = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL") or L["model"],
            contents=[types.Part.from_bytes(data=cv2.imencode(".jpg", im)[1].tobytes(), mime_type="image/jpeg"), prompt],
            config=types.GenerateContentConfig(temperature=L["temperature"], response_mime_type="application/json"))
        pts = json.loads(r.text)
    except Exception as e:  # noqa: BLE001
        log(f"WARNING: Gemini call failed ({type(e).__name__}); using config cup XY")
        return fallback, info
    info["latency_s"] = round(time.time() - t0, 2)
    by = {q.get("label"): [q["point"][1] / 1000 * w, q["point"][0] / 1000 * h] for q in pts if "point" in q}
    info["raw"] = pts
    if "cup_opening" not in by:
        log("WARNING: Gemini gave no cup point; using config cup XY")
        return fallback, info
    cup_px, plate_px = by["cup_opening"], by.get("pink_plate")
    cup_xy = px_to_xy(cup_px, D["cup_rim_z_mm"], C)
    plate_xy = px_to_xy(plate_px, L["plate_z_mm"], C) if plate_px else None
    info.update(cup_px=cup_px, plate_px=plate_px, cup_xy=cup_xy, plate_xy=plate_xy)
    log(f"Gemini ({info['latency_s']} s): cup px {fmt2(cup_px)} -> {fmt2(cup_xy)} mm @z{D['cup_rim_z_mm']}; "
        f"plate px {fmt2(plate_px)} -> {fmt2(plate_xy)} mm @z{L['plate_z_mm']}")
    # annotated frame
    a = im.copy()
    for nm, uv, col in (("cup", cup_px, (0, 0, 255)), ("plate", plate_px, (255, 0, 0))):
        if uv:
            cv2.drawMarker(a, (int(uv[0]), int(uv[1])), col, cv2.MARKER_CROSS, 30, 3)
    cv2.putText(a, f"GEMINI cup at ({cup_xy[0]:.0f}, {cup_xy[1]:.0f}) mm", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
    cv2.imwrite(str(OUT / "ov_gemini.jpg"), a)
    # gates
    reasons = []
    if plate_xy is None or math.dist(cup_xy, plate_xy) > L["max_cup_to_plate_mm"]:
        reasons.append(f"cup-plate {None if plate_xy is None else round(math.dist(cup_xy, plate_xy))} mm")
    if math.dist(cup_xy, fallback) > L["max_from_config_mm"]:
        reasons.append(f"{math.dist(cup_xy, fallback):.0f} mm from config")
    t = math.radians(D["tilt_deg"])
    azc = math.degrees(math.atan2(cup_xy[1] - PAN_AXIS[1], cup_xy[0] - PAN_AXIS[0]))
    off = D.get("bag_offset_mm", D["bag_hang_mm"] * math.sin(t))
    tx, ty = cup_xy[0] - off * math.cos(math.radians(azc)), cup_xy[1] - off * math.sin(math.radians(azc))
    zt = D["cup_rim_z_mm"] + D["bag_hang_mm"] * math.cos(t) + D["above_rim_mm"] + 8.0
    pv = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", "preview-pose", "arm", "--position-mm",
                         f"{tx:.1f},{ty:.1f},{zt:.1f}", "--approach", ",".join(f"{v:.4f}" for v in approach_vec(D["tilt_deg"], azc)),
                         "--jaw-yaw-degrees", str(C["grasp_pose"]["jaw_yaw_deg"])], cwd=RUA, capture_output=True, text=True)
    try:
        ok = json.loads(pv.stdout)["outcome"]["pose"]["position_error_mm"] < 3.0
    except Exception:  # noqa: BLE001
        ok = False
    info["drop_preview_ok"] = ok
    if not ok:
        reasons.append("drop pose not reachable (preview)")
    if reasons:
        log(f"WARNING: Gemini cup point rejected ({'; '.join(reasons)}); using config {fallback}")
        info["used"] = "config"
        return fallback, info
    info["used"] = "gemini"
    log(f"GEMINI cup at ({cup_xy[0]:.0f}, {cup_xy[1]:.0f}) mm")
    return cup_xy, info


def fmt2(v):
    return None if v is None else f"({v[0]:.1f}, {v[1]:.1f})"


def main():
    global DRY, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="configs/objects/coffee_bag.json")
    ap.add_argument("--run", default=time.strftime("%H%M%S"))
    ap.add_argument("--until", choices=["locate", "grasp", "lift", "all"], default="grasp")
    ap.add_argument("--locate-cup", choices=["gemini", "config"], default=None,
                    help="drop target source (default: gemini for --until all/locate, else config)")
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
    if a.until == "all" and "ready_pose" in C:
        rp = C["ready_pose"]["measured_mm"]
        cur0 = st["tool"]["position_mm"]
        if math.dist(cur0, rp) > 25.0 and not DRY:
            raise SystemExit(f"not at the ready pose {rp} (now {cur0}); move there first (no blind branch flips)")
    t_start = time.time()
    cup_xy = None
    loc_mode = a.locate_cup or ("gemini" if a.until in ("all", "locate") else "config")
    if a.drop_xy:
        cup_xy = [float(v) for v in a.drop_xy.split(",")]
    elif loc_mode == "gemini" and a.until in ("all", "locate"):
        cup_xy, info = locate_cup_gemini(C)
        res["locate"] = info
    if a.until == "locate":
        res["result"] = f"LOCATED {cup_xy}"
        (OUT / "result.json").write_text(json.dumps(res, indent=1, default=str))
        log(f"until=locate: cup target {cup_xy} (no motion)")
        return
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
        dx, dy = cup_xy if cup_xy else D["cup_rim_xy_mm"]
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

        # ---- back to the ready pose (same elbow branch, previewed waypoints)
        phase = "return"
        for W in C.get("return_waypoints", []) + ([dict(C["ready_pose"])] if "ready_pose" in C else []):
            got = move(W["tool_mm"], approach_vec(W["tilt_deg"], W["az_deg"]), yaw, 12)
        res["ready_again"] = got
        time.sleep(C.get("final_pause_s", 2.0))
        res["result"] = "BAG_IN_CUP"
    except Abort as e:
        res["abort"] = f"{phase}: {e}"
        log(f"ABORT at {phase}: {e} (arm holds where it is)")
    finally:
        (OUT / "result.json").write_text(json.dumps(res, indent=1, default=str))
        cl = res.get("close", {})
        log("=" * 70)
        log(f"SUMMARY: {res.get('result', 'ABORT ' + res.get('abort', '') if res.get('abort') else 'stopped at --until ' + a.until)}"
            f" | grasp z {res.get('grasp_measured', ['?'] * 3)[2]} | close {cl.get('kind')} {cl.get('opening')}"
            f" | dropped at {res.get('dropped_at')} | {time.time() - t_start if 't_start' in dir() else 0:.0f} s")
        log("=" * 70)
        log(f"result: {OUT}/result.json")


if __name__ == "__main__":
    main()
