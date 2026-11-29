"""Task A from the user's taught poses (motions/teach/teach1/poses.json): cup_grasp -> cup_on_plate. Encoder-only.

standoff (45 mm radially back, same z/orientation) -> open -> advance (5 mm steps over the last 30 mm) -> taught
joints if Cartesian error > 2 mm -> close 0 (stopped_short + opening check) -> lift 10 (slip check -> put back) ->
raise to z >= 210 measured -> carry over cup_on_plate (taught orientation) -> stepped 5 mm descent by ~20 mm
(stop on stall) -> open -> rise 30 -> back off radially.

  .venv/bin/python scripts/taught_cup_to_plate.py --run A1 [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUA = Path.home() / "tools/rua-0.1.11"
PAN = (38.8, 0.0)
DRY = False
LOGF = None


def log(m):
    s = f"{time.strftime('%H:%M:%S')} {m}"
    print(s, flush=True)
    if LOGF:
        LOGF.write(s + "\n"); LOGF.flush()


class Abort(Exception):
    pass


def H(*a, motion=False):
    log("$ hebbian-rua " + " ".join(a))
    if DRY and motion:
        return {"completion": {"outcome": "completed"}, "achieved": {"position_mm": None}}
    p = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", *a], cwd=RUA, capture_output=True, text=True)
    try:
        return json.loads(p.stdout)
    except Exception:  # noqa: BLE001
        raise Abort(f"CLI error: {(p.stderr or p.stdout)[:300]}")


def st():
    a = H("state")["arms"][0]
    if a.get("interlocks") or a.get("mode") != "holding" or a.get("fault"):
        raise Abort(f"arm not healthy: mode {a.get('mode')} interlocks {a.get('interlocks')}")
    return a


def pos():
    return st()["tool"]["position_mm"]


def opening():
    return st()["gripper_opening"]


def orient_args(o):
    return ["--approach", ",".join(f"{v:.4f}" for v in o["approach"]), "--jaw-yaw-degrees", f"{o['jaw_yaw_degrees']:.2f}"]


def preview(p, o, tag):
    d = H("preview-pose", "arm", "--position-mm", ",".join(f"{v:.1f}" for v in p), *orient_args(o))
    q = d["outcome"]["pose"]
    ok = q["position_error_mm"] <= 2.0 and q["orientation_error_degrees"] <= 2.0
    log(f"  preview {tag} {[round(v, 1) for v in p]}: err {q['position_error_mm']} mm {q['orientation_error_degrees']} deg "
        f"joints {q['joints_degrees']} -> {'OK' if ok else 'FAIL'}")
    if not ok:
        raise Abort(f"preview failed: {tag}")


def move(p, o, speed, tag=""):
    d = H("move-pose", "arm", "--position-mm", ",".join(f"{v:.1f}" for v in p), *orient_args(o),
          "--speed-degrees-per-second", f"{speed:g}", "--expected-revision", "arm=0", motion=True)
    c = d.get("completion") or {}
    got = (d.get("achieved") or {}).get("position_mm") or list(p)
    log(f"  -> {tag} {c.get('outcome')} measured {[round(v, 1) for v in got]} "
        f"{ {k: c[k] for k in ('was_limited', 'stopped_short') if c.get(k)} or ''}")
    if c.get("outcome") != "completed" or c.get("stopped_short"):
        raise Abort(f"move {tag} not completed: {d.get('error') or c}")
    return got


def move_joints(j, speed, tag=""):
    d = H("move-joints", "arm", "--joints-degrees", ",".join(f"{v:.2f}" for v in j), "--speed-degrees-per-second", f"{speed:g}",
          "--expected-revision", "arm=0", motion=True)
    c = d.get("completion") or {}
    log(f"  -> {tag} joints {c.get('outcome')}")
    if c.get("outcome") != "completed":
        raise Abort(f"move-joints {tag} not completed: {d.get('error') or c}")


FS, NS = 12, 8
FE = 20
CLEAR_PROVEN_CENTER = (295.2, 12.5)   # clear-cup centre when cup_on_plate (+left 20) / bag_drop were proven (A10-A23, B5-B12)
OPEN_GUARD = {"held": False, "xy": None, "zmax": None}   # user HARD RULE: once a cup is held, open ONLY at the put-back spot


def gripper(x):
    if x > 0.05 and OPEN_GUARD["held"] and not DRY:
        p = pos()
        ok = (OPEN_GUARD["xy"] is not None and math.dist(p[:2], OPEN_GUARD["xy"]) <= 15.0 and p[2] < OPEN_GUARD["zmax"])
        log(f"  open guard: tool {p} vs put-back xy {OPEN_GUARD['xy']} z< {OPEN_GUARD['zmax']}: {'OK' if ok else 'REFUSED'}")
        if not ok:
            raise Abort(f"REFUSED gripper open {x} at {p}: not at the put-back spot (holding position, gripper stays closed)")
    d = H("gripper", "arm", f"{x:g}", "--expected-revision", "arm=0", motion=True)
    c = d.get("completion") or {}
    g = c.get("gripper") or {}
    log(f"  -> gripper {x}: {c.get('outcome')} {g}")
    return g


def is_doubtful(close_open, start_open, strip_shift_px, lift_verified, doubt_drop=0.008, doubt_open=0.0,
                 doubt_shift_px=15.0) -> bool:
    """Recalibrated 17:50 (G1 0.0442 / G2 0.0356 = good deep grips): doubt = carry drop > doubt_drop, overview lift
    check failed, or big wrist strip shift (close >doubt_open only if enabled). Weak/empty close is gated earlier."""
    return ((close_open or 0.0) - start_open > doubt_drop or (doubt_open > 0 and (close_open or 0.0) > doubt_open)
            or (strip_shift_px or 0.0) > doubt_shift_px or lift_verified is False)


def release_dip_mm(dip_mm: float) -> float:
    """User 17:52: after opening at the put-back, ALWAYS descend (default 10 mm) before withdrawing; 0 no longer disables."""
    return dip_mm if dip_mm and dip_mm > 0 else 10.0


def run_gemini_calib(target, pose, max_mm=20.0, timeout=30.0, retries=1):
    """--gemini: gemini_calib absolute on a fresh overview frame -> (flags str, CALIB line). Never raises.
    B13: Gemini returned no point once -> retry (bounded) on errors only (not on a SKIP decision)."""
    flags, calib = _gemini_calib_once(target, pose, max_mm, timeout)
    for _ in range(retries):
        if flags or "error" not in calib:
            break
        log(f"GEMINI retry after: {calib[:120]}")
        flags, calib = _gemini_calib_once(target, pose, max_mm, timeout)
    return flags, calib


def _gemini_calib_once(target, pose, max_mm, timeout):
    import subprocess
    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/gemini_calib.py"), "--target", target, "--mode", "absolute",
                            "--pose", pose, "--apply-max-mm", f"{max_mm:g}", "--timeout", f"{timeout:g}"],
                           capture_output=True, text=True, timeout=150, cwd=str(ROOT))
        lines = [l for l in r.stdout.splitlines() if l.strip()]
        calib = next((l for l in lines if l.startswith("CALIB")), "")
        flags = lines[-1][len("FLAGS"):].strip() if lines and lines[-1].startswith("FLAGS") else ""
        return flags, calib
    except Exception as e:  # noqa: BLE001
        return "", f"gemini_calib failed: {e}"


def reaim(o, xy):
    """5-DOF: keep the approach's horizontal/vertical split but point it radially from the pan axis at xy."""
    hz = math.hypot(o["approach"][0], o["approach"][1]); rx, ry = xy[0] - PAN[0], xy[1] - PAN[1]; rn = math.hypot(rx, ry)
    return dict(o, approach=[hz * rx / rn, hz * ry / rn, o["approach"][2]])


def follow_target(p0, c0, c1, pan=PAN, iters=8):
    """Pour pose that keeps the clear cup at the SAME place in the gripper frame (forward/left of the radial approach).
    A26 lesson: translating the proven pose and re-aiming radially rotates the held cup about the tool point (~10 deg
    -> ~10 mm at the spout) -> spill / clear cup knocked. Solve p1 = c1 - f*u(p1) - l*left(p1) by fixed point."""
    def frame(p):
        ux, uy = p[0] - pan[0], p[1] - pan[1]; n = math.hypot(ux, uy); ux, uy = ux / n, uy / n
        return (ux, uy), (-uy, ux)
    (ux, uy), (lx, ly) = frame(p0)
    dx, dy = c0[0] - p0[0], c0[1] - p0[1]
    f, l = dx * ux + dy * uy, dx * lx + dy * ly
    p = [p0[0] + c1[0] - c0[0], p0[1] + c1[1] - c0[1]]
    for _ in range(iters):
        (ux, uy), (lx, ly) = frame(p)
        p = [c1[0] - f * ux - l * lx, c1[1] - f * uy - l * ly]
    return [p[0], p[1]] + list(p0[2:])


def pour_adjust(p, fwd, left, pan=PAN):
    """Shift a pose fwd/left in its own radial gripper frame (fwd = away from the pan axis)."""
    ux, uy = p[0] - pan[0], p[1] - pan[1]; n = math.hypot(ux, uy); ux, uy = ux / n, uy / n
    return [p[0] + fwd * ux - left * uy, p[1] + fwd * uy + left * ux] + list(p[2:])


def run_clear_calib(max_mm=60.0, timeout=40.0):
    """Gemini clear-cup shift vs the proven-scene reference -> (decision, (dx, dy), CALIB line). Never raises.
    decision: APPLY | INPLACE | ABORT (cup not found / moved too far / error -> caller must NOT pick)."""
    try:
        r = subprocess.run([sys.executable, str(ROOT / "scripts/gemini_calib.py"), "--target", "clear",
                            "--apply-max-mm", f"{max_mm:g}", "--timeout", f"{timeout:g}"],
                           capture_output=True, text=True, timeout=150, cwd=str(ROOT))
        return parse_clear(r.stdout)
    except Exception as e:  # noqa: BLE001
        return "ABORT", (0.0, 0.0), f"clear calib failed: {e}"


def parse_clear(stdout: str):
    lines = [l for l in stdout.splitlines() if l.strip()]
    calib = next((l for l in lines if l.startswith("CALIB")), "")
    dec = next((l.split()[1] for l in lines if l.startswith("CLEAR_DECISION")), "ABORT")
    flags = lines[-1][len("FLAGS"):].strip() if lines and lines[-1].startswith("FLAGS") else ""
    sh = (0.0, 0.0)
    for f in flags.split():
        k, _, v = f.partition("=")
        if k == "--clear-shift":
            sh = tuple(float(q) for q in v.split(","))
    return dec, sh, calib


def log_selfcal(row):
    """Append a Gemini-estimate vs measured-grasp row (selfcal dataset)."""
    try:
        with (ROOT / "motions/gemini_log/selfcal_runs.jsonl").open("a") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
    except Exception as e:  # noqa: BLE001
        log(f"selfcal log failed: {e}")


def ov_grab(path):
    """Overview-2 frame via LiveKit (uv subprocess) -> path or None."""
    import os
    import subprocess
    try:
        env = dict(os.environ)
        for name in (".env", ".livekit.env"):
            f = ROOT / name
            if f.exists():
                for line in f.read_text().splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        env.setdefault(k.replace("export ", "").strip(), v.strip().strip('"').strip("'"))
        subprocess.run(["uv", "run", "-q", "--with", "livekit", "--with", "livekit-api", "--with", "opencv-python-headless",
                        "--with", "numpy", "python", "-I", str(ROOT / "scripts/lk_overview_grab.py"), "station-d57093ff42f6",
                        "overview-2", str(path), "1"], env=env, capture_output=True, timeout=45)
        return path if Path(path).exists() else None
    except Exception:  # noqa: BLE001
        return None


def cup_shift_px(before, after, roi=(560, 40, 760, 220)):
    """Dark cup-body blob centroid shift (px) between two overview frames, or None."""
    import cv2
    import numpy as np
    out = []
    for f in (before, after):
        im = None if f is None else cv2.imread(str(f))
        if im is None:
            return None
        x0, y0, x1, y1 = roi
        m = (cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) < 70).astype(np.uint8)
        n, _, st_, c = cv2.connectedComponentsWithStats(m)
        if n < 2:
            return None
        i = 1 + int(np.argmax(st_[1:, 4]))
        out.append(c[i])
    return float(np.hypot(*(out[1] - out[0])))


def cup_upright(before, after, roi=(560, 40, 760, 220)):
    """Black cup still upright in its spot? Dark-blob area ratio and centroid shift vs the pre-run overview.
    -> (True|False|None, reason). None = no frames (check skipped)."""
    import cv2
    import numpy as np
    st_ = []
    for f in (before, after):
        im = None if f is None else cv2.imread(str(f))
        if im is None:
            return None, "no overview frame"
        x0, y0, x1, y1 = roi
        m = (cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) < 70).astype(np.uint8)
        n, _, s, c = cv2.connectedComponentsWithStats(m)
        if n < 2:
            return False, "no dark cup blob"
        i = 1 + int(np.argmax(s[1:, 4])); st_.append((s[i, 4], c[i]))
    r = st_[1][0] / max(1, st_[0][0]); sh = float(np.hypot(*(st_[1][1] - st_[0][1])))
    ok = 0.6 <= r <= 1.6 and sh <= 25.0
    return ok, f"area ratio {r:.2f}, centroid shift {sh:.1f} px -> {'upright' if ok else 'NOT upright'}"


def green_c(path):
    """Green strip centroid in a wrist frame (px) or None."""
    import cv2
    import numpy as np
    im = cv2.imread(str(path))
    if im is None:
        return None
    m = cv2.inRange(cv2.cvtColor(im, cv2.COLOR_BGR2HSV), np.array((40, 60, 60)), np.array((86, 255, 255)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, st_, c = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st_[1:, 4]))
    return None if st_[i, 4] < 800 else [round(float(c[i][0]), 1), round(float(c[i][1]), 1)]


def main():
    global DRY, LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from-grasp", action="store_true", help="already at the handle (open): continue from the current pose")
    ap.add_argument("--stop-at-pre", action="store_true", help="stop at the grasp pose (open) after the wrist frame")
    ap.add_argument("--from-zc", type=float, default=None, help="commanded z at the grasp pose (from the --stop-at-pre run)")
    ap.add_argument("--from-xy", default=None, help="commanded grasp XY 'x,y' for --from-grasp")
    ap.add_argument("--pour-ccw", type=float, default=0.0,
                    help="pour at cup_on_plate instead of placing: rotate jaw yaw by this many deg (+ = CCW seen along the approach)")
    ap.add_argument("--pour-speed", type=float, default=12.0)
    ap.add_argument("--fast", action="store_true", help="free-space moves 20 deg/s, near-object transit 15 (caps: 20 free / 15 near)")
    ap.add_argument("--first-pause", type=float, default=3.0)
    ap.add_argument("--pour-min-open", type=float, default=0.018, help="pour slip: abort below this opening")
    ap.add_argument("--pour-max-drop", type=float, default=0.012, help="pour slip: abort if the opening drops more than this")
    ap.add_argument("--dip-mm", type=float, default=10.0, help="after the release, descend this far (slow, non-fatal stop) before withdrawing; 0 -> 10")
    ap.add_argument("--fine", action="store_true", help="old fine-stepped motion (default: few key points, 17:36)")
    ap.add_argument("--sag-ff", type=float, default=9.0, help="z feed-forward at the standoff (smooth mode)")
    ap.add_argument("--doubt-open", type=float, default=0.0, help="(off by default: G1 good grip = 0.0442) close opening above this = doubtful")
    ap.add_argument("--doubt-drop", type=float, default=0.008, help="opening drop close->pour start above this = doubtful (no roll)")
    ap.add_argument("--lift-verify", choices=["off", "log", "gate"], default="log",
                    help="overview cup-shift check around the test lift (gate: not lifted -> release at the spot, CUP_NOT_LIFTED)")
    ap.add_argument("--lift-verify-px", type=float, default=3.0)
    ap.add_argument("--gemini", action="store_true", help="opt-in: Gemini absolute correction onto --grasp-pose before the run")
    ap.add_argument("--gemini-max-mm", type=float, default=20.0)
    ap.add_argument("--lean", action="store_true", help="minimal waypoints: <=3 fine steps at the grasp and at the put-back")
    ap.add_argument("--pour-adjust-fwd", type=float, default=0.0, help="extra pour shift forward (gripper frame, mm)")
    ap.add_argument("--pour-adjust-left", type=float, default=0.0, help="extra pour shift left (gripper frame, mm)")
    ap.add_argument("--pour-slow-start", type=float, default=30.0, help="first N deg of the roll at --pour-slow-speed (0 = off)")
    ap.add_argument("--pour-slow-speed", type=float, default=6.0)
    ap.add_argument("--upright-check", action="store_true", help="overview check that the black cup is upright after the put-back")
    ap.add_argument("--gemini-clear", action="store_true", help="opt-in: shift the pour pose by Gemini's clear-cup move")
    ap.add_argument("--clear-max-mm", type=float, default=60.0)
    ap.add_argument("--strip-gate", action="store_true",
                    help="old wrist green-strip lift gate (off: misfires on the box's green lines, A22 343 px); log only")
    ap.add_argument("--doubt-shift-px", type=float, default=15.0, help="lift-test strip shift above this = doubtful grip")
    ap.add_argument("--grasp-pose", default="cup_grasp_a22", help="pose name in poses.json (default cup_grasp_a22: user 17:43 good grasp)")
    ap.add_argument("--pour-left-mm", type=float, default=0.0, help="shift the pour pose along the gripper's left")
    ap.add_argument("--min-grip", type=float, default=0.018, help="weak-grip gate: opening after the close")
    ap.add_argument("--pour-hold", type=float, default=2.0)
    ap.add_argument("--shift-right-mm", type=float, default=0.0)
    ap.add_argument("--deeper-mm", type=float, default=0.0)
    ap.add_argument("--lift-test", action="store_true", help="judge the grasp by a 10 mm test lift + wrist strip shift")
    ap.add_argument("--max-strip-shift-px", type=float, default=60.0)
    ap.add_argument("--raise-mm", type=float, default=0.0, help="raise before closing (3 mm steps, upward only)")
    ap.add_argument("--poses", default="motions/teach/teach1/poses.json")
    ap.add_argument("--standoff-mm", type=float, default=45.0)
    ap.add_argument("--raise-z", type=float, default=210.0, help="measured z to reach before the carry")
    ap.add_argument("--descend-mm", type=float, default=20.0)
    ap.add_argument("--open", type=float, default=0.5)
    ap.add_argument("--min-held-opening", type=float, default=0.01)
    ap.add_argument("--max-open-drop", type=float, default=0.008)
    a = ap.parse_args()
    DRY = a.dry_run
    out = Path(f"/tmp/rua-agent/taught/{a.run}"); out.mkdir(parents=True, exist_ok=True)
    LOGF = open(out / "log.txt", "a")
    P = {p["pose"]: p for p in json.loads((ROOT / a.poses).read_text())["poses"]}
    global FS, NS
    FS, NS = (20, 15) if a.fast else (12, 8)    # hard caps: <=20 deg/s free space, <=15 near objects
    global FE
    FE = 20 if not a.fine else FS               # empty-gripper free-space transfers (cup carries stay at FS: A15 lesson)
    if a.fast:
        a.pour_speed = min(a.pour_speed, 15.0)
    G, D = P[a.grasp_pose], P["cup_on_plate"]
    g, og, jg = (G["tool"].get("commanded_mm", G["tool"]["position_mm"]),
                 G["tool"].get("commanded_orientation", G["tool"]["orientation"]), G["joints_deg"])
    log(f"grasp pose {a.grasp_pose}: target {g}")
    gem = None
    if a.gemini and not a.from_grasp:         # opt-in Gemini correction onto the taught grasp pose (fallback: taught)
        flags, calib = run_gemini_calib("cup", a.grasp_pose, a.gemini_max_mm)
        log(f"GEMINI: {calib} -> flags '{flags}'")
        gem = dict(calib=calib, flags=flags)
        for f in flags.split():
            k, _, v = f.partition("=")
            if k == "--shift-right-mm":
                a.shift_right_mm += float(v)
            elif k == "--deeper-mm":
                a.deeper_mm += float(v)
        if not flags:
            log("GEMINI: no correction applied (SKIP / > cap / failed) -> taught pose")
    d, od = D["tool"]["position_mm"], D["tool"]["orientation"]
    clear_info = None
    clear_follow = None
    if a.gemini_clear:                         # the clear cup moved -> pour pose follows it (no fallback: abort)
        dec, sh, calib = run_clear_calib(a.clear_max_mm)
        log(f"GEMINI CLEAR: {calib} -> {dec} shift {sh}")
        clear_info = dict(decision=dec, shift=sh, calib=calib)
        if dec in ("APPLY", "INPLACE") and any(sh):
            clear_follow = sh                   # applied after the pour-left (proven pose = taught + left), see below
    if a.pour_left_mm:                         # gripper's LEFT at the pour pose = (-ay, ax) of its approach
        ax_, ay_ = od["approach"][0], od["approach"][1]; m_ = math.hypot(ax_, ay_)
        d = [d[0] - a.pour_left_mm * ay_ / m_, d[1] + a.pour_left_mm * ax_ / m_, d[2]]
        # 5-DOF: the approach must stay radial from the pan axis -> re-aim it (pan changes ~3 deg, roll unchanged)
        hz = math.hypot(*od["approach"][:2]); rx_, ry_ = d[0] - PAN[0], d[1] - PAN[1]; rn_ = math.hypot(rx_, ry_)
        od = dict(od, approach=[hz * rx_ / rn_, hz * ry_ / rn_, od["approach"][2]])
        log(f"pour pose shifted {a.pour_left_mm} mm to the gripper's left -> {[round(v, 1) for v in d]}, approach {od['approach']}")
    if clear_follow:                           # keep the clear cup fixed in the gripper frame (not a plain translation)
        c0 = CLEAR_PROVEN_CENTER; c1 = [c0[0] + clear_follow[0], c0[1] + clear_follow[1]]
        d_plain = [d[0] + clear_follow[0], d[1] + clear_follow[1]]
        d = follow_target(d, c0, c1); od = reaim(od, d)
        if a.pour_adjust_fwd or a.pour_adjust_left:   # A26: sugar landed ~5-6 cm short + ~2.5 cm right -> measured miss
            d = pour_adjust(d, a.pour_adjust_fwd, a.pour_adjust_left); od = reaim(od, d)
        log(f"pour pose follows the clear cup {c0} -> {[round(v, 1) for v in c1]}: {[round(v, 1) for v in d]} "
            f"(plain translation would be {[round(v, 1) for v in d_plain]}), approach {[round(v, 4) for v in od['approach']]}")
    ux, uy = g[0] - PAN[0], g[1] - PAN[1]; n = math.hypot(ux, uy); ux, uy = ux / n, uy / n
    if a.shift_right_mm or a.deeper_mm:
        rx, ry = uy, -ux                       # gripper's RIGHT facing the advance direction
        g = [g[0] + a.deeper_mm * ux + a.shift_right_mm * rx, g[1] + a.deeper_mm * uy + a.shift_right_mm * ry, g[2]]
        ux, uy = g[0] - PAN[0], g[1] - PAN[1]; n = math.hypot(ux, uy); ux, uy = ux / n, uy / n
        az_ = og["approach"][2]; hz = math.sqrt(max(0.0, 1 - az_ * az_))
        og = dict(og, approach=[hz * ux, hz * uy, az_])   # radial again at the shifted point (5-DOF arm)
        log(f"shifted grasp target: right {a.shift_right_mm} mm, deeper {a.deeper_mm} mm -> {[round(v, 1) for v in g]}")
    S = [g[0] - a.standoff_mm * ux, g[1] - a.standoff_mm * uy, g[2]]
    res = {"run": a.run, "result": None}
    try:
        if clear_info:
            res["clear"] = clear_info
            if clear_info["decision"] not in ("APPLY", "INPLACE"):
                raise Abort(f"clear cup not located / moved too far ({clear_info['decision']}): not picking")
        cur = pos()
        log(f"start {cur}; grasp {g}; standoff {[round(v, 1) for v in S]}; place {d}")
        # ---- previews (all before any motion)
        steps = [a.standoff_mm - 30.0] + [a.standoff_mm - 30.0 + 5.0 * k for k in range(1, 7)]   # 15, 20 ... 45
        if a.lean:                   # 18:15 lead: one move to ~20 mm short, then <= 2 fine advance steps (+1 z-up)
            steps = [a.standoff_mm - 20.0, a.standoff_mm - 10.0, a.standoff_mm]
        # user 17:42: keep the FINE grasp phase (advance steps, z loop to 2 mm, put-back steps); smooth the rest
        preview([S[0], S[1], 150.0], og, "standoff_high")
        preview(S, og, "standoff")
        for s in steps:
            preview([S[0] + s * ux, S[1] + s * uy, g[2]], og, f"adv{s:.0f}")
        preview([g[0], g[1], g[2] + 10], og, "lift")
        preview([g[0], g[1], a.raise_z + 12], og, "raise")
        preview([d[0], d[1], a.raise_z + 10], od, "over")
        for k in range(0, int(a.descend_mm / 5) + 2):
            preview([d[0], d[1], d[2] - 5 * k], od, f"descend{k}")
        if a.pour_ccw:
            for k in range(1, int(math.ceil(abs(a.pour_ccw) / 30.0)) + 1):
                kk = a.pour_ccw * k / math.ceil(abs(a.pour_ccw) / 30.0)
                preview(d, dict(od, jaw_yaw_degrees=od["jaw_yaw_degrees"] + kk), f"pour{kk:+.0f}")
        back = [d[0] - 25 * (d[0] - PAN[0]) / math.hypot(d[0] - PAN[0], d[1]), d[1] - 25 * d[1] / math.hypot(d[0] - PAN[0], d[1]), d[2] + 10]
        preview(back, od, "back_off")
        if a.dry_run:
            log("dry run: previews only")
            res["result"] = "DRY_OK"
            return
        if a.upright_check:              # pre-run overview for the after-put-back upright check
            res["ov_start"] = ov_grab(out / "ov_start.jpg")
        # ---- standoff
        gx, gy = g[0], g[1]          # COMMANDED grasp XY
        if not a.from_grasp:
            gripper(a.open)
            cur = pos()
            if math.dist(cur[:2], S[:2]) > 5.0:
                if a.fine or cur[2] < 140.0:
                    move([cur[0], cur[1], max(cur[2], 150.0)], og, FE, "up")
                move([S[0], S[1], 150.0], og, FE, "standoff_high")
            # converge the MEASURED z to the taught z at the standoff (finish with an upward move)
            zc = g[2] if a.fine else g[2] + a.sag_ff
            got = move([S[0], S[1], zc], og, 8, "standoff")
            for _ in range(2 if a.lean else 4):
                if abs(got[2] - g[2]) <= 1.5:
                    break
                zc += g[2] - got[2]
                got = move([S[0], S[1], zc], og, 6, "standoff z")
            log(f"standoff measured {got}, cmd z {zc:.1f} (ff {zc - g[2]:+.1f})")
            for s_ in steps:
                got = move([S[0] + s_ * ux, S[1] + s_ * uy, zc], og, 8 if s_ <= a.standoff_mm - 30 else 5, f"adv{s_:.0f}")
            for _ in range(1 if a.lean else 3):           # upward-only correction at the grasp (A21: 1 pass left it 4 mm low)
                if got[2] >= g[2] - 2.0:
                    break
                zc += g[2] - got[2]
                got = move([g[0], g[1], zc], og, 4, "grasp z up")
            log(f"at grasp: measured {got} vs taught {g}: xy {math.dist(got[:2], g[:2]):.1f} mm, dz {got[2] - g[2]:+.1f}")
            H("camera", "snapshot", "--out", str(out / "wrist_pre.jpg"), "wrist")
            if a.stop_at_pre:
                res["result"] = "AT_PRE"; res["pre"] = got; res["zc"] = zc
                return
        else:
            got = pos()
            zc = a.from_zc if a.from_zc else got[2] + 5.0
            if a.from_xy:
                gx, gy = [float(v) for v in a.from_xy.split(",")]
            log(f"from grasp: measured {got}, cmd z {zc:.1f}")
        if a.raise_mm > 0:
            n_ = int(math.ceil(a.raise_mm / 3.0))
            for k in range(n_):
                dz = min(3.0, a.raise_mm - 3.0 * k)
                zc += dz
                got = move([gx, gy, zc], og, 3, f"raise{k}")
            H("camera", "snapshot", "--out", str(out / "wrist_raised.jpg"), "wrist")
        zc_grasp = zc
        z_grasp_meas = got[2]
        OPEN_GUARD["xy"], OPEN_GUARD["zmax"] = [got[0], got[1]], got[2] + 10.0
        res["grasp_tool_mm"] = got
        # ---- close
        gc = gripper(0.0)
        OPEN_GUARD["held"] = True
        time.sleep(0.5)
        o1 = opening()
        log(f"CLOSE: kind {gc.get('kind')} opening {o1:.4f}")
        res["close_opening"] = o1
        if a.min_grip and (o1 < a.min_grip or gc.get("kind") != "stopped_short"):
            # no-go: empty close = 0.0114 'reached' (A9); good grips 0.0356/0.0363 (A10/A11), 0.0235 (A12, user-confirmed
            # gripped) -> GRIPPED = stopped_short AND opening >= 0.018
            res["grasp_ok"] = False
            gripper(a.open)
            time.sleep(0.5)
            move([S[0], S[1], zc], og, 6, "back out")
            raise Abort(f"NO-GO weak/empty grip: kind {gc.get('kind')} opening {o1:.4f} < {a.min_grip}; released, backed out")
        if a.lift_test:
            H("camera", "snapshot", "--out", str(out / "wrist_closed.jpg"), "wrist")
            c1 = green_c(out / "wrist_closed.jpg")
            ovb = ov_grab(out / "ov_closed.jpg") if a.lift_verify != "off" else None
            gt = move([gx, gy, zc + (20 if a.lift_verify != "off" else 10)], og, 4, "test lift")
            if a.lift_verify != "off":
                time.sleep(1.0)
                ova = ov_grab(out / "ov_lifted.jpg")
                shp = cup_shift_px(ovb, ova)
                res["lift_overview_shift_px"] = shp
                if shp is not None:
                    res["lift_verified"] = shp >= a.lift_verify_px
                log(f"LIFT VERIFY (overview): cup blob shift {shp} px (>= {a.lift_verify_px} = lifted) -> {res.get('lift_verified')}")
                if a.lift_verify == "gate" and res.get("lift_verified") is False:
                    move([gx, gy, zc], og, 3, "lower back")
                    gripper(a.open)
                    move([S[0], S[1], zc], og, 6, "back out")
                    res["result"] = "CUP_NOT_LIFTED"
                    raise Abort(f"CUP_NOT_LIFTED: overview cup shift {shp:.1f} px < {a.lift_verify_px}; released at the spot, backed out")
            H("camera", "snapshot", "--out", str(out / "wrist_testlift.jpg"), "wrist")
            c2 = green_c(out / "wrist_testlift.jpg")
            sh = None if (c1 is None or c2 is None) else math.hypot(c2[0] - c1[0], c2[1] - c1[1])
            log(f"LIFT TEST: strip in wrist {c1} -> {c2} (shift {sh} px), measured dz {gt[2] - got[2]:.1f}, opening {opening():.4f}")
            res["lift_test_shift_px"] = sh
            res["grasp_ok"] = res.get("lift_verified") is not False if not a.strip_gate else \
                ((sh is not None and sh <= a.max_strip_shift_px) or res.get("lift_verified") is True)
            if res.get("lift_verified") is True:   # A22: the wrist strip finder grabbed the box's green lines (343 px)
                log("LIFT TEST: overview verified the lift -> wrist strip shift is informational only")
                sh = 0.0; res["lift_test_shift_px_raw"] = res["lift_test_shift_px"]; res["lift_test_shift_px"] = 0.0
            if a.strip_gate and (sh is None or sh > a.max_strip_shift_px):
                got_ = move([gx, gy, zc], og, 3, "lower back")
                for _k in range(6):         # A22: cmd zc under load sits ~14 mm high -> step down to the measured grasp z
                    if got_[2] <= z_grasp_meas + 1.0:
                        break
                    zc -= min(5.0, got_[2] - z_grasp_meas)
                    prev_ = got_; got_ = move([gx, gy, zc], og, 3, f"lower back {_k}")
                    if prev_[2] - got_[2] < 0.8:
                        break
                gripper(a.open)
                move([S[0], S[1], zc], og, 6, "back out")
                raise Abort(f"lift test: cup did not rise with the gripper (strip shift {sh} px); released, backed out")
            got = move([gx, gy, zc], og, 3, "lower after test") if False else gt
        elif gc.get("kind") != "stopped_short" or o1 < a.min_held_opening:
            gripper(a.open)
            move([S[0], S[1], zc], og, 6, "back out")
            raise Abort(f"close did not hold the handle (kind {gc.get('kind')}, opening {o1:.4f}); backed out")
        # ---- lift + slip check
        got0 = got
        if not a.lift_test:
            got = move([gx, gy, zc + 10], og, 5, "lift")
        time.sleep(1.0)
        o2 = opening()
        log(f"LIFT: dz {got[2] - got0[2]:.1f} opening {o1:.4f} -> {o2:.4f}")
        if (not a.lift_test) and (o1 - o2 > a.max_open_drop or o2 < a.min_held_opening):
            move([gx, gy, zc], og, 4, "put back")
            gripper(a.open)
            move([S[0], S[1], zc], og, 6, "back out")
            raise Abort("grip slipping after the lift: put back and released")
        # ---- raise
        zc = a.raise_z + 8.0
        got = move([gx, gy, zc], og, NS, "raise")
        for _ in range(3 if a.fine else 1):
            if got[2] >= a.raise_z:
                break
            zc += a.raise_z - got[2] + 1.0
            got = move([gx, gy, zc], og, 6, "raise more")
        if opening() < a.min_held_opening:
            raise Abort("cup lost while raising")
        # ---- carry
        sag = zc - got[2]
        got = move([d[0], d[1], max(a.raise_z, d[2]) + sag], od, FS, "over")
        o3 = opening(); log(f"over target: measured {got}, opening {o3:.4f}")
        if o3 < a.min_held_opening:
            raise Abort("cup lost during the carry")
        if a.pour_ccw:
            # ---- POUR at the taught pose (no descent). Sign (checked from preview quaternions, xyzw): increasing
            # jaw_yaw_degrees = right-handed about -approach = COUNTER-CLOCKWISE seen looking ALONG the approach
            # (from behind the gripper); the wrist_roll joint increases with it. CCW tips the cup top to the
            # gripper's LEFT (+y when the approach is ~+x).
            zp = d[2] + sag
            got = move([d[0], d[1], zp], od, 10 if a.fast else 5, "pour pose")
            res["pour_tool_mm"] = got
            # drive the WRIST_ROLL joint directly (A8: yaw-driven pour looked < 90 deg to the user).
            # + = CCW seen along the approach from behind the gripper (same sense as +jaw yaw, checked A6).
            J0 = list(st()["measured_joints_degrees"])
            o_ref = opening()
            n_ = max(1, int(math.ceil(abs(a.pour_ccw) / 30.0)))
            log(f"pour start: joints {J0}, opening {o_ref:.4f}")
            done = 0
            rolls = []
            targets = [a.pour_ccw * k / n_ for k in range(1, n_ + 1)]
            o1_ = res.get("close_opening") or 0.0; sh_ = res.get("lift_test_shift_px") or 0.0
            drop_ = o1_ - o_ref
            doubt = is_doubtful(o1_, o_ref, sh_ if a.strip_gate else 0.0, res.get("lift_verified"), a.doubt_drop, a.doubt_open, a.doubt_shift_px)
            if not a.fine:             # one continuous roll 0 -> pour_ccw, opening read at the end; one continuous unroll
                targets = [float(a.pour_ccw)]
                if a.pour_slow_start and abs(a.pour_ccw) > a.pour_slow_start:   # A26 early spill: first 30 deg slow
                    targets = [math.copysign(a.pour_slow_start, a.pour_ccw), float(a.pour_ccw)]
            if doubt:                  # A20: grip looked off (wide close / big lift shift) -> do NOT roll; carry back, put down
                H("camera", "snapshot", "--out", str(out / "wrist_doubt.jpg"), "wrist")
                log(f"PHASE: DOUBTFUL GRIP (carry drop {drop_:.4f} > {a.doubt_drop}, close {o1_:.4f}, lift shift {sh_:.1f} px, "
                    f"overview lift {res.get('lift_verified')}) "
                    f"-> NOT pouring; carrying back to put down")
                targets = []
                res["pour_skipped"] = "doubtful grip"
            k = 0
            while k < len(targets):
                dk = targets[k]
                J = list(J0); J[4] = J0[4] + dk
                move_joints(J, a.pour_slow_speed if (k == 0 and len(targets) > 1 and a.pour_slow_start) else a.pour_speed,
                            f"roll {dk:+.0f}")
                jm = st()["measured_joints_degrees"]
                o = opening()
                rolls.append(jm[4] - J0[4])
                log(f"  pour step {k + 1}: roll target {dk:+.1f}, MEASURED roll delta {jm[4] - J0[4]:+.1f} (roll {jm[4]:.1f}), opening {o:.4f}")
                done = k + 1
                if k == 0 and len(targets) > 1 and not a.pour_slow_start:
                    log(f"PHASE: first pour step done ({dk:+.0f} deg roll); pausing {a.first_pause:g} s")
                    time.sleep(a.first_pause)
                if o < a.pour_min_open or o_ref - o > a.pour_max_drop:   # absolute rule (A15: 0.0292 was still firm)
                    log("  slip during the pour -> rotating back")
                    break
                k += 1
            else:
                H("camera", "snapshot", "--out", str(out / "wrist_pour.jpg"), "wrist")
                time.sleep(a.pour_hold)
            res["pour_roll_deltas"] = rolls
            for kk in range(done - 2, -2, -1):
                dk = targets[kk] if kk >= 0 else 0.0
                J = list(J0); J[4] = J0[4] + dk
                move_joints(J, a.pour_speed, f"unroll {dk:+.0f}")
            o = opening(); log(f"POUR done, opening {o:.4f}")
            if o < a.min_held_opening:
                raise Abort("cup lost during the pour")
            # ---- carry back and put back at the grasp spot (stepped descent, release, back out)
            if a.fine:
                got = move([d[0], d[1], max(a.raise_z, d[2]) + sag], od, NS, "up from pour")
            got = move([gx, gy, a.raise_z + sag], og, FS, "back over grasp")
            zt = zc_grasp
            zcur = a.raise_z + sag
            if a.fine:
                while zcur - 5.0 > zt + 15.0:
                    zcur -= 10.0
                    got = move([gx, gy, zcur], og, NS, "lower")
            else:                      # one lowering move to ~15 mm above the grasp, then <= 2 put-back steps
                zcur = zt + 15.0
                got = move([gx, gy, zcur], og, NS, "lower")
            for k in range(3 if a.lean else 10):   # down to the MEASURED grasp height (+1), floor 10 mm below the grasp cmd
                prev = got
                if got[2] <= z_grasp_meas + 1.0:
                    break
                zcur = max(zt - 10.0, zcur - min(10.0 if a.lean else 5.0, got[2] - z_grasp_meas))
                try:
                    got = move([gx, gy, zcur], og, 4, f"putback{k}")
                except Abort as e:       # A13: IK stall ~1 mm above the grasp z -> treat as placed (still at the spot)
                    log(f"  put-back step {k} unreachable ({str(e)[:80]}); releasing at measured {pos()}")
                    zcur = zcur + 5.0
                    break
                log(f"  put-back step {k}: cmd {zcur:.1f} measured {got[2]:.1f} (grasp measured {z_grasp_meas:.1f})")
                if prev[2] - got[2] < 0.8 or zcur <= zt - 10.0:
                    break
            gripper(a.open)
            time.sleep(0.5)
            # user: open -> ~5 mm down slowly (stop on contact) -> straight back 40 mm along the approach -> then up
            H("camera", "snapshot", "--out", str(out / "wrist_open.jpg"), "wrist")
            dip = release_dip_mm(a.dip_mm)
            zd = zcur - dip
            try:
                got = move([gx, gy, zd], og, 3, f"release dip {dip:g}")
            except Abort as e:
                log(f"  release dip stopped ({e}); continuing")
                zd = pos()[2] + (zcur - got[2])
            hz = math.hypot(og["approach"][0], og["approach"][1])
            bx, by = gx - 40.0 * og["approach"][0] / hz, gy - 40.0 * og["approach"][1] / hz
            H("camera", "snapshot", "--out", str(out / "wrist_dip.jpg"), "wrist")
            move([bx, by, zd + 5.0], og, 5, "withdraw 40 along approach (+5 rise)")
            H("camera", "snapshot", "--out", str(out / "wrist_withdrawn.jpg"), "wrist")
            move([bx, by, 150.0], og, FE, "retreat up")
            if a.upright_check:              # A26: black cup tipped at the put-back -> verify on the overview, stop the chain
                ova = ov_grab(out / "ov_after_putback.jpg")
                ok, why = cup_upright(res.get("ov_start"), ova)
                res["upright_check"] = why
                log(f"UPRIGHT CHECK (overview): {why}")
                if ok is False:
                    res["result"] = "CUP_NOT_UPRIGHT_AFTER_PUTBACK"
                    return
            if res.get("result") == "CUP_NOT_UPRIGHT_AFTER_PUTBACK":
                return
            res["result"] = ("NOT_POURED_DOUBTFUL_GRIP_RETURNED" if not targets else
                             "POURED_AND_RETURNED" if done == len(targets) else "POUR_INCOMPLETE_RETURNED")
            return
        # ---- stepped descent from the taught height
        zc = d[2] + sag
        got = move([d[0], d[1], zc], od, 5, "taught place")
        z_goal = d[2] - a.descend_mm
        for k in range(8):
            if got[2] <= z_goal + 0.5:
                break
            prev = got
            zc -= 5.0
            got = move([d[0], d[1], zc], od, 4, f"descend{k}")
            log(f"  descend {k}: cmd {zc:.1f} measured {got[2]:.1f} (moved {prev[2] - got[2]:.1f})")
            if prev[2] - got[2] < 1.0:
                log("  z stall/contact -> release here")
                break
        res["release_measured"] = got
        # ---- release + retreat
        gripper(a.open)
        time.sleep(0.5)
        got = move([d[0], d[1], got[2] + 30.0 + sag], od, 6, "rise 30")
        move(back, od, 8, "back off")
        res["result"] = "PLACED"
    except Abort as e:
        res["result"] = f"ABORT: {e}"
        log(f"ABORT: {e}")
    finally:
        if a.gemini:
            log_selfcal(dict(run=a.run, time=time.strftime("%F %T"), target="cup", pose=a.grasp_pose, gemini=locals().get("gem"),
                             grasp_tool_mm=res.get("grasp_tool_mm"), close_opening=res.get("close_opening"),
                             lifted=res.get("lift_verified"), result=res.get("result")))
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
        log(f"RESULT {res['result']}  files: {out}")


if __name__ == "__main__":
    main()
