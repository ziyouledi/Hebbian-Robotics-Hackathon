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


def gripper(x):
    d = H("gripper", "arm", f"{x:g}", "--expected-revision", "arm=0", motion=True)
    c = d.get("completion") or {}
    g = c.get("gripper") or {}
    log(f"  -> gripper {x}: {c.get('outcome')} {g}")
    return g


def main():
    global DRY, LOGF
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--from-grasp", action="store_true", help="already at the handle (open): continue from the current pose")
    ap.add_argument("--stop-at-pre", action="store_true", help="stop at the grasp pose (open) after the wrist frame")
    ap.add_argument("--from-zc", type=float, default=None, help="commanded z at the grasp pose (from the --stop-at-pre run)")
    ap.add_argument("--from-xy", default=None, help="commanded grasp XY 'x,y' for --from-grasp")
    ap.add_argument("--raise-mm", type=float, default=0.0, help="raise before closing (3 mm steps, upward only)")
    ap.add_argument("--poses", default="motions/teach/teach1/poses.json")
    ap.add_argument("--standoff-mm", type=float, default=45.0)
    ap.add_argument("--raise-z", type=float, default=210.0, help="measured z to reach before the carry")
    ap.add_argument("--descend-mm", type=float, default=20.0)
    ap.add_argument("--open", type=float, default=0.5)
    ap.add_argument("--min-held-opening", type=float, default=0.01)
    ap.add_argument("--max-open-drop", type=float, default=0.004)
    a = ap.parse_args()
    DRY = a.dry_run
    out = Path(f"/tmp/rua-agent/taught/{a.run}"); out.mkdir(parents=True, exist_ok=True)
    LOGF = open(out / "log.txt", "a")
    P = {p["pose"]: p for p in json.loads((ROOT / a.poses).read_text())["poses"]}
    G, D = P["cup_grasp"], P["cup_on_plate"]
    g, og, jg = G["tool"]["position_mm"], G["tool"]["orientation"], G["joints_deg"]
    d, od = D["tool"]["position_mm"], D["tool"]["orientation"]
    ux, uy = g[0] - PAN[0], g[1] - PAN[1]; n = math.hypot(ux, uy); ux, uy = ux / n, uy / n
    S = [g[0] - a.standoff_mm * ux, g[1] - a.standoff_mm * uy, g[2]]
    res = {"run": a.run, "result": None}
    try:
        cur = pos()
        log(f"start {cur}; grasp {g}; standoff {[round(v, 1) for v in S]}; place {d}")
        # ---- previews (all before any motion)
        steps = [a.standoff_mm - 30.0] + [a.standoff_mm - 30.0 + 5.0 * k for k in range(1, 7)]   # 15, 20 ... 45
        preview([S[0], S[1], 150.0], og, "standoff_high")
        preview(S, og, "standoff")
        for s in steps:
            preview([S[0] + s * ux, S[1] + s * uy, g[2]], og, f"adv{s:.0f}")
        preview([g[0], g[1], g[2] + 10], og, "lift")
        preview([g[0], g[1], a.raise_z + 12], og, "raise")
        preview([d[0], d[1], a.raise_z + 10], od, "over")
        for k in range(0, int(a.descend_mm / 5) + 2):
            preview([d[0], d[1], d[2] - 5 * k], od, f"descend{k}")
        back = [d[0] - 25 * (d[0] - PAN[0]) / math.hypot(d[0] - PAN[0], d[1]), d[1] - 25 * d[1] / math.hypot(d[0] - PAN[0], d[1]), d[2] + 10]
        preview(back, od, "back_off")
        if a.dry_run:
            log("dry run: previews only")
            res["result"] = "DRY_OK"
            return
        # ---- standoff
        gx, gy = g[0], g[1]          # COMMANDED grasp XY
        if not a.from_grasp:
            gripper(a.open)
            cur = pos()
            if math.dist(cur[:2], S[:2]) > 5.0:
                move([cur[0], cur[1], max(cur[2], 150.0)], og, 12, "up")
                move([S[0], S[1], 150.0], og, 12, "standoff_high")
            # converge the MEASURED z to the taught z at the standoff (finish with an upward move)
            zc = g[2]
            got = move([S[0], S[1], zc], og, 8, "standoff")
            for _ in range(4):
                if abs(got[2] - g[2]) <= 1.5:
                    break
                zc += g[2] - got[2]
                got = move([S[0], S[1], zc], og, 6, "standoff z")
            log(f"standoff measured {got}, cmd z {zc:.1f} (ff {zc - g[2]:+.1f})")
            for s_ in steps:
                got = move([S[0] + s_ * ux, S[1] + s_ * uy, zc], og, 8 if s_ <= a.standoff_mm - 30 else 5, f"adv{s_:.0f}")
            for _ in range(3):           # upward-only correction at the grasp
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
        # ---- close
        gc = gripper(0.0)
        time.sleep(0.5)
        o1 = opening()
        log(f"CLOSE: kind {gc.get('kind')} opening {o1:.4f}")
        if gc.get("kind") != "stopped_short" or o1 < a.min_held_opening:
            gripper(a.open)
            move([S[0], S[1], zc], og, 6, "back out")
            raise Abort(f"close did not hold the handle (kind {gc.get('kind')}, opening {o1:.4f}); backed out")
        # ---- lift + slip check
        got0 = got
        got = move([gx, gy, zc + 10], og, 5, "lift")
        time.sleep(1.0)
        o2 = opening()
        log(f"LIFT: dz {got[2] - got0[2]:.1f} opening {o1:.4f} -> {o2:.4f}")
        if o1 - o2 > a.max_open_drop or o2 < a.min_held_opening:
            move([gx, gy, zc], og, 4, "put back")
            gripper(a.open)
            move([S[0], S[1], zc], og, 6, "back out")
            raise Abort("grip slipping after the lift: put back and released")
        # ---- raise
        zc = a.raise_z + 8.0
        got = move([gx, gy, zc], og, 8, "raise")
        for _ in range(3):
            if got[2] >= a.raise_z:
                break
            zc += a.raise_z - got[2] + 1.0
            got = move([gx, gy, zc], og, 6, "raise more")
        if opening() < a.min_held_opening:
            raise Abort("cup lost while raising")
        # ---- carry
        sag = zc - got[2]
        got = move([d[0], d[1], max(a.raise_z, d[2]) + sag], od, 10, "over")
        o3 = opening(); log(f"over target: measured {got}, opening {o3:.4f}")
        if o3 < a.min_held_opening:
            raise Abort("cup lost during the carry")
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
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
        log(f"RESULT {res['result']}  files: {out}")


if __name__ == "__main__":
    main()
