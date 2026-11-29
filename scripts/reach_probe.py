"""Empirical reach probe at bag_grasp2's orientation (tilt 25.7 deg from down, radial azimuth, jaw yaw 129.5), empty arm.
From bag_grasp2 xy at a safe z, step outward (+y, +x, diagonal) in 5 mm steps at <= 8 deg/s; preview first, then move.
A direction stops after 2 preview failures, a stopped-short/incomplete move, or 12 steps. Output: motions/reach/.
  .venv/bin/python scripts/reach_probe.py [--z 120] [--dry-run]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import taught_cup_to_plate as T  # noqa: E402

OUT = ROOT / "motions/reach"
TILT, YAW = 25.7, 129.5
START = (344.8, 142.3)
DIRS = {"+y": (0.0, 1.0), "+x": (1.0, 0.0), "diag": (math.sqrt(0.5), math.sqrt(0.5))}


def orient(x, y, tilt=TILT, yaw=YAW):
    az = math.atan2(y - T.PAN[1], x - T.PAN[0]); t = math.radians(tilt)
    return {"approach": [math.sin(t) * math.cos(az), math.sin(t) * math.sin(az), -math.cos(t)], "jaw_yaw_degrees": yaw}


def preview(p, o):
    d = T.H("preview-pose", "arm", "--position-mm", ",".join(f"{v:.1f}" for v in p), *T.orient_args(o))
    q = d["outcome"]["pose"]
    return q["position_error_mm"], q["orientation_error_degrees"], q["joints_degrees"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--z", type=float, default=120.0)
    ap.add_argument("--step", type=float, default=5.0)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    T.LOGF = open(OUT / "probe_log.txt", "a")
    rows = []
    s0 = [START[0], START[1], a.z]
    if not a.dry_run:
        T.gripper(0.5)
        cur = T.pos()
        if cur[2] < 150:
            T.move([cur[0], cur[1], 160.0], orient(cur[0], cur[1], 45), 12, "up")
        T.move([240.0, 60.0, 170.0], orient(240.0, 60.0, 45), 12, "via park")
        T.move(s0, orient(*START), 8, "probe start")
    for name, (ux, uy) in DIRS.items():
        fails = 0
        for k in range(0, a.max_steps + 1):
            p = [START[0] + k * a.step * ux, START[1] + k * a.step * uy, a.z]
            o = orient(p[0], p[1])
            err, oerr, jp = preview(p, o)
            row = dict(dir=name, k=k, cmd_x=round(p[0], 1), cmd_y=round(p[1], 1), cmd_z=a.z,
                       radius=round(math.hypot(p[0] - T.PAN[0], p[1] - T.PAN[1]), 1), preview_err_mm=err,
                       preview_ok=err <= 2.0 and oerr <= 2.0, preview_joints=jp)
            if not row["preview_ok"]:
                fails += 1
                rows.append(row); T.log(f"PROBE {name} k{k} preview FAIL err {err} joints {jp}")
                if fails >= 2:
                    break
                continue
            if not a.dry_run:
                d = T.H("move-pose", "arm", "--position-mm", ",".join(f"{v:.1f}" for v in p), *T.orient_args(o),
                        "--speed-degrees-per-second", "8", "--expected-revision", "arm=0", motion=True)
                c = d.get("completion") or {}
                got = (d.get("achieved") or {}).get("position_mm") or T.pos()
                stt = T.st()
                row.update(outcome=c.get("outcome"), stopped_short=bool(c.get("stopped_short")), was_limited=bool(c.get("was_limited")),
                           meas_x=got[0], meas_y=got[1], meas_z=got[2], meas_err_mm=round(math.dist(got, p), 1),
                           joints=stt.get("measured_joints_degrees"))
                T.log(f"PROBE {name} k{k} cmd {[round(v, 1) for v in p]} meas {got} {c.get('outcome')} err {row['meas_err_mm']}")
                rows.append(row)
                if c.get("outcome") != "completed" or c.get("stopped_short"):
                    break
            else:
                rows.append(row)
        if not a.dry_run:                      # back to the start before the next direction
            T.move(s0, orient(*START), 8, f"back to start after {name}")
    with (OUT / "reach_probe.csv").open("w", newline="") as fh:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
    (OUT / "reach_probe.json").write_text(json.dumps(dict(time=time.strftime("%F %T"), tilt=TILT, yaw=YAW, z=a.z,
                                                          start=START, dry_run=a.dry_run, rows=rows), indent=1, default=str))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    for r in rows:
        ok = r["preview_ok"] and (a.dry_run or (r.get("outcome") == "completed" and not r.get("stopped_short")))
        ax.plot(r["cmd_x"], r["cmd_y"], "o", color="g" if ok else "r", ms=6)
        if "meas_x" in r:
            ax.plot(r["meas_x"], r["meas_y"], "x", color="k", ms=4)
    ax.plot(*START, "b*", ms=14, label="bag_grasp2")
    ax.plot(346.7, 163.5, "m*", ms=14, label="Gemini bag 18:18")
    ax.plot(323.5, 153.0, "c*", ms=14, label="Gemini bag 18:20")
    ax.set_xlabel("x mm"); ax.set_ylabel("y mm"); ax.set_aspect("equal"); ax.legend(fontsize=8)
    ax.set_title(f"reach probe z={a.z:g}, tilt {TILT} yaw {YAW} (green ok, red fail, x measured)")
    fig.savefig(OUT / "reach_probe.png", dpi=110)
    for name in DIRS:
        okr = [r for r in rows if r["dir"] == name and r["preview_ok"] and (a.dry_run or r.get("outcome") == "completed")]
        last = okr[-1] if okr else None
        print(f"REACH {name}: last ok {last and (last['cmd_x'], last['cmd_y'])} radius {last and last['radius']}")


if __name__ == "__main__":
    main()
