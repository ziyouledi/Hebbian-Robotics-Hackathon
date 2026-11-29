"""Aim the wrist camera at the green label: image-based servoing on shoulder_pan (left/right)
and wrist_flex (up/down), with gains measured on the real arm by two small probe moves.

Every arm command goes through the RUA CLI and is printed. Moves are capped at 20 deg/s and
each correction step at 8 deg. Stops when the label is within --tol px of the target pixel.

  .venv/bin/python scripts/aim_green.py [--target-u 640 --target-v 360] [--tol 25] [--max-iter 8]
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hackathon.vision import detect_color_sticker  # noqa: E402

RUA = Path.home() / "tools/rua-0.1.11"
OUT = Path("/tmp/rua-agent/aim")
SPEED = "20"
MIN_AREA = 800.0  # px at 1280x720: rejects small false hits like the red tray edge


def cli(*args: str) -> dict:
    print("$ hebbian-rua " + " ".join(args), flush=True)
    p = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", *args],
                       cwd=RUA, capture_output=True, text=True)
    out = p.stdout.strip() or p.stderr.strip()
    try:
        d = json.loads(out)
    except json.JSONDecodeError:
        d = {"raw": out}
    if p.returncode != 0:
        sys.exit(f"  FAILED exit={p.returncode}: {out[:500]}")
    return d


def state() -> dict:
    p = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", "state"],
                       cwd=RUA, capture_output=True, text=True, check=True)
    return json.loads(p.stdout)["arms"][0]


def look(tag: str):
    path = OUT / f"{tag}.jpg"
    cli("camera", "snapshot", "wrist", "--out", str(path))
    time.sleep(0.05)
    img = cv2.imread(str(path))
    d = detect_color_sticker(img, "green", min_area_px=MIN_AREA)
    if d is not None:
        cv2.circle(img, (int(d.cx), int(d.cy)), 12, (0, 0, 255), 3)
    cv2.imwrite(str(path), img)
    print(f"  green: {'NOT FOUND' if d is None else f'({d.cx:.0f},{d.cy:.0f}) area={d.area_px:.0f}'}")
    return d


def move(joints: list[float], rev: int) -> list[float]:
    r = cli("move-joints", "arm", "--joints-degrees", ",".join(f"{j:.2f}" for j in joints),
            "--speed-degrees-per-second", SPEED, "--expected-revision", f"arm={rev}")
    c = r.get("completion", {})
    got = r.get("achieved", {}).get("joints_degrees", joints)
    print(f"  {c.get('outcome')} {c.get('detail') or ''} -> {got}")
    time.sleep(0.4)  # let the camera frame catch up
    return got


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target-u", type=float, default=640)
    ap.add_argument("--target-v", type=float, default=360)
    ap.add_argument("--tol", type=float, default=25)
    ap.add_argument("--max-iter", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    st = state()
    if st["mode"] != "holding":
        sys.exit(f"arm is {st['mode']}; enable it first")
    rev = st["revision"]
    j = list(st["measured_joints_degrees"])
    d0 = look("00_start")
    if d0 is None:
        sys.exit("green label not in view; point the camera roughly at it first")

    # Probe gains (px per degree) with two small moves toward the label.
    pan_step = 4.0  # small enough that the label stays in view either way; sign is measured
    j1 = move([j[0] + pan_step, *j[1:]], rev)
    d1 = look("01_probe_pan")
    flex_step = 4.0
    j2 = move([j1[0], j1[1], j1[2], j1[3] + flex_step, j1[4]], rev)
    d2 = look("02_probe_flex")
    if d1 is None or d2 is None:
        sys.exit("lost the label during probing; stopping (arm holds)")
    gu = (d1.cx - d0.cx) / (j1[0] - j[0])  # du per deg pan
    gv = (d2.cy - d1.cy) / (j2[3] - j1[3])  # dv per deg wrist_flex
    print(f"measured gains: {gu:+.1f} px/deg (pan->u), {gv:+.1f} px/deg (wrist_flex->v)")
    if abs(gu) < 2 or abs(gv) < 2:
        sys.exit("gain too small to servo safely; stopping")

    j, d = j2, d2
    for i in range(a.max_iter):
        eu, ev = d.cx - a.target_u, d.cy - a.target_v
        print(f"iter {i}: error du={eu:+.0f}px dv={ev:+.0f}px")
        if abs(eu) <= a.tol and abs(ev) <= a.tol:
            print(f"AIMED: label at ({d.cx:.0f},{d.cy:.0f}), joints {j}")
            print(f"snapshots in {OUT}")
            return
        dpan = max(-8.0, min(8.0, -eu / gu))
        dflex = max(-8.0, min(8.0, -ev / gv))
        j = move([j[0] + dpan, j[1], j[2], j[3] + dflex, j[4]], rev)
        d = look(f"{i + 3:02d}_iter")
        if d is None:
            sys.exit("lost the label; stopping (arm holds)")
    print(f"not converged after {a.max_iter} iterations; last error du={eu:+.0f} dv={ev:+.0f}")


if __name__ == "__main__":
    main()
