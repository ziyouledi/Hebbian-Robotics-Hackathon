"""Prototype: read the liquid volume in a clear cup in front of a blue backdrop, with no ROI and no
reference frame, so the phone or the cup can move between pours.

Per frame:
  1. blue backdrop = largest blue region; only look inside its bounding box
  2. liquid = not-blue pixels there (tea is dark orange, milk tea is pale), cleaned with a morphological
     open so thin rim/wall highlights drop out; keep the largest blob
  3. rows of that blob wider than half its median width are "liquid rows"; meniscus = top of the run
     that reaches the bottom; cup bottom = bottom of that run
  4. scale: the liquid's width just above the bottom is the cup's inner bottom diameter (mm known),
     so mm/px follows the phone moving closer or further
  5. height (mm) -> volume (ml) with the cup's frustum shape

    python scripts/milk_level_proto.py traces/level_calib/raw_122113.mp4 --step 3 --csv out.csv
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

# Clear cup (sim's measured dims): rim 69 mm, base 50 mm, height 75 mm, about 210 ml.
CUP_BOTTOM_MM = 50.0
CUP_TOP_MM = 69.0
CUP_HEIGHT_MM = 75.0
# Height correction fitted on traces/level_calib/raw_122113.mp4 (tea 100 ml, then +20 ml milk x3):
# h_true = CALIB_A * h_measured + CALIB_B. Absorbs the thick cup base and refraction at the bottom.
# Residuals <= 3 ml, leave-one-out <= 4 ml.
CALIB_A = 0.750
CALIB_B = 4.32


def volume_ml(h_mm: float) -> float:
    r0 = CUP_BOTTOM_MM / 2
    r1 = r0 + (CUP_TOP_MM - CUP_BOTTOM_MM) / 2 * min(h_mm, CUP_HEIGHT_MM) / CUP_HEIGHT_MM
    return math.pi * h_mm / 3 * (r0 * r0 + r0 * r1 + r1 * r1) / 1000.0


def analyze(frame: np.ndarray, work_w: int = 640) -> dict | None:
    scale = work_w / frame.shape[1]
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = ((h >= 95) & (h <= 135) & (s >= 70) & (v >= 30)).astype(np.uint8)

    n, lab, stats, _ = cv2.connectedComponentsWithStats(blue, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx, by, bw, bh = stats[k, :4]
    if bw * bh < 0.05 * small.shape[0] * small.shape[1]:
        return None

    # Only inside the backdrop's outline (convex hull of the blue region), not its bounding box: the
    # clear tray shows the blue mat through it, so the box reaches the bottom of the frame.
    hull = np.zeros_like(blue)
    pts = cv2.findNonZero((lab == k).astype(np.uint8))
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    # Liquid by colour, not "not blue". Tea: H 16-19, S 200+ (dark or bright). Milk tea: H 19-21, S 150-195,
    # and as more milk goes in it pales to S ~115-135 but stays bright (V 200+). Empty cup, wall/rim and
    # tray highlights are mostly S < 60; the tea's reflection on the tray is S 77-99 but dark (V < 115).
    warm = (h >= 8) & (h <= 26)  # liquids measured H 16-21; a lime/yellow sticky note is H 31-32
    cand = (warm & ((s >= 120) | ((s >= 60) & (v >= 185))) & (hull > 0)).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = lab == k
    widths = blob.sum(axis=1)
    rows = np.flatnonzero(widths)
    if rows.size < 5:
        return None
    med = float(np.median(widths[rows]))
    wide = widths >= 0.5 * med
    bottom = int(rows[wide[rows]].max())
    top = bottom
    while top - 1 >= 0 and wide[top - 1]:
        top -= 1
    height_px = bottom - top + 1
    if height_px < 5:
        return None
    base_rows = range(max(top, bottom - max(3, height_px // 10)), bottom + 1)
    base_w = float(np.median([widths[r] for r in base_rows]))
    # Reject highlight specks and the warm glint on the cup's base ring: a cup of liquid is wide (its base
    # is ~19% of the frame here; 8% still allows the phone twice as far) and solid inside its outline.
    if base_w < 0.08 * small.shape[1]:
        return None
    run = blob[top : bottom + 1]
    cols = np.flatnonzero(run.any(axis=0))
    if run.sum() < 0.6 * run.shape[0] * (cols.max() - cols.min() + 1):
        return None
    mm_per_px = CUP_BOTTOM_MM / base_w
    h_mm = height_px * mm_per_px
    h_true_mm = CALIB_A * h_mm + CALIB_B
    xs = np.flatnonzero(blob[bottom])
    return {
        "top": top / scale,
        "bottom": bottom / scale,
        "cx": (xs.min() + xs.max()) / 2 / scale if xs.size else float("nan"),
        "base_w_px": base_w / scale,
        "height_px": height_px / scale,
        "h_mm": h_mm,
        "ml_raw": volume_ml(h_mm),
        "ml": volume_ml(h_true_mm),
        "fill": volume_ml(h_true_mm) / volume_ml(CUP_HEIGHT_MM),
        "backdrop": (bx / scale, by / scale, bw / scale, bh / scale),
        "blob": blob,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % args.step == 0:
            r = analyze(f)
            out.append({"t": round(i / fps, 2), **({k: v for k, v in r.items() if k not in ("backdrop", "blob")} if r else {})})
        i += 1
    if args.csv:
        keys = ["t", "top", "bottom", "cx", "base_w_px", "height_px", "h_mm", "ml_raw", "ml", "fill"]
        with args.csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for row in out:
                w.writerow({k: row.get(k, "") for k in keys})
    print(f"{len(out)} frames analysed")


if __name__ == "__main__":
    main()
