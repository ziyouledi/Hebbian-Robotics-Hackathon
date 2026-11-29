"""Run scripts/cup_level.py over a recording and write one CSV row per analysed frame.

    python scripts/cup_level_eval.py traces/level_calib/raw_122113.mp4 --step 3 --csv traces/level_calib/cup_level_seg.csv

Each row has the colour/geometry detector (geo_*), the segmentation network (seg_*) and the published
value (ok, ml: both present and within cup_level.SEG_TOL_Q). --no-seg runs the colour detector only.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import cv2

import cup_level

KEYS = ["q", "ml", "geo_q", "geo_ml", "seg_q", "seg_ml", "y_s_top", "y_s_tip", "arc", "edge_lr", "ws_over_a", "a", "y_rim_line", "xl", "xr"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--no-seg", action="store_true")
    args = ap.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = n = 0
    spent = 0.0
    with args.csv.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "ok", "geo_ok", "seg_ok", "reason", *KEYS])
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % args.step == 0:
                d: dict = {}
                t = time.perf_counter()
                m = cup_level.measure(f, d) if args.no_seg else cup_level.measure_seg(f, d)
                spent += time.perf_counter() - t
                n += 1
                r = dict(m or d.get("raw") or {})
                geo, seg = d.get("geo"), d.get("seg")
                if args.no_seg:
                    geo = m
                if geo:
                    r.update(geo_q=geo["q"], geo_ml=geo["ml"])
                if seg:
                    r.update(seg_q=seg["q"], seg_ml=seg["ml"])
                w.writerow([round(i / fps, 3), int(m is not None), int(geo is not None), int(seg is not None), d.get("reason", ""),
                            *[round(float(r[k]), 4) if k in r else "" for k in KEYS]])
            i += 1
    print(f"{n} frames, {1000 * spent / max(1, n):.1f} ms/frame")


if __name__ == "__main__":
    main()
