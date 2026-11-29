"""Liquid level measured against the cup's own rim: nothing stuck on the cup, no reference frame,
no ROI, robust to the phone moving and to auto white balance.

  surface: liquid_seg.onnx mask (largest blob), its top run reaching the bottom
  rim:     above the surface, inside the cup's columns, the topmost row where pixels differ from the
           blue backdrop across (nearly) the whole cup width -> rim_y and rim_w (px)
  scale:   rim outer diameter is CUP_RIM_MM, so mm/px = CUP_RIM_MM / rim_w
  output:  depth_mm = (surface_y - rim_y) * mm/px  (distance from rim down to the liquid)
"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from hackathon.vision import ONNXLiquidSegmenter  # noqa: E402

CUP_RIM_MM = 69.0
# Liquid height = RIM_HEIGHT_MM - depth: plain cup geometry, valid when the phone looks at the cup
# roughly level with the rim. Looking down from above makes rim and surface ellipses and stretches the
# depth; the 11-29 table-top recording (phone above the rim) needed h = 74.03 - 0.714 * depth instead.
# set_known_volume() re-fits RIM_HEIGHT_MM from one cup of known volume at the current camera angle.
RIM_HEIGHT_MM = 75.0


def set_known_volume(depth_mm: float, ml: float) -> float:
    """One-point calibration: choose RIM_HEIGHT_MM so that this depth reads `ml`."""
    import milk_level_proto

    global RIM_HEIGHT_MM
    lo, hi = 0.0, 75.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if milk_level_proto.volume_ml(mid) < ml else (lo, mid)
    RIM_HEIGHT_MM = lo + depth_mm
    return RIM_HEIGHT_MM


def depth_to_ml(depth_mm: float) -> float:
    import milk_level_proto

    return milk_level_proto.volume_ml(max(0.0, RIM_HEIGHT_MM - depth_mm))
MODEL = Path(__file__).resolve().parent.parent / "artifacts" / "liquid_seg.onnx"
_seg: ONNXLiquidSegmenter | None = None


def segmenter() -> ONNXLiquidSegmenter:
    global _seg
    if _seg is None:
        _seg = ONNXLiquidSegmenter(MODEL)
    return _seg


def measure(frame: np.ndarray, work_w: int = 640, dev_thresh: float = 22.0) -> dict | None:
    sc = work_w / frame.shape[1]
    small = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    H, W = small.shape[:2]
    mask = (segmenter().predict_mask(frame) >= 0.5).astype(np.uint8)
    mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    blob = lab == k
    widths = blob.sum(axis=1)
    rows = np.flatnonzero(widths)
    if rows.size < 5:
        return None
    wide = widths >= 0.5 * float(np.median(widths[rows]))
    bottom = int(rows[wide[rows]].max())
    top = bottom
    while top - 1 >= 0 and wide[top - 1]:
        top -= 1
    band = blob[top : top + 6]
    cols = np.flatnonzero(band.any(axis=0))
    if cols.size < 0.06 * W:
        return None
    xl, xr = int(cols.min()), int(cols.max())
    liq_w = xr - xl + 1

    # Backdrop colour: blue pixels in the rows above the surface (same lighting as the rim).
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    labi = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    blue = (hsv[..., 0] >= 95) & (hsv[..., 0] <= 135) & (hsv[..., 1] >= 60)
    y_lo = max(0, top - int(1.2 * liq_w))
    ref_px = labi[y_lo:top][blue[y_lo:top]]
    if ref_px.shape[0] < 200:
        return None
    ref = np.median(ref_px, axis=0)
    dev = np.linalg.norm(labi - ref, axis=2) > dev_thresh

    # Rim: scan up from the surface inside a window a bit wider than the liquid.
    pad = int(0.2 * liq_w)
    x0, x1 = max(0, xl - pad), min(W, xr + pad + 1)
    rim_rows = []
    for y in range(top - 3, y_lo, -1):
        d = dev[y, x0:x1]
        c = np.flatnonzero(d)
        if c.size == 0:
            continue
        span = c.max() - c.min() + 1
        if span >= 0.95 * liq_w and d[c.min() : c.max() + 1].mean() >= 0.5:
            rim_rows.append((y, span))
    if not rim_rows:
        return None
    rim_top = min(y for y, _ in rim_rows)
    near = [s for y, s in rim_rows if y <= rim_top + 4]
    rim_w = float(np.median(near))
    mm_per_px = CUP_RIM_MM / rim_w
    return {
        "surface_y": top / sc,
        "rim_y": rim_top / sc,
        "rim_w": rim_w / sc,
        "liq_x": (xl / sc, xr / sc),
        "depth_mm": (top - rim_top) * mm_per_px,
        "bottom_y": bottom / sc,
        "rim_window": (x0 / sc, x1 / sc),
    }



def rim_above(small: np.ndarray, top: int, xl: int, xr: int, dev_thresh: float = 22.0) -> tuple[int, float] | None:
    """Rim above a known liquid surface row `top`, for a cup spanning columns xl..xr (work-scale px).

    The backdrop reference is the blue just above the surface (local, so the board's light falloff does
    not matter). Scanning up from the surface, the rim is the topmost row whose pixels differ from it
    across (nearly) the whole cup width. Returns (rim_y, rim_w) in work-scale px.
    """
    H, W = small.shape[:2]
    liq_w = xr - xl + 1
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    labi = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    blue = (hsv[..., 0] >= 95) & (hsv[..., 0] <= 135) & (hsv[..., 1] >= 60)
    y_lo = max(0, top - int(1.2 * liq_w))
    ref_px = labi[y_lo:top][blue[y_lo:top]]
    if ref_px.shape[0] < 200:
        return None
    ref = np.median(ref_px, axis=0)
    dev = np.linalg.norm(labi - ref, axis=2) > dev_thresh
    pad = int(0.2 * liq_w)
    x0, x1 = max(0, xl - pad), min(W, xr + pad + 1)
    rows = []
    for y in range(top - 3, y_lo, -1):
        d = dev[y, x0:x1]
        c = np.flatnonzero(d)
        if c.size == 0:
            continue
        span = c.max() - c.min() + 1
        if span >= 0.95 * liq_w and d[c.min() : c.max() + 1].mean() >= 0.5:
            rows.append((y, span))
    if not rows:
        return None
    rim_y = min(y for y, _ in rows)
    return rim_y, float(np.median([sp for y, sp in rows if y <= rim_y + 4]))


def measure_hybrid(frame: np.ndarray, work_w: int = 640) -> dict | None:
    """Surface from the liquid's colour (milk_level_proto: its top edge is reliable even when the
    lower part is missed), rim from rim_above, scale from the rim. The cup bottom is never used, so
    whatever sits under the cup (tray, a note, reflections) does not matter."""
    import milk_level_proto

    r = milk_level_proto.analyze(frame, work_w=work_w)
    if r is None:
        return None
    sc = work_w / frame.shape[1]
    small = cv2.resize(frame, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    blob = r["blob"]
    top = int(round(r["top"] * sc))
    band = blob[top : top + 6]
    cols = np.flatnonzero(band.any(axis=0))
    if cols.size < 0.05 * small.shape[1]:
        return None
    rim = rim_above(small, top, int(cols.min()), int(cols.max()))
    if rim is None:
        return None
    rim_y, rim_w = rim
    # The liquid surface spans most of the cup (its width at the surface is >= ~75% of the rim's).
    # Something narrower under the rim (a note under the cup, a speck) is not the liquid.
    if (cols.max() - cols.min() + 1) < 0.6 * rim_w:
        return None
    return {
        "surface_y": top / sc,
        "rim_y": rim_y / sc,
        "rim_w": rim_w / sc,
        "depth_mm": (top - rim_y) * CUP_RIM_MM / rim_w,
        "rim_window": ((cols.min() - 0.2 * (cols.max() - cols.min())) / sc, (cols.max() + 0.2 * (cols.max() - cols.min())) / sc),
        "blob": blob,
    }
