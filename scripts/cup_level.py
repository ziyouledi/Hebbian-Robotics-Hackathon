"""Liquid volume in the clear cup from one side-view frame, measured against the cup's own rim.

Two independent liquid detectors, one ruler:
  measure()      colour detector (CIELAB rules for tea / milk tea / milk) + the cup's rim geometry.
  seg_surface()  the LabPics segmentation network (artifacts/liquid_seg.onnx) on the whole frame.
  measure_seg()  both; a reading only when they agree on the liquid level at the cup walls.

Nothing on the cup, no ROI, no reference frame, no colour calibration, nothing below the liquid surface
is used (tray, riser box, a note or a white box under the cup do not matter).

Idea: measure everything in the cup's meridian plane (the vertical plane through the cup axis, facing
the camera). Points in that plane share one image scale, whatever the camera's distance or height:

  rim tips     leftmost / rightmost points of the rim flange. Their distance `a` (px) is the ruler,
               the line through them is the rim level (also absorbs camera roll).
  surface tip  the level where the liquid surface meets the left / right cup wall. The visible top
               edge of the liquid is an arc (front or back half of the surface circle, depending on
               whether the camera is below or above the surface, and on whether the pale top face of
               the liquid is picked up); its middle is off by up to several mm either way, its ends at
               the walls are where both halves meet. Read in the outer columns next to each wall.
  q            (surface tip - rim level) / a: depth below the rim in units of the rim diameter.
               Dimensionless, so phone distance, zoom and height drop out.
  ml           volume of the cup below that depth, from the cup's own profile (inner width vs depth,
               read off the same images) and one scale constant fitted on the 11-29 ground-truth pour.

Returns None whenever the picture is not a clean cup (hand or jug over the rim, cup hidden, the cup's
width at the surface not matching the cup profile): a missing reading, never a guessed one.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# Cup profile in rim units, read off milk-filled frames from two camera poses (recording 12:21 and the
# live setup 13:35, which agree within 0.01): inner width / a = PROF_C0 - PROF_C1 * q.
PROF_C0 = 0.89
PROF_C1 = 0.25
Q_BOTTOM = 0.93  # inner bottom, in rim units (cup 75 mm tall over a ~77.5 mm flange)
# ml = VOL_K * pi/4 * integral_q^Q_BOTTOM (PROF_C0 - PROF_C1 x)^2 dx. For a round cup VOL_K is the flange
# diameter (cm) cubed: 465 if the teammate's "rim 69 mm" is the inner top diameter (flange 77.5 mm).
# Not fitted: on traces/level_calib/raw_122113.mp4 a least-squares scale would be 460 (within 1%).
VOL_K = 465.0
# Columns (as a fraction of the half-width between the cup walls) where the liquid level is read.
WALL_ZONE = (0.80, 0.97)


def ml_from_q(q: float, k: float | None = None) -> float:
    k = VOL_K if k is None else k
    q = min(max(q, 0.0), Q_BOTTOM)
    f = ((PROF_C0 - PROF_C1 * q) ** 3 - (PROF_C0 - PROF_C1 * Q_BOTTOM) ** 3) / (3 * PROF_C1)
    return k * np.pi / 4 * f


def set_known_volume(q: float, ml: float) -> float:
    """One-point calibration: rescale VOL_K so that depth q reads `ml`. Returns the new VOL_K."""
    global VOL_K
    VOL_K = VOL_K * ml / max(1e-6, ml_from_q(q))
    return VOL_K


def _lab(img: np.ndarray):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    return lab[..., 0] * (100.0 / 255.0), lab[..., 1] - 128.0, lab[..., 2] - 128.0


def backdrop(img: np.ndarray, L, a, b):
    """Blue board: the big blue regions (the cup plus a milk stream or an arm can cut the board in two,
    so not only the largest one). Returns (hull mask, median Lab of the board, board mask) or None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blue = ((hsv[..., 0] >= 95) & (hsv[..., 0] <= 135) & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 30)).astype(np.uint8)
    n, lb, st, _ = cv2.connectedComponentsWithStats(blue, 8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[k, cv2.CC_STAT_AREA] < 0.05 * blue.size:
        return None
    keep = np.flatnonzero(st[:, cv2.CC_STAT_AREA] >= max(0.15 * st[k, cv2.CC_STAT_AREA], 0.01 * blue.size))
    board = np.isin(lb, keep[keep > 0])
    hull = np.zeros_like(blue)
    cnts, _ = cv2.findContours(board.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.fillConvexPoly(hull, cv2.convexHull(np.concatenate(cnts)), 1)
    sel = board[::4, ::4]
    bg = np.array([np.median(L[::4, ::4][sel]), np.median(a[::4, ::4][sel]), np.median(b[::4, ::4][sel])])
    return hull, bg, board


def liquid_mask(L, a, b, hull, bg):
    """Tea / milk tea / milk in CIELAB: warm and coloured (b* >= 10, chroma >= 18); or warm and dark
    with chroma large for its lightness (tea when the phone exposes dark: L* 10-18, chroma 13-18, the
    fixed chroma limit alone misses it); or far brighter than the board and not bluish (plain milk).
    The blue board seen through the empty cup stays bluish to grey (b* <= ~5); warm room reflections
    on the plastic reach b* ~16 but are light (chroma / L* <= 0.25) and below chroma 18, or thin
    glints, which the morphology in measure() removes."""
    C = np.hypot(a, b)
    m = ((b >= 8) & (C >= 12)) | ((b >= 8) & (C >= 10) & (C >= 0.55 * L)) | ((L >= bg[0] + 48) & (b >= -4))
    return (m & (hull > 0)).astype(np.uint8)


def _silhouette(L, a, b, board, win, thresh=20.0):
    """Pixels in the window that differ from the board behind them. The board colour at a pixel is taken
    from the board's own pixels in the same row, in a strip at the left and at the right end of the
    window, interpolated linearly across: light falloff down the board is followed row by row and a
    left-right gradient linearly. Rows whose strips are covered (hand, box) borrow from rows nearby."""
    x0, y0, x1, y1 = win
    h, w = y1 - y0, x1 - x0
    sw = max(8, w // 8)
    bd = board[y0:y1, x0:x1]
    rows = np.arange(h)
    d2 = np.zeros((h, w), np.float32)
    t = (np.arange(w, dtype=np.float32) - sw / 2) / max(1.0, w - sw)
    sides = []
    for sl in (slice(0, sw), slice(w - sw, w)):
        m = bd[:, sl]
        cnt = m.sum(axis=1)
        sides.append((m, cnt, cnt >= 0.3 * sw))
    if sides[0][2].sum() + sides[1][2].sum() < 20:
        return None
    k = np.ones(15, np.float32) / 15
    for ch, wgt in ((L, 2.55), (a, 1.0), (b, 1.0)):
        c = ch[y0:y1, x0:x1]
        prof = []
        for sl, (m, cnt, good) in zip((slice(0, sw), slice(w - sw, w)), sides):
            if good.sum() < 5:
                prof.append(None)
                continue
            mean = (c[:, sl] * m).sum(axis=1) / np.maximum(cnt, 1)
            v = np.interp(rows, rows[good], mean[good]).astype(np.float32)
            prof.append(np.convolve(np.pad(v, 7, mode="edge"), k, mode="valid"))
        left = prof[0] if prof[0] is not None else prof[1]
        right = prof[1] if prof[1] is not None else prof[0]
        model = left[:, None] + (right - left)[:, None] * t[None, :]
        d2 += ((c - model) * wgt) ** 2
    return (d2 > thresh * thresh).astype(np.uint8)


def measure(frame: np.ndarray, debug: dict | None = None) -> dict | None:
    """One frame -> dict with q (depth below rim / rim width), ml and the image points, or None.
    If `debug` is a dict it receives 'reason' (why None) and masks for drawing."""
    dbg = debug if debug is not None else {}

    def fail(why: str):
        dbg["reason"] = why
        return None

    H, W = frame.shape[:2]
    L, a, b = _lab(frame)
    bd = backdrop(frame, L, a, b)
    if bd is None:
        return fail("no blue board")
    hull, bg, board = bd
    liq = liquid_mask(L, a, b, hull, bg)
    liq = cv2.morphologyEx(liq, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    # A transparent liquid (tea) shows dark refraction lines just inside the cup walls: bridge them.
    liq = cv2.morphologyEx(liq, cv2.MORPH_CLOSE, np.ones((1, max(9, W // 64)), np.uint8))
    liq = cv2.morphologyEx(liq, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(liq, 8)
    if n < 2:
        return fail("no liquid-coloured region")
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    blob = lb == k
    # Vertical glints on the cup facets can touch the liquid from above; a liquid row is wide.
    blob = cv2.morphologyEx(blob.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, max(9, int(0.03 * W))), np.uint8)).astype(bool)
    widths = blob.sum(axis=1)
    # The region can be more than the liquid: a milk stream standing on it, the cup's reflection or a
    # liquid-coloured object (white box, paper) touching it from below. Cut it into bands of rows of
    # steady width and try them, biggest first; the liquid is the band that has this cup above it.
    bands = _bands(widths, W)
    if not bands:
        return fail("liquid region too small")
    first_reason = None
    for top, bottom in bands[:3]:
        sub_dbg: dict = {}
        out = _measure_band(L, a, b, board, blob, top, bottom, float(np.median(widths[top : bottom + 1])), sub_dbg)
        if out is not None or first_reason is None:
            for key in ("blob", "dev", "win", "xs", "ytop", "raw"):
                if key in sub_dbg:
                    dbg[key] = sub_dbg[key]
        if out is not None:
            dbg.pop("reason", None)
            return out
        first_reason = first_reason or sub_dbg.get("reason", "")
    return fail(first_reason or "no cup found")


def _bands(widths: np.ndarray, W: int) -> list[tuple[int, int]]:
    """Runs of rows at least 4% of the frame wide whose width stays within 0.5-1.4x of the rows just
    above (a cup tapers slowly; a box under it or a jug over it changes the width at once).
    Returns (top, bottom) pairs, at least 10 rows tall, largest area first."""
    sub = widths >= 0.04 * W
    n = len(widths)
    csum = np.concatenate([[0.0], np.cumsum(widths, dtype=np.float64)])
    out = []
    i = 0
    while i < n:
        if not sub[i]:
            i += 1
            continue
        j = i
        while j < n and sub[j]:
            if j - i >= 8:
                k0 = max(i, j - 40)
                ref = (csum[j] - csum[k0]) / (j - k0)
                nxt = widths[j : j + 4]
                if nxt.min() > 1.4 * ref or nxt.max() < 0.5 * ref:
                    break
            j += 1
        if j - i >= 10:
            out.append((int(widths[i:j].sum()), i, j - 1))
        i = max(j, i + 1)
    return [(t, b_) for _, t, b_ in sorted(out, reverse=True)]


def _measure_band(L, a, b, board, blob, top: int, bottom: int, med: float, dbg: dict) -> dict | None:
    """Geometry for one candidate liquid band of `blob` (rows top..bottom): cup silhouette above it, rim
    tips, liquid level at the walls, validity gates. Returns the reading or None with dbg['reason']."""
    H, W = blob.shape

    def fail(why: str):
        dbg["reason"] = why
        return None

    if med < 0.06 * W:
        return fail("liquid region too small")
    band = blob[top : min(bottom, top + max(6, int(0.15 * med))) + 1]
    cols = np.flatnonzero(band.any(axis=0))
    bxl, bxr = int(cols.min()), int(cols.max())
    bw = bxr - bxl + 1

    # Cup silhouette (cup + liquid vs board) from above the rim down to a little below the surface.
    win = (max(0, int(bxl - 0.5 * bw)), max(0, int(top - 1.3 * bw)), min(W, int(bxr + 0.5 * bw) + 1), min(H, int(top + 0.35 * bw)))
    x0, y0, x1, y1 = win
    if y1 - y0 < 20:
        return fail("window too small")
    dev = _silhouette(L, a, b, board, win)
    if dev is None:
        return fail("no board around the cup")
    dev = cv2.morphologyEx(dev, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    dev = cv2.morphologyEx(dev, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n2, lb2, st2, _ = cv2.connectedComponentsWithStats(dev, 8)
    ov = np.bincount(lb2[blob[y0:y1, x0:x1]], minlength=n2)
    ov[0] = 0
    if ov.max() == 0:
        return fail("no silhouette")
    cc = lb2 == int(np.argmax(ov))
    dbg.update(blob=blob, dev=cc, win=win)
    has = cc.any(axis=1)
    left = np.where(has, cc.argmax(axis=1), 10**6)
    right = np.where(has, cc.shape[1] - 1 - cc[:, ::-1].argmax(axis=1), -1)
    # Rim top: going up from the surface, every row of the cup (walls, shoulder, flange) spans at least
    # the liquid's width, whatever shows through its clear middle; the first stretch of rows that do
    # not ends the cup. A milk stream is narrow, and a jug held higher has board between it and the rim.
    solid = (right - left) >= 0.75 * bw
    rt = int(top - y0) - 1
    if rt < 4 or not solid[max(0, rt - 6) : rt + 1].any():
        return fail("no cup above the liquid")
    gap = 0
    y = rt
    while y > 0 and gap <= 4:
        y -= 1
        if solid[y]:
            rt, gap = y, 0
        else:
            gap += 1
    if rt <= 1:
        return fail("rim out of frame" if y0 == 0 else "something above the cup")
    r_hi = min(cc.shape[0], rt + int(0.4 * bw), int(top - y0) - 2)
    if r_hi - rt < 4:
        return fail("no room between rim and surface")
    lx = int(left[rt:r_hi].min())
    rx = int(right[rt:r_hi].max())
    if lx <= 1 or rx >= cc.shape[1] - 2:
        return fail("rim touches the window edge (something beside the cup)")
    yl = float(np.mean(np.flatnonzero(cc[rt:r_hi, lx : lx + 4].any(axis=1)))) + rt + y0
    yr = float(np.mean(np.flatnonzero(cc[rt:r_hi, rx - 3 : rx + 1].any(axis=1)))) + rt + y0
    xl, xr = lx + x0, rx + x0
    aw = float(np.hypot(xr - xl, yr - yl))

    # Cup walls at the surface (silhouette), then the per-column top of the liquid between them.
    s0, s1 = int(top - y0) + 2, min(cc.shape[0], int(top - y0) + max(6, int(0.12 * bw)))
    wl = float(np.median(left[s0:s1])) + x0
    wr = float(np.median(right[s0:s1])) + x0
    ws = wr - wl + 1
    y_ref = min(bottom, top + max(8, int(0.2 * bw)))
    xs = np.arange(int(wl), int(wr) + 1)
    sub = blob[: y_ref + 1, xs[0] : xs[-1] + 1]
    off = ~sub
    last_off = np.where(off.any(axis=0), sub.shape[0] - 1 - off[::-1].argmax(axis=0), -1)
    ytop = np.where(sub[-1], last_off + 1.0, np.nan)
    ok = ~np.isnan(ytop)
    xc_s = (wl + wr) / 2.0
    u = (xs - xc_s) / (ws / 2.0)
    zc = np.abs(u) <= 0.35
    zl, zr = (u >= -WALL_ZONE[1]) & (u <= -WALL_ZONE[0]), (u >= WALL_ZONE[0]) & (u <= WALL_ZONE[1])
    if (ok & zc).sum() < 0.5 * zc.sum() or (ok & zl).sum() < 0.5 * zl.sum() or (ok & zr).sum() < 0.5 * zr.sum():
        return fail("liquid does not span the cup")
    y_s_top = float(np.median(ytop[ok & zc]))
    # Wall zones: 30th percentile, because refraction at the wall of a transparent liquid cuts notches
    # (tops too low) into the mask there.
    y_el, y_er = float(np.percentile(ytop[ok & zl], 30)), float(np.percentile(ytop[ok & zr], 30))
    # Top face. Seen from above, an opaque liquid shows its top face as a paler, greyer band above the
    # body (front contact line below it, back contact line above it); the colour rule may or may not
    # take it. Decide it per frame: pixels just above the detected top that are nearer in colour to
    # this liquid's body than to this cup's empty interior are top face. At the walls the surface
    # level is midway between the two contact lines, so use the middle of that band there.
    face = _top_face(L, a, b, blob, ytop, ok, xs, top, bottom, int(rt + y0), bw, ws)
    half_face = 0.0  # half the height of the top-face band at the walls (0 when no top face shows)
    if face is not None:
        f_el, f_er = float(np.percentile(face[ok & zl], 30)), float(np.percentile(face[ok & zr], 30))
        half_face = 0.25 * ((y_el - f_el) + (y_er - f_er))
        y_el, y_er = 0.5 * (y_el + f_el), 0.5 * (y_er + f_er)
        dbg["yface"] = face
    dbg.update(xs=xs, ytop=ytop)
    y_s_tip = 0.5 * (y_el + y_er)

    y_rim_line = yl + (yr - yl) * (xc_s - xl) / max(1, xr - xl)
    q = (y_s_tip - y_rim_line) / aw
    out = {
        "q": q, "ml": float(ml_from_q(q)),
        "y_s_top": y_s_top, "y_s_tip": y_s_tip, "arc": y_s_tip - y_s_top, "edge_lr": y_el - y_er, "half_face": half_face,
        "y_el": y_el, "y_er": y_er, "x_el": float(xs[zl].mean()), "x_er": float(xs[zr].mean()),
        "wl": wl, "wr": wr, "ws_over_a": ws / aw,
        "xl": xl, "yl": yl, "xr": xr, "yr": yr, "a": aw,
        "y_rim_line": y_rim_line, "y_rim_top": float(rt + y0),
        "ctr_off": (xc_s - (xl + xr) / 2) / aw,
    }
    dbg["raw"] = out
    # Validity gates: the detection must look like this cup.
    if not (0.02 <= q <= Q_BOTTOM + 0.05):
        return fail(f"depth out of range (q={q:.2f})")
    if abs(out["ws_over_a"] - (PROF_C0 + 0.02 - PROF_C1 * q)) > 0.07:
        return fail(f"cup width at the surface does not match the cup (w/a={out['ws_over_a']:.2f}, q={q:.2f})")
    if abs(out["ctr_off"]) > 0.05 or abs(yr - yl) > 0.08 * aw:
        return fail("rim not centred over the liquid / tilted")
    if abs(out["arc"]) > 0.2 * ws or abs(y_el - y_er) > 0.08 * ws:
        return fail("surface edge not level between the two walls")
    return out


def _top_face(L, a, b, blob, ytop, ok, xs, top, bottom, y_rim, bw, ws):
    """Per column, the top of the liquid including its top face (see measure). Returns an array like
    ytop, or None when there is no room between rim and liquid to sample the empty cup interior."""
    r0, r1 = top + int(0.08 * bw), min(bottom, top + int(0.3 * bw))
    h0, h1 = y_rim + int(0.3 * (top - y_rim)), top - int(0.12 * bw)
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    if r1 - r0 < 4 or h1 - h0 < 6:
        return None
    sel = blob[r0:r1, x0:x1]
    if sel.sum() < 50:
        return None
    body = [float(np.median(ch[r0:r1, x0:x1][sel])) for ch in (L, a, b)]
    xi0, xi1 = x0 + int(0.1 * (x1 - x0)), x1 - int(0.1 * (x1 - x0))
    haze = [float(np.median(ch[h0:h1, xi0:xi1])) for ch in (L, a, b)]
    if sum((p - q) ** 2 for p, q in zip(body, haze)) < 15.0**2:
        return None  # liquid and empty interior look alike: nothing to decide with
    cap = max(3, int(0.1 * ws))
    ya = max(0, int(np.nanmin(ytop)) - cap)
    yb = int(np.nanmax(ytop)) + 1
    reg = [ch[ya:yb, x0:x1] for ch in (L, a, b)]
    near = sum((r - p) ** 2 for r, p in zip(reg, body)) < sum((r - q) ** 2 for r, q in zip(reg, haze))
    face = ytop.copy()
    for i in np.flatnonzero(ok):
        y = int(ytop[i]) - ya
        lim = max(0, y - cap)
        while y > lim and near[y - 1, i]:
            y -= 1
        face[i] = y + ya
    return face


def draw(vis: np.ndarray, m: dict, dbg: dict | None = None) -> np.ndarray:
    """Draw the measurement on vis (in place): rim tips and rim line (red), surface level at the walls
    (green), detected top edge of the liquid (thin yellow)."""
    if dbg and "ytop" in dbg:
        for x, y in zip(dbg["xs"], dbg["ytop"]):
            if not np.isnan(y):
                cv2.circle(vis, (int(x), int(y)), 0, (0, 255, 255), 1)
    cv2.line(vis, (int(m["xl"]), int(m["yl"])), (int(m["xr"]), int(m["yr"])), (0, 0, 255), 2)
    cv2.circle(vis, (int(m["xl"]), int(m["yl"])), 6, (0, 0, 255), 2)
    cv2.circle(vis, (int(m["xr"]), int(m["yr"])), 6, (0, 0, 255), 2)
    cv2.line(vis, (int(m["wl"]) - 15, int(round(m["y_s_tip"]))), (int(m["wr"]) + 15, int(round(m["y_s_tip"]))), (0, 255, 0), 2)
    return vis


# ---------------------------------------------------------------------------------------------------
# Second, independent liquid detector: the LabPics segmentation network (artifacts/liquid_seg.onnx,
# ResNet18 U-Net trained on 933 real lab-glassware photos, 279 for validation). It never sees the
# colour thresholds above. It is run on the whole frame and its mask gives its own liquid level at the
# two cup walls, in the same rim units q. A reading is published only when both detectors agree.
#
# Whole frame, not a crop around the cup: on the pale milk of the live setup the network is erratic
# with tighter framing (square crops of 1.4 / 1.7 rim widths: no liquid at all; 2.5 / 3.0: level 10-20
# ml too high; 2.2 and the whole frame: within 0.02 q of the colour detector on 21 of 22 frames).
#
# The network alone never produces a reading: it labels an empty cup as liquid up to the rim, and
# nothing in its mask tells that apart from a full cup. The colour detector has no reading on the
# empty cup (0 of 1801 recorded frames), so requiring both removes that failure.

SEG_MODEL = Path(__file__).resolve().parent.parent / "artifacts" / "liquid_seg.onnx"
# Agreement tolerance in q (depth / rim width) between the two detectors' upper edge of the liquid at
# the walls; 0.025 is about 6 ml around 100-160 ml. On the recording's still cups and pours the two
# differ by at most 0.012; on live frames typically <= 0.011, worst single frame 0.022. The colour
# detector's bad frames while the cup was being handled were off by 0.03-0.04.
SEG_TOL_Q = 0.025
_seg_net = None
_seg_pool = ThreadPoolExecutor(max_workers=1)  # one worker: the cv2.dnn net is not re-entrant


def _seg_prob(crop_bgr: np.ndarray, size: int = 256) -> np.ndarray:
    """Liquid probability map for a BGR crop (same preprocessing as hackathon.vision.ONNXLiquidSegmenter)."""
    global _seg_net
    if _seg_net is None:
        _seg_net = cv2.dnn.readNetFromONNX(str(SEG_MODEL))
    h, w = crop_bgr.shape[:2]
    rgb = cv2.cvtColor(cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    _seg_net.setInput(np.transpose(x, (2, 0, 1))[np.newaxis])
    logits = np.squeeze(_seg_net.forward()).astype(np.float32)
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)


def seg_surface(frame: np.ndarray, m: dict, debug: dict | None = None) -> dict | None:
    """Liquid level at the cup walls according to the network, given the cup found by measure()
    (m: rim tips and wall columns; its liquid level is not used). Returns {"q", "ml", "y_el", "y_er"}
    or None with debug["seg_reason"]."""
    dbg = debug if debug is not None else {}
    H, W = frame.shape[:2]
    a = m["a"]
    x0, y0 = 0, 0
    prob = dbg["seg_prob"] if "seg_prob" in dbg else _seg_prob(frame)
    mask = (prob >= 0.5).astype(np.uint8)
    dbg.update(seg_mask=mask)
    # Per column, going down from the rim: the first row where the network says liquid and keeps saying
    # so for the next 0.06 rim widths (a milk stream or a speck above the surface is shorter or narrower).
    wl, wr = m["wl"], m["wr"]
    xs = np.arange(int(wl), int(wr) + 1)
    u = (xs - 0.5 * (wl + wr)) / (0.5 * (wr - wl + 1))
    y_rim = int(max(0, m["y_rim_top"] - y0))
    y_end = int(min(mask.shape[0], m["y_rim_line"] + (Q_BOTTOM + 0.05) * a - y0))
    cols = xs - x0
    inside = (cols >= 0) & (cols < mask.shape[1])
    run = max(3, int(0.06 * a))
    if y_end - y_rim < 3 * run or inside.sum() < 0.9 * xs.size:
        dbg["seg_reason"] = "cup not fully in frame"
        return None
    sub = mask[y_rim:y_end][:, cols[inside]]
    solid = cv2.erode(sub, np.ones((run, 1), np.uint8), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    ytop = np.full(xs.size, np.nan)
    ytop[inside] = np.where(solid.any(axis=0), solid.argmax(axis=0) + float(y_rim + y0), np.nan)
    ok = ~np.isnan(ytop)
    zl, zr = (u >= -WALL_ZONE[1]) & (u <= -WALL_ZONE[0]), (u >= WALL_ZONE[0]) & (u <= WALL_ZONE[1])
    zc = np.abs(u) <= 0.35
    if ok.sum() < 0.5 * xs.size:
        dbg["seg_reason"] = "network sees no liquid in the cup"
        return None
    if (ok & zl).sum() < 0.5 * zl.sum() or (ok & zr).sum() < 0.5 * zr.sum() or (ok & zc).sum() < 0.5 * zc.sum():
        dbg["seg_reason"] = "network liquid does not span the cup"
        return None
    y_el, y_er = float(np.median(ytop[ok & zl])), float(np.median(ytop[ok & zr]))
    if min(y_el, y_er) <= y_rim + y0 + 1:
        dbg["seg_reason"] = "network liquid reaches the rim (how it labels an empty cup)"
        return None
    q = (0.5 * (y_el + y_er) - m["y_rim_line"]) / a
    dbg.update(seg_xs=xs, seg_ytop=ytop)
    return {"q": q, "ml": float(ml_from_q(q)), "y_el": y_el, "y_er": y_er, "y_s_top": float(np.median(ytop[ok & zc]))}


def measure_seg(frame: np.ndarray, debug: dict | None = None) -> dict | None:
    """Both detectors on one frame. Returns the measure() dict with ml/q replaced by the mean of the
    two detectors plus geo_ml, seg_ml, geo_q, seg_q, agree=True; or None (debug["reason"]) when either
    detector has no level or they differ by more than SEG_TOL_Q.

    What is compared: the network marks the liquid including its top face, so its level at the walls is
    the upper edge of the liquid there; the colour detector's upper edge is its level minus half the
    top-face band (m["half_face"], 0 when no top face shows). The same half band then turns the
    network's upper edge into a surface level, so both report the same physical thing."""
    dbg = debug if debug is not None else {}
    # The forward pass needs only the frame: run it in a worker thread while the geometry runs here
    # (OpenCV releases the GIL), so a frame costs the slower of the two instead of their sum.
    fut = _seg_pool.submit(_seg_prob, frame)
    m = measure(frame, dbg)
    dbg["seg_prob"] = fut.result()
    if m is None:
        dbg["seg_mask"] = (dbg["seg_prob"] >= 0.5).astype(np.uint8)
        return None
    sg = seg_surface(frame, m, dbg)
    dbg["geo"] = m
    dbg["seg"] = sg
    if sg is None:
        dbg["reason"] = dbg.get("seg_reason", "network: no reading")
        return None
    hf = m["half_face"] / m["a"]
    sg["q_upper"] = sg["q"]
    sg["q"] = sg["q_upper"] + hf
    sg["ml"] = float(ml_from_q(sg["q"]))
    agree = abs(sg["q_upper"] - (m["q"] - hf)) <= SEG_TOL_Q
    dbg["agree"] = agree
    out = dict(m)
    out.update(geo_q=m["q"], geo_ml=m["ml"], seg_q=sg["q"], seg_ml=sg["ml"], seg_y_el=sg["y_el"], seg_y_er=sg["y_er"], agree=agree)
    out["q"] = 0.5 * (m["q"] + sg["q"])
    out["ml"] = float(ml_from_q(out["q"]))
    dbg["raw"] = out
    if not agree:
        dbg["reason"] = f"detectors disagree (colour {m['ml']:.0f} ml, network {sg['ml']:.0f} ml)"
        return None
    return out


def _label(vis, text, org, scale=0.6, color=(255, 255, 255)):
    th = 1 if scale < 0.8 else 2
    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):  # dark outline
        cv2.putText(vis, text, (org[0] + dx, org[1] + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th, cv2.LINE_AA)
    cv2.putText(vis, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def draw_explain(vis: np.ndarray, dbg: dict, m: dict | None = None) -> np.ndarray:
    """Explain overlay for measure_seg (in place): the network's liquid mask (magenta), the rim tips and
    rim width a (red), the liquid level at the two cup walls from each detector (network: magenta dots,
    colour: green dots), the depth d below the rim (yellow) and q = d / a -> ml. Works on frames with no
    published reading too, as long as the cup was found (dbg["geo"])."""
    geo = dbg.get("geo") or (m if m and "xl" in m else None) or (dbg.get("raw") if dbg.get("raw") and "xl" in dbg["raw"] else None)
    seg = dbg.get("seg")
    mask = dbg.get("seg_mask")
    MAG, GRN, RED, YEL = (255, 0, 255), (0, 220, 0), (0, 0, 255), (0, 255, 255)
    if mask is not None:
        tint = vis.copy()
        tint[mask > 0] = MAG
        cv2.addWeighted(tint, 0.22, vis, 0.78, 0, dst=vis)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, MAG, 2)
    if geo is None:
        return vis
    xl, yl, xr, yr, a = int(geo["xl"]), int(geo["yl"]), int(geo["xr"]), int(geo["yr"]), geo["a"]
    cv2.line(vis, (xl, yl), (xr, yr), RED, 2)
    for x, y in ((xl, yl), (xr, yr)):
        cv2.circle(vis, (x, y), 7, RED, 2)
    _label(vis, f"rim width a = {a:.0f} px", (xl, min(yl, yr) - 14), 0.6, RED)
    xe_l, xe_r = int(geo["x_el"]), int(geo["x_er"])
    cv2.line(vis, (xe_l, int(geo["y_el"])), (xe_r, int(geo["y_er"])), GRN, 1)
    for x, y in ((xe_l, geo["y_el"]), (xe_r, geo["y_er"])):
        cv2.circle(vis, (x, int(y)), 6, GRN, -1)
        cv2.circle(vis, (x, int(y)), 6, (0, 0, 0), 1)
    y_surf = geo["y_s_tip"]
    if seg is not None:
        for x, y in ((xe_l, seg["y_el"]), (xe_r, seg["y_er"])):
            cv2.circle(vis, (x, int(y)), 10, MAG, 2)
        y_surf = 0.5 * (y_surf + 0.5 * (seg["y_el"] + seg["y_er"]))
    # Depth below the rim, drawn beside the cup.
    xd = xr + 28
    y_rim = int(geo["y_rim_line"])
    cv2.arrowedLine(vis, (xd, y_rim), (xd, int(y_surf)), YEL, 2, cv2.LINE_AA, tipLength=0.08)
    cv2.arrowedLine(vis, (xd, int(y_surf)), (xd, y_rim), YEL, 2, cv2.LINE_AA, tipLength=0.08)
    cv2.line(vis, (xr, y_rim), (xd + 8, y_rim), YEL, 1)
    cv2.line(vis, (int(geo["wr"]), int(y_surf)), (xd + 8, int(y_surf)), YEL, 1)
    d_px = y_surf - geo["y_rim_line"]
    _label(vis, f"depth d = {d_px:.0f} px", (xd + 12, int(0.5 * (y_rim + y_surf))), 0.6, YEL)
    _label(vis, f"d / a = {d_px / a:.3f}", (xd + 12, int(0.5 * (y_rim + y_surf)) + 24), 0.6, YEL)
    x_t, y_t = xd + 12, int(0.5 * (y_rim + y_surf)) + 58
    _label(vis, f"colour detector: {geo['ml']:.0f} ml", (x_t, y_t), 0.6, GRN)
    _label(vis, "network: " + (f"{seg['ml']:.0f} ml" if seg is not None else "no level"), (x_t, y_t + 24), 0.6, MAG)
    if seg is not None:
        agree = bool(dbg.get("agree"))
        both = float(ml_from_q(0.5 * (seg["q"] + geo["q"])))
        _label(vis, f"agree -> {both:.0f} ml" if agree else "DISAGREE: no reading", (x_t, y_t + 50), 0.7, (255, 255, 255) if agree else RED)
    return vis
