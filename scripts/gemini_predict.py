"""Gemini predicts target robot-XY from one overview frame; compares with taught poses -> recommended correction.

No arm motion. Camera moved (~15:20), so there is no absolute homography; we fit an affine
px <-> robot-XY model from logged frames whose tool pose is measured (teach1 + B1), report
leave-one-out, and predict RELATIVELY: delta_px(target, taught frame -> current frame) mapped through
the fitted linear part (mm/px) and added to the taught XY. Parallax offsets cancel in the delta.

  .venv/bin/python scripts/gemini_predict.py --calib            # (re)fit, writes motions/ovcal/homography_cam2_fromlogs.json
  .venv/bin/python scripts/gemini_predict.py                    # live frame (LiveKit overview-2)
  .venv/bin/python scripts/gemini_predict.py --image F.jpg      # offline frame
"""
from __future__ import annotations

import argparse, json, math, os, subprocess, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hackathon.real.gemini_scene import locate_scene  # noqa: E402
from hackathon.real.overview import hsv_blob  # noqa: E402

T1 = ROOT / "motions/teach/teach1"
MODEL_PATH = ROOT / "motions/ovcal/homography_cam2_fromlogs.json"
BASE = (38.8, 0.0)
GREEN_LO, GREEN_HI = (40, 60, 60), (86, 255, 255)

PROMPTS = {
    "cup_handle": "centre of the green strip / sticker on the black cup's handle",
    "coffee_bag": "centre of the coffee drip bag standing in the white rack",
    "clear_cup": "centre of the opening of the clear transparent plastic cup on the pink plate",
    "tip": "the tip of the robot gripper fingers (end of the jaws)",
}
# reference frame (taught) + taught XY + nominal height per object
REFS = {
    "cup_handle": dict(frame=str(T1 / "cup_grasp/overview_raw.jpg"), xy=(310.4, -107.6), z=106),
    "coffee_bag": dict(frame=str(T1 / "cup_grasp/overview_raw.jpg"), xy=(317.5, 139.2), z=60),
    "clear_cup": dict(frame="/tmp/rua-agent/taught/B1/ov_released.jpg", xy=(295.2, 12.5), z=100),
}
# calibration pairs: frame, measured tool XYZ (mm), what to point at
CALIB = [
    ("teach_cup_grasp", str(T1 / "cup_grasp/overview_raw.jpg"), (310.4, -107.6, 109.8), "tip"),
    ("teach_cup_on_plate", str(T1 / "cup_on_plate/overview_raw.jpg"), (251.4, -14.8, 198.8), "tip"),
    ("teach_bag_grasp", str(T1 / "bag_grasp/overview_raw.jpg"), (317.5, 139.2, 44.7), "tip"),
    ("B1_predrop", "/tmp/rua-agent/taught/B1/ov_predrop.jpg", (295.2, 12.5, 160.8), "tip"),
    ("B1_released_cup", "/tmp/rua-agent/taught/B1/ov_released.jpg", (295.2, 12.5, 100.0), "clear_cup"),
    ("teach_cup_strip", str(T1 / "cup_grasp/overview_raw.jpg"), (310.4, -107.6, 106.0), "cup_handle"),
]


def gemini_points(img, labels, n=2):
    """Median of n Gemini calls -> {label: (u, v)}."""
    acc: dict[str, list] = {}
    for _ in range(n):
        pts = locate_scene(img, {k: PROMPTS[k] for k in labels}, timeout_s=12.0)
        for k, p in pts.items():
            acc.setdefault(k, []).append(p[:2])
    return {k: tuple(np.median(np.array(v), axis=0)) for k, v in acc.items()}


def refine_green(img, uv, r=60):
    b = hsv_blob(img, GREEN_LO, GREEN_HI, 150, roi=(uv[0] - r, uv[0] + r, uv[1] - r, uv[1] + r), near=uv)
    return (b.u, b.v) if b else uv


def fit_affine(uv, xy):
    """xy = A @ [u, v, 1]  (least squares)."""
    X = np.c_[uv, np.ones(len(uv))]
    A, *_ = np.linalg.lstsq(X, xy, rcond=None)
    return A.T  # 2x3


def calibrate():
    rows = []
    for name, f, tool, what in CALIB:
        img = cv2.imread(f)
        if img is None:
            print("skip (missing)", f); continue
        p = gemini_points(img, [what], n=3).get(what)
        if p is None:
            print("skip (no point)", name); continue
        if what == "cup_handle":
            p = refine_green(img, p)
        rows.append(dict(name=name, uv=[round(p[0], 1), round(p[1], 1)], tool=list(tool), what=what))
        print(f"{name:20s} {what:10s} px ({p[0]:.0f},{p[1]:.0f}) tool {tool}")
    uv = np.array([r["uv"] for r in rows]); xy = np.array([r["tool"][:2] for r in rows])
    A = fit_affine(uv, xy)
    res = np.linalg.norm((np.c_[uv, np.ones(len(uv))] @ A.T) - xy, axis=1)
    loo = []
    for i in range(len(rows)):
        m = np.arange(len(rows)) != i
        Ai = fit_affine(uv[m], xy[m])
        loo.append(float(np.linalg.norm(Ai @ [*uv[i], 1] - xy[i])))
    J = A[:, :2]
    sv = np.linalg.svd(J, compute_uv=False)
    out = dict(model="affine px->robotXY (z ignored; heights 45-199 mm mixed)", created=time.strftime("%F %T"),
               A=A.round(5).tolist(), mm_per_px_singular=sv.round(4).tolist(), pairs=rows,
               fit_resid_mm=[round(float(r), 1) for r in res], loo_mm=[round(v, 1) for v in loo],
               loo_rms_mm=round(float(np.sqrt(np.mean(np.square(loo)))), 1),
               use="relative: dXY = A[:, :2] @ dpx (parallax cancels); absolute use only if loo_rms <= 6")
    MODEL_PATH.write_text(json.dumps(out, indent=1))
    print("fit resid mm", out["fit_resid_mm"]); print("LOO mm", out["loo_mm"], "rms", out["loo_rms_mm"])
    print("mm/px (singular values)", out["mm_per_px_singular"]); print("saved", MODEL_PATH)
    return out


def grab_live(out_jpg: Path) -> np.ndarray:
    env = dict(os.environ)
    for line in (ROOT / ".livekit.env").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1); env[k.replace("export ", "").strip()] = v.strip().strip('"').strip("'")
    subprocess.run(["uv", "run", "-q", "--with", "livekit", "--with", "livekit-api", "--with", "opencv-python-headless",
                    "--with", "numpy", "python", "-I", str(ROOT / "scripts/lk_overview_grab.py"), "station-d57093ff42f6", "overview-2",
                    str(out_jpg), "1"], env=env, check=True, capture_output=True, timeout=60)
    return cv2.imread(str(out_jpg))


def ref_pixels(model):
    """Reference px of each target in its taught frame (cached in the model file)."""
    cache = model.setdefault("ref_px", {})
    for k, r in REFS.items():
        if k in cache:
            continue
        img = cv2.imread(r["frame"]); p = gemini_points(img, [k], n=3).get(k)
        if p is not None and k == "cup_handle":
            p = refine_green(img, p)
        if p is not None:
            cache[k] = [round(p[0], 1), round(p[1], 1)]
    MODEL_PATH.write_text(json.dumps(model, indent=1))
    return cache


def correction(taught, pred):
    """Delta in gripper frame: forward = radial from base (38.8,0) to taught target; right = forward rotated -90."""
    fx, fy = taught[0] - BASE[0], taught[1] - BASE[1]; n = math.hypot(fx, fy); fx, fy = fx / n, fy / n
    rx, ry = fy, -fx  # right of forward (+Y is left)
    d = (pred[0] - taught[0], pred[1] - taught[1])
    return d[0] * fx + d[1] * fy, d[0] * rx + d[1] * ry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", default="cup_handle,coffee_bag,clear_cup")
    ap.add_argument("--image", help="offline frame instead of live LiveKit grab")
    ap.add_argument("--calib", action="store_true")
    a = ap.parse_args()
    model = calibrate() if a.calib or not MODEL_PATH.exists() else json.loads(MODEL_PATH.read_text())
    J = np.array(model["A"])[:, :2]
    refs = ref_pixels(model)
    od = Path("/tmp/rua-agent/predict") / time.strftime("%H%M%S"); od.mkdir(parents=True, exist_ok=True)
    img = cv2.imread(a.image) if a.image else grab_live(od / "overview.jpg")
    objs = [o for o in a.objects.split(",") if o]
    t0 = time.time(); pts = gemini_points(img, objs, n=2); latency = round(time.time() - t0, 2)
    strip = None
    rows, vis = [], img.copy()
    print(f"\n{'object':11s} {'px':>11s} {'pred XY':>16s} {'taught XY':>16s} {'delta':>6s}  correction")
    for o in objs:
        r = REFS[o]; p = pts.get(o)
        if p is None or o not in refs:
            print(f"{o:11s} not found"); rows.append(dict(object=o, error="not found")); continue
        if o == "cup_handle":
            p = refine_green(img, p); strip = [round(p[0], 1), round(p[1], 1)]
        dpx = np.array(p) - np.array(refs[o])
        pred = np.array(r["xy"]) + J @ dpx
        fwd, right = correction(r["xy"], pred)
        d = float(np.hypot(*(pred - r["xy"])))
        flags = f"--deeper-mm {fwd:+.0f} --shift-right-mm {right:+.0f}"
        print(f"{o:11s} ({p[0]:4.0f},{p[1]:4.0f}) ({pred[0]:6.1f},{pred[1]:6.1f}) ({r['xy'][0]:6.1f},{r['xy'][1]:6.1f}) {d:5.1f}  {flags}")
        rows.append(dict(object=o, px=[round(p[0], 1), round(p[1], 1)], ref_px=refs[o], z=r["z"],
                         pred_xy=pred.round(1).tolist(), taught_xy=list(r["xy"]), delta_mm=round(d, 1),
                         forward_mm=round(fwd, 1), right_mm=round(right, 1), flags=flags))
        cv2.circle(vis, (int(p[0]), int(p[1])), 8, (0, 0, 255), 2)
        cv2.circle(vis, (int(refs[o][0]), int(refs[o][1])), 8, (255, 0, 0), 2)
        cv2.putText(vis, f"{o} d={d:.0f}mm", (int(p[0]) + 10, int(p[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(str(od / "annotated.jpg"), vis)
    (od / "predict.json").write_text(json.dumps(dict(source=a.image or "livekit overview-2", rows=rows,
                                                     model=str(MODEL_PATH), loo_rms_mm=model.get("loo_rms_mm")), indent=1))
    gl = ROOT / "motions/gemini_log"; gl.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%H%M%S")
    rec = dict(run=f"predict_{ts}", time=time.strftime("%F %T"), model=os.environ.get("GEMINI_LOCATE_MODEL", "gemini-3.8-flash"),
               latency_s=latency, source=a.image or "livekit overview-2",
               objects={r["object"]: dict(px=r.get("px"), xy_pred=r.get("pred_xy"), taught_xy=r.get("taught_xy"),
                                          forward_mm=r.get("forward_mm"), right_mm=r.get("right_mm")) for r in rows},
               hsv_strip_px=strip, actual=None)
    (gl / f"predict_{ts}.json").write_text(json.dumps(rec, indent=1))
    readme = gl / "README.md"
    if not readme.exists():
        readme.write_text("# Gemini predictions vs actual grasp poses\n\n| run | time | source | object: xy_pred (fwd/right mm) | actual |\n|---|---|---|---|---|\n")
    cells = "; ".join(f"{r['object']}: {r.get('pred_xy')} ({r.get('forward_mm')}/{r.get('right_mm')})" for r in rows)
    with readme.open("a") as fh:
        fh.write(f"| predict_{ts} | {rec['time']} | {Path(rec['source']).name} | {cells} | |\n")
    print("saved", od, "and", gl / f"predict_{ts}.json")


if __name__ == "__main__":
    main()
