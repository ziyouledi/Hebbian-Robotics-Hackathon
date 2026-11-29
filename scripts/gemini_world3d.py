"""Gemini-only 3D world model of the overview camera (overview-2): camera pose (PnP), overlay, 3D plot.

Correspondences: frames of ~/data/hebbian-demo/*overview-2.mp4 (current camera placement, >= 16:09:27) at times
when /tmp/rua-agent/taught/*/log.txt says the arm was holding a MEASURED tool pose; Gemini locates the gripper
tip in each frame -> (u, v) <-> measured tool xyz. Gemini results are cached in motions/ovcal/world3d_corr.json.

  set -a; source .env; source .livekit.env; set +a
  PYTHONPATH=src uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
      --with google-genai --with matplotlib python -I scripts/gemini_world3d.py [--image F.jpg] [--refit]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hackathon.real.camera_pose import DEFAULT_PATH, load_pose, solve_pose  # noqa: E402

LOG = ROOT / "motions/gemini_log"
CORR = ROOT / "motions/ovcal/world3d_corr.json"
VID = Path.home() / "data/hebbian-demo"
TAUGHT = Path("/tmp/rua-agent/taught")
F_PRIOR = 1000.0
# video start (filename) + overlay offset (overlay wall clock - (start + t)), measured from the burnt-in timestamps.
# Only videos with the CURRENT camera placement (the camera was moved at ~16:09 after taskB_bag).
VIDEOS = {"20261129-160927_taskA9_pour": 1.07, "20261129-162303_FULLDEMO": 2.07, "20261129-163530_FULLDEMO2": 1.03}
TIP = {"gripper_tip": "the tip of the robot arm's gripper: the midpoint between the two white jaw fingertips "
                      "at the very end of the arm"}
TAUGHT_POSES = {"cup_grasp_a16": [318.2, -133.3, 110.0], "cup_on_plate (pour)": [252.9, 5.1, 198.8],
                "bag_grasp2": [344.8, 142.3, 49.6], "bag_drop": [295.2, 12.5, 160.8]}
# scene objects: (Gemini description, plane z mm, taught xy reference)
SCENE = {
    "handle_strip": ("the green sticker strip on the handle of the black cup", 110.0, TAUGHT_POSES["cup_grasp_a16"][:2]),
    "coffee_bag": ("the centre of the coffee drip bag in the white rack", 50.0, TAUGHT_POSES["bag_grasp2"][:2]),
    "cup_opening": ("the centre of the opening of the clear transparent plastic cup", 80.0, TAUGHT_POSES["bag_drop"][:2]),
    "pink_plate": ("the centre of the pink plate", 0.0, TAUGHT_POSES["bag_drop"][:2]),
}


def log_samples():
    """(wall datetime, xyz, run, name, sample delay s) for measured poses held >= 1 s (next command >= 1 s later)."""
    out = []
    pat = re.compile(r"^(\d\d:\d\d:\d\d)\s+-> (.+?) completed measured \[([-\d.]+), ([-\d.]+), ([-\d.]+)\]")
    for f in sorted(TAUGHT.glob("*/log.txt")):
        lines = f.read_text(errors="ignore").splitlines()
        for i, ln in enumerate(lines):
            m = pat.match(ln)
            if not m:
                continue
            t = datetime.strptime("2026-11-29 " + m.group(1), "%Y-%m-%d %H:%M:%S")
            nxt = None
            for l2 in lines[i + 1:]:
                if re.search(r"\$ hebbian-rua (move|gripper|go|home|run)", l2) or "-> " in l2 and "completed" in l2:
                    nxt = datetime.strptime("2026-11-29 " + l2[:8], "%Y-%m-%d %H:%M:%S")
                    break
            gap = 99.0 if nxt is None else (nxt - t).total_seconds()
            if gap < 1:
                continue
            # completion is logged with 1 s resolution: sample at +1.0 s when the hold lasts >= 2 s, else +0.6 s
            out.append((t, [float(m.group(k)) for k in (3, 4, 5)], f.parent.name, m.group(2), 1.0 if gap >= 2 else 0.6))
    return out


def video_time(t, delay=1.0):
    for v, off in VIDEOS.items():
        start = datetime.strptime(v[:15], "%Y%m%d-%H%M%S")
        p = VID / f"{v}_overview-2.mp4"
        if not p.exists():
            continue
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                    str(p)], capture_output=True, text=True).stdout or 0)
        tv = (t - start).total_seconds() - off + delay
        if 1.0 < tv < dur - 1.0:
            return p, tv
    return None, None


def grab_frame(path, tv):
    import cv2
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, tv * 1000.0)
    ok, im = cap.read()
    cap.release()
    return im if ok else None


def build_corr(max_n=60):
    from hackathon.real.gemini_scene import locate_scene_ex
    samples = [s[:4] + video_time(s[0], s[4]) for s in log_samples()]
    samples = [s for s in samples if s[4] is not None]
    # spread across heights: sort by z, take evenly
    samples.sort(key=lambda s: s[1][2])
    if len(samples) > max_n:
        samples = [samples[int(i)] for i in np.linspace(0, len(samples) - 1, max_n)]
    print(f"{len(samples)} held poses in video range; querying Gemini ...")

    def one(s):
        t, xyz, run, name, p, tv = s
        im = grab_frame(p, tv)
        if im is None:
            return None
        r = locate_scene_ex(im, TIP, max_width=1280, timeout_s=15.0, retries=1)
        if "gripper_tip" not in r.points:
            return None
        u, v, c = r.points["gripper_tip"]
        return {"run": run, "step": name, "wall": t.strftime("%H:%M:%S"), "video": p.name, "t_video": round(tv, 2),
                "xyz_mm": xyz, "uv": [round(u, 1), round(v, 1)], "conf": c, "image_size": [im.shape[1], im.shape[0]]}

    with ThreadPoolExecutor(8) as ex:
        rows = [r for r in ex.map(one, samples) if r]
    CORR.write_text(json.dumps({"model": "gemini-3.8-flash", "label": TIP, "rows": rows}, indent=1))
    return rows


def grab_live(path):
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/lk_overview_grab.py"), "station-d57093ff42f6", "overview-2",
                    str(path)], capture_output=True, text=True, timeout=60)


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", help="frame to annotate (default: grab live overview-2)")
    ap.add_argument("--refit", action="store_true", help="re-query Gemini on the recorded frames and re-solve")
    ap.add_argument("--resolve", action="store_true", help="re-solve from the cached Gemini correspondences")
    a = ap.parse_args()
    ts = time.strftime("%H%M%S")
    LOG.mkdir(parents=True, exist_ok=True)

    if a.refit or a.resolve or not DEFAULT_PATH.exists():
        rows = build_corr() if (a.refit or not CORR.exists()) else json.loads(CORR.read_text())["rows"]
        W, H = rows[0]["image_size"]
        obj = [r["xyz_mm"] for r in rows]
        img = [r["uv"] for r in rows]
        zs = [p[2] for p in obj]
        src = {"gripper_tip_in_recorded_frames": len(rows), "runs": sorted({r["run"] for r in rows}),
               "videos": sorted({r["video"] for r in rows}), "z_range_mm": [min(zs), max(zs)],
               "corr_file": str(CORR.relative_to(ROOT)), "gemini_model": "gemini-3.8-flash"}
        # The tool poses sit in 3 XY clusters (cup / plate / bag), so focal length and camera distance trade off
        # almost freely (scan: f 600..2000 px all give ~20 px RMS). Pin f to the phone main-camera prior
        # (~66 deg HFOV at 1280 px -> f ~ 1000 px) until a spread-out calibration sweep is recorded.
        src["focal_prior_px"] = F_PRIOR
        cam = solve_pose(obj, img, W, H, ransac_px=30.0, fit_k1=False, sources=src, f_fixed=F_PRIOR)
        cam.save()
        print(f"solved: f={cam.focal_px:.0f}px k1={cam.dist[0]:.3f} cam={cam.cam_pos_mm.round(0)} "
              f"rms={cam.reproj_err_px:.1f}px inliers {cam.n_inliers}/{cam.n_points}")
    cam = load_pose()
    rows = json.loads(CORR.read_text())["rows"] if CORR.exists() else []

    # ---- current frame + Gemini scene detections
    img_path = Path(a.image) if a.image else Path(f"/tmp/rua-agent/world3d_live_{ts}.jpg")
    if not a.image:
        grab_live(img_path)
    im = cv2.imread(str(img_path))
    if im is None:
        raise SystemExit(f"no frame at {img_path}")
    from hackathon.real.gemini_scene import locate_scene_ex
    r = locate_scene_ex(im, {k: v[0] for k, v in SCENE.items()} | TIP, max_width=1280, timeout_s=15.0)
    det = r.points

    ov = im.copy()
    P = cam.project
    # table grid z=0
    for x in range(100, 501, 50):
        q = P([[x, -250, 0], [x, 250, 0]]).astype(int); cv2.line(ov, tuple(q[0]), tuple(q[1]), (90, 90, 90), 1)
    for y in range(-250, 251, 50):
        q = P([[100, y, 0], [500, y, 0]]).astype(int); cv2.line(ov, tuple(q[0]), tuple(q[1]), (90, 90, 90), 1)
    o = P([[0, 0, 0]])[0]
    for e, col, nm in (([100, 0, 0], (0, 0, 255), "X"), ([0, 100, 0], (0, 255, 0), "Y"), ([0, 0, 100], (255, 0, 0), "Z")):
        q = P([e])[0]
        cv2.arrowedLine(ov, tuple(o.astype(int)), tuple(q.astype(int)), col, 3)
        cv2.putText(ov, nm, tuple(q.astype(int) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    cv2.putText(ov, "base", tuple(o.astype(int) + [6, -6]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    for nm, p in TAUGHT_POSES.items():
        q = P([p])[0].astype(int); g = P([[p[0], p[1], 0]])[0].astype(int)
        cv2.line(ov, tuple(g), tuple(q), (0, 200, 255), 1)
        cv2.drawMarker(ov, tuple(q), (0, 200, 255), cv2.MARKER_DIAMOND, 16, 2)
        cv2.putText(ov, f"{nm} z{p[2]:.0f}", tuple(q + [8, -8]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2)
    # calibration residuals (recorded frames): Gemini px (magenta) -> reprojected measured pose (cyan)
    for rw in rows:
        q = P([rw["xyz_mm"]])[0].astype(int); g = np.array(rw["uv"]).astype(int)
        cv2.line(ov, tuple(g), tuple(q), (255, 0, 255), 1)
        cv2.circle(ov, tuple(q), 3, (255, 255, 0), -1)
        cv2.circle(ov, tuple(g), 3, (255, 0, 255), -1)

    table = []
    est3d = {}
    for k, (desc, z, ref) in SCENE.items():
        if k not in det:
            table.append((k, None, None, ref, None)); continue
        u, v, _ = det[k]
        w = cam.pixel_to_world(u, v, z)
        est3d[k] = w
        err = float(np.hypot(w[0] - ref[0], w[1] - ref[1]))
        table.append((k, (u, v), w, ref, err))
        refpx = P([[ref[0], ref[1], z]])[0].astype(int)
        cv2.circle(ov, (int(u), int(v)), 7, (0, 0, 255), 2)
        cv2.line(ov, (int(u), int(v)), tuple(refpx), (0, 0, 255), 2)
        cv2.putText(ov, f"G:{k} -> ({w[0]:.0f},{w[1]:.0f},{z:.0f}) err {err:.0f}mm", (int(u) + 9, int(v) + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    if "gripper_tip" in det:
        u, v, _ = det["gripper_tip"]
        cv2.drawMarker(ov, (int(u), int(v)), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.putText(ov, f"PnP f={cam.focal_px:.0f}px rms {cam.reproj_err_px:.1f}px n={cam.n_inliers}/{cam.n_points} "
                f"cam {np.round(cam.cam_pos_mm).astype(int).tolist()} mm", (10, im.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    ov_path = LOG / f"world3d_overlay_{ts}.jpg"
    cv2.imwrite(str(ov_path), ov)

    print(f"\n{'object':14s} | {'Gemini px':12s} | {'3D estimate mm':22s} | {'taught xy':16s} | err mm")
    for k, uv, w, ref, err in table:
        print(f"{k:14s} | {'-' if uv is None else f'{uv[0]:.0f},{uv[1]:.0f}':12s} | "
              f"{'-' if w is None else f'{w[0]:.0f},{w[1]:.0f},{w[2]:.0f}':22s} | {ref[0]:.0f},{ref[1]:.0f}{'':8s} | "
              f"{'-' if err is None else f'{err:.0f}'}")

    # ---- 3D plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection="3d")
    gx, gy = np.meshgrid(np.linspace(-100, 500, 7), np.linspace(-300, 300, 7))
    ax.plot_wireframe(gx, gy, np.zeros_like(gx), color="0.8", lw=0.5)
    for e, c in (([150, 0, 0], "r"), ([0, 150, 0], "g"), ([0, 0, 150], "b")):
        ax.plot([0, e[0]], [0, e[1]], [0, e[2]], c, lw=3)
    ax.scatter([0], [0], [0], c="k", s=80, label="robot base")
    for nm, p in TAUGHT_POSES.items():
        ax.scatter(*p, c="orange", s=50, marker="D"); ax.text(*p, f" {nm}", fontsize=8)
    if rows:
        xyz = np.array([rw["xyz_mm"] for rw in rows])
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c="c", s=8, label="calib tool poses")
    C = cam.cam_pos_mm
    for k, w in est3d.items():
        ax.scatter(*w, c="red", s=50); ax.text(*w, f" G:{k}", fontsize=8, color="red")
        ax.plot([C[0], w[0]], [C[1], w[1]], [C[2], w[2]], "r:", lw=0.6)
    # frustum
    Wd, Hd = cam.width, cam.height
    d = 150.0
    corners = []
    for u, v in ((0, 0), (Wd, 0), (Wd, Hd), (0, Hd)):
        o_, dr = cam.ray(u, v)
        corners.append(C + dr / np.dot(dr, cam.view_dir) * d)
    for q in corners:
        ax.plot(*zip(C, q), "m", lw=1)
    cc = corners + [corners[0]]
    ax.plot(*zip(*cc), "m", lw=1.5)
    vd = C + cam.view_dir * 300
    ax.plot(*zip(C, vd), "m--", lw=1)
    ax.scatter(*C, c="m", s=80, marker="^", label=f"camera {np.round(C).astype(int).tolist()}")
    ax.set_xlabel("X fwd (mm)"); ax.set_ylabel("Y left (mm)"); ax.set_zlabel("Z up (mm)")
    allp = np.vstack([np.zeros(3), C, *TAUGHT_POSES.values()])
    mid = allp.mean(0); rng = (allp.max(0) - allp.min(0)).max() / 2 + 50
    ax.set_xlim(mid[0] - rng, mid[0] + rng); ax.set_ylim(mid[1] - rng, mid[1] + rng); ax.set_zlim(0, 2 * rng)
    ax.view_init(elev=25, azim=-135)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"Gemini-only world model: f={cam.focal_px:.0f}px rms={cam.reproj_err_px:.1f}px n={cam.n_inliers}/{cam.n_points}")
    png = LOG / f"world3d_{ts}.png"
    fig.savefig(png, dpi=110, bbox_inches="tight")
    print(f"\noverlay {ov_path}\nplot    {png}")
    subprocess.run(["open", str(ov_path), str(png)], check=False)


if __name__ == "__main__":
    main()
