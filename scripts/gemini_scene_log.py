"""Log Gemini scene coordinates (overview frame) next to the ACTUAL robot poses of a run.

  pre : grab one overview frame, Gemini locate_scene (GEMINI_LOCATE_MODEL, default gemini-3.8-flash) for the scene
        objects + HSV green strip, robot XY if motions/ovcal/homography_cam2_fromlogs.json exists; writes
        motions/gemini_log/<run>_<HHMMSS>.json (+ annotated jpg, gitignored).
  post: fill actual.{grasp_tool_mm, pour_tool_mm, grasp_ok} from /tmp/rua-agent/taught/<run>/result.json and append
        a row to motions/gemini_log/README.md.

  set -a; source .env; source .livekit.env; set +a
  PYTHONPATH=src uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy --with google-genai \
      python -I scripts/gemini_scene_log.py pre --run A9
  .venv/bin/python scripts/gemini_scene_log.py post --run A9
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "motions/gemini_log"
OBJECTS = {
    "handle_strip": "the green sticker strip on the handle of the black cup",
    "black_cup": "the centre of the black cup body",
    "cup_opening": "the centre of the opening of the clear transparent plastic cup",
    "pink_plate": "the centre of the pink plate",
    "coffee_bag": "the coffee drip bag / the white bag rack",
}


def latest(run):
    fs = sorted(LOG.glob(f"{run}_*.json"))
    return fs[-1] if fs else None


def pre(run):
    import cv2
    import numpy as np
    sys.path.insert(0, str(ROOT / "src"))
    from hackathon.real.gemini_scene import locate_scene_ex
    LOG.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%H%M%S")
    img = Path(f"/tmp/rua-agent/gemini_log_{run}_{ts}.jpg")
    subprocess.run([sys.executable, "-I", str(ROOT / "scripts/lk_overview_grab.py"), "station-d57093ff42f6", "overview-2", str(img)],
                   capture_output=True, text=True, timeout=60)
    im = cv2.imread(str(img))
    if im is None:
        raise SystemExit("no overview frame")
    model = os.environ.get("GEMINI_LOCATE_MODEL", "gemini-3.8-flash")
    t0 = time.time()
    r = locate_scene_ex(im, OBJECTS, model=model)
    lat = round(time.time() - t0, 2)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(cv2.inRange(hsv, np.array((40, 60, 60)), np.array((86, 255, 255))), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, s, c = cv2.connectedComponentsWithStats(m)
    strip = [round(float(v), 1) for v in c[1 + int(np.argmax(s[1:, 4]))]] if n > 1 else None
    hp = ROOT / "motions/ovcal/homography_cam2_fromlogs.json"
    Hi, A = None, None
    if hp.exists():
        hj = json.loads(hp.read_text())
        if "H_tool_to_px" in hj:
            Hi = np.linalg.inv(np.array(hj["H_tool_to_px"], np.float64))
        elif "A" in hj:                      # affine px -> robot XY (another agent's fit; see its loo_rms_mm)
            A = np.array(hj["A"], np.float64)
    def xy(p):
        if p is None:
            return None
        if A is not None:
            return [round(float(v), 1) for v in A[:, :2] @ np.array(p[:2]) + A[:, 2]]
        if Hi is None:
            return None
        return [round(float(v), 1) for v in cv2.perspectiveTransform(np.array([[p[:2]]], np.float64), Hi)[0, 0]]
    objs = {}
    a = im.copy()
    for k in OBJECTS:
        p = r.points.get(k)
        objs[k] = {"px": None if p is None else [round(p[0], 1), round(p[1], 1)], "conf": None if p is None else p[2], "xy_pred": xy(p)}
        if p:
            cv2.drawMarker(a, (int(p[0]), int(p[1])), (0, 0, 255), cv2.MARKER_CROSS, 26, 2)
            cv2.putText(a, k, (int(p[0]) + 8, int(p[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    if strip:
        cv2.drawMarker(a, (int(strip[0]), int(strip[1])), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 22, 2)
    rec = {"run": run, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "latency_s": lat, "error": r.error,
           "objects": objs, "hsv_strip_px": strip, "hsv_strip_xy_pred": xy(strip),
           "homography": str(hp.relative_to(ROOT)) if hp.exists() else None,
           "actual": {"grasp_tool_mm": None, "pour_tool_mm": None, "grasp_ok": None}}
    out = LOG / f"{run}_{ts}.json"
    out.write_text(json.dumps(rec, indent=1))
    cv2.imwrite(str(out.with_suffix(".jpg")), a)
    print(f"GEMINI {model} {lat}s: " + "; ".join(f"{k} px {v['px']} xy {v['xy_pred']}" for k, v in objs.items())
          + f"; HSV strip px {strip} xy {xy(strip)} -> {out.relative_to(ROOT)}")


def post(run):
    f = latest(run)
    rec = json.loads(f.read_text())
    res = json.loads(Path(f"/tmp/rua-agent/taught/{run}/result.json").read_text())
    rec["actual"] = {"grasp_tool_mm": res.get("grasp_tool_mm"), "pour_tool_mm": res.get("pour_tool_mm"),
                     "grasp_ok": res.get("grasp_ok"), "result": res.get("result")}
    f.write_text(json.dumps(rec, indent=1))
    h = rec["objects"]["handle_strip"]
    g = rec["actual"]["grasp_tool_mm"]
    err = None
    if h.get("xy_pred") and g:
        err = round(math.dist(h["xy_pred"], g[:2]), 1)
    md = LOG / "README.md"
    if not md.exists():
        md.write_text("# Gemini scene coordinates vs actual robot poses\n\nPer-run JSON + annotated overview (jpg, gitignored) "
                      "written by scripts/gemini_scene_log.py. xy_pred needs motions/ovcal/homography_cam2_fromlogs.json.\n\n"
                      "| run | Gemini handle px -> pred XY | HSV strip px | actual grasp XY (mm) | error mm | result |\n"
                      "|---|---|---|---|---|---|\n")
    with md.open("a") as fh:
        fh.write(f"| {run} | {h.get('px')} -> {h.get('xy_pred')} | {rec.get('hsv_strip_px')} | "
                 f"{None if not g else [round(v, 1) for v in g]} | {err} | {res.get('result')} |\n")
    print(f"logged {f.relative_to(ROOT)}: actual {rec['actual']}, error {err}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["pre", "post"])
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    pre(a.run) if a.mode == "pre" else post(a.run)
