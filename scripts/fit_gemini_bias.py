"""Fit motions/ovcal/gemini_bias.json: per-object correction of Gemini 3D (PnP camera, per-object z plane).

  .venv/bin/python scripts/fit_gemini_bias.py --remeasure   # Gemini on the saved frames (runtime prompts) -> samples
  .venv/bin/python scripts/fit_gemini_bias.py               # refit from motions/ovcal/gemini_bias_samples.json

No arm I/O. Frames: overview-2 after the 16:09:27 camera move, arm out of the target area. Labels = commanded xy of the
successful pick in that scene (same frame as the taught pose gemini_calib.py shifts).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from hackathon.real import gemini_bias as gb  # noqa: E402
from hackathon.real.camera_pose import DEFAULT_PATH as CAM_PATH, load_pose  # noqa: E402

SAMPLES = ROOT / "motions/ovcal/gemini_bias_samples.json"
T = "/tmp/rua-agent/"
CUP_A10 = [315.1, -136.4]      # cup_grasp_a10 commanded: A10/A11 POURED_AND_RETURNED
CUP_A16 = [319.6, -138.6]      # cup_grasp_a16 commanded: A17/A18/A19 POURED_AND_RETURNED (cup put back there 16:56)
BAG2 = [344.8, 142.3]          # bag_grasp2: B5 16:32 / B8 17:13 gripped
DROP = [295.2, 12.5]           # bag_drop: B5/B8 bag landed in the clear cup
# frame, scene id, {object: target xy}; cup_opening target is a release pose (cup-radius tolerance) -> low confidence
FRAMES = [
    (T + "gemini_log_A9_161000.jpg", "S1_1610", dict(handle_strip=CUP_A10, cup_opening=DROP)),
    (T + "gemini_log_A9_161014.jpg", "S1_1610", dict(handle_strip=CUP_A10, cup_opening=DROP)),
    (T + "gemini_log_A10_161306.jpg", "S1_1610", dict(handle_strip=CUP_A10, cup_opening=DROP)),
    (T + "gemini_log_A11_161639.jpg", "S2_1616", dict(handle_strip=CUP_A10, cup_opening=DROP)),
    (T + "gemini_calib/cup_170352.jpg", "S3_1703", dict(handle_strip=CUP_A16, cup_opening=DROP, coffee_bag=BAG2)),
    (T + "world3d_live_170432.jpg", "S3_1703", dict(handle_strip=CUP_A16, cup_opening=DROP)),
    (T + "world3d_live_170646.jpg", "S3_1703", dict(handle_strip=CUP_A16, cup_opening=DROP)),
    (T + "world3d_live_171243.jpg", "S4_1712", dict(handle_strip=CUP_A16, cup_opening=DROP, coffee_bag=BAG2)),
]
Z = dict(handle_strip=110.0, cup_opening=80.0, coffee_bag=50.0)
Z_ALT = dict(coffee_bag=85.0)
# Handle labels in S1/S2 are hand-placed cups grasped within tolerance (A11's strip moved ~25 px while the same pose
# worked; camera checked static to <1 px), so they disagree by ~16 mm. The model uses only scenes where the cup was put
# back BY THE ARM at the proven cup_grasp_a16 pose (label = true handle position); the all-scene fit/LOO is kept as a
# diagnostic.
FIT_SCENES = {"handle_strip": {"S3_1703", "S4_1712"}}
OPENING = {"cup_opening": "the centre of the opening of the clear transparent plastic cup"}


def remeasure():
    import cv2
    import gemini_calib as gc
    gc.load_env()
    locate, model = gc.live_locate(15.0)
    rows = []
    for path, scene, labels in FRAMES:
        im = cv2.imread(path)
        if im is None:
            print("missing", path); continue
        row = dict(frame=path, scene=scene, model=model, px={}, extra={})
        m = gc.measure(im, "cup", locate, gc.live_hsv, n=1)
        if "gemini_px" in m and m["agree"]:
            row["px"]["handle_strip"] = m["gemini_px"]
        row["extra"]["cup"] = m
        if "coffee_bag" in labels:
            mb = gc.measure(im, "bag", locate, n=2)
            if "gemini_px" in mb and mb["agree"]:
                row["px"]["coffee_bag"] = mb["gemini_px"]
            row["extra"]["bag"] = mb
        po = locate(im, OPENING)
        if "cup_opening" in po:
            row["px"]["cup_opening"] = [round(float(v), 1) for v in po["cup_opening"][:2]]
        print(scene, Path(path).name, row["px"])
        rows.append(row)
    SAMPLES.write_text(json.dumps(dict(measured_at=time.strftime("%F %T"), rows=rows), indent=1))


def build(z_over=None):
    cam = load_pose()
    z = dict(Z, **(z_over or {}))
    data = {}
    labels = {p: lab for p, _, lab in FRAMES}
    for r in json.loads(SAMPLES.read_text())["rows"]:
        for obj, px in r["px"].items():
            if obj not in labels.get(r["frame"], {}):
                continue
            w = cam.pixel_to_world(px[0], px[1], z[obj])
            d = data.setdefault(obj, dict(pred=[], target=[], groups=[], frames=[]))
            d["pred"].append([float(w[0]), float(w[1])]); d["target"].append(labels[r["frame"]][obj])
            d["groups"].append(r["scene"]); d["frames"].append(Path(r["frame"]).name)
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--remeasure", action="store_true")
    a = ap.parse_args()
    if a.remeasure or not SAMPLES.exists():
        remeasure()
    out = dict(fitted_at=time.strftime("%F %T"), camera_pose=str(Path(CAM_PATH).relative_to(ROOT)),
               camera_pose_sha1=hashlib.sha1(Path(CAM_PATH).read_bytes()).hexdigest()[:12],
               samples=str(SAMPLES.relative_to(ROOT)), formula="target_xy = pixel_to_world(px, z)[:2] + model",
               loo="leave-one-scene-out", objects={})
    for zo in (None, Z_ALT):
        for obj, d in build(zo).items():
            if zo and obj not in zo:
                continue
            keep = [i for i, g in enumerate(d["groups"]) if obj not in FIT_SCENES or g in FIT_SCENES[obj]]
            s = gb.select(*([d[k][i] for i in keep] for k in ("pred", "target", "groups")))
            if len(keep) < len(d["groups"]):
                s_all = gb.select(d["pred"], d["target"], d["groups"])
                s["all_scenes_diagnostic"] = {k: s_all[k] for k in ("offset", "n", "n_scenes", "loo_rms", "loo_max", "fit_rms")}
                s["fit_scenes"] = sorted(FIT_SCENES[obj])
                s["confidence"] = "low"
                d = {k: [d[k][i] for i in keep] for k in d}
            s.update(z_plane=(zo or Z)[obj], source_frames=d["frames"], scenes=sorted(set(d["groups"])))
            key = obj if not zo else f"{obj}@z{zo[obj]:.0f}"
            out["objects"][key] = s
            print(f"{key:18s} n={s['n']} scenes={s['n_scenes']} {s['model']} "
                  f"{[round(v, 1) for v in s.get('offset', [])]} fit_rms={s['fit_rms']:.1f} "
                  f"loo_rms={s['loo_rms'] if s['loo_rms'] is None else round(s['loo_rms'], 1)} "
                  f"loo_max={s['loo_max'] if s['loo_max'] is None else round(s['loo_max'], 1)} {s['confidence']}"
                  + (f"  [all scenes: {[round(v, 1) for v in s['all_scenes_diagnostic']['offset']]} n={s['all_scenes_diagnostic']['n']} "
                     f"loo_rms={s['all_scenes_diagnostic']['loo_rms']:.1f}]" if "all_scenes_diagnostic" in s else ""))
    gb.BIAS_PATH.write_text(json.dumps(out, indent=1))
    print("wrote", gb.BIAS_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
