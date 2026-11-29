"""Gemini CALIBRATION before a taught pick: relative pixel shift vs a reference frame -> small robot-XY correction.

No arm motion (camera + Gemini only). Lessons designed around:
  1. the absolute px->robot fit (motions/ovcal/homography_cam2_fromlogs.json) has ~50 mm error -> only its LOCAL
     linear part (Jacobian, mm/px + axis orientation) is used, on a pixel DELTA.
  2. B2: the reference px came from another frame/detector and Gemini confused the bag with the white rack ->
     the reference is captured here with the SAME camera, prompt and detector (--save-reference, object in its
     proven place); the bag prompt excludes the rack and two calls must agree.
  3. Gemini's handle bias (~15 mm toward the base, 20-30 mm left) is constant -> cancels in Gemini-now - Gemini-ref.

  .venv/bin/python scripts/gemini_calib.py --target cup --save-reference    # proven scene, arm parked
  .venv/bin/python scripts/gemini_calib.py --target bag                     # -> CALIB line + FLAGS line
  .venv/bin/python scripts/gemini_calib.py --target cup --mode absolute     # no reference: corrected Gemini 3D target
     (target = camera_pose_gemini pixel_to_world(px, z_obj) + motions/ovcal/gemini_bias.json; shift = target - taught)

Last stdout line is always `FLAGS <args for the pick script>` (empty on SKIP / any failure; exit code 0).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CALIB_DIR = ROOT / "motions/gemini_calib"
LOG = ROOT / "motions/gemini_log"
FIT = ROOT / "motions/ovcal/homography_cam2_fromlogs.json"
POSES = ROOT / "motions/teach/teach1/poses.json"
BIAS = ROOT / "motions/ovcal/gemini_bias.json"
PAN = (38.8, 0.0)                       # same pan axis as taught_cup_to_plate.py / taught_bag.py
GREEN_LO, GREEN_HI = (40, 60, 60), (86, 255, 255)
MIN_MM, AGREE_PX, BAG_AGREE_PX = 4.0, 15.0, 8.0

TARGETS = {
    "cup": dict(pose="cup_grasp_a16", label="handle_strip", objects={
        "handle_strip": "the centre of the small GREEN sticker strip on the handle of the black cup"}),
    "bag": dict(pose="bag_grasp2", label="coffee_bag", objects={
        "coffee_bag": "the centre of the printed paper coffee drip bag itself (NOT the white rack/stand holding it, "
                      "NOT any cup); point at the bag's paper body",
        "white_rack": "the centre of the white rack / stand that holds the coffee bag"}),
    # clear cup on the pink plate: bag DROP + cup POUR poses follow it (relative to the proven-scene reference)
    "clear": dict(pose="bag_drop", label="cup_opening", objects={
        "cup_opening": "the centre of the opening of the clear transparent plastic cup that stands ON THE PINK PLATE "
                       "(NOT the measuring jug with a handle, NOT any other cup)"}),
}
CLEAR_Z, CLEAR_MAX_MM = 80.0, 60.0


def clear_shift(cam, px_now, px_ref, z=CLEAR_Z) -> np.ndarray:
    """World XY shift of the clear cup: same camera/prompt/z for both -> constant Gemini bias cancels."""
    a = cam.pixel_to_world(float(px_now[0]), float(px_now[1]), z)[:2]
    b = cam.pixel_to_world(float(px_ref[0]), float(px_ref[1]), z)[:2]
    return np.asarray(a, float) - np.asarray(b, float)


def clear_decide(dmm, agree: bool, max_mm: float = CLEAR_MAX_MM):
    """-> (APPLY|INPLACE|ABORT, reason). No fallback: if the clear cup is not found / moved too far, do not pick."""
    d = float(math.hypot(*dmm))
    if not agree:
        return "ABORT", "clear-cup calls disagree"
    if d > max_mm:
        return "ABORT", f"clear cup moved {d:.1f} > {max_mm} mm"
    if d < MIN_MM:
        return "INPLACE", f"|d| {d:.1f} < {MIN_MM} mm"
    return "APPLY", "ok"


PLATE_Z, PLATE_AGREE_MM = 20.0, 10.0


def pink_centroid(img):
    """Pink plate centroid (px) in an overview-2 frame (largest pink blob below the top 200 rows) or None."""
    import cv2
    h = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(h, (150, 80, 80), (179, 255, 255)) | cv2.inRange(h, (0, 120, 80), (6, 255, 255))
    m[:200] = 0
    n, _, st, ce = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    return None if st[i, 4] < 5000 else [float(ce[i][0]), float(ce[i][1])]


def clear_total_shift(ref: dict, delta_mm) -> np.ndarray:
    """Shift for the bag DROP / cup POUR poses (proven with the clear cup at ref['proven_center_xy']):
    (clear_cup_center - proven centre) + Gemini delta since the reference frame."""
    base = np.asarray(ref.get("center_xy", [0, 0]), float) - np.asarray(ref.get("proven_center_xy", ref.get("center_xy", [0, 0])), float)
    return base + np.asarray(delta_mm, float)


def annotate(img, px, out_path, label):
    import cv2
    im = img.copy()
    u, v = int(round(px[0])), int(round(px[1]))
    cv2.drawMarker(im, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 40, 3)
    cv2.circle(im, (u, v), 25, (0, 0, 255), 2)
    cv2.putText(im, label, (u + 30, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(str(out_path), im)
    return out_path


# ----------------------------------------------------------------------------------------------- pure helpers
def jacobian(fit: dict, px) -> np.ndarray:
    """Local d(robot XY mm)/d(px) at px. Affine fit -> its linear part; homography -> numeric derivative."""
    if "A" in fit:
        return np.array(fit["A"], np.float64)[:, :2]
    Hi = np.linalg.inv(np.array(fit["H_tool_to_px"], np.float64))

    def f(p):
        q = Hi @ np.array([p[0], p[1], 1.0])
        return q[:2] / q[2]
    e = 1.0
    return np.c_[(f((px[0] + e, px[1])) - f((px[0] - e, px[1]))) / (2 * e),
                 (f((px[0], px[1] + e)) - f((px[0], px[1] - e))) / (2 * e)]


def delta_mm(J: np.ndarray, px_now, px_ref) -> np.ndarray:
    return J @ (np.asarray(px_now, float) - np.asarray(px_ref, float))


def gripper_frame(dxy, target_xy, pan=PAN):
    """World dXY -> (deeper, right) exactly as taught_cup_to_plate.py applies them (u = radial pan->target)."""
    ux, uy = target_xy[0] - pan[0], target_xy[1] - pan[1]
    n = math.hypot(ux, uy); ux, uy = ux / n, uy / n
    rx, ry = uy, -ux
    return dxy[0] * ux + dxy[1] * uy, dxy[0] * rx + dxy[1] * ry


def decide(dmm, apply_max_mm: float, agree: bool = True):
    """-> (APPLY|SKIP, reason)."""
    d = float(math.hypot(*dmm))
    if not agree:
        return "SKIP", "detectors disagree"
    if d < MIN_MM:
        return "SKIP", f"|d| {d:.1f} < {MIN_MM} mm (in place)"
    if d > apply_max_mm:
        return "SKIP", f"WARN object moved a lot ({d:.1f} > {apply_max_mm} mm), re-teach"
    return "APPLY", "ok"


def flags_for(target: str, dmm, target_xy) -> str:
    if target == "bag":
        return f"--shift-xy={round(float(dmm[0]), 1) + 0.0},{round(float(dmm[1]), 1) + 0.0}"
    deeper, right = gripper_frame(dmm, target_xy)
    return f"--shift-right-mm={round(right, 1) + 0.0} --deeper-mm={round(deeper, 1) + 0.0}"


RIM_PROMPT = {"black_cup": "the centre of the circular top opening (rim) of the black cup"}


def handle_from_rim(rim_xy, strip_xy, length_mm: float) -> np.ndarray:
    """Grasp point on the handle = cup rim centre + length_mm along the (rim -> green strip) direction.
    17:45 diagnosis: the strip moves ~10 mm with cup rotation while the rim centre stays put; with the A22 ground truth
    (rim (350.1,-133.3), strip (315.1,-139.4)) the A22 grasp lies ~29 mm along that ray (1.8 mm off it)."""
    r = np.asarray(rim_xy, float)[:2]
    d = np.asarray(strip_xy, float)[:2] - r
    n = float(np.hypot(*d))
    if n < 1e-6:
        raise ValueError("rim and strip coincide")
    return r + length_mm * d / n


def absolute_dmm(target: str, gemini_px, cam, bias: dict, pose_name: str | None = None, rim_px=None):
    """-> (target_xy, dmm = target - taught pose xy, bias entry). Taught xy = same frame the bias labels use."""
    sys.path.insert(0, str(ROOT / "src"))
    from hackathon.real import gemini_bias as gb
    T = TARGETS[target]
    b = bias["objects"][T["label"]]
    w = cam.pixel_to_world(float(gemini_px[0]), float(gemini_px[1]), float(b["z_plane"]))
    rm = b.get("rim_model")
    if rm and rim_px is not None:            # rotation-aware handle model (cup): rim centre + L along rim->strip
        wr = cam.pixel_to_world(float(rim_px[0]), float(rim_px[1]), float(rm["z_rim"]))
        tgt = handle_from_rim(wr[:2], w[:2], float(rm["length_mm"]))
        b = dict(b, model="rim_model", n=rm.get("n", 1), loo_rms=rm.get("loo_rms") or 0.0, confidence=rm.get("confidence", "low"))
    else:
        tgt = gb.apply(b, w[:2])
    if b.get("user_adjust_mm"):                         # user feedback term (e.g. bag ~10 mm too far forward, 17:35)
        tgt = np.asarray(tgt, float) + np.asarray(b["user_adjust_mm"], float)
    pose = {p["pose"]: p for p in json.loads(POSES.read_text())["poses"]}[pose_name or T["pose"]]
    txy = pose["tool"].get("commanded_mm", pose["tool"]["position_mm"])[:2]
    return tgt, tgt - np.asarray(txy, float), b


def measure(img, target: str, locate, hsv=None, n: int = 1) -> dict:
    """Gemini (n calls, median) [+ HSV green strip near it for the cup] -> {px, gemini_px, hsv_px, agree, ...}."""
    T = TARGETS[target]
    calls = []
    for _ in range(n):
        pts = locate(img, T["objects"])
        if T["label"] in pts:
            calls.append(pts)
    if not calls:
        return dict(error="gemini: no point")
    g = np.median([c[T["label"]][:2] for c in calls], axis=0)
    out = dict(gemini_px=[round(float(v), 1) for v in g], calls=[[round(float(v), 1) for v in c[T["label"]][:2]] for c in calls])
    agree = True
    if target == "cup":
        h = hsv(img, g) if hsv else None
        out["hsv_px"] = None if h is None else [round(float(v), 1) for v in h]
        out["gemini_hsv_px"] = None if h is None else round(float(np.hypot(*(np.array(h) - g))), 1)
        out["hsv_agree"] = bool(h is not None and out["gemini_hsv_px"] <= AGREE_PX)
        agree = True   # user 17:59 "ignore the green tag": Gemini alone decides; HSV is logged only
    else:
        sp = [math.dist(a, b) for a in out["calls"] for b in out["calls"]]
        out["call_spread_px"] = round(max(sp), 1) if sp else 0.0
        racks = [c["white_rack"][:2] for c in calls if "white_rack" in c]
        if racks:
            r = np.median(racks, axis=0)
            out["rack_px"] = [round(float(v), 1) for v in r]
            out["bag_rack_px"] = round(float(np.hypot(*(g - r))), 1)
        agree = out["call_spread_px"] <= (AGREE_PX if target == "clear" else BAG_AGREE_PX)
    out["agree"] = bool(agree)
    return out


# ----------------------------------------------------------------------------------------------- live I/O
def load_env():
    for name in (".env", ".livekit.env"):
        p = ROOT / name
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.replace("export ", "").strip(), v.strip().strip('"').strip("'"))


def grab(out_jpg: Path):
    import cv2
    subprocess.run(["uv", "run", "-q", "--with", "livekit", "--with", "livekit-api", "--with", "opencv-python-headless",
                    "--with", "numpy", "python", "-I", str(ROOT / "scripts/lk_overview_grab.py"), "station-d57093ff42f6",
                    "overview-2", str(out_jpg), "1"], env=dict(os.environ), check=True, capture_output=True, timeout=45)
    im = cv2.imread(str(out_jpg))
    if im is None:
        raise RuntimeError("no overview frame")
    return im


def live_locate(timeout_s: float):
    sys.path.insert(0, str(ROOT / "src"))
    from hackathon.real.gemini_scene import locate_scene
    model = os.environ.get("GEMINI_LOCATE_MODEL", "gemini-3.8-flash")
    return lambda img, objs: locate_scene(img, objs, model=model, timeout_s=timeout_s, retries=0), model


def live_hsv(img, near, r=60):
    sys.path.insert(0, str(ROOT / "src"))
    from hackathon.real.overview import hsv_blob
    u, v = near
    b = hsv_blob(img, GREEN_LO, GREEN_HI, 150, roi=(u - r, u + r, v - r, v + r), near=(u, v))
    return None if b is None else (b.u, b.v)


def readme_row(rec):
    md = LOG / "README.md"
    with md.open("a") as fh:
        fh.write(f"| calib_{rec['target']}_{rec['ts']} | {rec['time']} | {rec['mode']} | "
                 f"gemini {rec.get('now', {}).get('gemini_px')} hsv {rec.get('now', {}).get('hsv_px')} ref {rec.get('ref_px')} | "
                 f"dpx {rec.get('dpx')} dmm {rec.get('dmm')} -> {rec.get('decision')} {rec.get('flags') or ''} ({rec.get('reason')}) | |\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=list(TARGETS), required=True)
    ap.add_argument("--save-reference", action="store_true")
    ap.add_argument("--mode", choices=["relative", "absolute"], default="relative",
                    help="relative: Gemini-now vs saved reference frame; absolute: bias-corrected Gemini 3D vs taught pose")
    ap.add_argument("--apply-max-mm", type=float, default=15.0)
    ap.add_argument("--image", help="offline frame instead of a live LiveKit grab")
    ap.add_argument("--timeout", type=float, default=10.0, help="Gemini budget (s) for the whole measurement")
    ap.add_argument("--pose", default=None, help="taught pose to shift (default: the target's pose)")
    a = ap.parse_args(argv)
    t0 = time.time()
    ts = time.strftime("%H%M%S")
    rec = dict(target=a.target, ts=ts, time=time.strftime("%F %T"),
               mode="save-reference" if a.save_reference else ("absolute" if a.mode == "absolute" else "calib"))
    flags = ""
    try:
        import cv2
        load_env()
        T = TARGETS[a.target]
        pose_name = a.pose or T["pose"]
        pose = {p["pose"]: p for p in json.loads(POSES.read_text())["poses"]}[pose_name]
        txy = pose["tool"].get("commanded_mm", pose["tool"]["position_mm"])[:2]
        work = Path("/tmp/rua-agent/gemini_calib"); work.mkdir(parents=True, exist_ok=True)
        frame = Path(a.image) if a.image else work / f"{a.target}_{ts}.jpg"
        img = cv2.imread(str(frame)) if a.image else grab(frame)
        n = 3 if a.save_reference else (2 if a.target in ("bag", "clear") else 1)  # same n in absolute mode
        locate, model = live_locate(a.timeout if a.save_reference else a.timeout / n)
        rec.update(model=model, pose=pose_name, frame=str(frame))
        tg = time.time()
        m = measure(img, a.target, locate, live_hsv, n=n)
        rec.update(now=m, gemini_s=round(time.time() - tg, 2))
        if "error" in m:
            raise RuntimeError(m["error"])
        CALIB_DIR.mkdir(parents=True, exist_ok=True)
        ref_json = CALIB_DIR / f"reference_{a.target}.json"
        if a.save_reference:
            if not m["agree"]:
                raise RuntimeError(f"reference not saved: detectors disagree {m}")
            shutil.copy(frame, CALIB_DIR / f"reference_{a.target}.jpg")
            ref = dict(target=a.target, pose=T["pose"], pose_xy=txy, time=rec["time"], model=model, **m)
            if a.target == "clear" and ref_json.exists():   # keep the canonical centre geometry across re-references
                old = json.loads(ref_json.read_text())
                for k in ("center_xy", "proven_center_xy"):
                    if k in old:
                        ref[k] = old[k]
            ref_json.write_text(json.dumps(ref, indent=1))
            rec.update(decision="REFERENCE", ref_px=m["gemini_px"], reason=f"saved {ref_json.relative_to(ROOT)}")
            print(f"CALIB {a.target} REFERENCE saved: gemini {m['gemini_px']} hsv {m.get('hsv_px')} -> {ref_json.relative_to(ROOT)}")
        elif a.target == "clear":
            sys.path.insert(0, str(ROOT / "src"))
            from hackathon.real.camera_pose import load_pose
            if not ref_json.exists():
                raise RuntimeError(f"no reference {ref_json.relative_to(ROOT)}")
            ref = json.loads(ref_json.read_text())
            cam = load_pose()
            dmm = clear_shift(cam, m["gemini_px"], ref["gemini_px"])
            dec, why = clear_decide(dmm, m["agree"], a.apply_max_mm)
            # cross-check: pink plate centroid shift between the reference frame and now (must agree within 10 mm)
            ref_img = cv2.imread(str(CALIB_DIR / "reference_clear.jpg"))
            pc0, pc1 = (pink_centroid(ref_img) if ref_img is not None else None), pink_centroid(img)
            if pc0 and pc1:
                pd = clear_shift(cam, pc1, pc0, PLATE_Z)
                rec["plate_shift_mm"] = [round(float(v), 1) for v in pd]
                rec["plate_check"] = "ok" if math.dist(pd, dmm) <= PLATE_AGREE_MM else "WARN"
                if rec["plate_check"] == "WARN":
                    print(f"WARN clear: Gemini shift {np.round(dmm, 1)} vs pink plate shift {np.round(pd, 1)} differ > {PLATE_AGREE_MM} mm")
            else:
                rec["plate_check"] = "no plate"
            if rec.get("plate_shift_mm") is not None and (not m["agree"] or rec.get("plate_check") == "WARN"):
                # B13/A24: with the bag in the clear cup one Gemini call jumped 450 px -> deterministic plate centroid
                dmm = np.asarray(rec["plate_shift_mm"], float)
                dec, why = clear_decide(dmm, True, a.apply_max_mm)
                why = f"Gemini {'calls disagree' if not m['agree'] else 'disagrees with the plate'} -> pink plate centroid shift; {why}"
                rec["source"] = "plate"
            tot = clear_total_shift(ref, dmm) if dec in ("APPLY", "INPLACE") else np.zeros(2)
            if dec == "INPLACE":
                dmm_eff = np.zeros(2); tot = clear_total_shift(ref, dmm_eff)
            rec["total_shift_mm"] = [round(float(v), 1) for v in tot]
            ann = annotate(img, m["gemini_px"], work / f"clear_{ts}_annot.jpg", f"clear cup d=({dmm[0]:+.0f},{dmm[1]:+.0f})mm")
            rec.update(ref_px=ref["gemini_px"], dmm=[round(float(v), 1) for v in dmm], d_mm=round(float(np.hypot(*dmm)), 1),
                       decision=dec, reason=why, annotated=str(ann),
                       flags=f"--clear-shift={round(float(tot[0]), 1) + 0.0},{round(float(tot[1]), 1) + 0.0}" if dec != "ABORT" else "")
            flags = rec["flags"]
            print(f"CALIB clear px {m['gemini_px']} ref {ref['gemini_px']} dmm=({dmm[0]:+.1f},{dmm[1]:+.1f}) |d|={rec['d_mm']:.1f} "
                  f"-> {dec} ({why}) total pose shift {rec['total_shift_mm']} plate {rec.get('plate_shift_mm')} {rec['plate_check']} "
                  f"[calls {m.get('calls')} spread {m.get('call_spread_px')} px] annotated {ann}")
            print(f"CLEAR_DECISION {dec}")
        elif a.mode == "absolute":
            sys.path.insert(0, str(ROOT / "src"))
            from hackathon.real.camera_pose import load_pose
            bias = json.loads(BIAS.read_text())
            rim_px = None
            if a.target == "cup" and bias["objects"][TARGETS["cup"]["label"]].get("rim_model"):
                rr = locate(img, RIM_PROMPT)
                if "black_cup" in rr:
                    rim_px = [round(float(v), 1) for v in rr["black_cup"][:2]]
                rec["rim_px"] = rim_px
            tgt, dmm, b = absolute_dmm(a.target, m["gemini_px"], load_pose(), bias, pose_name, rim_px)
            dec, why = decide(dmm, a.apply_max_mm, m["agree"])
            f = flags_for(a.target, dmm, txy)
            rec.update(target_xy=[round(float(v), 1) for v in tgt], taught_xy=txy, dmm=[round(float(v), 1) for v in dmm],
                       d_mm=round(float(np.hypot(*dmm)), 1), decision=dec, reason=why, candidate_flags=f,
                       flags=f if dec == "APPLY" else "", bias=dict(model=b["model"], offset=b.get("offset"), n=b["n"],
                       loo_rms=b["loo_rms"], confidence=b["confidence"], fitted_at=bias["fitted_at"]))
            flags = rec["flags"]
            if why.startswith("WARN"):
                print(f"WARN {a.target}: object moved a lot ({rec['d_mm']} mm > {a.apply_max_mm}), re-teach")
            print(f"CALIB {a.target} ABS target=({tgt[0]:.1f},{tgt[1]:.1f}) taught=({txy[0]:.1f},{txy[1]:.1f}) "
                  f"dmm=({dmm[0]:+.1f},{dmm[1]:+.1f}) |d|={rec['d_mm']:.1f} -> {dec} ({why}) {f if dec == 'APPLY' else ''}  "
                  f"[gemini {m['gemini_px']} hsv {m.get('hsv_px')} agree={m['agree']} bias n={b['n']} "
                  f"loo {b['loo_rms']:.1f}mm {b['confidence']} {rec['gemini_s']}s]")
        else:
            if not ref_json.exists():
                raise RuntimeError(f"no reference {ref_json.relative_to(ROOT)} (run --save-reference in the proven scene)")
            ref = json.loads(ref_json.read_text())
            # like-with-like: Gemini-now vs Gemini-ref (constant Gemini bias cancels); HSV only gates agreement
            dpx = np.array(m["gemini_px"]) - np.array(ref["gemini_px"])
            J = jacobian(json.loads(FIT.read_text()), ref["gemini_px"])
            dmm = J @ dpx
            dec, why = decide(dmm, a.apply_max_mm, m["agree"])
            if a.target == "cup" and m.get("hsv_px") and ref.get("hsv_px"):
                rec["dmm_hsv"] = [round(float(v), 1) for v in J @ (np.array(m["hsv_px"]) - np.array(ref["hsv_px"]))]
            f = flags_for(a.target, dmm, txy)
            rec.update(ref_px=ref["gemini_px"], dpx=[round(float(v), 1) for v in dpx], dmm=[round(float(v), 1) for v in dmm],
                       d_mm=round(float(np.hypot(*dmm)), 1), decision=dec, reason=why, candidate_flags=f,
                       flags=f if dec == "APPLY" else "", mm_per_px=[round(float(v), 4) for v in np.linalg.svd(J, compute_uv=False)])
            flags = rec["flags"]
            if why.startswith("WARN"):
                print(f"WARN {a.target}: object moved a lot ({rec['d_mm']} mm > {a.apply_max_mm}), re-teach")
            print(f"CALIB {a.target} dpx=({dpx[0]:+.1f},{dpx[1]:+.1f}) dmm=({dmm[0]:+.1f},{dmm[1]:+.1f}) |d|={rec['d_mm']:.1f} "
                  f"-> {dec} ({why}) {f if dec == 'APPLY' else ''}  [gemini {m['gemini_px']} hsv {m.get('hsv_px')} "
                  f"agree={m['agree']} {rec['gemini_s']}s]")
    except Exception as e:  # noqa: BLE001 - calibration must never block the demo
        rec.update(decision="SKIP", reason=f"error: {type(e).__name__}: {str(e)[:200]}")
        print(f"CALIB {a.target} -> SKIP (error: {rec['reason']})")
    rec["total_s"] = round(time.time() - t0, 2)
    try:
        LOG.mkdir(parents=True, exist_ok=True)
        (LOG / f"calib_{a.target}_{ts}.json").write_text(json.dumps(rec, indent=1))
        readme_row(rec)
    except Exception as e:  # noqa: BLE001
        print(f"calib log failed: {e}")
    print(f"FLAGS {flags}".rstrip())
    return rec


if __name__ == "__main__":
    main()
