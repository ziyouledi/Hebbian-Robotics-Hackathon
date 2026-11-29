"""Closed-loop Gemini visual servo (+ self-calibration logging) for the taught bag / cup grasps.

Loop (overview camera): hover above the current grasp estimate (bag: on the bag_grasp2 approach axis, exactly the
`taught_bag.py --axis A --shift-xy` geometry; cup: radial standoff) -> settle -> capture -> Gemini locates the
gripper tip AND the target -> relative error vs the proven-scene reference (hackathon.real.visual_servo) -> clamped
correction -> repeat. The bag is hidden under the wrist at the hover, so its px comes from a CLEAR frame (arm away,
bag static) and only the gripper px is measured per iteration (`target_stale`, allowed). Phases: --hover-axis
(default 75) then optionally --fine-axis (e.g. 20 mm above the grasp along the approach, addendum 2). The loop never
moves below the current phase's hover.

  # validate (no motion at all): live overview frame + tolerant state read, or recorded frames
  .venv/bin/python scripts/gemini_servo.py --target bag --dry-run
  .venv/bin/python scripts/gemini_servo.py --target bag --dry-run --frame F.jpg --grip-xyz 309,128.3,120.6 [--target-frame CLEAR.jpg]
  # proven scene: bag in place, arm at the proven hover -> reference
  .venv/bin/python scripts/gemini_servo.py --target bag --save-reference --target-frame CLEAR.jpg [--frame F --grip-xyz ..]
  # live (needs the arm free + the user's GO)
  .venv/bin/python scripts/gemini_servo.py --target bag --live [--fine-axis 20] [--then-grasp]
  # self-cal sweep (dry-run / preview only unless --live --sweep-go)
  .venv/bin/python scripts/gemini_servo.py --sweep 8 --dry-run [--preview]
  # log a user correction ("1 cm back along the approach")
  .venv/bin/python scripts/gemini_servo.py --target bag --user-adjust-along -10 --note "1 cm back"

Last stdout line: `FLAGS <args for the pick script>` (empty unless converged).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import gemini_calib as GC  # noqa: E402  (load_env, grab, gripper_frame)
import taught_cup_to_plate as T  # noqa: E402  (H/preview/move helpers; PAN)
from hackathon.real import selfcal  # noqa: E402
from hackathon.real.camera_pose import load_pose  # noqa: E402
from hackathon.real.visual_servo import Detection, ServoConfig, ServoState, model_ref_rel, step  # noqa: E402

POSES = ROOT / "motions/teach/teach1/poses.json"
BIAS = ROOT / "motions/ovcal/gemini_bias.json"
REF_DIR = ROOT / "motions/gemini_servo"
CROP = (100, 0, 1100, 720)
TIP = {"gripper_tip": "the tip of the robot arm's gripper: the midpoint between the two white jaw fingertips at the very end "
                      "of the arm (if the fingertips are hidden, give confidence < 0.5)"}
TARGETS = {
    "bag": dict(pose="bag_grasp2", label="coffee_bag", z=50.0, bias="coffee_bag", desc=(
        "the centre of the printed paper coffee drip bag itself (NOT the white rack/stand holding it, NOT any cup). It may be "
        "partly hidden under the robot arm: if you cannot see the bag paper itself, give confidence < 0.5")),
    "cup": dict(pose="cup_grasp_a16", label="handle_strip", z=110.0, bias="handle_strip", desc=(
        "the centre of the small GREEN sticker strip on the handle of the black cup (confidence < 0.5 if hidden)")),
}
GREEN = ((40, 60, 60), (86, 255, 255))
BLUE = ((95, 120, 70), (130, 255, 255))   # blue jaw stickers (cross-check only when visible)


def tilt_o(x, y, tilt_deg, yaw):
    az = math.atan2(y - T.PAN[1], x - T.PAN[0]); t = math.radians(tilt_deg)
    return {"approach": [math.sin(t) * math.cos(az), math.sin(t) * math.sin(az), -math.cos(t)], "jaw_yaw_degrees": yaw}


def geometry(target: str, shift, axis: float, standoff: float = 45.0):
    """-> (grasp xyz, orientation, hover xyz) for the shifted grasp - same maths as taught_bag.py --shift-xy/--axis
    (approach re-aimed radially) and taught_cup_to_plate.py's standoff."""
    P = {p["pose"]: p for p in json.loads(POSES.read_text())["poses"]}[TARGETS[target]["pose"]]
    b = list(P["tool"].get("commanded_mm") or P["tool"]["position_mm"]) if target == "cup" else list(P["tool"]["position_mm"])
    ob = dict(P["tool"]["orientation"])
    b = [b[0] + shift[0], b[1] + shift[1], b[2]]
    if target == "bag":
        if any(shift):
            hz = math.hypot(*ob["approach"][:2]); rx, ry = b[0] - T.PAN[0], b[1] - T.PAN[1]; rn = math.hypot(rx, ry)
            ob = dict(ob, approach=[hz * rx / rn, hz * ry / rn, ob["approach"][2]])
        ax = ob["approach"]
        hov = [b[0] - axis * ax[0], b[1] - axis * ax[1], b[2] - axis * ax[2]]
    else:
        ux, uy = b[0] - T.PAN[0], b[1] - T.PAN[1]; n = math.hypot(ux, uy)
        hov = [b[0] - standoff * ux / n, b[1] - standoff * uy / n, b[2]]
    return b, {"approach": ob["approach"], "jaw_yaw_degrees": ob["jaw_yaw_degrees"]}, hov


def bias_offset(target: str) -> tuple[np.ndarray, dict]:
    """Gemini bias offset (+ user_adjust_mm if the other agent added one) for the model reference. Read-only."""
    try:
        b = json.loads(BIAS.read_text())["objects"][TARGETS[target]["bias"]]
    except Exception:  # noqa: BLE001
        return np.zeros(2), {}
    off = np.asarray(b.get("offset", [0.0, 0.0]), float)
    ua = np.asarray((b.get("user_adjust_mm") or [0.0, 0.0])[:2], float)
    return off + ua, dict(offset=b.get("offset"), user_adjust_mm=b.get("user_adjust_mm"), n=b.get("n"), z_plane=b.get("z_plane"))


def read_state():
    """Tolerant state read (no health gate: another agent may be moving)."""
    try:
        a = T.H("state")["arms"][0]
        return a["tool"]["position_mm"], a.get("mode")
    except Exception as e:  # noqa: BLE001
        return None, f"state error {e}"


def locate(img, objs, n=2, timeout=8.0):
    from hackathon.real.gemini_scene import locate_scene_ex
    calls, lat = [], []
    for _ in range(n):
        r = locate_scene_ex(img, objs, crop=CROP, timeout_s=timeout, retries=0)
        lat.append(r.latency_s)
        if r.points:
            calls.append(r.points)
    out = {}
    for k in objs:
        pts = [c[k] for c in calls if k in c]
        if pts:
            m = np.median([p[:2] for p in pts], axis=0)
            spread = max((math.dist(a[:2], b[:2]) for a in pts for b in pts), default=0.0)
            out[k] = dict(px=[round(float(v), 1) for v in m], conf=float(np.median([p[2] for p in pts])),
                          spread_px=round(spread, 1), calls=[[round(p[0], 1), round(p[1], 1), p[2]] for p in pts])
    return out, lat


def hsv_near(img, rng, near, r=60):
    from hackathon.real.overview import hsv_blob
    u, v = near
    b = hsv_blob(img, rng[0], rng[1], 80, roi=(u - r, u + r, v - r, v + r), near=(u, v))
    return None if b is None else [round(b.u, 1), round(b.v, 1)]


def measure_target(img, target):
    t = TARGETS[target]
    pts, lat = locate(img, {t["label"]: t["desc"]})
    d = pts.get(t["label"])
    if d and target == "cup":
        d["hsv_px"] = hsv_near(img, GREEN, d["px"])
    if d and d["spread_px"] > 8.0:
        d["conf"] = min(d["conf"], 0.3); d["note"] = "calls disagree"
    return d, lat


def measure_grip(img):
    pts, lat = locate(img, TIP)
    d = pts.get("gripper_tip")
    if d:
        d["hsv_px"] = hsv_near(img, BLUE, d["px"], r=40)
    return d, lat


def annotate(img, path, grip, tgt, err=None):
    import cv2
    im = img.copy()
    for d, col in ((grip, (255, 128, 0)), (tgt, (0, 200, 255))):
        if d:
            u, v = (int(round(x)) for x in d["px"])
            cv2.drawMarker(im, (u, v), col, cv2.MARKER_CROSS, 30, 2)
            cv2.putText(im, f"{d['conf']:.2f}", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    if err is not None:
        cv2.putText(im, f"err {err}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(str(path), im)


def flags_for(target, shift, axis):
    if target == "bag":
        return f"--grasp-pose bag_grasp2 --axis {axis:g} --shift-xy={shift[0]:.1f},{shift[1]:.1f}"
    g, _, _ = geometry("cup", (0.0, 0.0), 0.0)
    deeper, right = GC.gripper_frame(shift, g[:2])
    return f"--grasp-pose cup_grasp_a16 --shift-right-mm={right:.1f} --deeper-mm={deeper:.1f}"


def detection(grip, tgt, tgt_stale, z_grip, target):
    return Detection(grip_px=grip["px"] if grip else None, target_px=tgt["px"] if tgt else None, z_grip=z_grip,
                     z_target=TARGETS[target]["z"], grip_conf=grip["conf"] if grip else 0.0,
                     target_conf=tgt["conf"] if tgt else 0.0, grip_hsv_px=(grip or {}).get("hsv_px"),
                     target_hsv_px=(tgt or {}).get("hsv_px"), target_stale=tgt_stale)


def sweep_poses(n: int):
    """Free-space self-cal poses: z 140-220, x 180-280, |y| <= 60 (bag y~140, cup y~-130), tool tilted 35 deg."""
    rng = np.random.default_rng(7)
    out = []
    for k in range(n):
        x, y, z = 180 + 100 * (k % 3) / 2, -60 + 120 * ((k * 5) % n) / max(1, n - 1), 140 + 80 * ((k * 3) % n) / max(1, n - 1)
        x += rng.uniform(-5, 5)
        out.append(([round(x, 1), round(y, 1), round(z, 1)], tilt_o(x, y, 35, 90.0)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=list(TARGETS), default="bag")
    mx = ap.add_mutually_exclusive_group()
    mx.add_argument("--dry-run", action="store_true", default=True)
    mx.add_argument("--live", action="store_true")
    ap.add_argument("--max-iter", type=int, default=5)
    ap.add_argument("--step-max", type=float, default=10.0)
    ap.add_argument("--total-max", type=float, default=30.0)
    ap.add_argument("--tol", type=float, default=3.0)
    ap.add_argument("--hover-axis", type=float, default=75.0, help="bag: hover this far back along the approach (proven entry)")
    ap.add_argument("--fine-axis", type=float, default=0.0, help="bag: second phase this far above the grasp (e.g. 20)")
    ap.add_argument("--sag-ff", type=float, default=8.0)
    ap.add_argument("--speed", type=float, default=8.0, help="deg/s inside the loop (<= 15 near objects)")
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--frame", help="dry-run: recorded overview frame with the gripper at the hover")
    ap.add_argument("--grip-xyz", help="dry-run: encoder tool xyz for --frame (x,y,z mm)")
    ap.add_argument("--target-frame", help="clear frame (arm away) for the target px; else the current frame")
    ap.add_argument("--save-reference", action="store_true")
    ap.add_argument("--log-dir", default="")
    ap.add_argument("--log-pairs", action="store_true", help="append gripper px <-> encoder xyz pairs (default on in --live)")
    ap.add_argument("--then-grasp", action="store_true")
    ap.add_argument("--run", default="", help="run id for --then-grasp")
    ap.add_argument("--sweep", type=int, default=0)
    ap.add_argument("--sweep-go", action="store_true", help="REQUIRED with --live --sweep (explicit GO)")
    ap.add_argument("--preview", action="store_true", help="dry-run: also call preview-pose (no motion)")
    ap.add_argument("--user-adjust-along", type=float, default=None, help="log a user correction along the approach (mm, - = back)")
    ap.add_argument("--user-adjust-xy", default="", help="log a user correction dx,dy (mm)")
    ap.add_argument("--note", default="")
    a = ap.parse_args(argv)
    live = a.live
    T.DRY = not live
    ts = time.strftime("%H%M%S")
    out = Path(a.log_dir) if a.log_dir else ROOT / f"motions/gemini_log/servo_{a.target}_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    T.LOGF = open(out / "log.txt", "a")
    log = T.log
    GC.load_env()
    import cv2

    tgt_cfg = TARGETS[a.target]
    # ---------------------------------------------------------------- user correction -> labelled self-cal sample
    if a.user_adjust_along is not None or a.user_adjust_xy:
        _, o, _ = geometry(a.target, (0.0, 0.0), 0.0)
        adj = selfcal.approach_adjust(o["approach"], a.user_adjust_along) if a.user_adjust_along is not None else \
            [float(v) for v in a.user_adjust_xy.split(",")] + [0.0]
        row = selfcal.log_user_adjust(tgt_cfg["bias"], adj, a.note or f"along {a.user_adjust_along}")
        log(f"user adjust logged: {row}")
        print("FLAGS")
        return row

    # ---------------------------------------------------------------- calibration sweep
    if a.sweep:
        poses = sweep_poses(a.sweep)
        if live and not a.sweep_go:
            raise SystemExit("--live --sweep needs --sweep-go (explicit GO from the user)")
        for k, (p, o) in enumerate(poses):
            log(f"sweep {k}: {p} approach {[round(v, 3) for v in o['approach']]}")
            if a.preview or live:
                T.preview(p, o, f"sweep{k}")
            if live:
                T.move(p, o, 12, f"sweep{k}")
                time.sleep(a.settle)
                pos, _ = read_state()
                f = out / f"sweep{k}.jpg"
                img = GC.grab(f)
                g, lat = measure_grip(img)
                if g and pos:
                    selfcal.log_pair(pos, g["px"], g["conf"], f, f"sweep_{ts}_{k}", source="sweep")
                log(f"  pos {pos} grip {g}")
        print("FLAGS")
        return

    cam = load_pose()
    cfg = ServoConfig(step_max=a.step_max, total_max=a.total_max, tol=a.tol, max_iter=a.max_iter, allow_stale=True)
    ref_path = REF_DIR / f"reference_{a.target}.json"
    off, binfo = bias_offset(a.target)
    rec = dict(target=a.target, ts=ts, mode="live" if live else "dry-run", bias=binfo, iterations=[])

    # target px from a clear frame (bag hidden under the wrist at the hover)
    tframe = Path(a.target_frame) if a.target_frame else None
    t_img = cv2.imread(str(tframe)) if tframe else None
    tgt_clear, tl = measure_target(t_img, a.target) if t_img is not None else (None, [])
    if tframe:
        log(f"target from clear frame {tframe}: {tgt_clear} ({tl} s)")
        annotate(t_img, out / "target_clear.jpg", None, tgt_clear)

    def observe(shift, phase_axis, k):
        """-> (Detection, info). Live: grab + state; dry-run: --frame/--grip-xyz or one live frame."""
        if a.frame:
            img = cv2.imread(a.frame)
            pos = [float(v) for v in a.grip_xyz.split(",")] if a.grip_xyz else None
            fpath = Path(a.frame)
        else:
            fpath = out / f"it{k}_ax{phase_axis:g}.jpg"
            img = GC.grab(fpath)
            pos, _ = read_state()
        t0 = time.time()
        grip, gl = measure_grip(img)
        tgt, tl2, stale = tgt_clear, [], tgt_clear is not None
        fresh, tl2 = measure_target(img, a.target)
        if fresh and fresh["conf"] >= cfg.min_conf:
            tgt, stale = fresh, False
        if pos is not None:
            exp = geometry(a.target, shift, phase_axis)[2]
            if math.dist(pos[:2], exp[:2]) > 15.0:
                log(f"  NOTE arm at {pos}, not at the expected hover {[round(float(v), 1) for v in exp]}: the first live move goes to the hover")
        z_grip = pos[2] if pos else geometry(a.target, shift, phase_axis)[2][2]
        det = detection(grip, tgt, stale, z_grip, a.target)
        det.grip_encoder_xyz = pos
        info = dict(frame=str(fpath), encoder_xyz=pos, grip=grip, target=tgt, target_fresh=fresh, target_stale=stale,
                    gemini_s=round(time.time() - t0, 2), latency=gl + tl2)
        annotate(img, out / f"it{k}_ax{phase_axis:g}_ann.jpg", grip, tgt)
        if grip and pos and (a.log_pairs or live) and grip["conf"] >= 0.5:
            selfcal.log_pair(pos, grip["px"], grip["conf"], fpath, f"servo_{ts}", source="servo", phase_axis=phase_axis)
        return det, info

    flags = ""
    try:
        phases = [a.hover_axis] + ([a.fine_axis] if a.fine_axis and a.target == "bag" else [])
        if a.save_reference:
            det, info = observe(np.zeros(2), phases[0], 0)
            if det.grip_px is None or det.target_px is None or det.grip_conf < 0.5 or det.target_conf < 0.5:
                raise T.Abort(f"reference not saved: weak detections {info}")
            rel = cam.pixel_to_world(*det.target_px, det.z_target)[:2] - cam.pixel_to_world(*det.grip_px, det.z_grip)[:2]
            REF_DIR.mkdir(parents=True, exist_ok=True)
            ref_path.write_text(json.dumps(dict(target=a.target, axis=phases[0], ref_rel=[round(float(v), 2) for v in rel],
                                                time=time.strftime("%F %T"), **info), indent=1, default=str))
            log(f"REFERENCE saved {ref_path.relative_to(ROOT)}: ref_rel {rel.round(1).tolist()}")
            print("FLAGS")
            return
        st = ServoState()
        for ph in phases:
            if ref_path.exists() and json.loads(ref_path.read_text()).get("axis") == ph:
                ref_rel, ref_kind = np.asarray(json.loads(ref_path.read_text())["ref_rel"]), "proven-scene reference"
            else:
                g, _, hov = geometry(a.target, (0.0, 0.0), ph)
                ref_rel, ref_kind = model_ref_rel(hov, g, off), "MODEL reference (bias+user_adjust; absolute-ish)"
                if live and a.target == "bag" and not ref_path.exists():
                    log("WARN no proven-scene reference: servoing on the model reference")
            log(f"phase axis {ph:g}: ref_rel {np.round(ref_rel, 1).tolist()} ({ref_kind})")
            st.iters, st.errors, st.grow = 0, [], 0
            if live:
                g, o, hov = geometry(a.target, st.shift, ph)
                T.preview([hov[0], hov[1], hov[2] + a.sag_ff], o, f"hover ax{ph:g}")
                T.move([hov[0], hov[1], hov[2] + a.sag_ff], o, a.speed, f"hover ax{ph:g}")
            while True:
                k = len(rec["iterations"])
                if live:
                    time.sleep(a.settle)
                det, info = observe(st.shift, ph, k)
                r = step(st, det, cam, ref_rel, cfg)
                g, o, hov = geometry(a.target, st.shift, ph)
                it = dict(phase_axis=ph, ref_kind=ref_kind, ref_rel=np.round(ref_rel, 2).tolist(), **r.to_json(), **info,
                          next_hover=[round(float(v), 1) for v in hov])
                if a.target == "bag":   # what the camera-model-only (absolute) answer would have said, for comparison
                    if det.target_px is not None:
                        w = cam.pixel_to_world(*det.target_px, det.z_target)[:2] + off
                        it["absolute_shift_mm"] = [round(float(v), 1) for v in w - np.asarray(geometry(a.target, (0, 0), 0)[0][:2])]
                    if det.grip_px is not None and info["encoder_xyz"]:
                        wg = cam.pixel_to_world(*det.grip_px, det.z_grip)[:2]
                        it["grip_model_residual_mm"] = [round(float(v), 1) for v in wg - np.asarray(info["encoder_xyz"][:2])]
                rec["iterations"].append(it)
                log(f"it{k} ax{ph:g}: {r.status} {r.reason} err {r.error_mm} |e| {r.error_norm} corr {r.correction_mm} "
                    f"shift {r.shift_mm} grip {det.grip_px} c{det.grip_conf:.2f} tgt {det.target_px} c{det.target_conf:.2f}"
                    f"{' (stale)' if det.target_stale else ''} gemini {info['gemini_s']}s -> next hover {it['next_hover']}")
                if r.status == "reject" and live and st.iters < cfg.max_iter:
                    continue                      # re-photograph (no motion) and try again
                if r.status != "move":
                    break
                if not live:
                    log(f"  DRY: would preview + move-pose {[round(float(v), 1) for v in (hov[0], hov[1], hov[2] + a.sag_ff)]} "
                        f"approach {[round(float(v), 4) for v in o['approach']]} @ {a.speed} deg/s --expected-revision arm=0")
                    r.status = "dry_stop"
                    break
                T.preview([hov[0], hov[1], hov[2] + a.sag_ff], o, f"it{k}")
                T.move([hov[0], hov[1], hov[2] + a.sag_ff], o, a.speed, f"it{k}")   # StoppedShort -> Abort -> stop
                if st.iters >= cfg.max_iter:
                    r.status = "max_iter"
                    break
            rec[f"phase_{ph:g}"] = r.status
            if r.status != "converged":
                break
        rec["final_shift_mm"] = [round(float(v), 1) for v in st.shift]
        rec["result"] = r.status
        cand = flags_for(a.target, st.shift, a.hover_axis)
        rec["candidate_flags"] = cand
        if r.status == "converged":
            flags = cand
            g, o, _ = geometry(a.target, st.shift, 0.0)
            log(f"CONVERGED: corrected grasp {[round(v, 1) for v in g]} approach {[round(v, 4) for v in o['approach']]}")
            if live and a.then_grasp and a.target == "bag":
                cmd = [sys.executable, str(ROOT / "scripts/taught_bag.py"), "--run", a.run or f"Bservo_{ts}", *flags.split()]
                log("$ " + " ".join(cmd))
                subprocess.run(cmd, cwd=ROOT)
        log(f"RESULT {r.status} shift {rec['final_shift_mm']} candidate flags: {cand}")
    except T.Abort as e:
        rec["result"] = f"ABORT: {e}"
        log(f"ABORT: {e}")
    finally:
        (out / "servo.json").write_text(json.dumps(rec, indent=1, default=str))
        log(f"log: {out}")
    print(f"FLAGS {flags}".rstrip())
    return rec


if __name__ == "__main__":
    main()
