"""Teach poses: record hand-guided SO-101 poses by name, derive object-relative offsets, plan a safe replay.

Used by scripts/teach_poses.py (CLI) and scripts/jog_page.py ("Teach: save pose" button). Everything here except
`capture_pose` is pure (no hardware, no network) so it is unit-tested in tests/real/test_teach.py.

Layout:  motions/teach/<SET>/<pose>/{state.json, wrist.jpg, overview.jpg, overview_raw.jpg, record.json}
         motions/teach/<SET>/poses.json   {"set": ..., "poses": [record, ...]}  (re-capturing a name replaces it)
         motions/teach/<SET>/derived.json (from --derive)
Overview detections are stored in raw px (the overview camera moved; no homography is required). If
motions/ovcal/current.json exists (an `H_tool_to_px` file), px are also mapped to robot XY.
"""
from __future__ import annotations

import json
import math
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from hackathon.real.rig import ROOT

TEACH_DIR = ROOT / "motions/teach"
RUA_CWD = Path.home() / "tools/rua-0.1.11"
UVX = ["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua"]
CURRENT_H = ROOT / "motions/ovcal/current.json"
PAN_AXIS = (38.8, 0.0)

# Suggested names, in the order the user asked for; the rest are extras.
SUGGESTED = ["cup_grasp", "cup_on_plate", "bag_grasp",
             "cup_standoff", "pour_0", "pour_90", "place_box", "bag_drop"]
# pose -> overview detection its XY offset is measured against in --derive
REFERENCE = {"cup_grasp": "green", "cup_standoff": "green", "cup_on_plate": "pink_plate",
             "pour_0": "pink_plate", "pour_90": "pink_plate", "bag_grasp": "coffee_bag"}

# HSV ranges (OpenCV H 0..179). PINK = configs/calib_poses.json marker range; the largest pink blob is the plate,
# the next (small) one is the fixed-jaw sticker.
ORANGE = ((5, 120, 150), (30, 255, 255))
GREEN = ((40, 60, 60), (86, 255, 255))
PINK = ((155, 60, 150), (178, 255, 255))

GEMINI_OBJECTS = {
    "black_cup": "centre of the opening of the black cup",
    "green_strip": "centre of the green strip / sticker on the black cup's handle",
    "cup_opening": "centre of the opening of the clear transparent plastic cup",
    "pink_plate": "centre of the pink plate the clear plastic cup stands on (the plate nearest the robot)",
    "coffee_bag": "centre of the coffee drip bag (paper sachet, about 35 x 75 mm)",
    "macbook_box": "centre of the top face of the white MacBook box",
    "gripper_tip": "the tip of the robot gripper fingers",
}

PLATE_MIN_AREA = 8000
NAME_RE = re.compile(r"[A-Za-z0-9_\-]{1,40}")
APPROACH_Z = 150.0
MAX_SPEED = 15.0
OPEN_FOR_APPROACH = 0.6


def check_name(name: str) -> str:
    name = str(name).strip()
    if not NAME_RE.fullmatch(name):
        raise ValueError("name must be 1-40 chars of A-Z a-z 0-9 _ -")
    return name


# ------------------------------------------------------------------ vision (px only)
def _blobs(im: np.ndarray, lo, hi, min_area: int = 60) -> list[dict]:
    import cv2
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(lo), np.array(hi))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        if st[i, 4] < min_area:
            continue
        ys, xs = np.nonzero(lab == i)
        pts = np.stack([xs, ys], 1).astype(np.float64)
        c = pts.mean(0)
        ev, evec = np.linalg.eigh(np.cov((pts - c).T)) if len(pts) > 2 else (np.ones(2), np.eye(2))
        ax = evec[:, int(np.argmax(ev))]
        ang = math.degrees(math.atan2(ax[1], ax[0]))
        ang = (ang + 90) % 180 - 90   # axis direction is sign-free -> (-90, 90]
        out.append({"u": float(c[0]), "v": float(c[1]), "area": int(st[i, 4]),
                    "bbox": [int(x) for x in st[i, :4]], "axis_deg": round(ang, 2),
                    "elongation": round(float(math.sqrt(max(ev.max(), 1e-9) / max(ev.min(), 1e-9))), 2)})
    return sorted(out, key=lambda b: -b["area"])


def detect_overview(im: np.ndarray) -> dict:
    """HSV detections in raw overview px. axis_deg = principal-axis angle in the image (deg, x right, y down)."""
    g = _blobs(im, *GREEN, min_area=300)
    p = _blobs(im, *PINK, min_area=80)
    o = _blobs(im, *ORANGE, min_area=60)
    det: dict[str, Any] = {"green": g[0] if g else None, "pink_plate": p[0] if p else None,
                           "pink_sticker": None, "orange": o[0] if o else None}
    # plate ~43k px^2 in the 15:33 top-down view, sticker ~350: a "plate" below PLATE_MIN_AREA is really the sticker
    if p and p[0]["area"] < PLATE_MIN_AREA:
        det["pink_plate"] = None
    small = [b for b in p if b["area"] <= 4000]
    if small:
        det["pink_sticker"] = small[0]
    return det


def annotate(im: np.ndarray, det: dict, gem: dict | None = None) -> np.ndarray:
    import cv2
    im = im.copy()
    col = {"green": (0, 0, 255), "pink_plate": (255, 0, 255), "pink_sticker": (255, 255, 0), "orange": (0, 140, 255)}
    for k, b in det.items():
        if b:
            x, y, w, h = b["bbox"]
            cv2.rectangle(im, (x, y), (x + w, y + h), col[k], 2)
            cv2.putText(im, k, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col[k], 1)
    for k, p in (gem or {}).items():
        cv2.drawMarker(im, (int(p[0]), int(p[1])), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 16, 2)
        cv2.putText(im, "g:" + k, (int(p[0]) + 6, int(p[1]) + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return im


# ------------------------------------------------------------------ homography helpers (optional)
def load_homography(path: Path | str | None = None) -> np.ndarray | None:
    p = Path(path) if path else CURRENT_H
    if not p.exists():
        return None
    return np.array(json.loads(p.read_text())["H_tool_to_px"], dtype=np.float64)


def px_to_xy(Hm: np.ndarray, u: float, v: float) -> list[float]:
    q = np.linalg.inv(Hm) @ np.array([u, v, 1.0])
    return [float(q[0] / q[2]), float(q[1] / q[2])]


def radial(tool_xy: Sequence[float], d: Sequence[float]) -> dict:
    """Express XY vector d in the radial frame at tool_xy (fwd = away from the pan axis, left = +90 deg)."""
    dx, dy = tool_xy[0] - PAN_AXIS[0], tool_xy[1] - PAN_AXIS[1]
    n = math.hypot(dx, dy) or 1.0
    f, l = (dx / n, dy / n), (-dy / n, dx / n)
    return {"fwd": d[0] * f[0] + d[1] * f[1], "left": d[0] * l[0] + d[1] * l[1]}


# ------------------------------------------------------------------ records
def build_record(set_name: str, pose: str, compact: dict, raw: Any, det: dict, gemini: dict | None,
                 files: dict, note: str = "") -> dict:
    """compact = one arm entry of `hebbian-rua state` (mm/deg)."""
    tool = compact["tool"]
    return {"set": set_name, "pose": pose, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note,
            "joint_names": (raw or {}).get("joint_names") if isinstance(raw, dict) else None,
            "joints_deg": compact["measured_joints_degrees"],
            "tool": {"position_mm": tool["position_mm"], "orientation": tool.get("orientation"),
                     "quaternion": tool.get("quaternion")},
            "gripper_opening": compact.get("gripper_opening"), "mode": compact.get("mode"),
            "overview_px": det, "gemini": gemini, "files": files}


def poses_path(set_name: str, root: Path = TEACH_DIR) -> Path:
    return root / check_name(set_name) / "poses.json"


def load_poses(set_name: str, root: Path = TEACH_DIR) -> list[dict]:
    p = poses_path(set_name, root)
    return json.loads(p.read_text())["poses"] if p.exists() else []


def save_record(rec: dict, root: Path = TEACH_DIR) -> Path:
    poses = [r for r in load_poses(rec["set"], root) if r["pose"] != rec["pose"]] + [rec]
    p = poses_path(rec["set"], root)
    p.parent.mkdir(parents=True, exist_ok=True)
    (p.parent / rec["pose"]).mkdir(exist_ok=True)
    (p.parent / rec["pose"] / "record.json").write_text(json.dumps(rec, indent=1))
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"set": rec["set"], "poses": poses}, indent=1))
    tmp.replace(p)
    return p


def get_pose(set_name: str, pose: str, root: Path = TEACH_DIR) -> dict:
    for r in load_poses(set_name, root):
        if r["pose"] == pose:
            return r
    raise KeyError(f"pose '{pose}' not in set '{set_name}'")


def table(poses: list[dict]) -> str:
    rows = [f"{'pose':<16}{'time':<21}{'tool mm (x,y,z)':<26}{'yaw':>7}{'grip':>7}  joints deg / detections"]
    for r in poses:
        t = r["tool"]["position_mm"]
        yaw = (r["tool"].get("orientation") or {}).get("jaw_yaw_degrees")
        det = ",".join(k for k, v in (r.get("overview_px") or {}).items() if v)
        gem = ",".join((r.get("gemini") or {}).get("points", {}) or {})
        rows.append(f"{r['pose']:<16}{r['time']:<21}{','.join(f'{v:.1f}' for v in t):<26}"
                    f"{(yaw if yaw is not None else float('nan')):7.1f}{(r.get('gripper_opening') or 0):7.3f}  "
                    f"{[round(j, 1) for j in r['joints_deg']]}  hsv[{det}] gem[{gem}]")
    return "\n".join(rows)


# ------------------------------------------------------------------ derive
def _ref_px(rec: dict, ref: str) -> tuple[list[float] | None, str | None]:
    """Reference object px: HSV first (green, pink_plate), else Gemini point of the same object."""
    det = rec.get("overview_px") or {}
    b = det.get(ref)
    if b:
        return [b["u"], b["v"]], "hsv"
    gname = {"green": "green_strip"}.get(ref, ref)
    g = ((rec.get("gemini") or {}).get("points") or {}).get(gname)
    if g:
        return [g[0], g[1]], "gemini"
    return None, None


def derive(poses: list[dict], Hm: np.ndarray | None) -> dict:
    out: dict[str, Any] = {"homography": bool(Hm is not None), "poses": {}, "summary": []}
    for r in poses:
        tool = r["tool"]["position_mm"]
        ref = REFERENCE.get(r["pose"])
        d: dict[str, Any] = {"tool_mm": tool, "joints_deg": r["joints_deg"], "gripper_opening": r.get("gripper_opening"),
                             "jaw_yaw_deg": (r["tool"].get("orientation") or {}).get("jaw_yaw_degrees"), "reference": ref}
        if ref:
            px, src = _ref_px(r, ref)
            d["ref_px"], d["ref_px_source"] = px, src
            gname = {"green": "green_strip"}.get(ref, ref)
            gp = ((r.get("gemini") or {}).get("points") or {}).get(gname)
            if gp and src == "hsv":
                d["ref_px_gemini"] = [gp[0], gp[1]]
                d["hsv_vs_gemini_px"] = round(math.hypot(px[0] - gp[0], px[1] - gp[1]), 1)
            if ref == "green" and (r.get("overview_px") or {}).get("green"):
                d["strip_axis_deg_px"] = r["overview_px"]["green"]["axis_deg"]
            if px is not None and Hm is not None:
                xy = px_to_xy(Hm, *px)
                off = [tool[0] - xy[0], tool[1] - xy[1]]
                d["ref_xy_mm"] = xy
                d["tool_minus_ref_mm"] = off
                d["tool_minus_ref_radial_mm"] = radial(tool, off)
                rr = d["tool_minus_ref_radial_mm"]
                out["summary"].append(f"{r['pose']}: tool - {ref} = fwd {rr['fwd']:+.1f}, left {rr['left']:+.1f} mm "
                                      f"(xy {off[0]:+.1f},{off[1]:+.1f}); tool z {tool[2]:.1f} mm")
            elif px is not None:
                out["summary"].append(f"{r['pose']}: {ref} at px ({px[0]:.0f},{px[1]:.0f}) [{src}]; no homography -> "
                                      f"no mm offset; tool {tool[0]:.1f},{tool[1]:.1f},{tool[2]:.1f}")
            else:
                out["summary"].append(f"{r['pose']}: {ref} not detected; tool {tool[0]:.1f},{tool[1]:.1f},{tool[2]:.1f}")
        else:
            out["summary"].append(f"{r['pose']}: waypoint tool {tool[0]:.1f},{tool[1]:.1f},{tool[2]:.1f}")
        out["poses"][r["pose"]] = d
    by = {r["pose"]: r for r in poses}
    for a, b in (("cup_standoff", "cup_grasp"), ("cup_grasp", "cup_on_plate")):
        if a in by and b in by:
            ta, tb = by[a]["tool"]["position_mm"], by[b]["tool"]["position_mm"]
            dv = [tb[i] - ta[i] for i in range(3)]
            out.setdefault("relative", {})[f"{b}_minus_{a}_mm"] = {"xyz": dv, "radial": radial(tb, dv[:2]), "dz": dv[2]}
            out["summary"].append(f"{b} - {a}: dxyz {dv[0]:+.1f},{dv[1]:+.1f},{dv[2]:+.1f} mm")
    return out


# ------------------------------------------------------------------ safe replay plan
def _ori_args(tool: dict) -> list[str]:
    """Orientation as --approach vector + --jaw-yaw-degrees (the form scripts/auto_calib.py uses)."""
    o = tool.get("orientation") or {}
    a, yaw = o.get("approach"), o.get("jaw_yaw_degrees")
    out = []
    if a:
        out += ["--approach", ",".join(f"{v:.4f}" for v in a)]
    if yaw is not None:
        out += ["--jaw-yaw-degrees", f"{yaw:.1f}"]
    return out


def goto_plan(rec: dict, current: dict, z_up: float = APPROACH_Z, speed: float = MAX_SPEED,
              open_first: bool = False) -> list[list[str]]:
    """hebbian-rua arg lists: preview (raised + final), lift to z_up, [open if --open-first and the record is
    closed], travel at z_up, move-joints to the recorded joints, then the recorded gripper.
    The gripper is NOT changed before the final step by default (e.g. cup_on_plate carries the cup)."""
    speed = min(float(speed), MAX_SPEED)
    sp = ["--speed-degrees-per-second", f"{speed:g}"]
    t = rec["tool"]["position_mm"]
    c = current["tool"]["position_mm"]
    zu = max(z_up, t[2], c[2])
    ori, cori = _ori_args(rec["tool"]), _ori_args(current["tool"])
    mm = lambda p: ",".join(f"{v:.1f}" for v in p)
    joints = ",".join(f"{v:.2f}" for v in rec["joints_deg"])
    g = rec.get("gripper_opening")
    plan = [["preview-pose", "arm", "--position-mm", mm([t[0], t[1], zu]), *ori],
            ["preview-pose", "arm", "--position-mm", mm(t), *ori],
            ["move-pose", "arm", "--position-mm", mm([c[0], c[1], zu]), *cori, *sp]]
    if open_first and g is not None and g < OPEN_FOR_APPROACH - 0.05:
        plan.append(["gripper", "arm", f"{OPEN_FOR_APPROACH:g}"])
    plan += [["move-pose", "arm", "--position-mm", mm([t[0], t[1], zu]), *ori, *sp],
             ["move-joints", "arm", "--joints-degrees", joints, *sp]]
    if g is not None:
        plan.append(["gripper", "arm", f"{g:.3f}"])
    return plan


MAX_PREVIEW_ERR_MM = 2.0


def step_ok(args: Sequence[str], code: int, out: Any) -> str | None:
    """None if the step is acceptable, else a reason to abort the replay."""
    if code != 0:
        return f"exit {code}: {json.dumps(out)[:300]}"
    if args[0] == "preview-pose":
        try:
            e = float(out["outcome"]["pose"]["position_error_mm"])
        except Exception:  # noqa: BLE001
            return "preview: no outcome.pose.position_error_mm: " + json.dumps(out)[:300]
        if e > MAX_PREVIEW_ERR_MM:
            return f"preview: position error {e:.1f} mm > {MAX_PREVIEW_ERR_MM} (unreachable/limited)"
    if args[0] in ("move-pose", "move-joints") and isinstance(out, dict):
        c = out.get("completion") or {}
        if c.get("stopped_short") or c.get("was_limited") or out.get("pose_limited"):
            return "motion limited / stopped short: " + json.dumps(c)[:300]
    return None


def cli_line(args: Sequence[str]) -> str:
    return "hebbian-rua " + shlex.join([str(a) for a in args])


def run_rua(args: Sequence[str], timeout: float = 90.0) -> tuple[int, dict]:
    p = subprocess.run([*UVX, *map(str, args)], cwd=RUA_CWD, capture_output=True, text=True, timeout=timeout)
    try:
        d = json.loads(p.stdout) if p.stdout.strip() else {}
    except json.JSONDecodeError:
        d = {"raw": p.stdout[:400]}
    if p.returncode != 0:
        d = d if isinstance(d, dict) else {"value": d}
        d.setdefault("stderr", p.stderr.strip()[:400])
    return p.returncode, d


def execute_plan(plan: list[list[str]], runner: Callable[[Sequence[str]], tuple[int, Any]],
                 dry_run: bool, echo: Callable[[str], None] = print) -> list[dict]:
    """Dry-run: only preview-pose is executed (read-only); everything else is printed. Live: abort on first bad step."""
    log = []
    for args in plan:
        echo(("$ " if not dry_run or args[0] == "preview-pose" else "[dry-run] $ ") + cli_line(args))
        if dry_run and args[0] != "preview-pose":
            log.append({"args": args, "dry": True})
            continue
        code, out = runner(args)
        why = step_ok(args, code, out)
        log.append({"args": args, "exit": code, "out": out, "abort": why})
        if why:
            echo("ABORT: " + why)
            if not dry_run and args[0] != "preview-pose":
                runner(["stop", "arm"])
            break
    return log


# ------------------------------------------------------------------ capture (hardware read-only)
def capture_pose(set_name: str, pose: str, *, gemini: bool = True, note: str = "",
                 overview_fn: Callable[[], np.ndarray] | None = None,
                 runner: Callable[[Sequence[str]], tuple[int, Any]] = run_rua,
                 root: Path = TEACH_DIR, echo: Callable[[str], None] = print) -> dict:
    """Read-only: state, raw state, wrist snapshot, overview frame + HSV px + Gemini px. Writes files + poses.json."""
    import cv2
    set_name, pose = check_name(set_name), check_name(pose)
    out = root / set_name / pose
    out.mkdir(parents=True, exist_ok=True)
    echo("$ " + cli_line(["state", "--raw"]))
    code, raw = runner(["state", "--raw"])
    if code != 0:
        raise RuntimeError(f"state --raw failed: {raw}")
    echo("$ " + cli_line(["state"]))
    code, st = runner(["state"])
    if code != 0:
        raise RuntimeError(f"state failed: {st}")
    compact = st["arms"][0]
    (out / "state.json").write_text(json.dumps({"compact": compact, "raw": raw}, indent=1))
    files = {"state": str(out / "state.json")}
    echo("$ " + cli_line(["camera", "snapshot", "wrist", "--out", str(out / "wrist.jpg")]))
    code, _ = runner(["camera", "snapshot", "wrist", "--out", str(out / "wrist.jpg")])
    if code == 0 and (out / "wrist.jpg").exists():
        files["wrist"] = str(out / "wrist.jpg")
    det: dict = {}
    gem = None
    if overview_fn is not None:
        try:
            ov = overview_fn()
        except Exception as e:  # noqa: BLE001 - record the pose even without the overview
            echo(f"overview frame failed: {type(e).__name__}: {e}")
            ov = None
        if ov is not None:
            cv2.imwrite(str(out / "overview_raw.jpg"), ov)
            files["overview_raw"] = str(out / "overview_raw.jpg")
            det = detect_overview(ov)
            Hm = load_homography()
            if Hm is not None:
                for b in det.values():
                    if b:
                        b["xy_mm"] = px_to_xy(Hm, b["u"], b["v"])
            if gemini:
                try:
                    from hackathon.real.gemini_scene import locate_scene_ex
                    r = locate_scene_ex(ov, GEMINI_OBJECTS)
                    gem = {"model": r.model, "seconds": r.latency_s,
                           "points": {k: [float(v) for v in p] for k, p in r.points.items()},
                           "error": r.error}
                    if Hm is not None:
                        gem["xy_mm"] = {k: px_to_xy(Hm, p[0], p[1]) for k, p in r.points.items()}
                except Exception as e:  # noqa: BLE001
                    gem = {"error": f"{type(e).__name__}: {e}"}
                echo(f"gemini: {json.dumps(gem)[:400]}")
            cv2.imwrite(str(out / "overview.jpg"), annotate(ov, det, (gem or {}).get("points")))
            files["overview"] = str(out / "overview.jpg")
    rec = build_record(set_name, pose, compact, raw, det, gem, files, note)
    save_record(rec, root)
    return rec
