"""Self-calibration of Gemini's world-coordinate judgement from free ground truth.

Every held arm pose gives a pair: encoder tool xyz <-> Gemini px of the gripper reference point (same camera
placement). Pairs go to motions/ovcal/selfcal_pairs.jsonl; `refit_from_pairs` re-solves the overview PnP (focal FREE
only when the pairs span enough heights/positions, else pinned) and reports RMS + leave-one-GROUP-out world error.
It writes a CANDIDATE file only; promoting it over camera_pose_gemini.json must refit gemini_bias in the same step
(the bias is pinned to the camera pose sha1).

Kinds of rows (field "kind"):
  pair            {xyz_mm, px, ref_point, conf, frame, group, placement}
  grasp           {object, grasp_xyz_mm, gemini_px, z_plane, frame, group}   measured successful grasp vs Gemini px
  user_adjust     {object, adjust_mm:[dx,dy,dz], note}                       e.g. "1 cm back" along the approach
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PAIRS = ROOT / "motions/ovcal/selfcal_pairs.jsonl"
CORR = ROOT / "motions/ovcal/world3d_corr.json"
CANDIDATE = ROOT / "motions/ovcal/camera_pose_selfcal_candidate.json"
REFITS = ROOT / "motions/ovcal/selfcal_refits.jsonl"
PLACEMENT = "overview-2@16:09"          # camera placement id (camera moved at ~16:09; bump when it moves)
REF_POINT = "gripper_tip_jaw_midpoint"  # same definition as world3d_corr.json - never mix other points into the PnP
FREE_F = dict(n=12, z_range=80.0, xy_spread=150.0)
F_PRIOR = 1000.0


def append(row: dict, path: Path = PAIRS) -> dict:
    row = dict(time=time.strftime("%F %T"), placement=PLACEMENT, **row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def log_pair(xyz_mm, px, conf, frame, group, ref_point=REF_POINT, **extra) -> dict:
    return append(dict(kind="pair", xyz_mm=[round(float(v), 1) for v in xyz_mm], px=[round(float(v), 1) for v in px],
                       conf=float(conf), frame=str(frame), group=str(group), ref_point=ref_point, **extra))


def log_user_adjust(obj: str, adjust_mm, note: str = "", **extra) -> dict:
    return append(dict(kind="user_adjust", object=obj, adjust_mm=[float(v) for v in adjust_mm], note=note, **extra))


def log_grasp(obj: str, grasp_xyz_mm, gemini_px, z_plane: float, frame, group, **extra) -> dict:
    return append(dict(kind="grasp", object=obj, grasp_xyz_mm=[float(v) for v in grasp_xyz_mm],
                       gemini_px=[float(v) for v in gemini_px], z_plane=float(z_plane), frame=str(frame), group=str(group), **extra))


def load_rows(path: Path = PAIRS, kind: Optional[str] = None) -> list[dict]:
    if not path.exists():
        return []
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return [r for r in rows if kind is None or r.get("kind") == kind]


def all_pairs(placement: str = PLACEMENT, include_corr: bool = True) -> list[dict]:
    """Seed pairs from world3d_corr.json (group = run) + logged pairs for this placement and reference point."""
    out = []
    if include_corr and CORR.exists():
        for r in json.loads(CORR.read_text())["rows"]:
            out.append(dict(xyz_mm=r["xyz_mm"], px=r["uv"], conf=r.get("conf", 1.0), group=r["run"], source="world3d_corr"))
    for r in load_rows(kind="pair"):
        if r.get("placement") == placement and r.get("ref_point") == REF_POINT:
            out.append(dict(r, source="selfcal"))
    return out


def spans(xyz) -> dict:
    X = np.asarray(xyz, float).reshape(-1, 3)
    if len(X) == 0:
        return dict(n=0, z_range=0.0, xy_spread=0.0)
    d = X[:, :2][:, None, :] - X[:, :2][None, :, :]
    return dict(n=len(X), z_range=float(np.ptp(X[:, 2])), xy_spread=float(np.sqrt((d ** 2).sum(-1)).max()))


def free_focal_ok(xyz, req: dict = FREE_F) -> bool:
    s = spans(xyz)
    return s["n"] >= req["n"] and s["z_range"] >= req["z_range"] and s["xy_spread"] >= req["xy_spread"]


def world_err(cam, xyz, px) -> np.ndarray:
    """|pixel_to_world(px, z_true) - xyz_true| in XY (mm) per pair - the error a grasp would see."""
    return np.array([float(np.hypot(*(cam.pixel_to_world(p[0], p[1], x[2])[:2] - np.asarray(x[:2]))))
                     for x, p in zip(np.asarray(xyz, float), np.asarray(px, float))])


def refit_from_pairs(pairs: Iterable[dict], width: int = 1280, height: int = 720, *, min_conf: float = 0.5,
                     ransac_px: float = 30.0, f_prior: float = F_PRIOR, force_pinned: bool = False) -> dict:
    """Solve the PnP from pairs; LOO grouped by hold/run (servo iterations are near-duplicates).
    -> {cam, focal_free, rms_px, loo_mm_rms, loo_mm_max, n, n_groups, spans}."""
    from hackathon.real.camera_pose import solve_pose
    P = [p for p in pairs if float(p.get("conf", 1.0)) >= min_conf]
    xyz = np.array([p["xyz_mm"] for p in P], float)
    px = np.array([p["px"] for p in P], float)
    groups = np.array([str(p.get("group", i)) for i, p in enumerate(P)])
    free = (not force_pinned) and free_focal_ok(xyz)
    kw = dict(ransac_px=ransac_px, f_fixed=None if free else f_prior)
    cam = solve_pose(xyz, px, width, height, **kw)
    loo = []
    for g in sorted(set(groups.tolist())):
        tr, te = groups != g, groups == g
        if tr.sum() < 6:
            continue
        try:
            c = solve_pose(xyz[tr], px[tr], width, height, **kw)
        except Exception:  # noqa: BLE001
            continue
        loo.extend(world_err(c, xyz[te], px[te]).tolist())
    loo = np.array(loo)
    return dict(cam=cam, focal_free=bool(free), focal_px=round(cam.focal_px, 1), rms_px=round(float(cam.reproj_err_px), 2),
                loo_mm_rms=round(float(np.sqrt(np.mean(loo ** 2))), 2) if loo.size else None,
                loo_mm_max=round(float(loo.max()), 2) if loo.size else None, n=len(P), n_groups=len(set(groups.tolist())),
                n_inliers=int(cam.n_inliers), spans={k: round(v, 1) for k, v in spans(xyz).items()})


def loo_current(cam, pairs: Iterable[dict], min_conf: float = 0.5) -> dict:
    """World error of an EXISTING camera model on the pairs (not LOO - it may have been fit on some of them)."""
    P = [p for p in pairs if float(p.get("conf", 1.0)) >= min_conf]
    e = world_err(cam, [p["xyz_mm"] for p in P], [p["px"] for p in P])
    return dict(n=len(P), mm_rms=round(float(np.sqrt(np.mean(e ** 2))), 2), mm_median=round(float(np.median(e)), 2))


def refit_and_record(write_candidate: bool = True) -> dict:
    """Refit, compare to the current model's in-sample world error, write the candidate if LOO beats it, log."""
    from hackathon.real.camera_pose import load_pose
    pairs = all_pairs()
    res = refit_from_pairs(pairs)
    cur = loo_current(load_pose(), pairs)
    better = res["loo_mm_rms"] is not None and res["loo_mm_rms"] < cur["mm_rms"]
    rec = {k: v for k, v in res.items() if k != "cam"}
    rec.update(time=time.strftime("%F %T"), placement=PLACEMENT, current_model_mm_rms=cur["mm_rms"], improves=bool(better),
               candidate=str(CANDIDATE.relative_to(ROOT)) if (better and write_candidate) else None)
    if better and write_candidate:
        res["cam"].sources = dict(res["cam"].sources, selfcal=rec)
        res["cam"].save(CANDIDATE)
    REFITS.parent.mkdir(parents=True, exist_ok=True)
    with REFITS.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec


def bias_samples(obj: str, cam, rows: Optional[list] = None) -> dict:
    """Per-object bias samples from successful grasps (+ user adjustments): pred = W(px, z), target = measured
    grasp xy (+ user adjust). Feed to gemini_bias.select(pred, target, groups)."""
    rows = load_rows() if rows is None else rows
    adj = np.zeros(2)
    for r in rows:
        if r.get("kind") == "user_adjust" and r.get("object") == obj:
            adj += np.asarray(r["adjust_mm"][:2], float)
    pred, tgt, grp = [], [], []
    for r in rows:
        if r.get("kind") == "grasp" and r.get("object") == obj:
            w = cam.pixel_to_world(r["gemini_px"][0], r["gemini_px"][1], r["z_plane"])
            pred.append([float(w[0]), float(w[1])])
            tgt.append((np.asarray(r["grasp_xyz_mm"][:2], float) + adj).tolist())
            grp.append(r["group"])
    return dict(pred=pred, target=tgt, groups=grp, user_adjust_sum=adj.tolist())


def approach_adjust(approach_xyz, mm_along: float) -> list:
    """'1 cm back along the approach' -> xy(z) adjustment: mm_along * unit approach (negative = back)."""
    a = np.asarray(approach_xyz, float)
    a = a / np.linalg.norm(a)
    return [round(float(v), 2) for v in mm_along * a]

