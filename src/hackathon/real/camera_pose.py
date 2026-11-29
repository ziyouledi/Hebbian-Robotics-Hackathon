"""Overview-camera 3D pose model (robot frame: +X forward, +Y left, +Z up, mm, base at origin).

Pinhole camera with square pixels, principal point fixed at the image centre, optional k1. Solved from 2D-3D
correspondences (2D from Gemini) by a 1-D search over focal length, each step a RANSAC PnP + LM refinement.

    from hackathon.real.camera_pose import load_pose
    cam = load_pose()                                   # motions/ovcal/camera_pose_gemini.json
    xyz = cam.pixel_to_world(u, v, z_plane=110.0)       # ray / plane intersection, mm
    uv = cam.project([[300, -100, 110]])
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "motions/ovcal/camera_pose_gemini.json"


def make_K(f: float, w: int, h: int) -> np.ndarray:
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])


@dataclass
class CameraPose:
    K: np.ndarray
    dist: np.ndarray          # (5,) OpenCV order, only k1 used
    rvec: np.ndarray          # world -> camera
    tvec: np.ndarray          # mm
    width: int
    height: int
    reproj_err_px: float = float("nan")
    n_points: int = 0
    n_inliers: int = 0
    sources: dict = field(default_factory=dict)

    @property
    def R(self) -> np.ndarray:
        import cv2
        return cv2.Rodrigues(np.asarray(self.rvec, np.float64).reshape(3, 1))[0]

    @property
    def cam_pos_mm(self) -> np.ndarray:
        return (-self.R.T @ np.asarray(self.tvec, np.float64).reshape(3)).ravel()

    @property
    def view_dir(self) -> np.ndarray:
        """Optical axis (camera +Z) in the robot frame."""
        return self.R.T @ np.array([0.0, 0.0, 1.0])

    @property
    def focal_px(self) -> float:
        return float(self.K[0, 0])

    def project(self, pts_mm) -> np.ndarray:
        import cv2
        p = np.asarray(pts_mm, np.float64).reshape(-1, 3)
        uv, _ = cv2.projectPoints(p, np.asarray(self.rvec, np.float64), np.asarray(self.tvec, np.float64),
                                  self.K, self.dist)
        return uv.reshape(-1, 2)

    def ray(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """(origin, unit direction) of the back-projected ray in the robot frame."""
        import cv2
        n = cv2.undistortPoints(np.array([[[u, v]]], np.float64), self.K, self.dist).reshape(2)
        d = self.R.T @ np.array([n[0], n[1], 1.0])
        return self.cam_pos_mm, d / np.linalg.norm(d)

    def pixel_to_world(self, u: float, v: float, z_plane: float = 0.0) -> np.ndarray:
        """Intersect the pixel's ray with the horizontal plane z = z_plane (mm). Returns [x, y, z] mm."""
        o, d = self.ray(u, v)
        if abs(d[2]) < 1e-9:
            raise ValueError("ray parallel to plane")
        s = (z_plane - o[2]) / d[2]
        return o + s * d

    def to_json(self) -> dict:
        R = self.R
        yaw = float(np.degrees(np.arctan2(self.view_dir[1], self.view_dir[0])))
        tilt = float(np.degrees(np.arccos(np.clip(-self.view_dir[2], -1, 1))))
        return {
            "K": self.K.round(3).tolist(), "dist": np.asarray(self.dist).round(5).tolist(),
            "R": R.round(6).tolist(), "rvec": np.asarray(self.rvec).ravel().round(6).tolist(),
            "t": np.asarray(self.tvec).ravel().round(3).tolist(),
            "cam_pos_mm": self.cam_pos_mm.round(1).tolist(),
            "view_dir": self.view_dir.round(4).tolist(),
            "view_tilt_from_down_deg": round(tilt, 1), "view_azimuth_deg": round(yaw, 1),
            "focal_px": round(self.focal_px, 1), "image_size": [self.width, self.height],
            "reproj_err_px": round(float(self.reproj_err_px), 2),
            "n_points": int(self.n_points), "n_inliers": int(self.n_inliers), "sources": self.sources,
            "frame": "robot base: +X forward, +Y left, +Z up, mm; R,t map world->camera (OpenCV)",
        }

    def save(self, path: str | Path = DEFAULT_PATH) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_json(), indent=1))


def load_pose(path: str | Path = DEFAULT_PATH) -> CameraPose:
    j = json.loads(Path(path).read_text())
    return CameraPose(np.array(j["K"], np.float64), np.array(j["dist"], np.float64),
                      np.array(j["rvec"], np.float64), np.array(j["t"], np.float64),
                      int(j["image_size"][0]), int(j["image_size"][1]), j.get("reproj_err_px", float("nan")),
                      j.get("n_points", 0), j.get("n_inliers", 0), j.get("sources", {}))


def _pnp(obj, img, K, dist, thresh):
    import cv2
    ok, rv, tv, inl = cv2.solvePnPRansac(obj, img, K, dist, iterationsCount=500, reprojectionError=thresh,
                                         confidence=0.999, flags=cv2.SOLVEPNP_SQPNP)
    if not ok or inl is None or len(inl) < 6:
        return None
    inl = inl.ravel()
    rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], K, dist, rv, tv)
    # re-select inliers with the refined pose, refine again
    uv, _ = cv2.projectPoints(obj, rv, tv, K, dist)
    e = np.linalg.norm(uv.reshape(-1, 2) - img, axis=1)
    inl = np.where(e < thresh)[0]
    if len(inl) < 6:
        return None
    rv, tv = cv2.solvePnPRefineLM(obj[inl], img[inl], K, dist, rv, tv)
    uv, _ = cv2.projectPoints(obj, rv, tv, K, dist)
    e = np.linalg.norm(uv.reshape(-1, 2) - img, axis=1)
    return rv, tv, e, inl


def solve_pose(obj_mm: Sequence, img_px: Sequence, width: int, height: int, *, f_range=(400.0, 3000.0),
               ransac_px: float = 25.0, fit_k1: bool = False, sources: dict | None = None,
               f_fixed: float | None = None) -> CameraPose:
    """Joint focal + pose: golden-section-ish scan over f, RANSAC PnP + LM at each f, score = inlier RMS
    penalised by outlier count. Principal point fixed at the image centre. `f_fixed` pins the focal length
    (use when the 3D points are too clustered to separate focal length from camera distance)."""
    obj = np.asarray(obj_mm, np.float64).reshape(-1, 3)
    img = np.asarray(img_px, np.float64).reshape(-1, 2)
    if len(obj) < 6:
        raise ValueError("need >= 6 correspondences")
    dist = np.zeros(5)

    def score(f, k1=0.0):
        d = dist.copy(); d[0] = k1
        r = _pnp(obj, img, make_K(f, width, height), d, ransac_px)
        if r is None:
            return np.inf, None
        rv, tv, e, inl = r
        rms = float(np.sqrt(np.mean(e[inl] ** 2)))
        return rms * (1.0 + 2.0 * (len(obj) - len(inl)) / len(obj)), (rv, tv, e, inl, d)

    if f_fixed:
        f_range = (f_fixed, f_fixed)
    fs = np.geomspace(f_range[0], f_range[1], 60 if not f_fixed else 1)
    sc = [score(f)[0] for f in fs]
    i = int(np.argmin(sc))
    lo, hi = fs[max(0, i - 1)], fs[min(len(fs) - 1, i + 1)]
    for f in np.linspace(lo, hi, 40):
        sc.append(score(f)[0]); fs = np.append(fs, f)
    f_best = float(fs[int(np.argmin(sc))])
    best_k1 = 0.0
    if fit_k1:
        k1s = np.linspace(-0.3, 0.3, 25)
        kk = [score(f_best, k)[0] for k in k1s]
        best_k1 = float(k1s[int(np.argmin(kk))])
    s, res = score(f_best, best_k1)
    if res is None:
        raise RuntimeError("PnP failed for every focal length")
    rv, tv, e, inl, d = res
    rms = float(np.sqrt(np.mean(e[inl] ** 2)))
    src = dict(sources or {})
    src["inlier_mask"] = [int(k in set(inl.tolist())) for k in range(len(obj))]
    src["per_point_err_px"] = e.round(1).tolist()
    return CameraPose(make_K(f_best, width, height), d, rv.ravel(), tv.ravel(), width, height, rms, len(obj),
                      len(inl), src)
