"""Closed-loop Gemini visual servo: move a bit -> photo -> Gemini measures gripper AND target in the SAME image ->
correct the RELATIVE xy error -> repeat. Pure / testable: no I/O, no arm calls.

Measurement (overview camera, PnP model `cam` = camera_pose.load_pose()):
    rel = W(target_px, z_target) - W(grip_px, z_grip)          W = cam.pixel_to_world(..)[:2]
    error = rel - ref_rel                                       (mm, robot XY; +error = move the gripper by +error)
`ref_rel` is the same quantity captured with the object in its PROVEN place and the gripper at the proven hover
(save-reference). Camera-model / Gemini errors common to both points cancel in the difference; a camera bump
shifts both rays alike. Without a reference, `model_ref_rel` gives the geometric one (hover -> grasp offset),
which is effectively absolute mode again (flagged in the result).

State = accumulated grasp shift (dx, dy) - the same thing `taught_bag.py --shift-xy` applies.
Rules: per-step clamp (step_max), total clamp (total_max) from the start pose, converge when |error| < tol,
stop after max_iter, divergence = error grew by > noise_mm twice in a row, reject a step on low Gemini
confidence, stale/occluded target, or Gemini-vs-HSV disagreement > agree_px.

Wrist camera fine phase (EXPERIMENTAL): `fit_wrist_jacobian` estimates a 2x2 px->mm map at the hover height from two
known small moves; `wrist_error_mm` maps (target px - reference px) through it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Callable, Optional, Sequence

import numpy as np


@dataclass
class ServoConfig:
    step_max: float = 10.0       # mm per correction
    total_max: float = 30.0      # mm total shift from the start pose
    tol: float = 3.0             # converged when |error| < tol
    max_iter: int = 5
    min_conf: float = 0.5        # Gemini confidence floor (target and gripper)
    agree_px: float = 15.0       # Gemini vs HSV cross-check
    noise_mm: float = 1.5        # error growth below this is noise, not divergence
    grip_check_mm: float = 25.0  # reject if Gemini's gripper point disagrees with the encoder by more (when known)
    max_error_mm: float = 50.0   # larger errors are implausible (wrong object / object gone) -> reject
    allow_stale: bool = False    # accept a target px cached from a clear (unoccluded) frame of a static object


@dataclass
class Detection:
    """One frame: pixel points (full-frame) + the planes they lie on (mm)."""
    grip_px: Optional[Sequence[float]]
    target_px: Optional[Sequence[float]]
    z_grip: float
    z_target: float
    grip_conf: float = 1.0
    target_conf: float = 1.0
    grip_hsv_px: Optional[Sequence[float]] = None      # optional colour cross-check of the gripper point
    target_hsv_px: Optional[Sequence[float]] = None    # optional colour cross-check of the target point
    target_stale: bool = False                          # target px reused from an earlier (unoccluded) frame
    grip_encoder_xyz: Optional[Sequence[float]] = None  # encoder tool xyz (sanity check of the gripper point only)


@dataclass
class StepResult:
    status: str                  # move | converged | reject | diverged | max_iter | limit
    reason: str = ""
    error_mm: Optional[list] = None
    error_norm: Optional[float] = None
    correction_mm: Optional[list] = None
    shift_mm: Optional[list] = None
    rel_mm: Optional[list] = None

    def to_json(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class ServoState:
    shift: np.ndarray = field(default_factory=lambda: np.zeros(2))
    errors: list = field(default_factory=list)   # accepted error norms
    grow: int = 0
    iters: int = 0
    history: list = field(default_factory=list)


def relative_xy(cam, det: Detection) -> np.ndarray:
    t = cam.pixel_to_world(float(det.target_px[0]), float(det.target_px[1]), float(det.z_target))[:2]
    g = cam.pixel_to_world(float(det.grip_px[0]), float(det.grip_px[1]), float(det.z_grip))[:2]
    return np.asarray(t - g, float)


def model_ref_rel(hover_xy, grasp_xy, target_offset_xy=(0.0, 0.0)) -> np.ndarray:
    """Geometric reference when no proven-scene reference exists: target point = grasp xy + offset (e.g. the
    Gemini bias / user_adjust for this object), gripper at the hover -> rel the camera SHOULD see."""
    return np.asarray(grasp_xy, float)[:2] - np.asarray(target_offset_xy, float)[:2] - np.asarray(hover_xy, float)[:2]


def check(det: Detection, cfg: ServoConfig) -> Optional[str]:
    """Reason to reject this detection, or None."""
    if det.grip_px is None:
        return "gripper not detected"
    if det.target_px is None:
        return "target not detected (occluded?)"
    if det.target_stale and not cfg.allow_stale:
        return "target px stale (occluded in this frame)"
    if det.grip_conf < cfg.min_conf:
        return f"gripper confidence {det.grip_conf:.2f} < {cfg.min_conf}"
    if det.target_conf < cfg.min_conf and not (det.target_stale and cfg.allow_stale):
        return f"target confidence {det.target_conf:.2f} < {cfg.min_conf} (occluded?)"
    for name, g, h in (("gripper", det.grip_px, det.grip_hsv_px), ("target", det.target_px, det.target_hsv_px)):
        if h is not None:
            d = math.dist(g[:2], h[:2])
            if d > cfg.agree_px:
                return f"{name}: Gemini vs HSV disagree by {d:.1f} px > {cfg.agree_px}"
    return None


def clamp_step(err: np.ndarray, shift: np.ndarray, cfg: ServoConfig) -> tuple[np.ndarray, bool]:
    """-> (correction, hit_total_limit). Per-step norm clamp, then the total shift stays within total_max."""
    c = np.asarray(err, float).copy()
    n = float(np.hypot(*c))
    if n > cfg.step_max:
        c *= cfg.step_max / n
    new = shift + c
    nn = float(np.hypot(*new))
    if nn > cfg.total_max:
        new *= cfg.total_max / nn
        return new - shift, True
    return c, False


def step(state: ServoState, det: Detection, cam, ref_rel, cfg: ServoConfig = ServoConfig()) -> StepResult:
    """One servo iteration on a detection taken at the CURRENT shift. Updates state.shift on 'move'."""
    state.iters += 1
    why = check(det, cfg)
    if why:
        r = StepResult("reject", why, shift_mm=_r(state.shift))
        state.history.append(r.to_json())
        if state.iters >= cfg.max_iter:
            r.status, r.reason = "max_iter", f"{why}; iteration limit {cfg.max_iter}"
        return r
    rel = relative_xy(cam, det)
    err = rel - np.asarray(ref_rel, float)[:2]
    en = float(np.hypot(*err))
    why = None
    if det.grip_encoder_xyz is not None:
        gw = cam.pixel_to_world(float(det.grip_px[0]), float(det.grip_px[1]), float(det.grip_encoder_xyz[2]))[:2]
        gr = float(np.hypot(*(gw - np.asarray(det.grip_encoder_xyz[:2], float))))
        if gr > cfg.grip_check_mm:
            why = f"gripper point {gr:.0f} mm from the encoder (> {cfg.grip_check_mm}): Gemini mislocated the tip"
    if why is None and en > cfg.max_error_mm:
        why = f"implausible error {en:.0f} mm > {cfg.max_error_mm} (wrong object / object gone?)"
    if why:
        r = StepResult("reject", why, error_mm=_r(err), error_norm=round(en, 2), rel_mm=_r(rel), shift_mm=_r(state.shift))
        state.history.append(r.to_json())
        if state.iters >= cfg.max_iter:
            r.status = "max_iter"
        return r
    if state.errors and en > state.errors[-1] + cfg.noise_mm:
        state.grow += 1
    else:
        state.grow = 0
    state.errors.append(en)
    base = dict(error_mm=_r(err), error_norm=round(en, 2), rel_mm=_r(rel))
    if en < cfg.tol:
        r = StepResult("converged", f"|error| {en:.1f} < {cfg.tol} mm", shift_mm=_r(state.shift), **base)
    elif state.grow >= 2:
        r = StepResult("diverged", "error grew twice in a row", shift_mm=_r(state.shift), **base)
    else:
        c, lim = clamp_step(err, state.shift, cfg)
        if float(np.hypot(*c)) < 0.5 and lim:
            r = StepResult("limit", f"total shift limit {cfg.total_max} mm reached", shift_mm=_r(state.shift), **base)
        else:
            state.shift = state.shift + c
            r = StepResult("move", "clamped to total limit" if lim else "", correction_mm=_r(c), shift_mm=_r(state.shift), **base)
            if state.iters >= cfg.max_iter:
                r.reason = (r.reason + "; " if r.reason else "") + f"last iteration ({cfg.max_iter}): move not verified"
    state.history.append(r.to_json())
    return r


def run_loop(observe: Callable[[np.ndarray], Detection], cam, ref_rel, cfg: ServoConfig = ServoConfig(),
             apply: Callable[[np.ndarray], None] | None = None) -> tuple[str, ServoState]:
    """Generic loop: observe(shift) -> Detection; apply(new_shift) moves the arm (None = simulate/dry-run).
    Returns (final status, state). Stops on converged / diverged / limit / max_iter."""
    st = ServoState()
    while True:
        r = step(st, observe(st.shift.copy()), cam, ref_rel, cfg)
        if r.status in ("converged", "diverged", "limit", "max_iter"):
            return r.status, st
        if r.status == "move" and apply is not None:
            apply(st.shift.copy())
        if st.iters >= cfg.max_iter:
            return "max_iter", st


# ------------------------------------------------------------------------------ wrist camera (EXPERIMENTAL)
def fit_wrist_jacobian(moves_mm: Sequence[Sequence[float]], dpx: Sequence[Sequence[float]]) -> np.ndarray:
    """2x2 J with d(target px) = J_inv * d(gripper move): from >= 2 non-parallel known small moves of the gripper
    (target static) and the observed target pixel shifts. Returns J_mm_per_px such that move = J @ (px - px_ref)."""
    M = np.asarray(moves_mm, float).reshape(-1, 2)
    P = np.asarray(dpx, float).reshape(-1, 2)
    # moving the gripper by m shifts the static target in the wrist image by p: P = M @ A.T  -> solve A, J = -inv(A)
    A, *_ = np.linalg.lstsq(M, P, rcond=None)
    return -np.linalg.inv(A.T)


def wrist_error_mm(J: np.ndarray, target_px, ref_px) -> np.ndarray:
    """Gripper move (mm) that brings the target back to its reference pixel (e.g. the jaw-gap centre)."""
    return J @ (np.asarray(target_px, float)[:2] - np.asarray(ref_px, float)[:2])


def _r(v) -> list:
    return [round(float(x), 2) + 0.0 for x in np.asarray(v).ravel()]
