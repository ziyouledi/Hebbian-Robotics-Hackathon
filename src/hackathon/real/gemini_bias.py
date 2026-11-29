"""Systematic correction of Gemini localisation: target_xy = pixel_to_world(px, z_obj) + bias_obj.

Models (per object): "constant" (offset) or "affine" (2x2 + t, only with >= 5 independent scenes).
LOO is leave-one-SCENE-out (repeat frames of one static scene are not independent).
Targets are in the same frame as the taught pose the pick scripts shift (commanded xy), so the absolute shift
target - taught is 0 for the proven static scene.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BIAS_PATH = ROOT / "motions/ovcal/gemini_bias.json"
MIN_AFFINE_SCENES = 5
SIMPLER_WITHIN_MM = 2.0


def fit(model: str, pred, target) -> dict:
    P, T = np.asarray(pred, float).reshape(-1, 2), np.asarray(target, float).reshape(-1, 2)
    if model == "constant":
        return dict(model="constant", offset=[float(v) for v in (T - P).mean(0)])
    if model == "affine":
        X = np.c_[P, np.ones(len(P))]
        M, *_ = np.linalg.lstsq(X, T, rcond=None)          # T = P @ A.T + t
        return dict(model="affine", A=M[:2].T.tolist(), t=M[2].tolist())
    raise ValueError(model)


def apply(m: dict, xy) -> np.ndarray:
    p = np.asarray(xy, float)[:2]
    if m["model"] == "constant":
        return p + np.asarray(m["offset"])
    return np.asarray(m["A"]) @ p + np.asarray(m["t"])


def loo(model: str, pred, target, groups: Sequence) -> np.ndarray:
    """Leave-one-group-out residual norms (mm), one per sample. Empty if < 2 groups."""
    P, T, g = np.asarray(pred, float), np.asarray(target, float), np.asarray(groups)
    if len(set(g.tolist())) < 2:
        return np.array([])
    err = np.zeros(len(P))
    for k in set(g.tolist()):
        tr, te = g != k, g == k
        m = fit(model, P[tr], T[tr])
        err[te] = [np.hypot(*(apply(m, p) - t)) for p, t in zip(P[te], T[te])]
    return err


def select(pred, target, groups) -> dict:
    """Fit candidates, LOO each, pick the simplest within SIMPLER_WITHIN_MM of the best LOO RMS."""
    n_sc = len(set(groups))
    cands = ["constant"] + (["affine"] if n_sc >= MIN_AFFINE_SCENES else [])
    res = {}
    for c in cands:
        e = loo(c, pred, target, groups)
        res[c] = dict(fit(c, pred, target), loo_rms=float(np.sqrt(np.mean(e ** 2))) if e.size else None,
                      loo_max=float(e.max()) if e.size else None)
    best = min((r["loo_rms"] for r in res.values() if r["loo_rms"] is not None), default=None)
    pick = next((c for c in cands if best is None or res[c]["loo_rms"] <= best + SIMPLER_WITHIN_MM), "constant")
    P, T = np.asarray(pred, float), np.asarray(target, float)
    fe = [np.hypot(*(apply(res[pick], p) - t)) for p, t in zip(P, T)]
    return dict(res[pick], n=len(P), n_scenes=n_sc, fit_rms=float(np.sqrt(np.mean(np.square(fe)))),
                candidates={c: {k: v for k, v in r.items() if k.startswith("loo")} for c, r in res.items()},
                confidence="ok" if n_sc >= 3 else "low")


def load(path: str | Path = BIAS_PATH) -> dict:
    return json.loads(Path(path).read_text())
