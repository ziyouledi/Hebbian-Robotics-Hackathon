import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from hackathon.real import gemini_bias as gb  # noqa: E402


def test_constant_fit_and_apply():
    pred = [[300, -140], [310, -150], [305, -145]]
    tgt = [[308, -127], [318, -137], [313, -132]]
    m = gb.fit("constant", pred, tgt)
    assert np.allclose(m["offset"], [8, 13])
    assert np.allclose(gb.apply(m, [311, -147, 110]), [319, -134])


def test_affine_recovers_transform():
    rng = np.random.default_rng(0)
    P = rng.uniform(200, 400, (8, 2))
    A, t = np.array([[1.02, 0.05], [-0.03, 0.97]]), np.array([4.0, -6.0])
    m = gb.fit("affine", P, P @ A.T + t)
    assert np.allclose(m["A"], A) and np.allclose(m["t"], t)


def test_loo_leaves_whole_scene_out():
    pred = [[0, 0], [0, 0], [0, 0]]
    tgt = [[10, 0], [10, 0], [20, 0]]
    e = gb.loo("constant", pred, tgt, ["a", "a", "b"])
    assert np.allclose(e, [10, 10, 10])          # repeats of scene a do not train on themselves
    assert gb.loo("constant", pred, tgt, ["a", "a", "a"]).size == 0


def test_select_prefers_simplest_and_flags_low_confidence():
    rng = np.random.default_rng(1)
    P = rng.uniform(200, 400, (6, 2))
    s = gb.select(P, P + [5, -3] + rng.normal(0, 0.3, P.shape), list("abcdef"))
    assert s["model"] == "constant" and s["confidence"] == "ok" and "affine" in s["candidates"]
    assert np.allclose(s["offset"], [5, -3], atol=0.5)
    s2 = gb.select(P[:2], P[:2] + 1, ["a", "b"])
    assert s2["confidence"] == "low" and "affine" not in s2["candidates"]


class _Cam:
    def pixel_to_world(self, u, v, z):
        return np.array([u / 2.0, v / 2.0, z])


def test_absolute_dmm_zero_for_proven_scene(tmp_path):
    import gemini_calib as gc
    poses = json.loads(gc.POSES.read_text())["poses"]
    p = {q["pose"]: q for q in poses}["cup_grasp_a16"]["tool"]
    txy = np.asarray(p.get("commanded_mm", p["position_mm"])[:2])
    raw = txy - [8.6, 9.2]
    bias = {"objects": {"handle_strip": {"model": "constant", "offset": [8.6, 9.2], "z_plane": 110.0}}}
    tgt, dmm, _ = gc.absolute_dmm("cup", raw * 2, _Cam(), bias)
    assert np.allclose(tgt, txy) and np.allclose(dmm, 0)
    assert gc.decide(dmm, 15.0)[0] == "SKIP"
    _, dmm2, _ = gc.absolute_dmm("cup", (raw + [6, 0]) * 2, _Cam(), bias)
    assert gc.decide(dmm2, 15.0)[0] == "APPLY"


def test_committed_bias_file_shape():
    b = gb.load()
    for k in ("handle_strip", "cup_opening", "coffee_bag"):
        o = b["objects"][k]
        assert {"model", "n", "loo_rms", "z_plane", "source_frames", "confidence"} <= set(o)
