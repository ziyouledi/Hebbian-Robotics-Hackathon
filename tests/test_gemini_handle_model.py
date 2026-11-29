"""Rotation-aware cup-handle grasp model (scripts/gemini_calib.handle_from_rim)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import gemini_calib as gc  # noqa: E402


def test_a22_ground_truth_on_ray():
    # A22: rim (350.1,-133.3), strip (315.1,-139.4) -> grasp cmd (319.6,-138.6) lies ~31 mm along the ray
    p = gc.handle_from_rim([350.1, -133.3], [315.1, -139.4], 31.0)
    assert np.allclose(p, [319.6, -138.6], atol=0.5)


def test_rotation_moves_grasp_point_with_handle():
    rim = np.array([350.0, -133.0])
    for ang in (150.0, 180.0, 210.0):
        d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        p = gc.handle_from_rim(rim, rim + 40.0 * d, 31.0)
        assert np.isclose(np.linalg.norm(p - rim), 31.0)
        assert np.allclose((p - rim) / 31.0, d)


def test_degenerate_raises():
    with pytest.raises(ValueError):
        gc.handle_from_rim([1.0, 2.0], [1.0, 2.0], 31.0)


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _cup():
    import taught_cup_to_plate as T
    return T


def test_doubt_gate_recalibrated_g1_g2_pass():
    T = _cup()
    assert not T.is_doubtful(0.0442, 0.0413, 2.0, True)     # G1 deep good grip
    assert not T.is_doubtful(0.0356, 0.0321, 2.0, None)     # G2 (no overview verdict)
    assert T.is_doubtful(0.0442, 0.0300, 2.0, True)         # carry drop 0.014 > 0.008
    assert T.is_doubtful(0.0356, 0.0350, 2.0, False)        # overview lift check failed
    assert T.is_doubtful(0.0356, 0.0350, 20.0, True)        # wrist strip shift


def test_release_dip_always_descends():
    T = _cup()
    assert T.release_dip_mm(0) == 10.0
    assert T.release_dip_mm(10.0) == 10.0
    assert T.release_dip_mm(6.0) == 6.0


def test_clear_total_shift_rebases_on_center():
    ref = dict(center_xy=[329.8, 19.9], proven_center_xy=[295.2, 12.5])
    assert np.allclose(gc.clear_total_shift(ref, [0.0, 0.0]), [34.6, 7.4])
    assert np.allclose(gc.clear_total_shift(ref, [5.0, -2.0]), [39.6, 5.4])
    assert np.allclose(gc.clear_total_shift(dict(center_xy=[1, 2]), [3.0, 4.0]), [3.0, 4.0])


def test_clear_decide_aborts_without_fallback():
    assert gc.clear_decide([1.0, 1.0], True)[0] == "INPLACE"
    assert gc.clear_decide([30.0, 10.0], True)[0] == "APPLY"
    assert gc.clear_decide([70.0, 0.0], True)[0] == "ABORT"
    assert gc.clear_decide([10.0, 0.0], False)[0] == "ABORT"


def test_parse_clear_and_reaim():
    T = _cup()
    out = "CALIB clear px ...\nCLEAR_DECISION APPLY\nFLAGS --clear-shift=34.6,7.4\n"
    assert T.parse_clear(out)[:2] == ("APPLY", (34.6, 7.4))
    assert T.parse_clear("CALIB clear -> SKIP (error)\nFLAGS\n")[0] == "ABORT"
    o = T.reaim({"approach": [1.0, 0.0, 0.0], "jaw_yaw_degrees": 0.0}, [38.8, 100.0])
    assert np.allclose(o["approach"], [0.0, 1.0, 0.0])


def test_pink_centroid_synthetic():
    img = np.zeros((720, 1280, 3), np.uint8)
    import cv2
    cv2.circle(img, (600, 450), 90, (180, 60, 255), -1)   # BGR pink
    c = gc.pink_centroid(img)
    assert c is not None and abs(c[0] - 600) < 2 and abs(c[1] - 450) < 2
