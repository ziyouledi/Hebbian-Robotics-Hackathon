import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("gemini_calib", ROOT / "scripts/gemini_calib.py")
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)

AFF = {"A": [[-0.35869, -0.21958, 575.08], [-0.08261, 0.49487, -122.27]]}
CUP_XY = (319.6, -138.6)


def test_jacobian_affine_sign():
    J = gc.jacobian(AFF, (650, 160))
    assert gc.delta_mm(J, (660, 160), (650, 160)) == pytest.approx([-3.5869, -0.8261])   # +u -> toward base (-X)
    assert gc.delta_mm(J, (650, 170), (650, 160)) == pytest.approx([-2.1958, 4.9487])    # +v -> left (+Y)


def test_jacobian_homography_numeric():
    H = np.array([[2.0, 0, 10], [0, 3.0, 5], [0, 0, 1]])           # tool -> px
    J = gc.jacobian({"H_tool_to_px": H.tolist()}, (100, 100))
    assert J == pytest.approx(np.diag([0.5, 1 / 3]), abs=1e-9)


def test_gripper_frame_roundtrip():
    d = (3.0, -7.0)
    deeper, right = gc.gripper_frame(d, CUP_XY)
    ux, uy = CUP_XY[0] - gc.PAN[0], CUP_XY[1] - gc.PAN[1]; n = math.hypot(ux, uy); ux, uy = ux / n, uy / n
    rx, ry = uy, -ux                                                  # taught_cup_to_plate.py convention
    assert (deeper * ux + right * rx, deeper * uy + right * ry) == pytest.approx(d)
    f, r = gc.gripper_frame((ux * 10, uy * 10), CUP_XY)
    assert (f, r) == pytest.approx((10, 0))


@pytest.mark.parametrize("dmm,agree,exp", [((2, 2), True, "SKIP"), ((5, 0), True, "APPLY"), ((10, 10), True, "APPLY"),
                                           ((12, 12), True, "SKIP"), ((6, 0), False, "SKIP")])
def test_decide(dmm, agree, exp):
    dec, why = gc.decide(dmm, 15.0, agree)
    assert dec == exp
    if math.hypot(*dmm) > 15:
        assert why.startswith("WARN")


def test_flags_format_negative_values_use_equals():
    assert gc.flags_for("bag", (-3.04, 2.0), (344.8, 142.3)) == "--shift-xy=-3.0,2.0"
    assert gc.flags_for("cup", (0.0, 0.0), CUP_XY) == "--shift-right-mm=0.0 --deeper-mm=0.0"


def test_measure_cup_with_fake_locate():
    loc = lambda img, objs: {"handle_strip": (100.0, 200.0, 0.9)}
    m = gc.measure(None, "cup", loc, hsv=lambda img, g: (105.0, 203.0))
    assert m["agree"] and m["gemini_px"] == [100.0, 200.0] and m["hsv_px"] == [105.0, 203.0]
    m = gc.measure(None, "cup", loc, hsv=lambda img, g: (140.0, 200.0))
    assert m["agree"] and not m["hsv_agree"]   # 17:59 user: green tag is log-only, Gemini decides
    assert "error" in gc.measure(None, "cup", lambda i, o: {}, hsv=None)


def test_measure_bag_two_calls_must_agree():
    seq = iter([(300.0, 100.0), (330.0, 100.0)])
    m = gc.measure(None, "bag", lambda i, o: {"coffee_bag": (*next(seq), 0.9), "white_rack": (310, 140, 0.9)}, n=2)
    assert not m["agree"] and m["call_spread_px"] == 30.0
    m = gc.measure(None, "bag", lambda i, o: {"coffee_bag": (300, 100, 0.9)}, n=2)
    assert m["agree"]
