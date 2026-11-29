"""Pure geometry: homography/parallax, the script-pinned target computation, radial offsets, Gemini points."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from conftest import HOMOGRAPHY, STRIP_PX
from hackathon.real.grasp import GraspProfile, compute_targets
from hackathon.real.locate import gemini_point_to_px, parse_gemini_points
from hackathon.real.overview import OverviewGeometry
from hackathon.real.rig import Abort, radial_offset


def _raw_h() -> np.ndarray:
    return np.array(json.loads(HOMOGRAPHY.read_text())["H_tool_to_px"], np.float64)


def _apply(m: np.ndarray, p) -> list[float]:
    v = m @ np.array([p[0], p[1], 1.0])
    return [v[0] / v[2], v[1] / v[2]]


@pytest.mark.parametrize("xy", [(280.0, 30.0), (348.7, 32.8), (330.0, 60.0)])
@pytest.mark.parametrize("z", [None, 101.0, 86.0, 120.0])
def test_px_xy_round_trip(geo, xy, z):
    uv = geo.px(xy, z)
    back = geo.xy(uv, z)
    assert back == pytest.approx(list(xy), abs=1e-6)


def test_px_matches_raw_homography_on_reference_plane(geo):
    assert geo.px((300.0, 25.0), geo.z_ref) == pytest.approx(_apply(_raw_h(), (300.0, 25.0)), abs=1e-9)
    assert geo.px((300.0, 25.0)) == pytest.approx(_apply(_raw_h(), (300.0, 25.0)), abs=1e-9)


def test_px_parallax_is_linear_in_z(geo):
    a, b = geo.px((300.0, 25.0), 101.0), geo.px((300.0, 25.0), 111.0)
    assert [b[0] - a[0], b[1] - a[1]] == pytest.approx([-3.0, -8.0], abs=1e-9)


def test_xy_below_plane_pins_script_parallax_sign(geo):
    """geo.xy(uv, z=z_ref-h) must equal the script's H^-1(uv + kz*h). A round trip alone would pass a flipped sign."""
    h, kz = 15.0, (-0.3, -0.8)
    hi = np.linalg.inv(_raw_h())
    expected = _apply(hi, [STRIP_PX[0] + kz[0] * h, STRIP_PX[1] + kz[1] * h])
    got = geo.xy(STRIP_PX, z=geo.z_ref - h)
    assert got == pytest.approx(expected, abs=1e-6)
    flipped = _apply(hi, [STRIP_PX[0] - kz[0] * h, STRIP_PX[1] - kz[1] * h])
    assert math.hypot(got[0] - flipped[0], got[1] - flipped[1]) > 1.0


def test_compute_targets_pinned_to_reference_run(rig, geo):
    """Numbers from the SUCCESS run of scripts/grasp_handle_ov.py (iter/7)."""
    prof = GraspProfile(name="pin", deep_mm=10.0, lat_right_mm=0.0, parallax_h_mm=15.0, dx_mm=0.0, dy_mm=0.0,
                        standoff_back_mm=40.0, standoff_x_mm=307.0, standoff_x_max=312.0, target_x_max=384.0,
                        expected_xy=None)
    t = compute_targets(prof, rig, geo, STRIP_PX)
    assert t.feature_xy_flat == pytest.approx([348.74973152460143, 32.786445462575756], abs=0.05)
    assert t.parallax_shift_mm == pytest.approx([5.118585557041229, -5.0516041515462575], abs=0.05)
    assert t.target_xy == pytest.approx([363.8128353394963, 28.786771260795653], abs=0.05)
    # standoff: radial from the target, at least 40 mm back and back to x=307
    ux, uy = rig.radial(t.target_xy)
    back = math.hypot(t.target_xy[0] - t.standoff_xy[0], t.target_xy[1] - t.standoff_xy[1])
    assert back >= 40.0 - 1e-9
    assert t.standoff_xy[0] == pytest.approx(307.0, abs=1e-6)
    assert [(t.target_xy[0] - t.standoff_xy[0]) / back, (t.target_xy[1] - t.standoff_xy[1]) / back] == \
        pytest.approx([ux, uy], abs=1e-9)


def test_compute_targets_rejects_far_target(rig, geo):
    prof = GraspProfile(name="x", target_x_max=350.0, expected_xy=None)
    with pytest.raises(Abort, match="target x"):
        compute_targets(prof, rig, geo, STRIP_PX)
    prof = GraspProfile(name="x", expected_xy=[250.0, -30.0], expected_radius_mm=25.0)
    with pytest.raises(Abort, match="scene changed"):
        compute_targets(prof, rig, geo, STRIP_PX)


def test_radial_offset_on_axis(rig):
    # pan axis (38.8, 0): radial direction at (138.8, 0) is +X; right = (uy, -ux) = (0, -1) i.e. -Y
    assert radial_offset(rig, (138.8, 0.0), 10.0) == pytest.approx([148.8, 0.0])
    assert radial_offset(rig, (138.8, 0.0), 0.0, 5.0) == pytest.approx([138.8, -5.0])


def test_radial_offset_off_axis(rig):
    p = (38.8 + 30.0, 40.0)                 # u = (0.6, 0.8), right = (0.8, -0.6)
    assert rig.radial(p) == pytest.approx((0.6, 0.8))
    assert radial_offset(rig, p, 10.0) == pytest.approx([p[0] + 6.0, p[1] + 8.0])
    assert radial_offset(rig, p, 0.0, 10.0) == pytest.approx([p[0] + 8.0, p[1] - 6.0])
    assert radial_offset(rig, p, 10.0, 10.0) == pytest.approx([p[0] + 14.0, p[1] + 2.0])


def test_radial_on_pan_axis_aborts(rig):
    with pytest.raises(Abort):
        rig.radial((38.8, 0.0))


def test_gemini_point_axis_order():
    # Gemini returns [y, x] in 0..1000 -> pixel [u, v]
    assert gemini_point_to_px([250, 750], 1280, 720) == pytest.approx([960.0, 180.0])
    assert gemini_point_to_px([0, 1000], 1280, 720) == pytest.approx([1280.0, 0.0])


def test_parse_gemini_points_tolerates_fences():
    text = 'Sure:\n```json\n[{"point": [412, 655], "label": "handle"}, {"label": "bad"}]\n```'
    pts = parse_gemini_points(text)
    assert pts == [{"point": [412, 655], "label": "handle"}]
    assert parse_gemini_points("no json here") == []
    assert parse_gemini_points("[not json]") == []


def test_overview_geometry_load_rejects_singular(tmp_path):
    p = tmp_path / "h.json"
    p.write_text(json.dumps({"H_tool_to_px": [[1, 0, 0], [0, 0, 0], [0, 0, 1]]}))
    with pytest.raises(np.linalg.LinAlgError):
        OverviewGeometry.load(p, 101.0, (0.0, 0.0))
