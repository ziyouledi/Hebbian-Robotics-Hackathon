import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from hackathon.real.camera_pose import CameraPose, load_pose, make_K, solve_pose


def _synthetic_camera():
    # camera above/behind the workspace looking down-forward at the table
    W, H, f = 1280, 720, 900.0
    C = np.array([250.0, 0.0, 700.0])
    target = np.array([300.0, 0.0, 0.0])
    z = target - C; z /= np.linalg.norm(z)
    x = np.cross(z, [1.0, 0.0, 0.0]); x /= np.linalg.norm(x)   # image +u
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    tvec = -R @ C
    rvec = cv2.Rodrigues(R)[0].ravel()
    return CameraPose(make_K(f, W, H), np.zeros(5), rvec, tvec, W, H), C


def test_solve_recovers_pose():
    cam, C = _synthetic_camera()
    rng = np.random.default_rng(0)
    obj = np.column_stack([rng.uniform(150, 420, 30), rng.uniform(-180, 180, 30), rng.uniform(40, 220, 30)])
    img = cam.project(obj) + rng.normal(0, 1.0, (30, 2))
    img[:3] += 80.0                                    # outliers
    est = solve_pose(obj, img, cam.width, cam.height)
    assert abs(est.focal_px - 900.0) < 45
    assert np.linalg.norm(est.cam_pos_mm - C) < 30
    assert est.reproj_err_px < 3
    assert est.n_inliers >= 25


def test_pixel_to_world_roundtrip(tmp_path):
    cam, _ = _synthetic_camera()
    for p in ([300, -100, 110], [250, 120, 50], [350, 0, 0]):
        u, v = cam.project([p])[0]
        q = cam.pixel_to_world(u, v, z_plane=p[2])
        assert np.allclose(q, p, atol=1e-3)
    cam.save(tmp_path / "c.json")
    c2 = load_pose(tmp_path / "c.json")
    u, v = cam.project([[300, -100, 110]])[0]
    assert np.allclose(c2.pixel_to_world(u, v, 110), [300, -100, 110], atol=0.5)
