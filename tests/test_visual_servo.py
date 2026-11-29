import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from hackathon.real.camera_pose import CameraPose, make_K
from hackathon.real import selfcal
from hackathon.real.visual_servo import (Detection, ServoConfig, fit_wrist_jacobian, model_ref_rel, run_loop,
                                         wrist_error_mm)


def _cam(C=(181.0, 171.0, 623.0), look=(330.0, 60.0, 0.0), f=1000.0):
    """Off-axis overhead camera like overview-2 (behind-left, looking down-forward-right)."""
    W, H = 1280, 720
    C = np.asarray(C, float)
    z = np.asarray(look, float) - C; z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0]); x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    return CameraPose(make_K(f, W, H), np.zeros(5), cv2.Rodrigues(R)[0].ravel(), -R @ C, W, H)


GRASP = np.array([344.8, 142.3, 49.6])
HOVER_OFF = np.array([-29.5, -13.7, 67.6])          # L(75) - grasp (approach-axis standoff)
Z_BAG = 50.0


def _world(bag_xy, shift, noise=0.0, rng=None):
    """Gripper at the hover of the shifted grasp; bag centre at bag_xy (static)."""
    g = GRASP + np.r_[shift, 0.0] + HOVER_OFF
    n = (lambda: rng.normal(0, noise, 2)) if rng is not None else (lambda: np.zeros(2))
    return g, np.r_[bag_xy, Z_BAG], n


def _observer(true_cam, bag_xy, conf=0.9, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)

    def obs(shift):
        g, b, n = _world(bag_xy, shift, noise, rng)
        gp, bp = true_cam.project([g, b])
        return Detection(grip_px=gp + n(), target_px=bp + n(), z_grip=g[2], z_target=Z_BAG, grip_conf=conf, target_conf=conf)
    return obs


def _ref(cam):
    """Reference rel captured in the proven scene: bag at GRASP xy, zero shift."""
    g, b, _ = _world(GRASP[:2], np.zeros(2))
    gp, bp = cam.project([g, b])
    return cam.pixel_to_world(*bp, Z_BAG)[:2] - cam.pixel_to_world(*gp, g[2])[:2]


def test_converges_to_bag_displacement_signed():
    cam = _cam()
    d = np.array([12.0, -7.0])                       # bag moved +x, -y
    status, st = run_loop(_observer(cam, GRASP[:2] + d), cam, _ref(cam), ServoConfig())
    assert status == "converged"
    assert np.allclose(st.shift, d, atol=3.0)


def test_relative_beats_absolute_with_wrong_camera_model():
    true, model = _cam(), _cam(C=(200.0, 150.0, 640.0), f=950.0)   # model camera bumped / wrong focal
    d = np.array([8.0, 10.0])
    ref = _ref(true)                                 # reference captured with the same (true) camera
    status, st = run_loop(_observer(true, GRASP[:2] + d), model, _ref_model(model, true), ServoConfig(tol=0.5, max_iter=8))
    assert status == "converged" and np.hypot(*(st.shift - d)) < 3.5
    # absolute: bag estimate from the wrong model vs the true bag
    bp = true.project([np.r_[GRASP[:2] + d, Z_BAG]])[0]
    abs_err = np.hypot(*(model.pixel_to_world(*bp, Z_BAG)[:2] - (GRASP[:2] + d)))
    assert abs_err > 2 * np.hypot(*(st.shift - d))
    assert ref is not None


def _ref_model(model, true):
    g, b, _ = _world(GRASP[:2], np.zeros(2))
    gp, bp = true.project([g, b])                    # proven-scene pixels, interpreted with the (wrong) model
    return model.pixel_to_world(*bp, Z_BAG)[:2] - model.pixel_to_world(*gp, g[2])[:2]


def test_step_and_total_clamp():
    cam = _cam()
    cfg = ServoConfig(max_iter=10)
    applied = []
    status, st = run_loop(_observer(cam, GRASP[:2] + np.array([45.0, 0.0])), cam, _ref(cam), cfg, apply=applied.append)
    steps = np.diff(np.vstack([np.zeros(2)] + applied), axis=0)
    assert np.all(np.hypot(steps[:, 0], steps[:, 1]) <= cfg.step_max + 1e-6)
    assert np.hypot(*st.shift) <= cfg.total_max + 1e-6
    assert status == "limit"


def test_divergence_stop():
    cam = _cam()
    obs0 = _observer(cam, GRASP[:2] + np.array([8.0, 0.0]))

    def flipped(shift):                               # sign bug: the arm moves the wrong way
        return obs0(-shift)
    status, st = run_loop(flipped, cam, _ref(cam), ServoConfig(max_iter=8))
    assert status == "diverged"
    assert st.iters <= 4


def test_low_confidence_rejected_no_motion():
    cam = _cam()
    applied = []
    status, st = run_loop(_observer(cam, GRASP[:2] + np.array([8.0, 0.0]), conf=0.2), cam, _ref(cam), ServoConfig(), applied.append)
    assert status == "max_iter" and not applied and np.allclose(st.shift, 0)
    assert all(h["status"] == "reject" for h in st.history)


def test_hsv_disagreement_and_stale_rejected():
    cam = _cam()
    from hackathon.real.visual_servo import ServoState, step
    obs = _observer(cam, GRASP[:2] + np.array([8.0, 0.0]))
    det = obs(np.zeros(2)); det.grip_hsv_px = np.asarray(det.grip_px) + [20.0, 0.0]
    assert step(ServoState(), det, cam, _ref(cam)).status == "reject"
    det = obs(np.zeros(2)); det.target_stale = True
    assert step(ServoState(), det, cam, _ref(cam)).status == "reject"
    det = obs(np.zeros(2)); det.grip_hsv_px = np.asarray(det.grip_px) + [5.0, 0.0]
    assert step(ServoState(), det, cam, _ref(cam)).status == "move"


def test_noise_tolerant_convergence():
    cam = _cam()
    status, st = run_loop(_observer(cam, GRASP[:2] + np.array([-9.0, 6.0]), noise=1.0, seed=3), cam, _ref(cam), ServoConfig(max_iter=6))
    assert status in ("converged", "max_iter") and np.hypot(*(st.shift - [-9.0, 6.0])) < 4.0


def test_model_ref_rel():
    r = model_ref_rel(hover_xy=[315.3, 128.6], grasp_xy=[344.8, 142.3])
    assert np.allclose(r, [29.5, 13.7])


def test_wrist_jacobian_roundtrip():
    A = np.array([[3.0, 0.4], [-0.2, 2.5]])          # px per mm (target moves in the image when the gripper moves)
    moves = [[5.0, 0.0], [0.0, 5.0]]
    J = fit_wrist_jacobian(moves, [A @ m for m in moves])
    ref = np.array([320.0, 240.0])
    off = np.array([4.0, -3.0])                      # gripper off by +off -> target appears at ref + A @ off
    assert np.allclose(wrist_error_mm(J, ref + A @ off, ref), -off)


def test_selfcal_refit_and_gates(tmp_path):
    cam = _cam()
    rng = np.random.default_rng(1)
    xyz = np.column_stack([rng.uniform(200, 360, 30), rng.uniform(-140, 150, 30), rng.uniform(40, 220, 30)])
    px = cam.project(xyz) + rng.normal(0, 1.0, (30, 2))
    pairs = [dict(xyz_mm=x.tolist(), px=p.tolist(), conf=0.9, group=f"g{i // 3}") for i, (x, p) in enumerate(zip(xyz, px))]
    r = selfcal.refit_from_pairs(pairs)
    assert r["focal_free"] and abs(r["focal_px"] - 1000.0) < 60 and r["loo_mm_rms"] < 3.0
    assert not selfcal.free_focal_ok(xyz[:5])
    f = tmp_path / "p.jsonl"
    selfcal.append(dict(kind="user_adjust", object="coffee_bag", adjust_mm=[-9.0, -4.4, 0.0]), f)
    assert selfcal.load_rows(f, "user_adjust")[0]["object"] == "coffee_bag"
    assert np.allclose(selfcal.approach_adjust([0.3935, 0.182, -0.9012], -10)[:2], [-3.94, -1.82], atol=0.02)


def test_gripper_vs_encoder_and_implausible_rejected():
    cam = _cam()
    from hackathon.real.visual_servo import ServoState, step
    obs = _observer(cam, GRASP[:2] + np.array([8.0, 0.0]))
    det = obs(np.zeros(2))
    g = GRASP + HOVER_OFF
    det.grip_encoder_xyz = (g + [40.0, 0.0, 0.0]).tolist()     # Gemini tip 40 mm from the encoder
    assert "encoder" in step(ServoState(), det, cam, _ref(cam)).reason
    det.grip_encoder_xyz = g.tolist()
    assert step(ServoState(), det, cam, _ref(cam)).status == "move"
    far = _observer(cam, GRASP[:2] + np.array([80.0, 0.0]))(np.zeros(2))
    assert step(ServoState(), far, cam, _ref(cam)).status == "reject"
