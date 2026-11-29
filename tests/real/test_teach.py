"""Teach-poses library: record serialisation, --derive maths, --goto plan/dry-run (no hardware)."""
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from hackathon.real import teach as T

COMPACT = {"arm": "arm", "gripper_opening": 0.02, "measured_joints_degrees": [16.2, -45.8, 79.1, -31.6, -84.8],
           "mode": "holding", "revision": 3,
           "tool": {"orientation": {"approach": [1, 0, 0], "degrees_from_down": 88.0, "jaw_yaw_degrees": 92.0},
                    "position_mm": [281.6, -70.0, 105.0], "quaternion": [-0.25, 0.67, -0.47, 0.5]}}
RAW = {"joint_names": ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]}


def rec(pose, det=None, gem=None, pos=None):
    c = json.loads(json.dumps(COMPACT))
    if pos:
        c["tool"]["position_mm"] = pos
    return T.build_record("s1", pose, c, RAW, det or {}, gem, {})


def test_record_roundtrip_and_replace(tmp_path):
    r = rec("cup_grasp", det={"green": {"u": 10.0, "v": 20.0, "area": 400, "bbox": [0, 0, 1, 1], "axis_deg": 5.0}})
    T.save_record(r, tmp_path)
    T.save_record(rec("cup_on_plate"), tmp_path)
    T.save_record(rec("cup_grasp", pos=[1.0, 2.0, 3.0]), tmp_path)      # re-capture replaces
    poses = T.load_poses("s1", tmp_path)
    assert [p["pose"] for p in poses] == ["cup_on_plate", "cup_grasp"]
    g = T.get_pose("s1", "cup_grasp", tmp_path)
    assert g["tool"]["position_mm"] == [1.0, 2.0, 3.0] and g["joints_deg"] == COMPACT["measured_joints_degrees"]
    assert g["joint_names"][0] == "shoulder_pan" and g["gripper_opening"] == 0.02
    assert (tmp_path / "s1/cup_grasp/record.json").exists()
    assert "cup_grasp" in T.table(poses)
    with pytest.raises(KeyError):
        T.get_pose("s1", "nope", tmp_path)
    with pytest.raises(ValueError):
        T.check_name("../x")


def test_detect_overview_px_and_axis():
    im = np.zeros((480, 640, 3), np.uint8)
    hsv = lambda h, s, v: tuple(int(x) for x in cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0])
    cv2.rectangle(im, (100, 100), (180, 120), hsv(60, 200, 200), -1)        # green strip, horizontal
    cv2.circle(im, (400, 300), 70, hsv(165, 200, 220), -1)                  # pink plate (largest pink)
    cv2.circle(im, (500, 100), 8, hsv(165, 200, 220), -1)                   # pink sticker
    d = T.detect_overview(im)
    assert d["green"]["u"] == pytest.approx(140, abs=1) and abs(d["green"]["axis_deg"]) < 2
    assert d["pink_plate"]["u"] == pytest.approx(400, abs=1)
    assert d["pink_sticker"]["u"] == pytest.approx(500, abs=1)
    assert d["orange"] is None


def test_derive_with_fake_homography():
    # fake H: px = 2*x + 100, 2*y + 300  (tool mm -> px)
    Hm = np.array([[2.0, 0, 100], [0, 2.0, 300], [0, 0, 1]])
    strip_xy, plate_xy = (270.0, -60.0), (300.0, 40.0)
    to_px = lambda x, y: {"u": 2 * x + 100, "v": 2 * y + 300, "area": 500, "bbox": [0, 0, 1, 1], "axis_deg": 30.0}
    grasp = rec("cup_grasp", det={"green": to_px(*strip_xy)}, pos=[280.0, -65.0, 105.0])
    place = rec("cup_on_plate", det={"pink_plate": to_px(*plate_xy)}, pos=[290.0, 30.0, 120.0])
    bag = rec("bag_grasp", gem={"points": {"coffee_bag": [2 * 200 + 100, 2 * 50 + 300, 0.9]}}, pos=[205.0, 50.0, 40.0])
    d = T.derive([grasp, place, bag], Hm)
    g = d["poses"]["cup_grasp"]
    assert g["ref_xy_mm"] == pytest.approx(list(strip_xy))
    assert g["tool_minus_ref_mm"] == pytest.approx([10.0, -5.0])
    r = T.radial([280.0, -65.0], [10.0, -5.0])
    assert g["tool_minus_ref_radial_mm"] == pytest.approx(r)
    assert r["fwd"] ** 2 + r["left"] ** 2 == pytest.approx(125.0)
    assert g["strip_axis_deg_px"] == 30.0
    assert d["poses"]["cup_on_plate"]["tool_minus_ref_mm"] == pytest.approx([-10.0, -10.0])
    b = d["poses"]["bag_grasp"]
    assert b["ref_px_source"] == "gemini" and b["tool_minus_ref_mm"] == pytest.approx([5.0, 0.0])
    assert d["relative"]["cup_on_plate_minus_cup_grasp_mm"]["dz"] == pytest.approx(15.0)
    assert len(d["summary"]) >= 4


def test_radial_frame_straight_ahead():
    assert T.radial([238.8, 0.0], [5.0, 2.0]) == pytest.approx({"fwd": 5.0, "left": 2.0})


def test_derive_without_homography_keeps_px():
    d = T.derive([rec("cup_grasp", det={"green": {"u": 5.0, "v": 6.0, "axis_deg": 0.0}})], None)
    g = d["poses"]["cup_grasp"]
    assert g["ref_px"] == [5.0, 6.0] and "tool_minus_ref_mm" not in g and d["homography"] is False


class FakeRua:
    def __init__(self, fail_on=None, preview_err=0.3):
        self.calls, self.fail_on, self.preview_err = [], fail_on, preview_err

    def __call__(self, args):
        self.calls.append(list(args))
        if self.fail_on and args[0] == self.fail_on:
            return 1, {"error": "refused"}
        if args[0] == "preview-pose":
            return 0, {"outcome": {"pose": {"position_error_mm": self.preview_err}}}
        return 0, {"completion": {"outcome": "completed"}}


def test_goto_plan_and_dry_run():
    target = rec("cup_grasp", pos=[280.0, -65.0, 105.0])
    cur = json.loads(json.dumps(COMPACT))
    cur["tool"]["position_mm"] = [250.0, 0.0, 130.0]
    assert "gripper" not in [p[0] for p in T.goto_plan(target, cur)[:-1]]   # default: no pre-open (cup_on_plate)
    plan = T.goto_plan(target, cur, speed=40, open_first=True)
    kinds = [p[0] for p in plan]
    assert kinds == ["preview-pose", "preview-pose", "move-pose", "gripper", "move-pose", "move-joints", "gripper"]
    assert plan[1][4:] == ["--approach", "1.0000,0.0000,0.0000", "--jaw-yaw-degrees", "92.0"]
    assert plan[0][3] == "280.0,-65.0,150.0" and plan[1][3] == "280.0,-65.0,105.0"
    assert plan[2][3] == "250.0,0.0,150.0"                       # lift straight up first
    assert plan[3][2] == "0.6"                                   # open before descending onto a closed-grip pose
    assert plan[5][3] == "16.20,-45.80,79.10,-31.60,-84.80"      # exact joint replay
    assert plan[6][2] == "0.020"
    for p in plan:
        if p[0] in ("move-pose", "move-joints"):
            assert p[p.index("--speed-degrees-per-second") + 1] == "15"   # capped
    fake, lines = FakeRua(), []
    log = T.execute_plan(plan, fake, dry_run=True, echo=lines.append)
    assert [c[0] for c in fake.calls] == ["preview-pose", "preview-pose"]   # dry-run only runs previews
    assert len(log) == len(plan) and len(lines) == len(plan)


def test_goto_live_aborts_and_stops():
    plan = T.goto_plan(rec("p", pos=[280.0, -65.0, 105.0]), COMPACT)
    fake = FakeRua(fail_on="move-joints")
    log = T.execute_plan(plan, fake, dry_run=False, echo=lambda s: None)
    assert log[-1]["abort"] and fake.calls[-1] == ["stop", "arm"]
    assert "gripper" not in [c[0] for c in fake.calls[fake.calls.index(next(p for p in plan if p[0] == "move-joints")):]]


def test_capture_pose_with_fakes(tmp_path):
    def runner(args):
        if args[0] == "state":
            return 0, (RAW if "--raw" in args else {"arms": [COMPACT]})
        if args[0] == "camera":
            cv2.imwrite(args[-1], np.zeros((10, 10, 3), np.uint8))
            return 0, {}
        raise AssertionError(f"capture must be read-only, got {args}")
    r = T.capture_pose("s2", "cup_grasp", gemini=False, overview_fn=lambda: np.zeros((48, 64, 3), np.uint8),
                       runner=runner, root=tmp_path, echo=lambda s: None)
    d = tmp_path / "s2/cup_grasp"
    assert {f.name for f in d.iterdir()} >= {"state.json", "wrist.jpg", "overview.jpg", "overview_raw.jpg", "record.json"}
    assert T.load_poses("s2", tmp_path)[0]["pose"] == "cup_grasp" and r["gemini"] is None


def test_goto_preview_gate_blocks_motion():
    plan = T.goto_plan(rec("p", pos=[280.0, -65.0, 105.0]), COMPACT)
    fake = FakeRua(preview_err=12.0)
    log = T.execute_plan(plan, fake, dry_run=False, echo=lambda s: None)
    assert [c[0] for c in fake.calls] == ["preview-pose"] and "position error" in log[-1]["abort"]
    assert T.step_ok(["move-pose"], 0, {"completion": {"was_limited": True}})
