"""Dry-run grasp pipeline with a fake ArmBackend and synthetic overview frames (no hardware, no network)."""
from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from conftest import STRIP_PX, FakeArm, FakeOverview
from hackathon.real.grasp import GraspProfile, compute_targets, grasp_and_lift


def _prof(**kw) -> GraspProfile:
    base = dict(name="cup_test", deep_mm=10.0, lat_right_mm=0.0, parallax_h_mm=15.0, expected_xy=None,
                hold_cup_width_px=None, wrist_centre_band=None)
    base.update(kw)
    return GraspProfile(**base)


def test_dry_run_grasp_all(rig, geo, tmp_path, no_sleep):
    prof = _prof()
    arm = FakeArm(start=(300.0, 20.0, 120.0))
    ov = FakeOverview(geo, STRIP_PX, arm)
    res = grasp_and_lift(prof, rig, arm, ov, geo, until="all", out_dir=tmp_path / "run")

    assert res.dry_run is True and res.held is False
    assert res.result == "DRY_RUN_OK", res.abort
    assert res.abort is None
    expected = compute_targets(prof, rig, geo, res.targets["feature_px"])
    assert res.targets == asdict(expected)
    assert res.targets["feature_px"] == pytest.approx(STRIP_PX, abs=1.0)    # synthetic blob found
    assert res.targets["target_xy"] == pytest.approx([363.81, 28.79], abs=0.6)
    for st in ("init", "locate", "target", "standoff", "check", "advance", "pre", "centre", "close", "lift"):
        assert st in res.stages, st
    assert res.stages["check"]["marker_px"] is not None                     # orange marker drawn and detected

    moves = [c[1] for c in arm.calls if c[0] == "move_pose"]
    for m in moves:
        rig.limits.check(m)
    grips = [c[1] for c in arm.calls if c[0] == "gripper"]
    assert grips[-1] == prof.gripper_close
    # every move is radial at its commanded point
    for c in arm.calls:
        if c[0] == "move_pose":
            ux, uy = rig.radial(c[1])
            assert c[2][:2] == pytest.approx((ux, uy), abs=1e-9)

    d = json.loads((tmp_path / "run" / "result.json").read_text())
    assert d["result"] == "DRY_RUN_OK" and d["targets"]["target_xy"] == res.targets["target_xy"]
    assert (tmp_path / "run" / "log.txt").read_text()
    assert res.to_dict()["profile"] == "cup_test"


def test_dry_run_no_z_decrease_near_object(rig, geo, no_sleep):
    """From the first advance move until the lift, commanded z never decreases (no press-down on the object)."""
    arm = FakeArm(start=(300.0, 20.0, 120.0))
    grasp_and_lift(_prof(), rig, arm, FakeOverview(geo, STRIP_PX, arm), geo, until="all")
    names = [c[0] for c in arm.calls]
    moves = [(i, c[1]) for i, c in enumerate(arm.calls) if c[0] == "move_pose"]
    close_i = max(i for i, n in enumerate(names) if n == "gripper")
    # the standoff ends with a descending move to z_pre (+ff +lead); the advance starts right after
    standoff_last = max(i for i, m in moves if i < close_i and m[2] > _prof().z_pre + 8.0 + 2.9)
    near = [m[2] for i, m in moves if standoff_last < i < close_i]
    assert near, "no advance moves recorded"
    assert all(b >= a - 1e-9 for a, b in zip(near, near[1:]))


def test_until_target_sends_no_motion(rig, geo):
    arm = FakeArm()
    res = grasp_and_lift(_prof(), rig, arm, FakeOverview(geo, STRIP_PX, arm), geo, until="target")
    assert res.result == "STOPPED_AT_TARGET"
    assert res.targets and res.targets["standoff_xy"][0] == pytest.approx(307.0, abs=1e-6)
    assert arm.motion_calls == []


def test_missing_feature_aborts_without_motion(rig, geo):
    arm = FakeArm()
    ov = FakeOverview(geo, (-100, -100), arm)       # blob drawn off-image
    res = grasp_and_lift(_prof(), rig, arm, ov, geo, until="all")
    assert res.result == "ABORT@locate" and "not found" in res.abort
    assert arm.motion_calls == []
