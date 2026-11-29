"""Rig config, SafetyBox, place() limits, and the Rua dry-run choke point (fake runner only)."""
from __future__ import annotations

import json
import subprocess

import pytest

from conftest import RIG_DICT, FakeArm
from hackathon.real.grasp import GraspProfile, PlaceProfile, place
from hackathon.real.rig import DEFAULT_CLI, DEFAULT_CLI_CWD, Abort, Rig, Rua, SafetyBox

STATE = {"arms": [{"name": "arm", "mode": "holding", "fault": None, "interlocks": [],
                   "measured_joint_efforts": [0.5] * 6, "gripper_opening": 0.5,
                   "tool": {"position_mm": [300.0, 20.0, 120.0], "orientation": {"jaw_yaw_degrees": 92.0}}}]}


def test_rig_from_dict_defaults_and_extras(rig):
    assert rig.cli == DEFAULT_CLI and rig.cli[:3] == ("uvx", "--from", "hebbian-rua==0.1.11")
    assert rig.cli_cwd == DEFAULT_CLI_CWD
    assert rig.extra == {"some_future_key": 1}      # _doc dropped, unknown keys kept
    assert rig.limits == SafetyBox((240.0, 388.0), (-40.0, 90.0), (88.0, 160.0))
    assert rig.homography.is_file()


def test_rig_load_relative_path(tmp_path):
    p = tmp_path / "rig.json"
    p.write_text(json.dumps({**RIG_DICT, "homography": "motions/ovcal/homography_z105_yaw92_orange.json",
                             "cli_cwd": "~/somewhere"}))
    r = Rig.load(p)
    assert r.homography.is_absolute() and r.homography.is_file()
    assert "~" not in str(r.cli_cwd)


def test_safety_box_check():
    box = SafetyBox((240.0, 388.0), (-40.0, 90.0), (88.0, 160.0))
    box.check([300.0, 0.0, 100.0])
    box.check([240.0, 90.0, 160.0])           # inclusive bounds
    for bad in ([239.9, 0, 100], [300, 90.1, 100], [300, 0, 87.9], [300, 0, 161]):
        with pytest.raises(Abort, match="outside safety box"):
            box.check(bad)
    low = box.with_z((26.0, 160.0))
    low.check([300.0, 0.0, 30.0])
    assert low.x == box.x and low.y == box.y


def _holding_prof() -> GraspProfile:
    return GraspProfile(name="t", place=PlaceProfile(carry_z_min=120.0, release_z=36.0, z_never_below=26.0))


def test_place_rejects_xy_outside_limits(rig):
    arm = FakeArm(start=(330.0, 30.0, 110.0))
    with pytest.raises(Abort, match="outside safety box"):
        place(_holding_prof(), rig, arm, [400.0, 30.0])       # x > 388
    with pytest.raises(Abort, match="outside safety box"):
        place(_holding_prof(), rig, arm, [300.0, -60.0])      # y < -40
    assert arm.motion_calls == []


def test_place_rejects_z_below_never_below(rig):
    arm = FakeArm(start=(330.0, 30.0, 110.0))
    with pytest.raises(Abort, match="z_never_below"):
        place(_holding_prof(), rig, arm, [300.0, 30.0], z=20.0)
    assert arm.motion_calls == []


def test_place_dry_run_goes_below_grasp_floor(rig):
    """place swaps the rig's z floor (88) for z_never_below (26); release at 36 is allowed and ends with a rise."""
    arm = FakeArm(start=(330.0, 30.0, 110.0))
    out = place(_holding_prof(), rig, arm, [300.0, 30.0])
    assert out["result"] == "DRY_RUN_OK"
    moves = [c[1] for c in arm.calls if c[0] == "move_pose"]
    assert min(m[2] for m in moves) < 88.0
    assert ("gripper", 0.5) in arm.calls
    assert moves[-1][2] >= 120.0


class FakeRunner:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        assert kw.get("timeout") and kw.get("capture_output")
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(STATE), stderr="")


def test_rua_dry_run_choke_point(rig):
    runner = FakeRunner()
    lines: list[str] = []
    rua = Rua(rig, dry_run=True, runner=runner, sink=lines.append)
    assert rua.state()["tool"]["position_mm"] == [300.0, 20.0, 120.0]
    got = rua.move_pose([310.0, 25.0, 115.0], (1.0, 0.0, 0.0), 92.0, 10.0)
    assert got == [310.0, 25.0, 115.0]
    assert rua.move_joints([0, 0, 0, 0, 0, 0]) == {"outcome": "dry_run"}
    assert rua.gripper(0.2)["kind"] == "dry_run"
    rua.check_health("t")
    st = rua.state()
    assert st["tool"]["position_mm"] == [310.0, 25.0, 115.0] and st["gripper_opening"] == 0.2
    verbs = [c[len(rig.cli)] for c in runner.calls]
    assert set(verbs) == {"state"}
    assert not any(v in ("move-pose", "move-joints", "gripper") for c in runner.calls for v in c)
    assert all(c[:len(rig.cli)] == list(rig.cli) for c in runner.calls)
    assert any("[DRY] $ hebbian-rua move-pose" in ln for ln in lines)
    assert any("[DRY] $ hebbian-rua gripper" in ln for ln in lines)
    assert STATE["arms"][0]["tool"]["position_mm"] == [300.0, 20.0, 120.0]   # dry pose did not mutate the reply


def test_rua_live_mode_sends_motion_to_runner(rig):
    """With a fake runner only: non-dry motion reaches the runner with the expected revision."""
    calls = []

    def runner(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(
            {"completion": {"outcome": "completed"}, "achieved": {"position_mm": [309.0, 24.0, 108.0]}}), stderr="")

    rua = Rua(rig, dry_run=False, runner=runner)
    import hackathon.real.rig as rigmod
    orig = rigmod.time.sleep
    rigmod.time.sleep = lambda s: None
    try:
        got = rua.move_pose([310.0, 25.0, 115.0], (1.0, 0.0, 0.0), 92.0, 10.0)
    finally:
        rigmod.time.sleep = orig
    assert got == [309.0, 24.0, 108.0]
    args = calls[0][len(rig.cli):]
    assert args[:2] == ["move-pose", "arm"] and "--expected-revision" in args


def test_rua_failed_move_aborts(rig):
    def runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr='{"error": "lease held"}')

    with pytest.raises(Abort, match="not completed"):
        Rua(rig, dry_run=False, runner=runner).move_pose([310.0, 25.0, 115.0], (1, 0, 0), 92.0, 10.0)


def test_rua_failed_state_read_is_abort(rig):
    def runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="connection refused")

    rua = Rua(rig, dry_run=True, runner=runner)
    with pytest.raises(Abort, match="connection refused"):
        rua.state()
    with pytest.raises(Abort, match="state read failed"):
        rua.check_health("t")
