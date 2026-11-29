"""Skills + declarative tasks: offline dry runs (fake arm + synthetic overview) and replays of the live logs.

The replay tests feed the encoder-measured poses from the live runs back into a fake arm and require the skills to
issue the same hebbian-rua commands as the scripts did (skipped when /tmp/rua-agent logs are absent).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from hackathon.real.fakes import FakeArm, FakeScene, fake_point_fn
from hackathon.real.overview import OverviewGeometry
from hackathon.real.rig import ROOT, Rig
from hackathon.real.skills import (Ctx, Held, SkillAbort, _handle_profile, drop, grasp, handle_targets, lift,
                                   load_object, locate, place, preflight, retreat)
from hackathon.real.tasks import load_task, parse_set, resolve, run_task

ITER7, ITER9, BAG1 = Path("/tmp/rua-agent/iter/7"), Path("/tmp/rua-agent/iter/9"), Path("/tmp/rua-agent/bag/run_1")
STRIP7 = [575.3224472922695, 477.69913330581926]
STRIP9 = [582.4046862589356, 495.7692613185068]
TASKS = ["cup_to_macbook", "bag_into_cup", "pour_black_cup"]


@pytest.fixture
def rig_live() -> Rig:
    # live rig limits (y down to -200 for the MacBook box, z up to 175); homography from motions/ovcal
    d = json.loads((ROOT / "configs/rig.json").read_text())
    return Rig.from_dict(d)


def _ctx(rig, tmp_path, arm, feature_px=None, handle_deg=0.0, params=None):
    geo = OverviewGeometry.from_rig(rig)
    scene = FakeScene(rig, geo, feature_px, arm, handle_off_radial_deg=handle_deg)
    g120 = OverviewGeometry(geo.H, 120.0, geo.kz)
    pts = {"cup_opening": g120.px([274.0, -21.0], 87.0), "pink_plate": g120.px([274.0, -21.0], 12.0)}
    return Ctx(rig, arm, scene, tmp_path / "run", point_fn=fake_point_fn(pts), params=params or {},
               sleep=lambda s: None)


def _offline(rig, tmp_path, name, **kw):
    task = load_task(name)
    off = task["offline"]
    arm = FakeArm(start=off["start_mm"], opening=off["opening"])
    ctx = _ctx(rig, tmp_path, arm, off.get("feature_px"), params={**task["params"], **kw})
    return task, ctx, arm


def _moves(ctx, skill_prefix=None):
    return [c for c in ctx.commands if c["kind"] == "move-pose"
            and (skill_prefix is None or c["skill"].startswith(skill_prefix))]


def _skill_seq(ctx):
    seq = []
    for c in ctx.commands:
        if c["kind"] != "preview-pose" and (not seq or seq[-1] != c["skill"]):
            seq.append(c["skill"])
    return seq


# ---------------------------------------------------------------- offline dry runs of the three tasks
@pytest.mark.parametrize("name", TASKS)
def test_task_files_load(name):
    t = load_task(name)
    assert t["name"] == name and t["steps"]


def test_cup_to_macbook_dry(rig_live, tmp_path, no_sleep):
    task, ctx, arm = _offline(rig_live, tmp_path, "cup_to_macbook")
    rep = run_task(task, ctx)
    assert rep["result"] == "DONE", rep.get("abort")
    assert _skill_seq(ctx) == ["grasp(cup_handle)", "place", "retreat"]
    grips = [c["value"] for c in ctx.commands if c["kind"] == "gripper"]
    assert grips == [0.0, 0.5]                                 # close on the handle, open on the box
    pm = _moves(ctx, "place")
    assert pm[2]["pos"][:2] == pytest.approx([326.6, -128.0])  # over the MacBook box
    lows = [m["pos"][2] for m in pm[3:] if m["pos"][:2] == pytest.approx([326.6, -128.0])]
    assert all(b == pytest.approx(a - 3.0) for a, b in zip(lows[1:], lows[2:]))    # 3 mm stepped descent
    assert pm[3]["pos"][2] == pytest.approx(104.0 + 15.0)      # start above expected release
    # every moving skill previewed before its first move
    for sk in ("grasp(cup_handle)", "place", "retreat"):
        idx = [i for i, c in enumerate(ctx.commands) if c["skill"] == sk]
        assert ctx.commands[idx[0]]["kind"] == "preview-pose", sk
    assert (ctx.out_dir / "result.json").exists() and (ctx.out_dir / "state.json").exists()


def test_bag_into_cup_dry(rig_live, tmp_path, no_sleep):
    task, ctx, arm = _offline(rig_live, tmp_path, "bag_into_cup")
    rep = run_task(task, ctx)
    assert rep["result"] == "DONE", rep.get("abort")
    assert _skill_seq(ctx) == ["grasp(coffee_bag)", "lift", "drop", "goto_ready(coffee_bag)"]
    dm = _moves(ctx, "drop")
    assert [m["pos"] for m in dm] == [[254.1, -19.2, 178.0], [254.1, -19.2, 164.6], [254.1, -19.2, 177.6]]
    assert [c["value"] for c in ctx.commands if c["kind"] == "gripper"] == [0.0, 0.6]
    assert [m["pos"][2] for m in _moves(ctx, "lift")] == [72.0, 88.0, 108.0, 148.0]
    assert _moves(ctx, "goto_ready")[-1]["pos"] == [293.8, 116.8, 148.0]
    assert ctx.located["clear_cup"]["source"] == "gemini"


def test_pour_black_cup_dry(rig_live, tmp_path, no_sleep):
    task, ctx, arm = _offline(rig_live, tmp_path, "pour_black_cup")
    rep = run_task(task, ctx)
    assert rep["result"] == "DONE", rep.get("abort")
    assert _skill_seq(ctx) == ["grasp(cup_handle)", "pour", "place", "retreat"]
    yaws = [m["yaw"] for m in _moves(ctx, "pour")]
    assert yaws == [92, 92, 92, 137, 182, 137, 92, 92, 92]
    grasp_xy = ctx.commands[[c["kind"] for c in ctx.commands].index("gripper") - 1]["pos"][:2]
    released = [m for m in _moves(ctx, "place")][3]["pos"][:2]
    assert released == pytest.approx(grasp_xy, abs=0.11)       # put back where it was grasped


def test_until_and_from_with_state(rig_live, tmp_path, no_sleep):
    task, ctx, arm = _offline(rig_live, tmp_path, "cup_to_macbook")
    rep = run_task(task, ctx, until="grasp")
    assert rep["result"] == "STOPPED_AFTER grasp" and ctx.holding is not None
    ctx.close()
    task2, ctx2, _ = _offline(rig_live, tmp_path / "b", "cup_to_macbook")
    ctx2.load_state(ctx.out_dir / "state.json")
    rep2 = run_task(task2, ctx2, start="place")
    assert rep2["result"] == "DONE" and _skill_seq(ctx2) == ["place", "retreat"]


def test_set_overrides_param_and_locate_ref(rig_live, tmp_path):
    p = parse_set(["dest_xy=330,-120", "pour_z=150"])
    assert p == {"dest_xy": [330.0, -120.0], "pour_z": 150}
    _, ctx, _ = _offline(rig_live, tmp_path, "pour_black_cup", **p)
    assert resolve(ctx, "$param:pour_z") == 150
    assert resolve(ctx, "$locate:clear_cup") == pytest.approx([274.0, -21.0], abs=0.5)


# ---------------------------------------------------------------- preflight / aborts
def test_preflight_handle_not_radial_aborts_with_instruction(rig_live, tmp_path):
    arm = FakeArm(start=(308.7, 28.2, 115.3))
    ctx = _ctx(rig_live, tmp_path, arm, STRIP9, handle_deg=60.0)
    with pytest.raises(SkillAbort) as e:
        preflight(ctx, "cup_handle", expect_xy=[350, 40])
    assert "rotate the cup so the handle points at the arm" in e.value.instruction
    assert not [c for c in ctx.commands if c["kind"] in ("move-pose", "gripper")]
    ok = _ctx(rig_live, tmp_path / "ok", FakeArm(start=(308.7, 28.2, 115.3)), STRIP9, handle_deg=5.0)
    assert abs(preflight(ok, "cup_handle").data["handle_angle_deg"]) < 10
    warn = _ctx(rig_live, tmp_path / "w", FakeArm(start=(308.7, 28.2, 115.3)), STRIP9, handle_deg=20.0)
    assert 10 < abs(preflight(warn, "cup_handle").data["handle_angle_deg"]) < 35      # warns, does not abort
    strict = _ctx(rig_live, tmp_path / "s", FakeArm(start=(308.7, 28.2, 115.3)), STRIP9, handle_deg=20.0)
    with pytest.raises(SkillAbort):
        preflight(strict, "cup_handle", abort_handle_angle_deg=10)


@pytest.mark.parametrize("run,lo,hi", [("7", 15, 28), ("9", 8, 18)])
def test_handle_angle_on_real_frames(rig_live, run, lo, hi):
    """Good live grasps: the overview angle estimate reads 13-21 deg (approximate; hence warn at 10, abort at 35)."""
    import cv2

    f = Path(f"/tmp/rua-agent/iter/{run}/ov_00_scene.jpg")
    if not f.exists():
        pytest.skip("live frame absent")
    from hackathon.real.skills import dark_blob_near, handle_angle_deg

    sp = json.loads((f.parent / "result.json").read_text())["strip_px"][:2]
    geo = OverviewGeometry.from_rig(rig_live)
    b = dark_blob_near(cv2.imread(str(f)), sp, rig_live.overview_roi)
    assert b is not None
    assert lo < abs(handle_angle_deg(rig_live, geo.xy(sp, z=86), geo.xy(b, z=86))) < hi


def test_preflight_bag_requires_ready_pose(rig_live, tmp_path):
    ctx = _ctx(rig_live, tmp_path, FakeArm(start=(300.0, 20.0, 120.0)))
    with pytest.raises(SkillAbort) as e:
        preflight(ctx, "coffee_bag")
    assert "ready pose" in e.value.instruction


def test_scene_changed_aborts_before_motion(rig_live, tmp_path):
    ctx = _ctx(rig_live, tmp_path, FakeArm(start=(308.7, 28.2, 115.3)), STRIP9)
    with pytest.raises(SkillAbort):
        locate(ctx, "cup_handle", expect_xy=[300, -60])
    assert not _moves(ctx)


def test_unreachable_preview_aborts_pour_before_moving(rig_live, tmp_path, no_sleep):
    task, ctx, arm = _offline(rig_live, tmp_path, "pour_black_cup")
    arm.unreachable = lambda p: p[2] > 150
    rep = run_task(task, ctx)
    assert rep["result"] == "ABORT" and rep["abort"]["skill"] == "pour"
    assert not _moves(ctx, "pour")
    assert ctx.holding is not None                            # still holding: no blind release


def test_grasp_requires_empty_gripper(rig_live, tmp_path):
    ctx = _ctx(rig_live, tmp_path, FakeArm())
    ctx.holding = Held("cup_handle", "side_handle", [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 8], 92.0)
    with pytest.raises(SkillAbort):
        grasp(ctx, "cup_handle")


# ---------------------------------------------------------------- targets of the proven handle runs
@pytest.mark.parametrize("strip,tune,target,standoff", [
    # iter/7 SUCCESS ran with deep 10 / lat 0: log "TARGET now (363.8, 28.8)", first standoff cmd 307.0,28.4
    (STRIP7, {"deep_mm": 10.0, "lat_right_mm": 0.0}, [363.81, 28.79], [307.0, 28.4]),
    # iter/9 PLACED with the current profile (deep 4 / lat 6): (350.8, 29.8), standoff cmd 306.0,30.3
    (STRIP9, None, [350.80, 29.83], [306.0, 30.3]),
])
def test_handle_targets_match_script_runs(rig_live, strip, tune, target, standoff):
    raw, _ = load_object("cup_handle")
    t = handle_targets(rig_live, OverviewGeometry.from_rig(rig_live), _handle_profile(raw, tune), strip, [350, 40])
    assert t["xy"] == pytest.approx(target, abs=0.05)
    assert t["standoff_xy"] == pytest.approx(standoff, abs=0.06)


def test_locate_handle_from_overview_frames(rig_live, tmp_path):
    ctx = _ctx(rig_live, tmp_path, FakeArm(start=(308.7, 28.2, 115.3)), STRIP9)
    d = locate(ctx, "cup_handle", expect_xy=[350, 40]).data
    assert d["feature_px"] == pytest.approx(STRIP9, abs=0.7) and d["xy"] == pytest.approx([350.8, 29.83], abs=0.5)


# ---------------------------------------------------------------- replays of the live logs
class ReplayArm(FakeArm):
    """Not dry: each move returns the next encoder-measured pose recorded in the live log."""

    def __init__(self, measured, efforts=None, **kw):
        super().__init__(dry_run=False, **kw)
        self.measured, self.efforts = list(measured), list(efforts or [])

    def move_pose(self, pos_mm, approach, yaw_deg, speed_dps):
        self.calls.append(("move_pose", list(pos_mm), tuple(approach), yaw_deg, speed_dps))
        self.pose = self.measured.pop(0)
        return list(self.pose)

    def raw_state(self):
        e = self.efforts.pop(0) if self.efforts else [-3.2, 0.0, 0.0, 2.4, -2.8]
        return {"mode": "holding", "fault": None, "interlocks": [], "measured_joint_efforts": e}

    def check_health(self, tag):
        return {"mode": "holding", "fault": None, "interlocks": []}


def _log_cmds(log: Path, after: str | None = None):
    text = log.read_text()
    if after:
        text = text[text.index(after):]
    cmds, meas = [], []
    for line in text.splitlines():
        m = re.search(r"\$ hebbian-rua (move-pose|gripper) (.*)", line)
        if m and m.group(1) == "move-pose":
            pos = [float(v) for v in re.search(r"--position-mm (\S+)", line).group(1).split(",")]
            app = [float(v) for v in re.search(r"--approach (\S+)", line).group(1).split(",")]
            yaw = float(re.search(r"--jaw-yaw-degrees (\S+)", line).group(1))
            cmds.append(("move-pose", pos, app, yaw))
        elif m:
            cmds.append(("gripper", float(m.group(2).split()[1])))
        mm = re.search(r"-> (?:completed )?measured \[([^\]]+)\]", line)
        if mm:
            meas.append([float(v) for v in mm.group(1).split(",")])
    return cmds, meas


def _ours(ctx):
    out = []
    for c in ctx.commands:
        if c["kind"] == "move-pose":
            out.append(("move-pose", c["pos"], c["approach"], c["yaw"]))
        elif c["kind"] == "gripper":
            out.append(("gripper", c["value"]))
    return out


def _assert_same(ours, theirs):
    assert len(ours) == len(theirs), (len(ours), len(theirs))
    for k, (a, b) in enumerate(zip(ours, theirs)):
        assert a[0] == b[0], k
        if a[0] == "gripper":
            assert a[1] == pytest.approx(b[1]), k
        else:
            assert a[1] == pytest.approx(b[1], abs=0.11), (k, a, b)
            assert a[2] == pytest.approx(b[2], abs=2e-4), (k, a, b)
            assert a[3] == pytest.approx(b[3]), k


@pytest.mark.skipif(not (BAG1 / "log.txt").exists(), reason="live bag log absent")
def test_bag_run1_replay_reproduces_all_commands(rig_live, tmp_path):
    theirs, meas = _log_cmds(BAG1 / "log.txt")
    arm = ReplayArm(meas, start=(294.5, 115.2, 68.6), opening=0.595)
    arm.held_opening = 0.012
    ctx = _ctx(rig_live, tmp_path, arm)
    grasp(ctx, "coffee_bag")
    lift(ctx)
    drop(ctx, at_xy=[274.0, -21.0])
    _assert_same(_ours(ctx), theirs)
    assert len(theirs) == 19 and ctx.holding is None


@pytest.mark.skipif(not (ITER9 / "log.txt").exists(), reason="live iter/9 log absent")
def test_iter9_place_and_retreat_replay(rig_live, tmp_path):
    theirs, meas = _log_cmds(ITER9 / "log.txt", after="PLACE:")
    res = json.loads((ITER9 / "result.json").read_text())
    arm = ReplayArm(meas, efforts=[[2.4, 9.6, 4.8, -3.2, -2.8]], start=(351.8, 29.7, 115.3), opening=0.032)
    ctx = _ctx(rig_live, tmp_path, arm, STRIP9)
    raw, _ = load_object("cup_handle")
    info = handle_targets(rig_live, ctx.geo, _handle_profile(raw), res["strip_px"][:2], [350, 40])
    gc = res["grasp_cmd"]
    ctx.holding = Held("cup_handle", "side_handle", gc, [gc[0], gc[1], gc[2] + 10.0], res["lift"]["measured"],
                       res["ff_pre"], 92.0, standoff_xy=info["standoff_xy"], target_xy=info["xy"])
    R = ctx.reacher("cup_handle", 92.0)
    R.ff, R.last_cmd_z = list(res["ff_pre"]), gc[2]
    place(ctx, [326.6, -128.0], stepped=True)
    retreat(ctx)
    _assert_same(_ours(ctx), theirs)
