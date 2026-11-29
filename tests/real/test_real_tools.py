"""RealArmTools / RealArmSkills handler logic with fakes (no station, lease, hardware or network)."""
from __future__ import annotations

import asyncio
import json

import pytest
from hebbian_rua import RobotToolCall, RobotToolResult, RobotTools

from conftest import STRIP_PX, FakeArm, FakeOverview
from hackathon.real.tools import RealArmSkills, RealArmTools, list_profiles, run_real_call, tool_specs

PROFILE = {"_doc": "test", "jaw_yaw_deg": 92.0, "deep_mm": 10.0, "parallax_h_mm": 15.0, "hold_cup_width_px": None,
           "place": {"carry_z_min": 120.0, "release_z": 36.0, "z_never_below": 26.0}}


@pytest.fixture
def skills(rig, geo, tmp_path, no_sleep):
    pdir = tmp_path / "objects"
    pdir.mkdir()
    (pdir / "cup.json").write_text(json.dumps(PROFILE))
    (pdir / "_schema_example.json").write_text(json.dumps(PROFILE))
    arm = FakeArm()
    made: list[FakeOverview] = []

    def factory():
        made.append(FakeOverview(geo, STRIP_PX, arm))
        return made[-1]

    s = RealArmSkills(rig, arm, factory, profiles_dir=pdir, geometry=geo, out_root=tmp_path / "out")
    s.made = made          # type: ignore[attr-defined]
    return s


def call(name, **args) -> RobotToolCall:
    return RobotToolCall(call_id=f"c-{name}", name=name, arguments=args)


def test_specs_and_profiles(skills):
    assert list_profiles(skills.profiles_dir) == ["cup"]
    specs = {s.name: s for s in tool_specs(skills.profiles())}
    assert set(specs) == {"locate_object", "grasp_object", "place_object"}
    assert "cup" in specs["grasp_object"].description
    assert set(specs["place_object"].parameters_schema["properties"]) == {"x_mm", "y_mm", "z_mm"}
    assert specs["place_object"].parameters_schema["required"] == ["x_mm", "y_mm"]


def test_locate_is_read_only(skills):
    text, data, err = skills.locate("cup")
    assert not err, text
    assert data["result"] == "STOPPED_AT_TARGET"
    assert data["targets"]["target_xy"] == pytest.approx([363.81, 28.79], abs=0.6)
    assert skills.backend.motion_calls == []
    assert skills.made[-1].closed


def test_grasp_then_place(skills):
    assert skills.place(300.0, 30.0)[2]                      # nothing held yet -> error
    text, data, err = skills.grasp("cup")
    assert not err, text
    assert data["result"] == "DRY_RUN_OK" and skills.held_profile.name == "cup"
    assert skills.grasp("cup")[1]["error"] == "already_holding"
    text, data, err = skills.place(400.0, 30.0)               # x outside the rig limits
    assert err and data["aborted"] and skills.held_profile is not None
    n = len(skills.backend.motion_calls)
    text, data, err = skills.place(300.0, 30.0, 40.0)
    assert not err, text
    assert data["result"] == "DRY_RUN_OK" and data["release_z"] == 40.0
    assert len(skills.backend.motion_calls) > n
    assert skills.held_profile is None


def test_bad_profile_names_are_errors(skills):
    for name in ("missing", "_schema_example", "../cup"):
        text, data, err = skills.grasp(name)
        assert err and "error" in data
    assert skills.backend.motion_calls == []


def test_run_real_call_validation_and_dispatch(skills):
    r = asyncio.run(run_real_call(skills, call("place_object", x_mm="far", y_mm=1)))
    assert isinstance(r, RobotToolResult) and r.is_error
    r = asyncio.run(run_real_call(skills, call("grasp_object", profile_name="cup", extra=1)))
    assert r.is_error                                            # extra=forbid
    assert asyncio.run(run_real_call(skills, call("move_to_pose"))) is None
    r = asyncio.run(run_real_call(skills, call("locate_object", profile_name="cup")))
    assert not r.is_error and r.data["targets"] and r.call.call_id == "c-locate_object"


def test_execute_delegates_unknown_calls(skills, monkeypatch):
    tools = object.__new__(RealArmTools)       # the base __init__ needs a real lease; set only what we use
    tools.real = skills
    seen = {}

    async def fake_super_execute(self, calls, wrap=None, *, expected_revision=None, expected_revisions=None):
        seen["calls"] = [c.name for c in calls]
        seen["revs"] = (expected_revision, expected_revisions)
        return [RobotToolResult(c, "base", is_error=False, data={}) for c in calls]

    monkeypatch.setattr(RobotTools, "execute", fake_super_execute)
    res = asyncio.run(tools.execute([call("locate_object", profile_name="cup"), call("observe")],
                                    expected_revisions={"arm": 3}))
    assert [r.call.name for r in res] == ["locate_object", "observe"]
    assert res[1].text == "base" and seen == {"calls": ["observe"], "revs": (None, {"arm": 3})}
    assert not res[0].is_error


def test_tools_property_extends_base(skills, monkeypatch):
    tools = object.__new__(RealArmTools)
    tools.real = skills
    monkeypatch.setattr(RobotTools, "tools", property(lambda self: []))
    assert [s.name for s in tools.tools] == ["locate_object", "grasp_object", "place_object"]


def test_make_locator_from_profile(rig):
    from hackathon.real.grasp import GraspProfile
    from hackathon.real.locate import GeminiLocator, HsvLocator
    from hackathon.real.tools import make_locator

    assert isinstance(make_locator(GraspProfile(), rig), HsvLocator)
    loc = make_locator(GraspProfile(locator="gemini", gemini_query="the jug handle"), rig)
    assert isinstance(loc, GeminiLocator) and loc.roi == rig.overview_roi    # constructed lazily: no network
    with pytest.raises(ValueError):
        make_locator(GraspProfile(locator="gemini"), rig)
