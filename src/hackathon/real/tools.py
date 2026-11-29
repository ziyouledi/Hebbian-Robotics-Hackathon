"""Gemini-facing RobotTools for the real-arm grasp library: locate_object, grasp_object, place_object.

Mirrors src/hackathon/skills.py (pydantic arg models, `tools` property, `execute` delegating unknown calls to super).
The handler logic lives in `RealArmSkills` (plain, sync, testable without a station/lease); `RealArmTools` runs it
off the event loop via asyncio.to_thread.

Units are model-facing: millimetres and degrees. Motion goes through the injected ArmBackend (e.g. hackathon.real.rig.Rua,
which enforces dry_run at its single `_run` choke point). Note: the CLI backend cannot receive the SDK's
`expected_revisions`; it uses rig.expected_revision instead.
"""
from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hebbian_rua import RobotToolCall, RobotToolResult, RobotTools, RobotToolSpec, StationClient
from hebbian_rua.client.llm.robot_tools import CallWrapper

from hackathon.real.grasp import GraspProfile, GraspResult, find_profile, grasp_and_lift, make_locator, place
from hackathon.real.locate import Locator  # noqa: F401  (re-export)
from hackathon.real.overview import FrameSource, OverviewGeometry
from hackathon.real.rig import ROOT, Abort, ArmBackend, Rig

DEFAULT_PROFILES_DIR = ROOT / "configs/objects"
DEFAULT_OUT_ROOT = Path("/tmp/rua-agent/tools")


class LocateObjectArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile_name: str = Field(description="Object profile name (a file in configs/objects without .json).")


class GraspObjectArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile_name: str = Field(description="Object profile name (a file in configs/objects without .json).")


class PlaceObjectArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x_mm: float = Field(description="Release X in the SO-101 world frame (mm, +X forward).")
    y_mm: float = Field(description="Release Y in the SO-101 world frame (mm, +Y left).")
    z_mm: float | None = Field(default=None, description="Release tool z (mm). Default: the profile's release_z.")


def list_profiles(directory: Path) -> list[str]:
    return sorted(p.stem for p in Path(directory).glob("*.json") if not p.name.startswith("_"))


def tool_specs(profiles: Sequence[str] = ()) -> list[RobotToolSpec]:
    avail = f" Available profiles: {', '.join(profiles)}." if profiles else ""
    return [
        RobotToolSpec(
            name="locate_object",
            description=("Find the object's grasp feature in the fixed overview camera and return the computed grasp "
                         "target and standoff (mm, world frame). Read-only: the arm does not move." + avail),
            parameters_schema=LocateObjectArgs.model_json_schema(),
        ),
        RobotToolSpec(
            name="grasp_object",
            description=("Grasp the object described by profile_name using the overview camera and encoder-measured "
                         "poses (standoff, advance, gates, close, verified lift) and keep holding it. Call "
                         "place_object next." + avail),
            parameters_schema=GraspObjectArgs.model_json_schema(),
        ),
        RobotToolSpec(
            name="place_object",
            description=("Carry the object held by the last successful grasp_object to (x_mm, y_mm) at a safe height, "
                         "lower it to z_mm (default: the profile's release height), open the gripper and rise."),
            parameters_schema=PlaceObjectArgs.model_json_schema(),
        ),
    ]


TOOL_NAMES = frozenset(s.name for s in tool_specs())


class RealArmSkills:
    """Sync handler logic. Each method returns (text, data, is_error). Never raises."""

    def __init__(self, rig: Rig, backend: ArmBackend, frame_source_factory: Callable[[], FrameSource], *,
                 profiles_dir: Path = DEFAULT_PROFILES_DIR, geometry: OverviewGeometry | None = None,
                 out_root: Path | None = DEFAULT_OUT_ROOT, grasp_kwargs: Mapping[str, Any] | None = None):
        self.rig, self.backend, self.frame_source_factory = rig, backend, frame_source_factory
        self.profiles_dir = Path(profiles_dir)
        self.geometry = geometry
        self.out_root = Path(out_root) if out_root is not None else None
        self.grasp_kwargs = dict(grasp_kwargs or {})
        self.held_profile: GraspProfile | None = None
        self._lock = threading.Lock()   # one motion pipeline at a time

    def profiles(self) -> list[str]:
        return list_profiles(self.profiles_dir)

    def _geo(self) -> OverviewGeometry:
        return self.geometry or OverviewGeometry.from_rig(self.rig)

    def _out(self, tag: str) -> Path | None:
        return self.out_root / f"{time.strftime('%H%M%S')}_{tag}_{time.time_ns() % 10**6}" if self.out_root else None

    def _pipeline(self, profile_name: str, until: str) -> GraspResult:
        prof = find_profile(profile_name, self.profiles_dir)
        kw = dict(self.grasp_kwargs)
        kw.setdefault("locator", make_locator(prof, self.rig))
        ov = self.frame_source_factory()
        try:
            return grasp_and_lift(prof, self.rig, self.backend, ov, self._geo(), until=until, then="hold",
                                  out_dir=self._out(f"{prof.name}_{until}"), **kw)
        finally:
            try:
                ov.close()
            except Exception:  # noqa: BLE001
                pass

    def locate(self, profile_name: str) -> tuple[str, dict, bool]:
        try:
            with self._lock:
                res = self._pipeline(profile_name, "target")
        except Exception as e:  # noqa: BLE001
            return f"locate_object error: {e}", {"error": str(e)}, True
        data = res.to_dict()
        if res.result != "STOPPED_AT_TARGET" or not res.targets:
            return f"locate_object failed: {res.abort or res.result}", data, True
        t = res.targets
        return (f"{profile_name}: feature px {[round(v, 1) for v in t['feature_px']]}, target_xy_mm "
                f"{[round(v, 1) for v in t['target_xy']]}, standoff_xy_mm {[round(v, 1) for v in t['standoff_xy']]}",
                data, False)

    def grasp(self, profile_name: str) -> tuple[str, dict, bool]:
        if self.held_profile is not None:
            return (f"already holding {self.held_profile.name}: call place_object first",
                    {"error": "already_holding", "held": self.held_profile.name}, True)
        try:
            with self._lock:
                res = self._pipeline(profile_name, "all")
        except Exception as e:  # noqa: BLE001
            return f"grasp_object error: {e}", {"error": str(e)}, True
        data = res.to_dict()
        ok = res.result in ("HELD", "DRY_RUN_OK")
        if ok:
            # In dry run nothing is held physically, but remember the profile so place_object can be dry-run too.
            self.held_profile = find_profile(profile_name, self.profiles_dir)
        text = f"grasp_object {profile_name}: {res.result}" + (f" ({res.abort})" if res.abort else "")
        return text, data, not ok

    def place(self, x_mm: float, y_mm: float, z_mm: float | None = None) -> tuple[str, dict, bool]:
        prof = self.held_profile
        if prof is None:
            return "place_object: nothing held (call grasp_object first)", {"error": "nothing_held"}, True
        try:
            with self._lock:
                out = place(prof, self.rig, self.backend, [x_mm, y_mm], z_mm)
        except Abort as e:
            return f"place_object refused/aborted: {e}", {"error": str(e), "aborted": True}, True
        except Exception as e:  # noqa: BLE001
            return f"place_object error: {e}", {"error": str(e)}, True
        self.held_profile = None
        return f"place_object {prof.name} at ({x_mm:.1f}, {y_mm:.1f}): {out['result']}", out, False


async def run_real_call(skills: RealArmSkills, call: RobotToolCall) -> RobotToolResult | None:
    """Run one real-arm call off the event loop. Returns None if the call is not one of ours."""
    try:
        if call.name == "locate_object":
            a = LocateObjectArgs.model_validate(call.arguments)
            text, data, err = await asyncio.to_thread(skills.locate, a.profile_name)
        elif call.name == "grasp_object":
            g = GraspObjectArgs.model_validate(call.arguments)
            text, data, err = await asyncio.to_thread(skills.grasp, g.profile_name)
        elif call.name == "place_object":
            p = PlaceObjectArgs.model_validate(call.arguments)
            text, data, err = await asyncio.to_thread(skills.place, p.x_mm, p.y_mm, p.z_mm)
        else:
            return None
    except ValidationError as error:
        return RobotToolResult(call, str(error), is_error=True, data=str(error))
    return RobotToolResult(call, text, is_error=err, data=data)


class RealArmTools(RobotTools):
    """RobotTools subclass adding overview-camera grasp/place of profiled objects on the real SO-101."""

    def __init__(
        self,
        station: StationClient,
        lease: Any,
        arm: str,
        cameras: Sequence[str] = (),
        *,
        rig: Rig,
        backend: ArmBackend,
        frame_source_factory: Callable[[], FrameSource],
        profiles_dir: Path = DEFAULT_PROFILES_DIR,
        **skills_kw: Any,
    ) -> None:
        super().__init__(station, lease, arm, list(cameras))
        self.real = RealArmSkills(rig, backend, frame_source_factory, profiles_dir=profiles_dir, **skills_kw)

    @property
    def tools(self) -> list[RobotToolSpec]:
        return [*super().tools, *tool_specs(self.real.profiles())]

    async def execute(
        self,
        calls: Sequence[RobotToolCall],
        wrap: CallWrapper | None = None,
        *,
        expected_revision: int | None = None,
        expected_revisions: Mapping[str, int] | None = None,
    ) -> list[RobotToolResult]:
        results: list[RobotToolResult] = []
        for call in calls:
            r = await run_real_call(self.real, call) if call.name in TOOL_NAMES else None
            if r is not None:
                results.append(r)
            else:
                results.extend(
                    await super().execute(
                        [call],
                        wrap,
                        expected_revision=expected_revision,
                        expected_revisions=expected_revisions,
                    )
                )
        return results
