"""Modular high-level barista skills exposed to Gemini as RobotTools.

Compatible with both hebbian-rua 0.1.5 and 0.1.8 (uses only shared StationClient /
LeasedArm primitives: move_to_joints with max_joint_speed, move_to_pose, set_gripper,
run_action_sequence, preview_pose, state, and lease-free station.arm(...).stop()).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
import json
import logging
import math
from pathlib import Path
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from hebbian_rua import (
    RobotToolCall,
    RobotToolResult,
    RobotTools,
    RobotToolSpec,
    StationClient,
    angular_radians,
    position_metres,
)
from hebbian_rua.client.contract.station_api import (
    ActionSequenceGripper,
    ActionSequenceMove,
    ActionSequencePoseMovement,
    ArmMode,
    GraspOrientation,
    NamedApproach,
    PoseProjection,
)
from hebbian_rua.client.llm.robot_tools import CallWrapper
from hebbian_rua.client.station_types import ResultOutcome

from hackathon.vision import (
    LiquidLevelMonitor,
    LiquidReading,
    StickerColor,
    detect_color_sticker,
)

DEFAULT_LAYOUT_PATH = (
    Path(__file__).resolve().parent.parent.parent / "configs" / "station_layout.json"
)


class PickAtArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x_mm: float
    y_mm: float
    z_mm: float
    yaw_deg: float = 0.0
    hover_mm: float = 60.0


class PlaceAtArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x_mm: float
    y_mm: float
    z_mm: float
    yaw_deg: float = 0.0
    hover_mm: float = 60.0


class SteepTeaBagArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    beverage: Literal["tea", "coffee"] = Field(
        default="tea",
        description="Which upright bag slot to pick and steep: 'tea' (Lipton yellow label) or 'coffee' (folded Kopi bag).",
    )
    dips: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Number of vertical dips into the cup (e.g. 2 for light, 4-5 for strong).",
    )


class PourMilkUntilArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_fill_ratio: float = Field(
        ge=0.20,
        le=0.92,
        description="Target cup liquid fill fraction (e.g. 0.55 for Teh C Light, 0.70 for Regular, 0.85 for Extra Creamy).",
    )
    already_holding_pitcher: bool | None = Field(
        default=None,
        description="Override whether the gripper is already holding the pitcher (Level 1 mode).",
    )


class FinishArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str


_log = logging.getLogger(__name__)

# Outcomes that count as "arrived": completed, or stopped_short (the reference finished but a
# loaded servo did not settle inside the tolerance), the same pair the pour-ready and
# upright-recovery checks accept. Anything else (tripped, stopped, faulted, rejected, timed
# out, ...) leaves the arm somewhere the rest of the skill was not planned from.
_MOTION_OK = (ResultOutcome.COMPLETED, ResultOutcome.STOPPED_SHORT)


class MotionStepFailed(RuntimeError):
    """A commanded arm/gripper motion did not finish, so the skill must not send the next one."""

    def __init__(self, step: str, outcome: ResultOutcome, detail: str | None) -> None:
        self.step, self.outcome, self.detail = step, outcome, detail
        super().__init__(
            f"motion step '{step}' ended {outcome.value} ({detail}); aborted there, no further arm "
            "or gripper command was sent and the arm is left where it stopped for a person to check"
        )


async def _must_finish(step: str, command: Awaitable[Any]) -> Any:
    """Await one motion command and raise MotionStepFailed unless it finished.

    Not for motions the skill ends on purpose with stop() (the pour tilt): those end `stopped`.
    Callers must not move, re-home or open the gripper in response: the stop may be an operator
    or safety stop, the path home from an arbitrary pose is unverified, and the gripper may hold a
    hot wet bag or a full scoop.
    """
    result = await command
    if result.outcome not in _MOTION_OK:
        raise MotionStepFailed(step, result.outcome, result.detail)
    if result.outcome is not ResultOutcome.COMPLETED:
        _log.warning("motion step '%s' ended %s (%s); continuing", step, result.outcome.value, result.detail)
    return result


def _skill_error(call: RobotToolCall, skill: str, exc: Exception) -> RobotToolResult:
    """The skill broke off part-way. `interrupted` ends the Gemini loop (ToolTurn.should_stop)
    instead of letting the model retry: every skill starts by opening the gripper."""
    data: Any = str(exc)
    if isinstance(exc, MotionStepFailed):
        data = {"failed_step": exc.step, "outcome": exc.outcome.value, "detail": exc.detail}
    return RobotToolResult(call, f"{skill} error: {exc}", is_error=True, interrupted=True, data=data)


async def _wait_until_holding(
    station: StationClient, arm_name: str, timeout_s: float = 2.5
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        st = await station.arm(arm_name).state()
        if st.mode == ArmMode.holding:
            return True
        await asyncio.sleep(0.03)
    return False


async def _safe_stop_and_wait_holding(
    station: StationClient, arm_name: str, active_task: asyncio.Task[Any] | None = None
) -> None:
    await station.arm(arm_name).stop()
    if active_task is not None and not active_task.done():
        try:
            await asyncio.wait_for(active_task, timeout=1.5)
        except TimeoutError:
            active_task.cancel()
    await _wait_until_holding(station, arm_name, timeout_s=2.0)


class HackathonRobotTools(RobotTools):
    """RobotTools subclass adding closed-loop milk pouring, tea steeping, pick/place, and finish."""

    finish_reason: str | None = None

    def __init__(
        self,
        station: StationClient,
        lease: Any,
        arm: str,
        cameras: Sequence[str] = (),
        *,
        liquid_monitor: LiquidLevelMonitor | None = None,
        reading_provider: Callable[[], LiquidReading] | None = None,
        wrist_frame_provider: Callable[[], Any] | None = None,
        layout_path: Path = DEFAULT_LAYOUT_PATH,
    ) -> None:
        super().__init__(station, lease, arm, list(cameras))
        self.liquid_monitor = liquid_monitor
        self._reading_provider = reading_provider or (
            liquid_monitor.latest if liquid_monitor is not None else None
        )
        self._wrist_frame_provider = wrist_frame_provider
        self.layout_path = layout_path

    def _load_layout(self) -> dict[str, Any]:
        if self.layout_path.is_file():
            return json.loads(self.layout_path.read_text())
        return {}

    @property
    def tools(self) -> list[RobotToolSpec]:
        return [
            *super().tools,
            RobotToolSpec(
                name="pour_milk_until",
                description=(
                    "Pour milk into the cup using wrist_roll while monitoring real-time side-view "
                    "liquid level, slowing down near the target, stopping immediately when filled "
                    "to target_fill_ratio, and returning the pitcher upright."
                ),
                parameters_schema=PourMilkUntilArgs.model_json_schema(),
            ),
            RobotToolSpec(
                name="steep_tea_bag",
                description=(
                    "Pick either the upright 'tea' bag or folded 'coffee' bag from its fixed tray slot, "
                    "dip it vertically `dips` times into the cup of water, and return it to its slot."
                ),
                parameters_schema=SteepTeaBagArgs.model_json_schema(),
            ),
            RobotToolSpec(
                name="pick_at",
                description=(
                    "Move above (x_mm, y_mm, z_mm) in the SO-101 world frame with gripper open, "
                    "descend vertically, close the gripper, and lift back up."
                ),
                parameters_schema=PickAtArgs.model_json_schema(),
            ),
            RobotToolSpec(
                name="place_at",
                description=(
                    "Move above (x_mm, y_mm, z_mm) in the SO-101 world frame, "
                    "descend vertically, open the gripper to release, and lift back up."
                ),
                parameters_schema=PlaceAtArgs.model_json_schema(),
            ),
            RobotToolSpec(
                name="finish",
                description="End the task and report the outcome. Call alone.",
                parameters_schema=FinishArgs.model_json_schema(),
            ),
        ]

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
            if call.name == "pour_milk_until":
                results.append(await self._run_pour_milk_until(call))
            elif call.name == "steep_tea_bag":
                results.append(await self._run_steep_tea_bag(call))
            elif call.name == "pick_at":
                results.append(await self._run_pick_or_place(call, grasp=True))
            elif call.name == "place_at":
                results.append(await self._run_pick_or_place(call, grasp=False))
            elif call.name == "finish":
                results.append(self._run_finish(call))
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

    async def _resolve_pose_joints(
        self, spec: dict[str, Any], *, z_offset_mm: float = 0.0
    ) -> list[float]:
        """Support either taught joint arrays ('joints_rad') or Cartesian mm poses via preview_pose."""
        if "joints_rad" in spec and z_offset_mm == 0.0:
            return [float(j) for j in spec["joints_rad"]]
        approach_name = spec.get("approach", "forward")
        if approach_name == "forward":
            # Radial horizontal direction from shoulder_pan axis (38.8mm, 0) so 5-DoF IK hits off-axis Y with 0 error!
            approach: NamedApproach | list[float] = [
                max(10.0, float(spec["x_mm"]) - 38.8),
                float(spec["y_mm"]),
                0.0,
            ]
        else:
            approach = NamedApproach.down
        ori = GraspOrientation(
            approach=approach,
            jaw_yaw_radians=angular_radians(float(spec.get("jaw_yaw_deg", -90.0)), unit="deg"),
        )
        pos = position_metres(
            [
                float(spec["x_mm"]),
                float(spec["y_mm"]),
                float(spec["z_mm"]) + z_offset_mm,
            ],
            unit="mm",
        )
        proj = await self.station.arm(self.arm).preview_pose(pos, ori)
        if not isinstance(proj, PoseProjection):
            raise RuntimeError(f"Pose unreachable/refused at {spec}: {proj.reason.value} ({proj.detail})")
        if proj.outcome.kind == "unavailable":
            raise RuntimeError(f"Pose projection unavailable at {spec}: {proj.outcome.reason}")
        if proj.outcome.pose.position_error_meters > 0.020:
            raise RuntimeError(
                f"Pose limited short by {proj.outcome.pose.position_error_meters*1000:.1f}mm at {spec}: {proj.outcome.reason}"
            )
        return list(proj.outcome.pose.joints)

    async def _recover_upright_with_retry(
        self, upright_joints: list[float], speed_rad_s: float
    ) -> bool:
        leased_arm = self.lease.arm(self.arm)
        arm = self.station.arm(self.arm)
        for _ in range(5):
            await _wait_until_holding(self.station, self.arm, timeout_s=1.5)
            res = await leased_arm.move_to_joints(
                upright_joints, max_joint_speed=speed_rad_s
            )
            if res.outcome in (ResultOutcome.COMPLETED, ResultOutcome.STOPPED_SHORT):
                return True
            await arm.stop()
            await asyncio.sleep(0.08)
        return False

    def _estimate_cup_shift_mm(self) -> tuple[float, float]:
        """Convert side-camera neon-green cup-base sticker shift into world (dx_mm, dy_mm)."""
        if self._reading_provider is None:
            return (0.0, 0.0)
        reading = self._reading_provider()
        if reading.cup_sticker_cx is None:
            return (0.0, 0.0)
        # Nominal cup center projects to u0 = 320.0 px with +6.14 px/mm along (sin 30°, cos 30°)
        delta_cross_mm = max(-38.0, min(38.0, (reading.cup_sticker_cx - 320.0) / 6.14))
        return (delta_cross_mm * 0.500, delta_cross_mm * 0.866025)

    async def _visual_servo_vertical_wrist(
        self,
        nominal_gx: float,
        nominal_gy: float,
        gz: float,
        *,
        color: StickerColor,
        initial_scan_xy: tuple[float, float] | None = None,
        u_ref: float = 321.2,
        v_ref: float = 251.0,
    ) -> tuple[float, float, bool]:
        """Eye-in-Hand visual centering using the wrist camera in vertical-jaw mode (`jaw_yaw=0°`).

        Falls back gracefully to `(nominal_gx, nominal_gy, False)` if no wrist stream is attached
        or if the sticker is occluded.
        """
        if self._wrist_frame_provider is None:
            return (nominal_gx, nominal_gy, False)

        leased_arm = self.lease.arm(self.arm)
        cur_gx, cur_gy = nominal_gx, nominal_gy
        matched = False

        for step_idx in range(2):
            if step_idx == 0 and initial_scan_xy is not None:
                scan_x, scan_y = initial_scan_xy
                scan_z = gz + 18.0
                # Reference target when scanning from custom central overview point:
                rad_dx = max(10.0, scan_x - 38.8)
                rn = math.hypot(rad_dx, scan_y)
                s_ux, s_uy = rad_dx / rn, scan_y / rn
                s_px, s_py = -s_uy, s_ux
            else:
                rad_dx = max(10.0, cur_gx - 38.8)
                rn = math.hypot(rad_dx, cur_gy)
                s_ux, s_uy = rad_dx / rn, cur_gy / rn
                s_px, s_py = -s_uy, s_ux
                scan_x = cur_gx - 44.5 * s_ux
                scan_y = cur_gy - 44.5 * s_uy
                scan_z = gz + 15.0

            scan_joints = await self._resolve_pose_joints(
                {
                    "x_mm": scan_x,
                    "y_mm": scan_y,
                    "z_mm": scan_z,
                    "approach": "forward",
                    "jaw_yaw_deg": 0.0,
                }
            )
            # Force wrist_roll to -87° neighborhood so wrist camera is ON TOP (never +93° upside-down)!
            if scan_joints[4] > 0.0:
                scan_joints[4] -= math.pi
            await _must_finish(
                f"wrist-camera scan {step_idx + 1}/2 for the {color} sticker",
                leased_arm.move_to_joints(scan_joints, max_joint_speed=1.3),
            )
            await asyncio.sleep(0.08)

            frame = self._wrist_frame_provider()
            if frame is None:
                return (cur_gx, cur_gy, matched)

            s_box = None if (step_idx == 0 and initial_scan_xy is not None) else (75, 50, 565, 390)
            det = detect_color_sticker(
                frame,
                color=color,
                min_area_px=15.0,
                search_box=s_box,
                # Several same-colour stickers can be in view (the green scoop strip outsizes the
                # green coffee-bag dot): servo to the one nearest the expected image position,
                # not the largest blob.
                prefer_xy=(u_ref, v_ref),
            )
            if det is None:
                return (cur_gx, cur_gy, matched)

            du = det.cx - u_ref
            dv = det.cy - v_ref
            # Calibrated Eye-in-Hand Jacobian at 175mm lookahead: -2.45 px/mm lateral, -1.07 px/mm radial
            d_perp_mm = max(-75.0, min(75.0, -du / 2.45))
            d_rad_mm = max(-45.0, min(45.0, -dv / 1.07))

            # New target position relative to the reference grasp anchor of the current scan pose
            anchor_x = scan_x + 44.5 * s_ux
            anchor_y = scan_y + 44.5 * s_uy
            cur_gx = anchor_x + d_rad_mm * s_ux + d_perp_mm * s_px
            cur_gy = anchor_y + d_rad_mm * s_uy + d_perp_mm * s_py
            matched = True
            if abs(du) <= 3.0 and abs(dv) <= 3.0:
                break

        return (cur_gx, cur_gy, matched)

    async def _run_pour_milk_until(self, call: RobotToolCall) -> RobotToolResult:
        try:
            args = PourMilkUntilArgs.model_validate(call.arguments)
        except ValidationError as error:
            return RobotToolResult(call, str(error), is_error=True, data=str(error))

        if self._reading_provider is None:
            return RobotToolResult(
                call,
                "No side-view LiquidLevelMonitor attached to HackathonRobotTools.",
                is_error=True,
                data={"error": "missing_liquid_monitor"},
            )

        layout = self._load_layout()
        cfg = layout.get("pour_control", {})
        wps = layout.get("waypoints_mm", {})

        already_holding = (
            args.already_holding_pitcher
            if args.already_holding_pitcher is not None
            else bool(cfg.get("already_holding_pitcher", False))
        )
        pour_sign = float(cfg.get("pour_direction_sign", 1.0))
        max_tilt_deg = float(cfg.get("max_tilt_deg", 105.0))
        coarse_speed = float(cfg.get("coarse_speed_rad_s", 0.14))
        enable_two_stage = bool(cfg.get("enable_two_stage_slowdown", True))
        slow_margin = float(cfg.get("slow_zone_margin", 0.10))
        trickle_above_onset_deg = float(cfg.get("trickle_above_onset_deg", 4.5))
        trickle_speed = float(cfg.get("trickle_speed_rad_s", 0.04))
        delta = float(cfg.get("lead_offset_delta", 0.02))
        upright_speed = float(cfg.get("upright_speed_rad_s", 2.0))
        max_pour_s = float(cfg.get("max_pour_seconds", 22.0))
        max_invalid = int(cfg.get("max_invalid_vision_frames", 8))
        tea_baseline = float(cfg.get("default_tea_baseline_ratio", 0.35))

        leased_arm = self.lease.arm(self.arm)
        arm = self.station.arm(self.arm)

        if self.liquid_monitor is not None:
            self.liquid_monitor.set_target_overlay(args.target_fill_ratio)

        # Step 1: Pick pitcher from fixed riser slot if not in Level-1 (hand-loaded) mode
        grasp_spec = wps.get("pitcher_handle_grasp")
        pour_spec = wps.get("pour_ready_pose")
        lift_joints: list[float] | None = None
        grasp_joints: list[float] | None = None
        under_handle_joints: list[float] | None = None
        pre_grasp_joints: list[float] | None = None

        try:
            if not already_holding and grasp_spec:
                # 1) Start with gripper open & contact faces VERTICAL (wrist_roll ~ -87° -> wrist camera ON TOP!)
                await _must_finish("open gripper before scoop pick", leased_arm.set_gripper(1.0))
                await _must_finish(
                    "move to scoop search pose",
                    leased_arm.move_to_joints([0.0, -0.55, 0.75, 0.0, -1.52], max_joint_speed=1.3),
                )
                nom_gx = float(grasp_spec["x_mm"])
                nom_gy = float(grasp_spec["y_mm"])
                gz = float(grasp_spec["z_mm"])
                lift_mm = float(grasp_spec.get("lift_mm", 45.0))
                back_mm = float(grasp_spec.get("approach_back_mm", 45.0))
                slide_under_mm = float(grasp_spec.get("slide_under_mm", 4.3))

                # 2) Eye-in-Hand wrist-camera centering on the orange handle sticker!
                gx, gy, servo_ok = await self._visual_servo_vertical_wrist(
                    nom_gx, nom_gy, gz, color="orange"
                )

                rad_dx = max(10.0, gx - 38.8)
                rad_norm = math.hypot(rad_dx, gy)
                ux, uy = rad_dx / rad_norm, gy / rad_norm
                px, py = -uy, ux  # left-perpendicular (+5mm shift lets fixed_finger orbit handle cleanly!)
                pre_x = gx - back_mm * ux
                pre_y = gy - back_mm * uy

                # 3) Straddle handle with VERTICAL jaws (+6.2mm left-perp, -5.5mm Z), then roll wrist_roll +90°
                #    so fixed_finger orbits smoothly underneath the handle with >1.5mm positive clearance!
                straddle_x = gx + 6.2 * px
                straddle_y = gy + 6.2 * py
                straddle_z = gz - 5.5

                pre_vert_spec = {
                    "x_mm": pre_x + 6.2 * px,
                    "y_mm": pre_y + 6.2 * py,
                    "z_mm": straddle_z,
                    "approach": "forward",
                    "jaw_yaw_deg": 0.0,
                }
                straddle_vert_spec = {
                    "x_mm": straddle_x,
                    "y_mm": straddle_y,
                    "z_mm": straddle_z,
                    "approach": "forward",
                    "jaw_yaw_deg": 0.0,
                }
                final_grasp_spec = {**grasp_spec, "x_mm": gx, "y_mm": gy, "z_mm": gz}
                under_spec = {**final_grasp_spec, "z_mm": gz - slide_under_mm}
                pre_slide_spec = {**final_grasp_spec, "x_mm": pre_x, "y_mm": pre_y, "z_mm": gz - slide_under_mm}

                if not servo_ok:
                    pre_high_joints = await self._resolve_pose_joints(
                        {**pre_vert_spec, "z_mm": gz + lift_mm}
                    )
                    if pre_high_joints[4] > 0.0:
                        pre_high_joints[4] -= math.pi
                    await _must_finish(
                        "move high above scoop handle",
                        leased_arm.move_to_joints(pre_high_joints, max_joint_speed=1.3),
                    )

                pre_vert_joints = await self._resolve_pose_joints(pre_vert_spec)
                if pre_vert_joints[4] > 0.0:
                    pre_vert_joints[4] -= math.pi
                await _must_finish(
                    "approach scoop handle",
                    leased_arm.move_to_joints(pre_vert_joints, max_joint_speed=1.0),
                )

                straddle_vert_joints = await self._resolve_pose_joints(straddle_vert_spec)
                if straddle_vert_joints[4] > 0.0:
                    straddle_vert_joints[4] -= math.pi
                await _must_finish(
                    "straddle scoop handle",
                    leased_arm.move_to_joints(straddle_vert_joints, max_joint_speed=0.8),
                )

                grasp_joints = await self._resolve_pose_joints(final_grasp_spec)
                # Rotate ONLY wrist_roll (+90°) while straddling with eccentric clearance!
                straddle_rolled_joints = list(straddle_vert_joints)
                straddle_rolled_joints[4] = grasp_joints[4]
                await _must_finish(
                    "roll wrist under scoop handle",
                    leased_arm.move_to_joints(straddle_rolled_joints, max_joint_speed=1.2),
                )

                # Snug 5mm right-perp & +5.3mm upward flush against handle underside, then clamp!
                await _must_finish(
                    "snug against scoop handle",
                    leased_arm.move_to_joints(grasp_joints, max_joint_speed=0.6),
                )
                await _must_finish("close gripper on scoop handle", leased_arm.set_gripper(0.0))
                await asyncio.sleep(0.25)

                under_handle_joints = await self._resolve_pose_joints(under_spec)
                pre_grasp_joints = await self._resolve_pose_joints(pre_slide_spec)
                lift_joints = await self._resolve_pose_joints(final_grasp_spec, z_offset_mm=lift_mm)
                await _must_finish(
                    "lift scoop out of its slot",
                    leased_arm.move_to_joints(lift_joints, max_joint_speed=0.9),
                )

            # Step 2: Move to pour-ready pose over cup side (auto-shifted if cup base sticker moved!)
            cup_dx, cup_dy = self._estimate_cup_shift_mm()
            if pour_spec:
                shifted_pour = {
                    **pour_spec,
                    "x_mm": float(pour_spec["x_mm"]) + cup_dx,
                    "y_mm": float(pour_spec["y_mm"]) + cup_dy,
                }
                upright_joints = await self._resolve_pose_joints(shifted_pour)
                move_ready = await leased_arm.move_to_joints(
                    upright_joints, max_joint_speed=1.2
                )
                if not move_ready.completed and move_ready.outcome != ResultOutcome.STOPPED_SHORT:
                    return RobotToolResult(
                        call,
                        f"Could not reach pour_ready_pose: {move_ready.outcome} {move_ready.detail}",
                        is_error=True,
                        data={"outcome": move_ready.outcome.value},
                    )
            else:
                upright_joints = list((await arm.state()).measured_joints)

            # Capture reference frame AFTER pitcher is poised over cup (bakes static shadow in!)
            await asyncio.sleep(0.2)
            if self.liquid_monitor is not None:
                self.liquid_monitor.request_reference_capture(
                    baseline_ratio=tea_baseline, timeout_s=1.0
                )
                await asyncio.sleep(0.08)

            # Step 3: Closed-loop wrist_roll pour with try/finally guaranteed upright recovery
            full_tilt_rad = max(
                -2.70,
                min(2.80, upright_joints[4] + pour_sign * math.radians(max_tilt_deg)),
            )
            goal_joints = list(upright_joints)
            goal_joints[4] = full_tilt_rad

            stop_threshold = args.target_fill_ratio - delta
            slow_threshold = args.target_fill_ratio - slow_margin
            in_trickle = False
            stop_reason = "unknown"
            pour_task: asyncio.Task[Any] | None = None
            initial_fill = self._reading_provider().filtered_ratio or tea_baseline
            flow_onset_wrist_rad: float | None = None

            try:
                pour_task = asyncio.create_task(
                    leased_arm.move_to_joints(goal_joints, max_joint_speed=coarse_speed)
                )
                t_start = time.monotonic()

                while True:
                    reading = self._reading_provider()
                    elapsed = time.monotonic() - t_start

                    if not reading.valid and reading.consecutive_invalid >= max_invalid:
                        stop_reason = f"vision_dropout({reading.consecutive_invalid}_frames)"
                        await _safe_stop_and_wait_holding(self.station, self.arm, pour_task)
                        break

                    cur_fill = reading.filtered_ratio or 0.0
                    if (
                        flow_onset_wrist_rad is None
                        and cur_fill >= initial_fill + 0.02
                    ):
                        flow_onset_wrist_rad = (await arm.state()).measured_joints[4]

                    if cur_fill >= stop_threshold:
                        stop_reason = "target_reached"
                        await _safe_stop_and_wait_holding(self.station, self.arm, pour_task)
                        break

                    if (
                        enable_two_stage
                        and not in_trickle
                        and cur_fill >= slow_threshold
                    ):
                        in_trickle = True
                        await _safe_stop_and_wait_holding(self.station, self.arm, pour_task)
                        # Back off wrist_roll near the measured flow-onset angle to slash flow rate!
                        if flow_onset_wrist_rad is not None:
                            backoff_joints = list(upright_joints)
                            backoff_joints[4] = flow_onset_wrist_rad + pour_sign * math.radians(
                                trickle_above_onset_deg
                            )
                            backoff = await leased_arm.move_to_joints(
                                backoff_joints, max_joint_speed=1.2
                            )
                            # A rejected back-off never moved the arm: trickle from the stopped
                            # angle, as when no flow onset was seen. Cut short by a trip or by
                            # someone's stop, it must not be followed by another tilt.
                            if backoff.outcome not in (*_MOTION_OK, ResultOutcome.REJECTED):
                                stop_reason = f"motion_failed(back-off {backoff.outcome.value}: {backoff.detail})"
                                break
                        pour_task = asyncio.create_task(
                            leased_arm.move_to_joints(
                                goal_joints, max_joint_speed=trickle_speed
                            )
                        )

                    if pour_task.done():
                        # Not stopped by us: the tilt ran to its end, was refused (the arm never
                        # moved), or was cut short by a trip / someone else's stop / a fault.
                        tilt = pour_task.result()
                        if tilt.outcome in _MOTION_OK:
                            stop_reason = "max_tilt_reached"
                        elif tilt.outcome is ResultOutcome.REJECTED:
                            stop_reason = f"tilt_rejected({tilt.detail})"
                        else:
                            stop_reason = f"motion_failed(tilt {tilt.outcome.value}: {tilt.detail})"
                        break

                    if elapsed >= max_pour_s:
                        stop_reason = "timeout"
                        await _safe_stop_and_wait_holding(self.station, self.arm, pour_task)
                        break

                    await asyncio.sleep(0.025)
            finally:
                if pour_task is not None and not pour_task.done():
                    await _safe_stop_and_wait_holding(self.station, self.arm, pour_task)
                recovered = await self._recover_upright_with_retry(
                    upright_joints, upright_speed
                )

            # Wait briefly for milk surface ripples to settle and take final settled reading
            await asyncio.sleep(0.35)
            settled_reading = self._reading_provider()
            final_ratio = settled_reading.filtered_ratio

            # Return pitcher to fixed riser slot, unstick bottom jaw 4.3mm downward, then slide radially out!
            # ...but not when a pour motion was cut short by a trip, a fault or someone else's
            # stop, or the upright recovery failed: after the recovery attempt above, send
            # nothing more and leave the scoop in the gripper for a person to check.
            motion_failed = not recovered or stop_reason.startswith("motion_failed")
            if not motion_failed and not already_holding and grasp_joints and lift_joints and pre_grasp_joints:
                await _must_finish(
                    "carry scoop back above its slot",
                    leased_arm.move_to_joints(lift_joints, max_joint_speed=1.1),
                )
                await _must_finish(
                    "lower scoop into its slot",
                    leased_arm.move_to_joints(grasp_joints, max_joint_speed=0.65),
                )
                await _must_finish("open gripper to release scoop", leased_arm.set_gripper(1.0))
                await asyncio.sleep(0.2)
                if under_handle_joints is not None:
                    await _must_finish(
                        "drop jaw below scoop handle",
                        leased_arm.move_to_joints(under_handle_joints, max_joint_speed=0.65),
                    )
                await _must_finish(
                    "slide out from scoop handle",
                    leased_arm.move_to_joints(pre_grasp_joints, max_joint_speed=0.9),
                )

            payload = {
                "target_fill_ratio": args.target_fill_ratio,
                "final_fill_ratio": final_ratio,
                "stop_reason": stop_reason,
                "upright_recovered": recovered,
                "used_trickle_stage": in_trickle,
            }
            summary = (
                f"pour_milk_until stopped ({stop_reason}): "
                f"target={args.target_fill_ratio*100:.1f}%, settled={((final_ratio or 0.0)*100):.1f}%, "
                f"upright_recovered={recovered}"
            )
            if motion_failed:
                summary += "; aborted after the upright recovery attempt, no further motion sent" + (
                    "" if already_holding else ", scoop NOT returned to its slot (still in the gripper)"
                )
            return RobotToolResult(
                call,
                summary,
                is_error=motion_failed or stop_reason.startswith(("vision_dropout", "tilt_rejected")),
                interrupted=motion_failed,
                data=payload,
            )
        except Exception as exc:
            return _skill_error(call, "pour_milk_until", exc)

    async def _run_steep_tea_bag(self, call: RobotToolCall) -> RobotToolResult:
        try:
            return await self._steep_tea_bag(call)
        except Exception as exc:
            return _skill_error(call, "steep_tea_bag", exc)

    async def _steep_tea_bag(self, call: RobotToolCall) -> RobotToolResult:
        try:
            args = SteepTeaBagArgs.model_validate(call.arguments)
        except ValidationError as error:
            return RobotToolResult(call, str(error), is_error=True, data=str(error))

        layout = self._load_layout()
        wps = layout.get("waypoints_mm", {})
        slot_key = "coffee_bag_tab" if args.beverage == "coffee" else "tea_bag_tab"
        default_x = 270.0 if args.beverage == "coffee" else 285.0
        default_y = -185.0 if args.beverage == "coffee" else -135.0
        tea = wps.get(
            slot_key,
            {"x_mm": default_x, "y_mm": default_y, "z_mm": 102.0, "yaw_deg": 0.0, "hover_mm": 55.0},
        )
        cup = wps.get("cup_center", {"x_mm": 308.0, "y_mm": 99.0, "z_mm": 94.0})
        discard = wps.get("used_bag_discard", {"x_mm": 240.0, "y_mm": -120.0, "z_mm": 115.0})

        # Eye-in-Hand wrist-camera search across the bag-box zone:
        # 'coffee' -> neon-green sticker; 'tea' -> neon-magenta sticker (handles ±35mm shifts & full box swaps!)
        hover_mm = float(tea.get("hover_mm", 80.0))
        lat_clear_mm = float(tea.get("lateral_clear_mm", 3.8))
        nom_tx, nom_ty, tz = float(tea["x_mm"]), float(tea["y_mm"]), float(tea["z_mm"])
        sticker_color: StickerColor = "green" if args.beverage == "coffee" else "magenta"

        leased_arm = self.lease.arm(self.arm)
        bag = f"{args.beverage} bag"
        await _must_finish("open gripper before bag pick", leased_arm.set_gripper(1.0))
        await _must_finish(
            "move to bag search pose",
            leased_arm.move_to_joints([0.0, -0.55, 0.75, 0.0, -1.52], max_joint_speed=1.3),
        )

        tx, ty, bag_servo_ok = await self._visual_servo_vertical_wrist(
            nom_tx,
            nom_ty,
            tz,
            color=sticker_color,
            initial_scan_xy=(254.0, -126.0),
            u_ref=320.6,
            v_ref=232.7,
        )

        rad_dx = max(10.0, tx - 38.8)
        rad = math.hypot(rad_dx, ty)
        ux, uy = rad_dx / rad, ty / rad
        px, py = -uy, ux
        slide_tx = tx + lat_clear_mm * px
        slide_ty = ty + lat_clear_mm * py
        pre_tx = slide_tx - 32.0 * ux
        pre_ty = slide_ty - 32.0 * uy
        yaw = float(tea.get("yaw_deg", 0.0))

        if not bag_servo_ok:
            tea_pre_high_j = await self._resolve_pose_joints(
                {"x_mm": pre_tx, "y_mm": pre_ty, "z_mm": tz + hover_mm, "approach": "forward", "jaw_yaw_deg": yaw}
            )
            if tea_pre_high_j[4] > 0.0:
                tea_pre_high_j[4] -= math.pi
            await _must_finish(
                f"move high above {bag}", leased_arm.move_to_joints(tea_pre_high_j, max_joint_speed=1.3)
            )

        tea_pre_j = await self._resolve_pose_joints(
            {"x_mm": pre_tx, "y_mm": pre_ty, "z_mm": tz, "approach": "forward", "jaw_yaw_deg": yaw}
        )
        if tea_pre_j[4] > 0.0:
            tea_pre_j[4] -= math.pi
        await _must_finish(f"approach {bag}", leased_arm.move_to_joints(tea_pre_j, max_joint_speed=1.0))

        tea_beside_j = await self._resolve_pose_joints(
            {"x_mm": slide_tx, "y_mm": slide_ty, "z_mm": tz, "approach": "forward", "jaw_yaw_deg": yaw}
        )
        if tea_beside_j[4] > 0.0:
            tea_beside_j[4] -= math.pi
        await _must_finish(
            f"slide beside {bag}", leased_arm.move_to_joints(tea_beside_j, max_joint_speed=0.75)
        )

        tea_grasp_j = await self._resolve_pose_joints(
            {"x_mm": tx, "y_mm": ty, "z_mm": tz, "approach": "forward", "jaw_yaw_deg": yaw}
        )
        if tea_grasp_j[4] > 0.0:
            tea_grasp_j[4] -= math.pi
        await _must_finish(
            f"move onto {bag} tab", leased_arm.move_to_joints(tea_grasp_j, max_joint_speed=0.55)
        )
        await _must_finish(f"close gripper on {bag}", leased_arm.set_gripper(0.0))
        await asyncio.sleep(0.25)

        tea_hover_j = await self._resolve_pose_joints(
            {"x_mm": tx, "y_mm": ty, "z_mm": tz + hover_mm, "approach": "forward", "jaw_yaw_deg": yaw}
        )
        tea_hover_j[4] = tea_grasp_j[4]
        await _must_finish(
            f"lift {bag} out of its slot", leased_arm.move_to_joints(tea_hover_j, max_joint_speed=1.0)
        )

        cup_dx, cup_dy = self._estimate_cup_shift_mm()
        cup_x = float(cup["x_mm"]) + cup_dx
        cup_y = float(cup["y_mm"]) + cup_dy

        cup_high_j = await self._resolve_pose_joints(
            {"x_mm": cup_x, "y_mm": cup_y, "z_mm": float(cup["z_mm"]) + 65.0, "approach": "forward", "jaw_yaw_deg": 0.0}
        )
        cup_high_j[4] = tea_grasp_j[4]
        await _must_finish(
            f"carry {bag} above the cup", leased_arm.move_to_joints(cup_high_j, max_joint_speed=1.1)
        )

        # Finger bottom stays safely above the 75mm cup rim while lower 45-55mm of bag submerges into Z=41mm water!
        cup_low_j = await self._resolve_pose_joints(
            {"x_mm": cup_x, "y_mm": cup_y, "z_mm": float(cup["z_mm"]), "approach": "forward", "jaw_yaw_deg": 0.0}
        )
        cup_low_j[4] = tea_grasp_j[4]
        for dip in range(1, args.dips + 1):
            await _must_finish(
                f"dip {dip}/{args.dips}: lower {bag} into the cup",
                leased_arm.move_to_joints(cup_low_j, max_joint_speed=0.7),
            )
            await asyncio.sleep(0.50)
            await _must_finish(
                f"dip {dip}/{args.dips}: raise {bag} out of the cup",
                leased_arm.move_to_joints(cup_high_j, max_joint_speed=0.8),
            )

        # Drop wet bag into open discard dish instead of risking a jam re-entering a 12mm slot!
        discard_j = await self._resolve_pose_joints(
            {"x_mm": discard["x_mm"], "y_mm": discard["y_mm"], "z_mm": discard["z_mm"], "approach": "forward", "jaw_yaw_deg": 0.0}
        )
        discard_j[4] = tea_grasp_j[4]
        await _must_finish(
            f"carry {bag} to the discard dish", leased_arm.move_to_joints(discard_j, max_joint_speed=1.1)
        )
        await _must_finish(f"open gripper to drop {bag}", leased_arm.set_gripper(1.0))
        await asyncio.sleep(0.2)
        res_end = await leased_arm.move_to_joints(
            [0.0, -0.55, 0.75, 0.0, 0.048], max_joint_speed=1.3
        )
        return RobotToolResult(
            call,
            f"steep_tea_bag beverage={args.beverage} dips={args.dips} outcome={res_end.outcome}",
            is_error=not res_end.completed,
            data={"beverage": args.beverage, "dips": args.dips, "outcome": res_end.outcome.value},
        )

    async def _run_pick_or_place(
        self, call: RobotToolCall, *, grasp: bool
    ) -> RobotToolResult:
        try:
            args = (
                PickAtArgs.model_validate(call.arguments)
                if grasp
                else PlaceAtArgs.model_validate(call.arguments)
            )
        except ValidationError as error:
            return RobotToolResult(call, str(error), is_error=True, data=str(error))

        orientation = GraspOrientation(
            approach=NamedApproach.down,
            jaw_yaw_radians=angular_radians(args.yaw_deg, unit="deg"),
        )
        above = position_metres(
            [args.x_mm, args.y_mm, args.z_mm + args.hover_mm], unit="mm"
        )
        target = position_metres([args.x_mm, args.y_mm, args.z_mm], unit="mm")

        if grasp:
            steps = [
                ActionSequenceMove(
                    goal=ActionSequencePoseMovement(
                        position=above, orientation=orientation
                    ),
                    gripper_opening=1.0,
                ),
                ActionSequenceMove(
                    goal=ActionSequencePoseMovement(
                        position=target, orientation=orientation
                    )
                ),
                ActionSequenceGripper(gripper_opening=0.0),
                ActionSequenceMove(
                    goal=ActionSequencePoseMovement(
                        position=above, orientation=orientation
                    )
                ),
            ]
        else:
            steps = [
                ActionSequenceMove(
                    goal=ActionSequencePoseMovement(
                        position=above, orientation=orientation
                    )
                ),
                ActionSequenceMove(
                    goal=ActionSequencePoseMovement(
                        position=target, orientation=orientation
                    )
                ),
                ActionSequenceGripper(gripper_opening=1.0),
                ActionSequenceMove(
                    goal=ActionSequencePoseMovement(
                        position=above, orientation=orientation
                    )
                ),
            ]

        seq = await self.lease.arm(self.arm).run_action_sequence(steps)
        action_name = "pick_at" if grasp else "place_at"
        return RobotToolResult(
            call,
            f"{action_name} phase={seq.phase}",
            is_error=seq.phase.state != "completed",
            data=seq.model_dump(mode="json"),
        )

    def _run_finish(self, call: RobotToolCall) -> RobotToolResult:
        try:
            args = FinishArgs.model_validate(call.arguments)
        except ValidationError as error:
            return RobotToolResult(call, str(error), is_error=True, data=str(error))
        self.finish_reason = args.reason
        return RobotToolResult(
            call,
            args.reason,
            is_error=False,
            data={"finished": True, "reason": args.reason},
        )
