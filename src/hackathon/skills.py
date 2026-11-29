"""Modular high-level barista skills exposed to Gemini as RobotTools.

Compatible with both hebbian-rua 0.1.5 and 0.1.8 (uses only shared StationClient /
LeasedArm primitives: move_to_joints with max_joint_speed, move_to_pose, set_gripper,
run_action_sequence, preview_pose, state, and lease-free station.arm(...).stop()).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
import json
import math
from pathlib import Path
import time
from typing import Literal, Any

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

from hackathon.vision import LiquidLevelMonitor, LiquidReading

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
    dips: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Number of vertical tea-bag dips into the cup (e.g. 2 for light, 5 for strong).",
    )


PITCHER_GRASP_WAYPOINT = {"milk": "pitcher_handle_grasp", "coffee": "coffee_jug_handle_grasp"}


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
    pitcher: Literal["milk", "coffee"] = Field(
        default="milk",
        description=(
            "Which jug to pour from: 'milk' (waypoint pitcher_handle_grasp) or 'coffee', the "
            "pre-brewed coffee jug (waypoint coffee_jug_handle_grasp). Same level-controlled pour."
        ),
    )


class FinishArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str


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
        layout_path: Path = DEFAULT_LAYOUT_PATH,
    ) -> None:
        super().__init__(station, lease, arm, list(cameras))
        self.liquid_monitor = liquid_monitor
        self._reading_provider = reading_provider or (
            liquid_monitor.latest if liquid_monitor is not None else None
        )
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
                    "Pour milk (or, with pitcher='coffee', pre-brewed coffee) into the cup using wrist_roll while monitoring real-time side-view "
                    "liquid level, slowing down near the target, stopping immediately when filled "
                    "to target_fill_ratio, and returning the pitcher upright."
                ),
                parameters_schema=PourMilkUntilArgs.model_json_schema(),
            ),
            RobotToolSpec(
                name="steep_tea_bag",
                description=(
                    "Pick the rigid-tab tea bag from its fixed tray slot, dip it vertically `dips` "
                    "times into the cup, and return it to its slot."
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
        approach = (
            NamedApproach.forward
            if approach_name == "forward"
            else NamedApproach.down
        )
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
        grasp_key = PITCHER_GRASP_WAYPOINT[args.pitcher]
        grasp_spec = wps.get(grasp_key)
        if args.pitcher != "milk" and not already_holding and not grasp_spec:
            # Without this the pour below would tilt an empty gripper; teach it with scripts/teach_poses.py.
            return RobotToolResult(
                call,
                f"No waypoint '{grasp_key}' in the station layout; teach the {args.pitcher} jug grasp first.",
                is_error=True,
                data={"error": "missing_waypoint", "waypoint": grasp_key},
            )
        pour_spec = wps.get("pour_ready_pose")
        lift_joints: list[float] | None = None
        grasp_joints: list[float] | None = None

        try:
            if not already_holding and grasp_spec:
                lift_mm = float(grasp_spec.get("lift_mm", 65.0))
                grasp_joints = await self._resolve_pose_joints(grasp_spec)
                lift_joints = await self._resolve_pose_joints(grasp_spec, z_offset_mm=lift_mm)

                await leased_arm.set_gripper(1.0)
                await leased_arm.move_to_joints(lift_joints, max_joint_speed=1.4)
                await leased_arm.move_to_joints(grasp_joints, max_joint_speed=0.8)
                await leased_arm.set_gripper(0.0)
                await asyncio.sleep(0.2)
                await leased_arm.move_to_joints(lift_joints, max_joint_speed=1.0)

            # Step 2: Move to pour-ready pose over cup side (or lock current joints in Level-1 mode)
            if pour_spec:
                upright_joints = await self._resolve_pose_joints(pour_spec)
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
                            await leased_arm.move_to_joints(
                                backoff_joints, max_joint_speed=1.2
                            )
                        pour_task = asyncio.create_task(
                            leased_arm.move_to_joints(
                                goal_joints, max_joint_speed=trickle_speed
                            )
                        )

                    if pour_task.done():
                        stop_reason = "max_tilt_reached"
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

            # Return pitcher to fixed slot if we picked it up
            if not already_holding and grasp_joints and lift_joints:
                await leased_arm.move_to_joints(lift_joints, max_joint_speed=1.2)
                await leased_arm.move_to_joints(grasp_joints, max_joint_speed=0.8)
                await leased_arm.set_gripper(1.0)
                await asyncio.sleep(0.15)
                await leased_arm.move_to_joints(lift_joints, max_joint_speed=1.4)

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
            return RobotToolResult(
                call,
                summary,
                is_error=not recovered or stop_reason.startswith("vision_dropout"),
                data=payload,
            )
        except Exception as exc:
            return RobotToolResult(call, f"pour_milk_until error: {exc}", is_error=True, data=str(exc))

    async def _run_steep_tea_bag(self, call: RobotToolCall) -> RobotToolResult:
        try:
            args = SteepTeaBagArgs.model_validate(call.arguments)
        except ValidationError as error:
            return RobotToolResult(call, str(error), is_error=True, data=str(error))

        layout = self._load_layout()
        wps = layout.get("waypoints_mm", {})
        tea = wps.get("tea_bag_tab", {"x_mm": 185.0, "y_mm": 110.0, "z_mm": 95.0, "yaw_deg": 0.0, "hover_mm": 55.0})
        cup = wps.get("cup_center", {"x_mm": 210.0, "y_mm": 50.0, "z_mm": 90.0})

        ori = GraspOrientation(
            approach=NamedApproach.down,
            jaw_yaw_radians=angular_radians(float(tea.get("yaw_deg", 0.0)), unit="deg"),
        )
        tea_hover = position_metres(
            [tea["x_mm"], tea["y_mm"], tea["z_mm"] + tea.get("hover_mm", 55.0)], unit="mm"
        )
        tea_grasp = position_metres([tea["x_mm"], tea["y_mm"], tea["z_mm"]], unit="mm")
        cup_high = position_metres([cup["x_mm"], cup["y_mm"], cup["z_mm"] + 65.0], unit="mm")
        cup_low = position_metres([cup["x_mm"], cup["y_mm"], cup["z_mm"] + 10.0], unit="mm")

        steps: list[ActionSequenceMove | ActionSequenceGripper] = [
            ActionSequenceMove(
                goal=ActionSequencePoseMovement(position=tea_hover, orientation=ori),
                gripper_opening=1.0,
            ),
            ActionSequenceMove(
                goal=ActionSequencePoseMovement(position=tea_grasp, orientation=ori)
            ),
            ActionSequenceGripper(gripper_opening=0.0),
            ActionSequenceMove(
                goal=ActionSequencePoseMovement(position=tea_hover, orientation=ori)
            ),
            ActionSequenceMove(
                goal=ActionSequencePoseMovement(position=cup_high, orientation=ori)
            ),
        ]
        for _ in range(args.dips):
            steps.append(
                ActionSequenceMove(
                    goal=ActionSequencePoseMovement(position=cup_low, orientation=ori)
                )
            )
            steps.append(
                ActionSequenceMove(
                    goal=ActionSequencePoseMovement(position=cup_high, orientation=ori)
                )
            )
        steps.extend(
            [
                ActionSequenceMove(
                    goal=ActionSequencePoseMovement(position=tea_hover, orientation=ori)
                ),
                ActionSequenceMove(
                    goal=ActionSequencePoseMovement(position=tea_grasp, orientation=ori)
                ),
                ActionSequenceGripper(gripper_opening=1.0),
                ActionSequenceMove(
                    goal=ActionSequencePoseMovement(position=tea_hover, orientation=ori)
                ),
            ]
        )

        seq = await self.lease.arm(self.arm).run_action_sequence(steps)
        return RobotToolResult(
            call,
            f"steep_tea_bag dips={args.dips} phase={seq.phase}",
            is_error=False,
            data=seq.model_dump(mode="json"),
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
            is_error=False,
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
