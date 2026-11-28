"""Verify soft-gripper kinematics, horizontal handle grasp clearance, wrist_roll pour direction,
and continuous move_to_joints -> stop() -> wait holding -> upright recovery in simulation.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import subprocess
import sys
import time
from pathlib import Path

from hebbian_rua import StationClient, angular_radians, position_metres
from hebbian_rua.client.contract.station_api import (
    ArmMode,
    GraspOrientation,
    NamedApproach,
    PoseProjection,
    PreviewRefused,
)
from hebbian_rua.client.station_types import ResultOutcome

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOFT_GRIPPER_PROFILE = PROJECT_ROOT / "configs" / "sim_soft_gripper.toml"


def quat_rotate(q: list[float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    """Rotate 3D vector `v` by unit quaternion `q = [x, y, z, w]`."""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


async def wait_until_holding(
    station: StationClient, arm_name: str, timeout_s: float = 3.0
) -> bool:
    """Poll arm state until mode returns to ArmMode.holding after stop()."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state = await station.arm(arm_name).state()
        if state.mode == ArmMode.holding:
            return True
        await asyncio.sleep(0.03)
    return False


async def run_verification(server_url: str) -> None:
    async with StationClient(server_url) as station:
        await station.connect()
        st = await station.state()
        arm_name = await station.resolve_arm_name(None)
        arm = station.arm(arm_name)
        print(f"=== Connected to station ({server_url}), arm='{arm_name}' ===")
        print(f"Robot profile reported by station: {st.robot}")

        # First enable and lift out of the folded rest_reference pose so path checks start collision-free!
        async with station.holding_lease("verify_sim_pour", required_cameras=[]) as lease:
            if (await arm.state()).mode != ArmMode.holding:
                en = await arm.enable()
                if not en.completed:
                    raise RuntimeError(f"Enable failed: {en.outcome} {en.detail}")

            leased_arm = lease.arm(arm_name)
            # Move to a neutral unfolded home joint pose [0, -0.6, 0.8, 0.0, 0.0]
            home_res = await leased_arm.move_to_joints(
                [0.0, -0.6, 0.8, 0.0, 0.0], max_joint_speed=1.2
            )
            print(f"Unfolded to neutral home pose: outcome={home_res.outcome}")

            # 1. Sweep horizontal ('forward') handle grasp across X and Z with soft-gripper-camera assembly
            print("\n--- [Check 1] Horizontal ('forward') Flat-Handle Grasp Envelope Sweep ---")
            valid_candidates: list[tuple[int, int, float, list[float]]] = []
            for x_mm in (240, 280, 310):
                for z_mm in (35, 50, 65, 80, 100, 130):
                    for yaw_deg in (90.0, 0.0):
                        pos = position_metres([float(x_mm), 0.0, float(z_mm)], unit="mm")
                        ori = GraspOrientation(
                            approach=NamedApproach.forward,
                            jaw_yaw_radians=angular_radians(yaw_deg, unit="deg"),
                        )
                        preview = await arm.preview_pose(pos, ori)
                        if isinstance(preview, PreviewRefused):
                            print(
                                f"  X={x_mm} Z={z_mm:3d}mm yaw={yaw_deg:+5.0f}° -> REFUSED ({preview.reason.value})"
                            )
                        elif isinstance(preview, PoseProjection):
                            if preview.outcome.kind == "unavailable":
                                print(
                                    f"  X={x_mm} Z={z_mm:3d}mm yaw={yaw_deg:+5.0f}° -> UNAVAILABLE ({preview.outcome.reason})"
                                )
                            else:
                                pose = preview.outcome.pose
                                joints = list(pose.joints)
                                w_deg = math.degrees(joints[4])
                                err_mm = pose.position_error_meters * 1000.0
                                jaw_axis_world = quat_rotate(list(pose.quaternion), (1.0, 0.0, 0.0))
                                status = "REACHABLE" if err_mm <= 3.0 else f"SHORT(err={err_mm:.1f}mm)"
                                print(
                                    f"  X={x_mm} Z={z_mm:3d}mm yaw={yaw_deg:+5.0f}° -> {status:18s} | "
                                    f"wrist_roll={w_deg:+6.1f}° | jaw_close_axis=({jaw_axis_world[0]:+.2f},{jaw_axis_world[1]:+.2f},{jaw_axis_world[2]:+.2f})"
                                )
                                # Flat horizontal handle requires jaw closing axis vertical: |jaw_axis_world.z| > 0.9
                                if err_mm <= 3.0 and abs(jaw_axis_world[2]) > 0.9:
                                    valid_candidates.append((x_mm, z_mm, yaw_deg, joints))

            if not valid_candidates:
                raise RuntimeError("No collision-free horizontal grasp pose found!")

            best_x, best_z, best_yaw, grasp_joints = valid_candidates[0]
            w_rad = grasp_joints[4]
            w_deg = math.degrees(w_rad)
            headroom_neg_deg = math.degrees(w_rad - (-2.74385))
            headroom_pos_deg = math.degrees(2.84121 - w_rad)
            pour_sign = 1.0 if headroom_pos_deg >= headroom_neg_deg else -1.0

            print("\n--- [Check 2] Wrist-Roll Headroom & Cup Side Selection ---")
            print(
                f"Lowest clean horizontal handle pose: X={best_x}mm, Z={best_z}mm (jaw_yaw={best_yaw:+.1f}°, wrist_roll={w_deg:+.1f}°)"
            )
            print(
                f"Rotation headroom: +wrist_roll = {headroom_pos_deg:.1f}° (pours LEFT +Y) | "
                f"-wrist_roll = {headroom_neg_deg:.1f}° (pours RIGHT -Y)"
            )

            print("\n--- [Check 3] Continuous Pour -> stop() -> Wait Holding -> Upright Recovery ---")
            pour_pos = position_metres([float(best_x), 0.0, 135.0], unit="mm")
            pour_ori = GraspOrientation(
                approach=NamedApproach.forward,
                jaw_yaw_radians=angular_radians(best_yaw, unit="deg"),
            )
            ready_proj = await arm.preview_pose(pour_pos, pour_ori)
            assert isinstance(ready_proj, PoseProjection) and ready_proj.outcome.kind == "projected"
            upright_joints = list(ready_proj.outcome.pose.joints)

            res_ready = await leased_arm.move_to_joints(upright_joints, max_joint_speed=1.5)
            print(f"1) Moved to upright pour-ready pose: outcome={res_ready.outcome}")

            up_state = await arm.state()
            q_up = list(up_state.tool.quaternion) if up_state.tool else [0.0, 0.0, 0.0, 1.0]

            test_tilt_joints = list(upright_joints)
            test_tilt_joints[4] = upright_joints[4] + pour_sign * math.radians(90.0)

            pour_task: asyncio.Task | None = None
            t_stop_sent = 0.0
            try:
                print(
                    f"2) Starting continuous slow wrist_roll pour toward {math.degrees(test_tilt_joints[4]):+.1f}° at 0.35 rad/s..."
                )
                pour_task = asyncio.create_task(
                    leased_arm.move_to_joints(test_tilt_joints, max_joint_speed=0.35)
                )
                await asyncio.sleep(1.2)
                mid_state = await arm.state()
                if mid_state.tool is not None:
                    # Find where a vector pointing World +Z (cup open top) in the upright gripper frame points now!
                    # Inverse rotate world (0,0,1) by q_up to get cup-top in local tool frame, then rotate by q_mid!
                    qx, qy, qz, qw = q_up
                    cup_top_local = quat_rotate([-qx, -qy, -qz, qw], (0.0, 0.0, 1.0))
                    cup_top_tilted = quat_rotate(list(mid_state.tool.quaternion), cup_top_local)
                    side_str = "LEFT (+Y)" if cup_top_tilted[1] > 0 else "RIGHT (-Y)"
                    print(
                        f"   => Cup open top tilted toward world ({cup_top_tilted[0]:+.2f}, {cup_top_tilted[1]:+.2f}, {cup_top_tilted[2]:+.2f}) -> POURS TO THE {side_str}!"
                    )
                print(
                    f"   Mid-pour wrist_roll = {math.degrees(mid_state.measured_joints[4]):+.1f}° (mode={mid_state.mode.value}) -> firing stop()!"
                )

                t_stop_sent = time.monotonic()
                stop_res = await arm.stop()
                pour_res = await pour_task
                held = await wait_until_holding(station, arm_name, timeout_s=2.0)
                t_holding = time.monotonic()
                stopped_state = await arm.state()
                print(
                    f"3) stop() result={stop_res.outcome}, interrupted pour outcome={pour_res.outcome}, "
                    f"settled to holding={held} in {(t_holding - t_stop_sent)*1000:.0f} ms "
                    f"at wrist_roll={math.degrees(stopped_state.measured_joints[4]):+.1f}°"
                )
            finally:
                # Guaranteed upright recovery with retry if settling/active race occurs
                recovered = False
                for attempt in range(1, 5):
                    await wait_until_holding(station, arm_name, timeout_s=1.5)
                    rec_res = await leased_arm.move_to_joints(
                        upright_joints, max_joint_speed=2.0
                    )
                    if rec_res.outcome in (
                        ResultOutcome.COMPLETED,
                        ResultOutcome.STOPPED_SHORT,
                    ):
                        t_upright = time.monotonic()
                        final_state = await arm.state()
                        print(
                            f"4) Upright recovery SUCCEEDED on attempt {attempt} "
                            f"({(t_upright - t_stop_sent)*1000:.0f} ms total from stop trigger) "
                            f"-> final wrist_roll={math.degrees(final_state.measured_joints[4]):+.1f}°"
                        )
                        recovered = True
                        break
                    print(
                        f"   Recovery attempt {attempt} returned {rec_res.outcome} ({rec_res.detail}); retrying..."
                    )
                    await arm.stop()
                    await asyncio.sleep(0.1)
                if not recovered:
                    raise RuntimeError("Failed to recover upright pose!")

            # Check 4: End-to-end HackathonRobotTools.pour_milk_until closed-loop test
            print("\n--- [Check 4] End-to-End HackathonRobotTools('pour_milk_until') Closed-Loop Test ---")
            from hebbian_rua import RobotToolCall
            from hackathon.skills import HackathonRobotTools
            from hackathon.vision import LiquidReading

            sim_fill = 0.35
            stop_bg = False

            async def _mock_pour_physics() -> None:
                nonlocal sim_fill
                while not stop_bg:
                    s = await arm.state()
                    tilt_deg = abs(math.degrees(s.measured_joints[4] - upright_joints[4]))
                    if tilt_deg > 10.0:
                        sim_fill = min(1.0, sim_fill + 0.012 * (tilt_deg - 10.0) * 0.04)
                    await asyncio.sleep(0.04)

            phys_task = asyncio.create_task(_mock_pour_physics())
            try:
                tools = HackathonRobotTools(
                    station,
                    lease,
                    arm_name,
                    reading_provider=lambda: LiquidReading(
                        timestamp=time.monotonic(),
                        raw_ratio=sim_fill,
                        filtered_ratio=sim_fill,
                        meniscus_y=300,
                        valid=True,
                        consecutive_invalid=0,
                        active_mode="sim_mock",
                        fps=30.0,
                    ),
                )
                call = RobotToolCall(
                    call_id="test-pour-1",
                    name="pour_milk_until",
                    arguments={"target_fill_ratio": 0.70, "already_holding_pitcher": False},
                )
                results = await tools.execute([call])
                print(f"Tool result: {results[0].text}")
                print(f"Tool payload: {results[0].data}")
                assert not results[0].is_error, f"Tool errored: {results[0].text}"
            finally:
                stop_bg = True
                await phys_task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--server",
        default=None,
        help="Connect to an existing station URL; if omitted, spawns a temporary local soft-gripper stand-in server.",
    )
    args = parser.parse_args()

    if args.server:
        asyncio.run(run_verification(args.server))
        return

    rua_bin = PROJECT_ROOT / ".venv" / "bin" / "rua"
    http_addr = "127.0.0.1:18792"
    media_addr = "127.0.0.1:18781"
    cmd = [
        str(rua_bin),
        "serve",
        "--profile",
        str(SOFT_GRIPPER_PROFILE),
        "--no-physics-stand-in",
        "--local-only-no-remote-cameras",
        "--http-address",
        http_addr,
        "--media-address",
        media_addr,
    ]
    print(f"Spawning temporary soft-gripper RUA station: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        time.sleep(1.5)
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            print(f"Station exited early:\n{out}", file=sys.stderr)
            sys.exit(1)
        asyncio.run(run_verification(f"http://{http_addr}"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
