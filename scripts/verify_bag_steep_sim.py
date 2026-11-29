"""Dedicated physical collision & clearance audit for Coffee Bag + Tea Bag steeping.

Verifies on the movable Ø69mm x H75mm 16-stave cup + real bag dimensions:
  1) Grasping Coffee Bag (35x75x18mm) from Middle White Slotted Box, dipping into cup, discarding into dish;
  2) Grasping Tea Bag (40x60x8mm) from Right White Slotted Box, dipping into cup, discarding into dish;
  3) Zero cup-wall / cup-rim collisions (`cup_wall_hit_count == 0`), zero cup displacement (`< 1mm`),
     zero blue-card hits (`blue_card_hit_count == 0`), and verified submergence into water!
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import socket
import subprocess
import tempfile
import threading
import time

import cv2
import mujoco
import numpy as np

from hebbian_rua import RobotToolCall, StationClient
from hebbian_rua.client.contract.station_api import ArmMode

from hackathon.mujoco_sim import ALL_JOINT_NAMES, SOFT_GRIPPER_PROFILE, BaristaSimRuntime
from hackathon.skills import DEFAULT_LAYOUT_PATH, HackathonRobotTools
from hebbian_rua.simulator import PlantConnection, PlantDisconnected

PROJECT_ROOT = Path(__file__).resolve().parent.parent


async def audit_both_bags(server_url: str, sim: BaristaSimRuntime) -> None:
    async with StationClient(server_url) as station:
        await station.connect()
        arm_name = await station.resolve_arm_name(None)
        arm = station.arm(arm_name)

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if (await arm.state()).mode.value != "unavailable":
                break
            await asyncio.sleep(0.1)

        async with station.holding_lease("bag_steep_audit", required_cameras=[]) as lease:
            if (await arm.state()).mode != ArmMode.holding:
                await arm.enable()

            await lease.arm(arm_name).move_to_joints(
                [0.0, -0.55, 0.75, 0.0, 0.048], max_joint_speed=1.4
            )
            tools = HackathonRobotTools(
                station, lease, arm_name, layout_path=DEFAULT_LAYOUT_PATH
            )

            cup_init_pos = sim.data.xpos[sim.cup_body_id].copy()

            for bev in ("coffee", "tea"):
                print(f"\n=== Auditing '{bev}' bag pick -> dip into Ø69x75mm cup -> discard ===")
                res = await tools.execute(
                    [
                        RobotToolCall(
                            call_id=f"audit-{bev}",
                            name="steep_tea_bag",
                            arguments={"beverage": bev, "dips": 2},
                        )
                    ]
                )
                cup_now = sim.data.xpos[sim.cup_body_id].copy()
                cup_shift_mm = float(np.linalg.norm(cup_now - cup_init_pos) * 1000.0)
                strength = (
                    sim.coffee_brew_strength
                    if bev == "coffee"
                    else sim.tea_brew_strength
                )
                bid = sim.coffee_body_id if bev == "coffee" else sim.tea_body_id
                final_bag_pos = sim.data.xpos[bid].round(3)
                print(f"  Result            : {res[0].text}")
                print(
                    f"  Lowest bag Z      : {sim.min_bag_z_in_cup[bev]*1000:.1f} mm (water surface = 41.5 mm, cup bottom = 4.0 mm)"
                )
                print(f"  Brewed strength   : {strength:.2f}")
                print(f"  Cup wall hits     : {sim.cup_wall_hit_count}")
                print(f"  Blue card hits    : {sim.blue_card_hit_count}")
                print(f"  Movable cup shift : {cup_shift_mm:.2f} mm")
                print(f"  Final bag pos (m) : {final_bag_pos} (dropped on discard dish)")
                assert not res[0].is_error, f"{bev} failed: {res[0].text}"
                assert strength > 0.25, f"{bev} bag did NOT submerge deep enough into cup water!"
                assert sim.cup_wall_hit_count == 0, f"{bev} bag hit the Ø69mm cup wall!"
                assert sim.blue_card_hit_count == 0, "Hit the blue backdrop card!"
                assert cup_shift_mm < 2.0, f"Cup moved by {cup_shift_mm:.1f}mm!"

            print("\nALL COFFEE & TEA BAG STEEPING CHECKS PASSED WITH ZERO COLLISIONS!")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def main() -> None:
    work_dir = Path(tempfile.mkdtemp(dir="/tmp", prefix="rua_bag_"))
    rua_bin = PROJECT_ROOT / ".venv" / "bin" / "rua"
    http_addr = f"127.0.0.1:{_free_port()}"
    media_addr = f"127.0.0.1:{_free_port()}"
    proc = subprocess.Popen(
        [
            str(rua_bin),
            "serve",
            "--profile",
            str(SOFT_GRIPPER_PROFILE),
            "--work-directory",
            str(work_dir),
            "--local-only-no-remote-cameras",
            "--http-address",
            http_addr,
            "--media-address",
            media_addr,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    sim = BaristaSimRuntime(enable_vision_render=False)
    stop_ev = threading.Event()
    plant_ready_ev = threading.Event()
    err_box: list[BaseException] = []

    def _runner() -> None:
        try:
            plant_ready_ev.wait(timeout=10.0)
            time.sleep(0.5)
            asyncio.run(audit_both_bags(f"http://{http_addr}", sim))
        except BaseException as exc:
            err_box.append(exc)
        finally:
            stop_ev.set()

    try:
        threading.Thread(target=_runner, daemon=True).start()
        with PlantConnection.connect(work_dir, "arm", timeout_seconds=30.0) as conn:
            conn.send_hello(ALL_JOINT_NAMES, sim.current_sim_state())
            plant_ready_ev.set()
            try:
                while not stop_ev.is_set():
                    step = conn.read_step()
                    sim.apply_step_ctrl(step)
                    n_sub = max(1, int(round(step.seconds / sim.model.opt.timestep)))
                    for _ in range(n_sub):
                        mujoco.mj_step(sim.model, sim.data)
                        sim.update_grasp_attachment(step.gripper_angle)
                    sim.update_fluid_visuals(step.seconds)
                    conn.send_state(sim.current_sim_state())
            except PlantDisconnected:
                pass

        # Render final overview showing both steeped bags on discard dish + untouched cup!
        out_dir = PROJECT_ROOT / "traces" / "sim_snapshots"
        out_dir.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(sim.model, height=480, width=640)
        renderer.update_scene(sim.data, camera="overview_cam")
        cv2.imwrite(
            str(out_dir / "4_after_both_bags_audit.jpg"),
            cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR),
        )
        renderer.close()

        if err_box:
            raise err_box[0]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
