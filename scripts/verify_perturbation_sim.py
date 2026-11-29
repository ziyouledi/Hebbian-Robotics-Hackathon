"""Judge-Perturbation Simulation Audit for Sticker + Wrist-Camera Visual Servoing.

Simulates a judge deliberately disturbing ALL THREE station zones before ordering:
  1) Physically SWAPS the Coffee and Tea white slotted boxes (~62mm swap!) + nudges them;
  2) Pushes the 70ml Grey Scoop + Riser off nominal by (+14mm, +22mm) (~26mm shift!);
  3) Slides the Clear Disposable Cup +16mm sideways inside the coaster zone!

Verifies that:
  - Wrist camera (`wrist_cam`) finds the swapped Coffee box via its neon-green sticker (and does NOT grab Tea!);
  - Side camera (`side_level_cam`) auto-recenters `CupROI` onto the displaced cup's neon-green base sticker;
  - Wrist camera centers on the displaced scoop's neon-green handle strip, straddles vertically,
    rotates `wrist_roll` by 90° with ZERO handle collisions (`scoop_collision_count == 0`),
    pours milk into the displaced cup to ~70%, and returns the scoop cleanly!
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
from hebbian_rua.simulator import PlantConnection, PlantDisconnected

from hackathon.mujoco_sim import ALL_JOINT_NAMES, SOFT_GRIPPER_PROFILE, BaristaSimRuntime
from hackathon.skills import DEFAULT_LAYOUT_PATH, HackathonRobotTools

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class PerturbSimAdapter:
    def __init__(self, sim: BaristaSimRuntime) -> None:
        self.sim = sim
        self.analyzer = sim.analyzer

    def latest(self):
        return self.sim.latest_reading()

    def request_wrist_frame(self):
        return self.sim.request_wrist_frame()

    def set_target_overlay(self, target_ratio: float | None) -> None:
        with self.sim._lock:
            self.sim._target_overlay = target_ratio

    def request_reference_capture(
        self, *, baseline_ratio: float = 0.50, timeout_s: float = 1.0
    ) -> bool:
        with self.sim._lock:
            frame = None if self.sim._latest_bgr is None else self.sim._latest_bgr.copy()
        if frame is not None:
            self.sim.analyzer.set_reference_frame(frame, baseline_ratio=baseline_ratio)
            return True
        return False


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


async def run_perturbation_audit(
    server_url: str, sim: BaristaSimRuntime, adapter: PerturbSimAdapter
) -> None:
    out_dir = PROJECT_ROOT / "traces" / "sim_snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)

    async with StationClient(server_url) as station:
        await station.connect()
        arm_name = await station.resolve_arm_name(None)
        arm = station.arm(arm_name)

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if (await arm.state()).mode.value != "unavailable":
                break
            await asyncio.sleep(0.1)

        # Wait 0.3s so side_level_cam renders the perturbed cup base sticker and auto-recenters CupROI!
        await asyncio.sleep(0.35)
        roi_now = sim.analyzer.roi
        print(
            f"[Judge Perturbation Applied]\n"
            f"  - Swapped Coffee & Tea boxes! Coffee bag now at {(sim.data.xpos[sim.coffee_body_id]*1000).round(1)} mm\n"
            f"  - Shifted 70ml Scoop (+14, +22)mm! Scoop now at {(sim.data.xpos[sim.scoop_body_id]*1000).round(1)} mm\n"
            f"  - Shifted Clear Cup +16mm cross-ray! Cup now at {(sim.data.xpos[sim.cup_body_id]*1000).round(1)} mm\n"
            f"  - Side-cam auto-recentered CupROI: x=[{roi_now.x_left}, {roi_now.x_right}] (nominal [225, 415])"
        )
        assert roi_now.x_left > 270, f"Expected CupROI to auto-shift right >45px, got {roi_now}"

        async with station.holding_lease("perturbation_audit", required_cameras=[]) as lease:
            if (await arm.state()).mode != ArmMode.holding:
                await arm.enable()

            tools = HackathonRobotTools(
                station,
                lease,
                arm_name,
                liquid_monitor=adapter,  # type: ignore[arg-type]
                reading_provider=adapter.latest,
                wrist_frame_provider=adapter.request_wrist_frame,
                layout_path=DEFAULT_LAYOUT_PATH,
            )

            print("\n[Step 1] Ordering COFFEE after Coffee & Tea boxes were SWAPPED...")
            res_steep = await tools.execute(
                [
                    RobotToolCall(
                        call_id="pert-steep",
                        name="steep_tea_bag",
                        arguments={"beverage": "coffee", "dips": 2},
                    )
                ]
            )
            # Save the wrist camera frame captured during visual servoing!
            if sim._latest_wrist_bgr is not None:
                cv2.imwrite(str(out_dir / "5_wrist_cam_bag_servo.jpg"), sim._latest_wrist_bgr)

            print(
                f"  -> {res_steep[0].text} | coffee_strength={sim.coffee_brew_strength:.2f}, "
                f"tea_strength={sim.tea_brew_strength:.2f} | cup_wall_hits_after_steep={sim.cup_wall_hit_count}"
            )
            assert not res_steep[0].is_error, res_steep[0].text
            assert sim.coffee_brew_strength > 0.40, "Failed to find & steep the swapped COFFEE bag!"
            assert sim.tea_brew_strength == 0.0, "Grabbed the wrong (TEA) bag instead of COFFEE!"

            print("\n[Step 2] Picking displaced 70ml scoop (Vertical Align -> 90° Roll -> Clamp) & pouring into displaced cup...")
            res_pour = await tools.execute(
                [
                    RobotToolCall(
                        call_id="pert-pour",
                        name="pour_milk_until",
                        arguments={"target_fill_ratio": 0.70},
                    )
                ]
            )
            if sim._latest_wrist_bgr is not None:
                cv2.imwrite(str(out_dir / "6_wrist_cam_scoop_servo.jpg"), sim._latest_wrist_bgr)
            if sim._latest_bgr is not None:
                vis = sim.analyzer.annotate_frame(
                    sim._latest_bgr, sim.latest_reading(), target_ratio=0.70
                )
                cv2.imwrite(str(out_dir / "7_perturbed_cup_pour_hud.jpg"), vis)

            print(f"  -> {res_pour[0].text}")
            print(
                f"  -> True cup fill={sim.true_fill_ratio*100:.1f}% | "
                f"Scoop STL collisions={sim.scoop_collision_count} "
                f"(min clearance={sim.min_scoop_approach_clearance_mm:+.2f} mm) | "
                f"Cup wall hits={sim.cup_wall_hit_count}"
            )
            assert not res_pour[0].is_error, res_pour[0].text
            assert sim.scoop_collision_count == 0, f"Collided with scoop {sim.scoop_collision_count} times!"
            assert sim.cup_wall_hit_count == 0, f"Hit cup wall {sim.cup_wall_hit_count} times!"
            assert 0.62 <= sim.true_fill_ratio <= 0.76, f"Unexpected true fill {sim.true_fill_ratio:.3f}"

            print("\nJUDGE-PERTURBATION VISUAL SERVOING AUDIT PASSED 100%!")


def main() -> None:
    work_dir = Path(tempfile.mkdtemp(dir="/tmp", prefix="rua_pert_"))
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

    sim = BaristaSimRuntime(enable_vision_render=True)
    # Apply judge perturbations BEFORE starting!
    sim.perturb_props(
        scoop_dxy_mm=(14.0, 22.0),
        cup_cross_mm=16.0,
        swap_bags=True,
    )
    adapter = PerturbSimAdapter(sim)
    stop_ev = threading.Event()
    err_box: list[BaseException] = []

    def _runner() -> None:
        try:
            time.sleep(1.0)
            asyncio.run(run_perturbation_audit(f"http://{http_addr}", sim, adapter))
        except BaseException as exc:
            err_box.append(exc)
        finally:
            stop_ev.set()

    try:
        threading.Thread(target=_runner, daemon=True).start()
        sim.run_plant_loop(work_dir, "arm", stop_event=stop_ev)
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
