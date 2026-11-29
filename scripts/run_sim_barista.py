"""One-command launcher for the full MuJoCo 4.0 Barista Physics Simulator + RUA Station.

Modes:
  1) Self-test end-to-end physical Kopi/Teh run (grasps folded coffee bag -> dips -> grasps 70ml grey scoop -> closed-loop vision pour):
       python scripts/run_sim_barista.py --self-test
  2) Interactive 3D MuJoCo GUI + Live Web HUD (run with `.venv/bin/mjpython` on macOS for 3D window!):
       .venv/bin/mjpython scripts/run_sim_barista.py --viewer --hud-port 8080
"""

from __future__ import annotations

import argparse
import asyncio
from http.server import ThreadingHTTPServer
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import mujoco

from hebbian_rua import RobotToolCall, StationClient
from hebbian_rua.client.contract.station_api import ArmMode

from hackathon.hud_server import BaristaHUDApp, make_handler
from hackathon.mujoco_sim import ALL_JOINT_NAMES, SOFT_GRIPPER_PROFILE, BaristaSimRuntime
from hackathon.skills import DEFAULT_LAYOUT_PATH, HackathonRobotTools

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class SimMonitorAdapter:
    """Exposes BaristaSimRuntime's rendered side-camera stream with the LiquidLevelMonitor interface."""

    def __init__(self, sim: BaristaSimRuntime) -> None:
        self.sim = sim
        self.analyzer = sim.analyzer

    def latest(self):
        return self.sim.latest_reading()

    def set_target_overlay(self, target_ratio: float | None) -> None:
        with self.sim._lock:
            self.sim._target_overlay = target_ratio

    def request_reference_capture(
        self, *, baseline_ratio: float = 0.35, timeout_s: float = 1.0
    ) -> bool:
        with self.sim._lock:
            frame = None if self.sim._latest_bgr is None else self.sim._latest_bgr.copy()
        if frame is not None:
            self.sim.analyzer.set_reference_frame(frame, baseline_ratio=baseline_ratio)
            return True
        return False

    def request_wrist_frame(self):
        return self.sim.request_wrist_frame()

    def latest_annotated_jpeg(self, quality: int = 82) -> bytes | None:
        with self.sim._lock:
            frame = None if self.sim._latest_bgr is None else self.sim._latest_bgr.copy()
            reading = self.sim._latest_reading
            target = self.sim._target_overlay
        if frame is None:
            return None
        vis = self.sim.analyzer.annotate_frame(frame, reading, target_ratio=target)
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return bytes(buf) if ok else None


async def run_self_test(
    server_url: str, sim: BaristaSimRuntime, adapter: SimMonitorAdapter
) -> None:
    out_dir = PROJECT_ROOT / "traces" / "sim_snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)

    async with StationClient(server_url) as station:
        await station.connect()
        arm_name = await station.resolve_arm_name(None)
        arm = station.arm(arm_name)

        # Wait until plant socket handshake completes so controller is no longer unavailable
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            st = await arm.state()
            if st.mode.value != "unavailable":
                break
            await asyncio.sleep(0.1)

        async with station.holding_lease("mujoco_barista_self_test", required_cameras=[]) as lease:
            if (await arm.state()).mode != ArmMode.holding:
                en = await arm.enable()
                if not en.completed:
                    raise RuntimeError(f"Enable failed: {en.outcome} {en.detail}")

            # Unfold cleanly from folded rest pose first
            await lease.arm(arm_name).move_to_joints(
                [0.0, -0.55, 0.75, 0.0, 0.048], max_joint_speed=1.4
            )
            await asyncio.sleep(0.2)

            tools = HackathonRobotTools(
                station,
                lease,
                arm_name,
                liquid_monitor=adapter,  # type: ignore[arg-type]
                reading_provider=adapter.latest,
                wrist_frame_provider=adapter.request_wrist_frame,
                layout_path=DEFAULT_LAYOUT_PATH,
            )

            print("\n[Step 1/2] Physically picking folded COFFEE bag from Slot 2 and steeping 2 dips...")
            coffee_pos_before = sim.data.xpos[sim.coffee_body_id].copy()
            res_steep = await tools.execute(
                [
                    RobotToolCall(
                        call_id="sim-steep-1",
                        name="steep_tea_bag",
                        arguments={"beverage": "coffee", "dips": 2},
                    )
                ]
            )
            print(
                f"  -> {res_steep[0].text} | brewed coffee strength={sim.coffee_brew_strength:.2f} "
                f"(initial bag pos={coffee_pos_before.round(3)})"
            )
            assert not res_steep[0].is_error, res_steep[0].text
            jpg1 = adapter.latest_annotated_jpeg()
            if jpg1:
                (out_dir / "1_after_coffee_steep.jpg").write_bytes(jpg1)
            # The skill can report 'completed' even if the bag was never grasped; check the physics.
            assert sim.coffee_brew_strength >= 0.5, (
                f"Coffee bag was not steeped (strength={sim.coffee_brew_strength:.2f}); "
                "the gripper likely missed the bag."
            )

            print(
                f"\n[Step 2/2] Physically picking 70ml grey flat-handle scoop (currently at {sim.data.xpos[sim.scoop_body_id].round(3)}) & closed-loop pouring to 70%..."
            )
            res_pour = await tools.execute(
                [
                    RobotToolCall(
                        call_id="sim-pour-1",
                        name="pour_milk_until",
                        arguments={"target_fill_ratio": 0.70},
                    )
                ]
            )
            print(f"  -> {res_pour[0].text}")
            print(
                f"  -> True simulated cup fill={sim.true_fill_ratio*100:.1f}%, "
                f"Vision measured={((adapter.latest().filtered_ratio or 0.0)*100):.1f}%"
            )
            print(
                f"  -> Scoop STL collision count={sim.scoop_collision_count} "
                f"(min open-jaw clearance={sim.min_scoop_approach_clearance_mm:+.2f} mm), "
                f"Cup wall hits={sim.cup_wall_hit_count}"
            )
            assert not res_pour[0].is_error, res_pour[0].text
            assert sim.scoop_collision_count == 0, (
                f"Gripper STL collided with scoop {sim.scoop_collision_count} times "
                f"(min clearance {sim.min_scoop_approach_clearance_mm:+.2f} mm)!"
            )
            assert sim.cup_wall_hit_count == 0, "Hit cup wall!"
            assert 0.60 <= sim.true_fill_ratio <= 0.80, (
                f"True cup fill {sim.true_fill_ratio*100:.1f}% is outside 60-80% for a 70% target"
            )
            print("SELF-TEST PASSED: coffee steeped, pour within 60-80%, zero collisions.")
            jpg2 = adapter.latest_annotated_jpeg()
            if jpg2:
                (out_dir / "2_after_milk_pour.jpg").write_bytes(jpg2)
            print(f"Saved rendered side-camera verification snapshots to {out_dir}")


def run_plant_with_optional_viewer(
    sim: BaristaSimRuntime,
    socket_dir: Path,
    stop_event: threading.Event,
    use_viewer: bool,
) -> None:
    if not use_viewer:
        sim.run_plant_loop(socket_dir, "arm", stop_event=stop_event)
        return

    import mujoco.viewer

    renderer = mujoco.Renderer(sim.model, height=480, width=640)
    last_render_t = 0.0
    from hebbian_rua.simulator import PlantConnection, PlantDisconnected

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        with PlantConnection.connect(socket_dir, "arm", timeout_seconds=30.0) as conn:
            conn.send_hello(ALL_JOINT_NAMES, sim.current_sim_state())
            try:
                while viewer.is_running() and not stop_event.is_set():
                    step = conn.read_step()
                    sim.apply_step_ctrl(step)
                    n_sub = max(1, int(round(step.seconds / sim.model.opt.timestep)))
                    for _ in range(n_sub):
                        mujoco.mj_step(sim.model, sim.data)
                        sim.update_grasp_attachment(step.gripper_angle)
                    sim.update_fluid_visuals(step.seconds)

                    now = time.monotonic()
                    if sim._wrist_req_event.is_set():
                        sim._wrist_req_event.clear()
                        renderer.update_scene(sim.data, camera="wrist_cam")
                        w_bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                        with sim._lock:
                            sim._latest_wrist_bgr = w_bgr
                        sim._wrist_done_event.set()

                    if (now - last_render_t) >= 0.033:
                        renderer.update_scene(sim.data, camera="side_level_cam")
                        rgb = renderer.render()
                        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        reading = sim.analyzer.process_frame(bgr, fps=30.0)
                        with sim._lock:
                            sim._latest_bgr = bgr
                            sim._latest_reading = reading
                        viewer.sync()
                        last_render_t = now

                    conn.send_state(sim.current_sim_state())
            except PlantDisconnected:
                pass
            finally:
                renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run automated Kopi steep + 70%% pour physics test.")
    parser.add_argument("--viewer", action="store_true", help="Open interactive 3D MuJoCo window (use mjpython on macOS).")
    parser.add_argument("--hud-port", type=int, default=None, help="Serve live Web Ordering + Side-Camera HUD on this port.")
    parser.add_argument("--http-address", default="127.0.0.1:8792")
    parser.add_argument("--media-address", default="127.0.0.1:8781")
    args = parser.parse_args()

    work_dir = Path(tempfile.mkdtemp(dir="/tmp", prefix="rua_"))
    rua_bin = PROJECT_ROOT / ".venv" / "bin" / "rua"
    cmd = [
        str(rua_bin),
        "serve",
        "--profile",
        str(SOFT_GRIPPER_PROFILE),
        "--work-directory",
        str(work_dir),
        "--local-only-no-remote-cameras",
        "--http-address",
        args.http_address,
        "--media-address",
        args.media_address,
    ]
    print(f"Starting RUA station: {' '.join(cmd)}")
    station_proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )

    sim = BaristaSimRuntime(enable_vision_render=True)
    adapter = SimMonitorAdapter(sim)
    stop_event = threading.Event()
    httpd: ThreadingHTTPServer | None = None

    try:
        if args.hud_port is not None:
            hud_app = BaristaHUDApp(
                adapter,  # type: ignore[arg-type]
                station_url=f"http://{args.http_address}",
                model="gemini-2.5-flash",
                default_direct=True,
            )
            httpd = ThreadingHTTPServer(("127.0.0.1", args.hud_port), make_handler(hud_app))
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            print(f"Live Barista Web HUD running at http://127.0.0.1:{args.hud_port}")

        if args.self_test:
            test_error: list[BaseException] = []

            def _test_runner() -> None:
                try:
                    time.sleep(1.0)
                    asyncio.run(run_self_test(f"http://{args.http_address}", sim, adapter))
                except BaseException as exc:
                    test_error.append(exc)
                    stop_event.set()
                finally:
                    if not args.viewer:
                        stop_event.set()
                    else:
                        print("\n[3D Viewer] Self-test finished! Close the MuJoCo window when done inspecting.")

            threading.Thread(target=_test_runner, daemon=True).start()
            # Keep MuJoCo OpenGL CGL renderer on the macOS main thread!
            run_plant_with_optional_viewer(sim, work_dir, stop_event, args.viewer)
            if sim._latest_overview_bgr is not None:
                cv2.imwrite(
                    str(PROJECT_ROOT / "traces" / "sim_snapshots" / "3_overview_layout.jpg"),
                    sim._latest_overview_bgr,
                )
            if station_proc.poll() is not None and station_proc.stdout is not None:
                print("Station output:\n" + station_proc.stdout.read())
            if test_error:
                raise test_error[0]
        else:
            print(
                f"Barista MuJoCo simulator ready! Station URL: http://{args.http_address}\n"
                "You can now place orders via the Web HUD or run:\n"
                f"  .venv/bin/python -m hackathon.agent --server http://{args.http_address} 'Make a Kopi C Regular'"
            )
            run_plant_with_optional_viewer(sim, work_dir, stop_event, args.viewer)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        if httpd is not None:
            httpd.shutdown()
        station_proc.terminate()
        try:
            station_proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            station_proc.kill()


if __name__ == "__main__":
    main()
