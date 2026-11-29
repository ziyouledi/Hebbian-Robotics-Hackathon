"""Minimal Gemini + RUA agent loop using HackathonRobotTools."""

import argparse
import asyncio
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict, cast

from dotenv import load_dotenv
from google import genai
from google.genai.interactions import Interaction, ModelParam, StepParam

from hebbian_rua import StationClient, filter_sequence_actions
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.llm.gemini import GeminiInteractionRobotTools

from hackathon.skills import DEFAULT_LAYOUT_PATH, HackathonRobotTools
from hackathon.vision import CupROI, LiquidAnalyzer, LiquidLevelMonitor


class Continuation(TypedDict, total=False):
    previous_interaction_id: str


def build_liquid_monitor_from_layout(
    camera_source: int | str, layout_path: Path = DEFAULT_LAYOUT_PATH
) -> LiquidLevelMonitor:
    if isinstance(camera_source, str) and camera_source.startswith("livekit:"):
        # Reading arrives as data packets in the station's LiveKit room (see remote_level.py).
        from hackathon.remote_level import LiveKitLevelMonitor

        return LiveKitLevelMonitor(camera_source.split(":", 1)[1])  # type: ignore[return-value]
    if isinstance(camera_source, str) and camera_source.startswith(("http://", "https://")):
        # The side camera is on another machine running scripts/milk_level_live.py (see remote_level.py).
        from hackathon.remote_level import RemoteLevelMonitor

        return RemoteLevelMonitor(camera_source)  # type: ignore[return-value]
    layout = json.loads(layout_path.read_text()) if layout_path.is_file() else {}
    roi_cfg = layout.get("cup_roi", {})
    roi = CupROI(
        x_left=int(roi_cfg.get("x_left", 480)),
        y_rim=int(roi_cfg.get("y_rim", 180)),
        x_right=int(roi_cfg.get("x_right", 800)),
        y_bottom=int(roi_cfg.get("y_bottom", 620)),
        center_width_ratio=float(roi_cfg.get("center_width_ratio", 0.50)),
    )
    baseline = float(
        layout.get("pour_control", {}).get("default_tea_baseline_ratio", 0.35)
    )
    # "reference" rather than "auto": with the planned blue backdrop, auto resolves to blue_bg,
    # whose "not saturated blue" test also fires on the clear falling stream (it blurs the blue
    # behind it). On the 11-28 hand-pour video blue_bg overshot 23-55% mid-pour vs 2-14% for
    # reference. Override with layout["cup_roi"]["mode"] if on-site footage says otherwise.
    mode = roi_cfg.get("mode", "reference")
    analyzer = LiquidAnalyzer(roi, mode=mode, initial_baseline_ratio=baseline)
    return LiquidLevelMonitor(camera_source, analyzer)


async def run_agent(
    task: str,
    model: str,
    cameras: list[str],
    arm: str | None = None,
    server: str | None = None,
    max_turns: int = 20,
    liquid_monitor: LiquidLevelMonitor | None = None,
    layout_path: Path = DEFAULT_LAYOUT_PATH,
) -> str | None:
    async with StationClient(server) as station:
        arm_name = await station.resolve_arm_name(arm)
        arm_client = station.arm(arm_name)

        async with station.holding_lease(task, required_cameras=cameras) as lease:
            if (await arm_client.state()).mode != ArmMode.holding:
                enabled = await arm_client.enable()
                if not enabled.completed:
                    raise RuntimeError(f"Could not enable arm {arm_name}: {enabled}")

            robot = HackathonRobotTools(
                station,
                lease,
                arm_name,
                cameras,
                liquid_monitor=liquid_monitor,
                layout_path=layout_path,
            ).map_tools(filter_sequence_actions(lambda action: action != "joints"))
            gemini_tools = GeminiInteractionRobotTools(robot)
            instructions = (
                "You are an AI Barista controlling an SO-101 robot arm via RUA tools. "
                "World frame: +X forward, +Y left (facing +X), +Z up; units are mm and degrees. "
                "Workflow for making a drink: "
                "1) Call steep_tea_bag(beverage='coffee' for Kopi/coffee orders or 'tea' for Teh/tea orders, dips=2..5); "
                "2) Call pour_milk_until(target_fill_ratio=0.55 for Light, 0.70 for Regular, 0.85 for Extra Creamy, or custom [0.45, 0.88]); "
                "3) Once pouring succeeds, call finish alone with a concise summary. "
                f"Robot context: {json.dumps(await robot.context())}"
            )

            pending_input: list[StepParam] = [
                {"type": "user_input", "content": [{"type": "text", "text": task}]}
            ]
            continuation: Continuation = {}
            revisions: Mapping[str, int] | None = None

            async with genai.Client().aio as client:
                for turn_idx in range(1, max_turns + 1):
                    obs = await gemini_tools.observe(wait_for_recovery=True)
                    pending_input.append(obs.message)
                    revisions = obs.revisions

                    response = await client.interactions.create(
                        model=cast(ModelParam, model),
                        stream=False,
                        system_instruction=instructions,
                        tools=gemini_tools.tools,
                        store=True,
                        input=pending_input,
                        **continuation,
                    )
                    if not isinstance(response, Interaction) or not response.id:
                        raise RuntimeError("Expected a stored Gemini Interaction response")

                    turn = await gemini_tools.execute(
                        response, expected_revisions=revisions
                    )
                    continuation = {"previous_interaction_id": response.id}
                    pending_input = turn.messages

                    print(f"[Turn {turn_idx}] executed {len(turn.results)} tool call(s)")
                    if robot.finish_reason is not None:
                        print(f"Finished: {robot.finish_reason}")
                        return robot.finish_reason
                    if turn.should_stop or not turn.results:
                        msg = response.output_text or "Stopped."
                        print(msg)
                        return msg
    return None


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run the Hebbian x Gemini RUA Barista agent.")
    parser.add_argument("task", help="Order or task prompt for the barista robot.")
    parser.add_argument(
        "--model",
        default=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        help="Gemini model ID (defaults to GEMINI_MODEL env var or gemini-2.5-flash).",
    )
    parser.add_argument(
        "--camera",
        action="append",
        default=[],
        help="Optional RUA station camera name (for scene overview only; NOT used for 30FPS level tracking).",
    )
    parser.add_argument(
        "--level-camera",
        default=None,
        help="Side-view level camera: macOS camera name (preferred; indices shift on replug) or OpenCV index.",
    )
    parser.add_argument("--arm", default=None, help="Arm name (defaults to sole arm).")
    parser.add_argument("--server", default=None, help="Station URL override.")
    parser.add_argument("--max-turns", type=int, default=20, help="Max agent turns.")
    args = parser.parse_args()

    monitor: LiquidLevelMonitor | None = None
    if args.level_camera is not None:
        monitor = build_liquid_monitor_from_layout(args.level_camera)
        monitor.start()

    try:
        asyncio.run(
            run_agent(
                task=args.task,
                model=args.model,
                cameras=args.camera,
                arm=args.arm,
                server=args.server,
                max_turns=args.max_turns,
                liquid_monitor=monitor,
            )
        )
    finally:
        if monitor is not None:
            monitor.stop()


if __name__ == "__main__":
    main()
