"""Hand-guiding pose recorder for Sunday morning on-site calibration.

Disables arm torque (support the arm by hand first!) and records exact `joints_rad`
and `tool.position` (in mm) into `configs/station_layout.json` whenever Enter is pressed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path

from hebbian_rua import StationClient

DEFAULT_LAYOUT = Path(__file__).resolve().parent.parent / "configs" / "station_layout.json"


async def teach_loop(server: str | None, layout_path: Path, disable_torque: bool) -> None:
    layout = json.loads(layout_path.read_text()) if layout_path.is_file() else {"waypoints_mm": {}}
    wps = layout.setdefault("waypoints_mm", {})

    async with StationClient(server) as station:
        await station.connect()
        arm_name = await station.resolve_arm_name(None)
        arm = station.arm(arm_name)

        if disable_torque:
            input(f"Hold '{arm_name}' with your hand, then press Enter to disable torque...")
            await arm.disable()
            print("Torque is OFF. Move the gripper to each target pose.")

        for key in ("pitcher_handle_grasp", "pour_ready_pose", "cup_center", "tea_bag_tab"):
            ans = input(f"\nPosition arm at [{key}] and press Enter to record (or 's' to skip): ").strip().lower()
            if ans == "s":
                continue
            st = await arm.state()
            joints = [round(float(j), 5) for j in st.measured_joints]
            pos_mm = (
                [round(float(c) * 1000.0, 1) for c in st.tool.position]
                if st.tool is not None
                else [0.0, 0.0, 0.0]
            )
            entry = wps.setdefault(key, {})
            entry["x_mm"], entry["y_mm"], entry["z_mm"] = pos_mm
            entry["joints_rad"] = joints
            print(
                f"Recorded {key}: pos_mm={pos_mm}, wrist_roll={math.degrees(joints[4]):+.1f}°, joints_rad={joints}"
            )

    layout_path.write_text(json.dumps(layout, indent=2) + "\n")
    print(f"\nSaved taught poses to {layout_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default=None, help="Station URL override.")
    parser.add_argument("--layout", type=Path, default=DEFAULT_LAYOUT)
    parser.add_argument(
        "--keep-torque",
        action="store_true",
        help="Read poses without disabling torque (e.g. after jogging in Browser Viewer).",
    )
    args = parser.parse_args()
    asyncio.run(teach_loop(args.server, args.layout, disable_torque=not args.keep_torque))


if __name__ == "__main__":
    main()
