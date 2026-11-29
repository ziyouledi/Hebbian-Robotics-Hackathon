"""Render still frames of the barista scene for visual review (no RUA station needed).

Writes hero shots plus the vision cameras (wrist_cam, side_level_cam) so visual tweaks can be
checked for side effects on sticker detection and the liquid-level analyzer:

    .venv/bin/python scripts/render_showcase.py --out traces/showcase/baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from hackathon.mujoco_sim import BaristaSimRuntime
from hackathon.vision import detect_color_sticker

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Arm poses (5 arm joints, radians) for the stills.
POSES = {
    "reach": [0.0, -0.55, 0.75, 0.0, 0.048],
    "scan_bag": [0.53, -0.475, 1.471, -0.996, -1.522],
}

# Free-camera hero shots: (lookat xyz, distance, azimuth deg, elevation deg)
HERO_CAMERAS = {
    "hero_front": ([0.27, -0.02, 0.07], 0.78, 200.0, -24.0),
    "hero_side": ([0.27, -0.02, 0.06], 0.70, 130.0, -18.0),
}


def _render(renderer: mujoco.Renderer, data: mujoco.MjData, camera) -> np.ndarray:
    renderer.update_scene(data, camera=camera)
    return cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="traces/showcase/latest")
    args = parser.parse_args()
    out = PROJECT_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    sim = BaristaSimRuntime(enable_vision_render=False)
    model, data = sim.model, sim.data
    hero = mujoco.Renderer(model, height=720, width=1280)
    vis = mujoco.Renderer(model, height=480, width=640)

    for pose_name, joints in POSES.items():
        data.qpos[:5] = joints
        data.qpos[5] = 0.6
        mujoco.mj_forward(model, data)
        for cam_name, (lookat, dist, az, el) in HERO_CAMERAS.items():
            cam = mujoco.MjvCamera()
            cam.lookat[:] = lookat
            cam.distance, cam.azimuth, cam.elevation = dist, az, el
            cv2.imwrite(str(out / f"{pose_name}_{cam_name}.jpg"), _render(hero, data, cam))
        cv2.imwrite(str(out / f"{pose_name}_overview_cam.jpg"), _render(hero, data, "overview_cam"))

    # Vision cameras: report what the detectors see so lighting changes can be compared.
    data.qpos[:5] = POSES["scan_bag"]
    mujoco.mj_forward(model, data)
    wrist = _render(vis, data, "wrist_cam")
    cv2.imwrite(str(out / "vision_wrist_cam.jpg"), wrist)
    for color in ("green", "magenta"):
        det = detect_color_sticker(wrist, color=color, min_area_px=15.0)
        print(f"wrist_cam {color}: {None if det is None else (round(det.cx, 1), round(det.cy, 1), round(det.area_px, 1))}")

    side = _render(vis, data, "side_level_cam")
    cv2.imwrite(str(out / "vision_side_level_cam.jpg"), side)
    reading = sim.analyzer.process_frame(side, fps=30.0)
    print(f"side_level_cam reading: {reading}")
    print(f"Wrote stills to {out}")


if __name__ == "__main__":
    main()
