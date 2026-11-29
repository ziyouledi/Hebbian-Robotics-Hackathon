"""Record a GROUND-TRUTH grasp pose: the user hand-places the gripper where it should close; this script measures it.

Read-only: it never moves the arm. It saves to motions/truth/<name>/:
  state.json   full raw state (measured joints, tool pose, gripper opening)
  wrist.jpg    wrist camera frame
  overview.jpg overview (LiveKit `overview-2`) frame, annotated
  truth.json   summary: measured tool pose, orange marker px -> XY (homography), green strip px -> XY,
               offset (ideal tool XY - strip XY) in the radial frame, and marker-vs-encoder XY error

  set -a; source .livekit.env; set +a
  uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
      python -I scripts/capture_truth.py NAME [--homography motions/ovcal/homography_z105_yaw92_orange.json]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from livekit import api, rtc

ROOT = Path(__file__).resolve().parents[1]
RUA = Path.home() / "tools/rua-0.1.11"
ROOM, WHO = "station-d57093ff42f6", "overview-2"
PAN_AXIS = (38.8, 0.0)
ORANGE = ((5, 120, 150), (30, 255, 255))
GREEN = ((40, 60, 60), (86, 255, 255))


def H(*a: str) -> dict:
    print("$ hebbian-rua " + " ".join(a), flush=True)
    p = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", *a], cwd=RUA,
                       capture_output=True, text=True, check=True)
    return json.loads(p.stdout)


def blob(im, lo, hi, roi=None, min_area=60):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(lo), np.array(hi))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    c = [i for i in range(1, n) if st[i, 4] >= min_area
         and (roi is None or (roi[0] < cen[i][0] < roi[1] and roi[2] < cen[i][1] < roi[3]))]
    if not c:
        return None
    i = max(c, key=lambda k: st[k, 4])
    return {"u": float(cen[i][0]), "v": float(cen[i][1]), "area": int(st[i, 4]), "bbox": [int(x) for x in st[i, :4]]}


async def overview_frame() -> np.ndarray:
    tok = (api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
           .with_identity(f"cc-truth-{int(time.time())}")
           .with_grants(api.VideoGrants(room_join=True, room=ROOM, can_publish=False, can_subscribe=True)).to_jwt())
    room, frames, done = rtc.Room(), [], asyncio.Event()

    @room.on("track_subscribed")
    def on_track(track, pub, part):
        if part.identity != WHO or track.kind != rtc.TrackKind.KIND_VIDEO:
            return

        async def pump():
            async for ev in rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA):
                f = ev.frame
                frames.append(cv2.cvtColor(np.frombuffer(f.data, np.uint8).reshape(f.height, f.width, 4),
                                           cv2.COLOR_RGBA2BGR))
                if len(frames) >= 10:
                    done.set()
                    break
        asyncio.ensure_future(pump())

    await room.connect(os.environ["LIVEKIT_URL"], tok)
    try:
        await asyncio.wait_for(done.wait(), 20)
    finally:
        await room.disconnect()
    return frames[-1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--homography", default=str(ROOT / "motions/ovcal/homography_z105_yaw92_orange.json"))
    a = ap.parse_args()
    out = ROOT / "motions/truth" / a.name
    out.mkdir(parents=True, exist_ok=True)

    raw = H("state", "--raw")
    st = H("state")["arms"][0]
    (out / "state.json").write_text(json.dumps({"compact": st, "raw": raw}, indent=1))
    H("camera", "snapshot", "wrist", "--out", str(out / "wrist.jpg"))
    ov = asyncio.run(overview_frame())

    Hm = np.array(json.loads(Path(a.homography).read_text())["H_tool_to_px"])
    Hi = np.linalg.inv(Hm)
    to_xy = lambda u, v: cv2.perspectiveTransform(np.array([[[u, v]]], np.float32), Hi)[0][0].tolist()
    to_px = lambda x, y: cv2.perspectiveTransform(np.array([[[x, y]]], np.float32), Hm)[0][0].tolist()

    tool = st["tool"]["position_mm"]
    ux, uy = PAN_AXIS[0], PAN_AXIS[1]
    dx, dy = tool[0] - ux, tool[1] - uy
    n = math.hypot(dx, dy)
    f, l = (dx / n, dy / n), (-dy / n, dx / n)
    orange = blob(ov, *ORANGE, roi=(350, 1000, 250, 700))
    green = blob(ov, *GREEN, min_area=300)
    res = {"name": a.name, "time": time.strftime("%H:%M:%S"),
           "tool_mm": tool, "joints_deg": st["measured_joints_degrees"],
           "orientation": st["tool"]["orientation"], "gripper_opening": st["gripper_opening"],
           "homography": a.homography, "tool_px_pred": to_px(tool[0], tool[1])}
    if orange:
        oxy = to_xy(orange["u"], orange["v"])
        res["orange"] = {**orange, "xy": oxy, "err_vs_encoder_mm": [oxy[0] - tool[0], oxy[1] - tool[1]]}
        cv2.circle(ov, (int(orange["u"]), int(orange["v"])), 10, (0, 140, 255), 2)
    if green:
        gxy = to_xy(green["u"], green["v"])
        d = [tool[0] - gxy[0], tool[1] - gxy[1]]
        res["green"] = {**green, "xy": gxy,
                        "ideal_minus_strip_mm": d,
                        "ideal_minus_strip_radial_mm": {"fwd": d[0] * f[0] + d[1] * f[1], "left": d[0] * l[0] + d[1] * l[1]}}
        x, y, w, h = green["bbox"]
        cv2.rectangle(ov, (x, y), (x + w, y + h), (0, 0, 255), 2)
    p = res["tool_px_pred"]
    cv2.drawMarker(ov, (int(p[0]), int(p[1])), (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
    cv2.imwrite(str(out / "overview.jpg"), ov)
    (out / "truth.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
