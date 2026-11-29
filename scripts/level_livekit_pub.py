"""Publish the milk-level reading (and the annotated camera view) into the station's LiveKit room.

Runs on the Mac that has the side camera, next to scripts/milk_level_live.py. Every 50 ms it reads
that viewer's `GET /level` and publishes the same JSON as a data packet on topic `milk_level`; with
--video it also publishes a square view (camera image + big reading/STOP band, ~10 fps) as a camera
track named `milk-level`, so it
shows up in the room (meet.livekit.io, RUA viewer) like the other cameras.

    python scripts/level_livekit_pub.py --creds ~/.config/hackathon/livekit_cc_cam.json --video

--creds is a JSON file {"url": "wss://...", "token": "..."} with a token that may publish (video +
data). Keep it out of git. On the robot laptop, hackathon.remote_level reads the packets
(`--level-camera livekit:<creds.json>`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import time
import urllib.request

import cv2
import numpy as np
from livekit import rtc

TOPIC = "milk_level"


def fetch(url: str, timeout: float = 0.5) -> bytes | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read()
    except OSError:
        return None


def latest_annotated(stream_url: str) -> np.ndarray | None:
    """One frame from the viewer's MJPEG stream."""
    try:
        r = urllib.request.urlopen(stream_url, timeout=2)
    except OSError:
        return None
    buf = b""
    try:
        while len(buf) < 4_000_000:
            chunk = r.read(65536)
            if not chunk:
                return None
            buf += chunk
            a = buf.find(b"\xff\xd8")
            b = buf.find(b"\xff\xd9", a + 2)
            if a != -1 and b != -1:
                return cv2.imdecode(np.frombuffer(buf[a : b + 2], np.uint8), cv2.IMREAD_COLOR)
    finally:
        r.close()
    return None


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--creds", type=Path, required=True)
    ap.add_argument("--viewer", default="http://127.0.0.1:8082")
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--video", action="store_true", help="also publish the annotated view (~10 fps, 640x360)")
    args = ap.parse_args()
    creds = json.loads(args.creds.expanduser().read_text())

    room = rtc.Room()
    await room.connect(creds["url"], creds["token"])
    print(f"connected to {room.name} as {room.local_participant.identity}", flush=True)

    video_task = None
    latest_msg: dict = {}
    if args.video:
        # Square canvas: meet.livekit.io and most grid views crop tiles to ~square, which cut the
        # 16:9 view's corner text. Whole camera view letterboxed on top, reading in big type below.
        side = 720
        source = rtc.VideoSource(side, side)
        track = rtc.LocalVideoTrack.create_video_track("milk-level", source)
        await room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_CAMERA)
        )

        def compose(frame: np.ndarray, msg: dict) -> np.ndarray:
            canvas = np.full((side, side, 3), 25, np.uint8)
            fh = int(side * frame.shape[0] / frame.shape[1])
            canvas[:fh] = cv2.resize(frame, (side, fh))
            ml, valid, stop, target = msg.get("ml"), msg.get("valid"), msg.get("stop"), msg.get("target_ml")
            if not valid or ml is None:
                word, color, line = "NO READING", (90, 90, 90), "cup hidden / no liquid"
            elif stop:
                word, color, line = "STOP", (0, 0, 230), f"{ml:.0f} ml  (target {target:.0f})" if target else f"{ml:.0f} ml"
            else:
                word, color = "POUR", (0, 170, 0)
                line = f"{ml:.0f} ml  ({target - ml:.0f} to go)" if target else f"{ml:.0f} ml"
            cv2.rectangle(canvas, (0, fh), (side, side), color, -1)
            for text, scale, thick, y in ((word, 3.2, 9, fh + (side - fh) // 2 + 10), (line, 1.4, 4, side - 40)):
                (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
                cv2.putText(canvas, text, ((side - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                            (255, 255, 255), thick, cv2.LINE_AA)
            return canvas

        async def pump_video() -> None:
            loop = asyncio.get_running_loop()
            while True:
                frame = await loop.run_in_executor(None, latest_annotated, args.viewer + "/stream.mjpg")
                if frame is not None:
                    rgba = cv2.cvtColor(compose(frame, latest_msg), cv2.COLOR_BGR2RGBA)
                    source.capture_frame(rtc.VideoFrame(side, side, rtc.VideoBufferType.RGBA, rgba.tobytes()))
                await asyncio.sleep(0.1)

        video_task = asyncio.create_task(pump_video())

    period = 1.0 / args.hz
    sent = 0
    loop = asyncio.get_running_loop()
    try:
        while True:
            t0 = time.monotonic()
            raw = await loop.run_in_executor(None, fetch, args.viewer + "/level")
            if raw is not None:
                msg = json.loads(raw)
                latest_msg.clear()
                latest_msg.update(msg)
                msg["sent_at"] = time.time()
                await room.local_participant.publish_data(json.dumps(msg), reliable=False, topic=TOPIC)
                sent += 1
                if sent % 200 == 1:
                    print(f"sent {sent}: {msg.get('ml')} ml valid={msg.get('valid')} stop={msg.get('stop')}", flush=True)
            await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))
    finally:
        if video_task:
            video_task.cancel()
        await room.disconnect()


if __name__ == "__main__":
    asyncio.run(main())
