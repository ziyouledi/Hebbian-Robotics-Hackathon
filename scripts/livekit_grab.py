"""Subscribe-only LiveKit client: grab JPEG frames from video tracks in the station room.

Joins the running station's room as `grabber` (subscribe only, publishes nothing) and saves frames from
every remote video track (or only --source identities) to --out/<identity>_<n>.jpg.

  scripts/livekit_grab                          # 1 frame from every video publisher -> traces/livekit/
  scripts/livekit_grab --source overview-2 -n 5 --every 1.0
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

from livekit import rtc
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from livekit_bridge import PROJECT, load_env, mint, station_room  # noqa: E402

import os  # noqa: E402


async def grab_track(track: rtc.Track, who: str, out: Path, n: int, every: float, done: asyncio.Event) -> None:
    stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA)
    saved, last = 0, 0.0
    async for ev in stream:
        now = time.monotonic()
        if now - last < every:
            continue
        last = now
        f = ev.frame
        img = Image.frombytes("RGBA", (f.width, f.height), bytes(f.data)).convert("RGB")
        path = out / f"{who}_{saved}.jpg"
        img.save(path, quality=90)
        print(f"saved {path} ({f.width}x{f.height})", flush=True)
        saved += 1
        if saved >= n:
            break
    await stream.aclose()
    done.set()


async def main(a: argparse.Namespace) -> None:
    load_env()
    room_name = a.room or station_room()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    room = rtc.Room()
    tasks: dict[str, asyncio.Event] = {}

    @room.on("track_subscribed")
    def _sub(track: rtc.Track, pub: rtc.RemoteTrackPublication, p: rtc.RemoteParticipant) -> None:
        if track.kind != rtc.TrackKind.KIND_VIDEO or (a.source and p.identity not in a.source):
            return
        print(f"subscribed: {p.identity} track={pub.sid} source={pub.source}", flush=True)
        ev = tasks.setdefault(p.identity, asyncio.Event())
        asyncio.ensure_future(grab_track(track, p.identity, out, a.n, a.every, ev))

    token = mint(a.identity, room_name, hours=1, publish_data=False)
    await room.connect(os.environ["LIVEKIT_URL"], token, rtc.RoomOptions(auto_subscribe=True))
    print(f"connected to {room_name}; participants: {sorted(room.remote_participants)}", flush=True)
    try:
        await asyncio.wait_for(_wait_all(tasks, a), timeout=a.timeout)
    except asyncio.TimeoutError:
        print("timeout waiting for frames", flush=True)
    finally:
        await room.disconnect()


async def _wait_all(tasks: dict[str, asyncio.Event], a: argparse.Namespace) -> None:
    await asyncio.sleep(2.0)  # let subscriptions arrive
    while not tasks or not all(e.is_set() for e in tasks.values()):
        await asyncio.sleep(0.2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--room", help="room name (default: discovered from the running station)")
    ap.add_argument("--source", action="append", help="only these participant identities")
    ap.add_argument("--identity", default="grabber")
    ap.add_argument("-n", type=int, default=1, help="frames per track")
    ap.add_argument("--every", type=float, default=0.5, help="seconds between saved frames")
    ap.add_argument("--out", default=str(PROJECT / "traces" / "livekit"))
    ap.add_argument("--timeout", type=float, default=30.0)
    asyncio.run(main(ap.parse_args()))
