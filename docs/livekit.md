# LiveKit: reading the station's camera streams

The RUA station publishes its cameras into a LiveKit room, and other people (and our own sessions) can join that room.
Any session can subscribe to the video directly. Nothing is mirrored to local files.

## Facts

- **Credentials**: `.livekit.env` in the repo root (gitignored), with `LIVEKIT_URL`, `LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET`.
  Project host: `wss://hebbian-hackathon-*.livekit.cloud`. Note that the `lk` CLI default project (`rua`) is a *different* project,
  so always load `.livekit.env`.
- **Room name**: random per station run (e.g. `station-d57093ff42f6`). Discover it from the running station: decode the JWT
  from `GET http://127.0.0.1:8792/media/access-token` and read `video.room` (`station_room()` in `scripts/livekit_bridge.py`), or
  `lk room list`.
- **Video publishers** (participant identity → track), both 1280x720:
  - `wrist`: our SO-101 wrist camera (published by the station, `--camera wrist=0`).
  - `overview-2`: an overhead phone camera that a teammate publishes. It sees the table from above: gripper, black cup with the green
    handle, beaker, milk carton. This is the best view for checking task state (did the cup move or lift, where is the gripper
    relative to the handle).
- **Other participants** (no video): `viewer-*`, `recorder-*`, `model-*` (station side), `josh` (teammate), and
  `arm-bridge` when `scripts/livekit_bridge serve` is running (arm state on data topic `arm/state`, plus RPCs).
- **Token for a reader**: mint it with the API key, `room_join=True, room=<room>, can_subscribe=True, can_publish=False`.
  Give each reader its own identity, because a second connection with the same identity kicks the first one.

## Quick commands

```bash
set -a; . ./.livekit.env; set +a
lk room list                                   # rooms + participant counts
lk room participants list <room>               # who is in, how many tracks each
scripts/livekit_grab                           # one JPEG per video publisher -> traces/livekit/<identity>_0.jpg
scripts/livekit_grab --source overview-2 -n 5 --every 1.0
scripts/livekit_bridge token <identity>        # URL + room + token JSON for an external client
```

`scripts/livekit_grab` runs through `uv run --with livekit --with livekit-api --with pillow`. The project `.venv` has no `livekit`.

## Reading frames in Python (minimal)

```python
from livekit import rtc
from PIL import Image
import sys; sys.path.insert(0, "scripts")
from livekit_bridge import load_env, mint, station_room
import os

load_env(); room_name = station_room()
room = rtc.Room()

@room.on("track_subscribed")
def on_track(track, pub, participant):
    if track.kind == rtc.TrackKind.KIND_VIDEO and participant.identity == "overview-2":
        asyncio.ensure_future(consume(track))

async def consume(track):
    async for ev in rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA):
        f = ev.frame
        img = Image.frombytes("RGBA", (f.width, f.height), bytes(f.data)).convert("RGB")
        ...  # judge state from img

await room.connect(os.environ["LIVEKIT_URL"], mint("my-checker", room_name, publish_data=False))
```

Notes for verification logic:
- After an arm move completes, discard frames until one arrives with a receive time after the move finished. Latency
  end-to-end is about 0.3–0.6 s.
- Pair a frame with arm state from the station (`GET http://127.0.0.1:8792/state`; `tool.position` is in **metres**) or from
  `arm-bridge`'s `arm/state` packets (already in mm and degrees).
- The overhead camera belongs to a teammate. If `overview-2` is missing from the room, fall back to the wrist camera
  (`hebbian-rua camera snapshot wrist`).
