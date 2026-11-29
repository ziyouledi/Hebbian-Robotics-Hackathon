"""Join the station LiveKit room, subscribe to one participant's video, save frames as JPEG."""
import asyncio, os, sys, time
import numpy as np, cv2
from livekit import rtc, api
ROOM, WHO, OUT, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1
async def main():
    tok = (api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
           .with_identity(f"cc-grab-{int(time.time())}").with_name("cc-grab")
           .with_grants(api.VideoGrants(room_join=True, room=ROOM, can_publish=False, can_subscribe=True)).to_jwt())
    room = rtc.Room(); got = asyncio.Event(); frames = []
    @room.on("track_subscribed")
    def on_track(track, pub, part):
        if part.identity != WHO or track.kind != rtc.TrackKind.KIND_VIDEO: return
        async def pump():
            async for ev in rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA):
                f = ev.frame; a = np.frombuffer(f.data, np.uint8).reshape(f.height, f.width, 4)
                frames.append(cv2.cvtColor(a, cv2.COLOR_RGBA2BGR))
                if len(frames) >= N + 5: got.set(); break
        asyncio.ensure_future(pump())
    await room.connect(os.environ["LIVEKIT_URL"], tok)
    try: await asyncio.wait_for(got.wait(), 20)
    finally: await room.disconnect()
    for i, im in enumerate(frames[-N:]):
        p = OUT if N == 1 else OUT.replace(".jpg", f"_{i}.jpg"); cv2.imwrite(p, im); print(p, im.shape)
asyncio.run(main())
