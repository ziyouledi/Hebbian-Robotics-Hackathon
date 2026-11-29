"""Overview-camera calibration: move tool to known XY (upright, z fixed), detect pink marker, fit homography tool XY -> pixel."""
import asyncio, os, sys, time, json, math, subprocess
import numpy as np, cv2
from livekit import rtc, api
ROOM, WHO = "station-d57093ff42f6", "overview-2"
RUA = os.path.expanduser("~/tools/rua-0.1.11"); OUT = "/tmp/rua-agent/ovcal"; os.makedirs(OUT, exist_ok=True)
PTS = [(300, 15), (300, 55), (280, 55), (280, 15), (262, 15), (262, 55), (280, 35)]
if os.environ.get("OVCAL_PTS"):   # "x,y;x,y;..." (e.g. after props/camera moved)
    PTS = [tuple(float(v) for v in q.split(",")) for q in os.environ["OVCAL_PTS"].split(";")]
ROI = [int(v) for v in os.environ.get("OVCAL_ROI", "450,950,300,660").split(",")]   # u0,u1,v0,v1
Z = float(sys.argv[1]) if len(sys.argv) > 1 else 105.0
YAW = sys.argv[2] if len(sys.argv) > 2 else "0"
TAG = f"z{int(Z)}_yaw{YAW}" + os.environ.get("OVCAL_SUFFIX", "")
latest = {}
def H(*a):
    print("$ hebbian-rua " + " ".join(a), flush=True)
    p = subprocess.run(["uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua", *a], cwd=RUA, capture_output=True, text=True)
    try: return json.loads(p.stdout)
    except Exception: return {"error": p.stderr[:300]}
def marker(im, lo, hi):
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(cv2.inRange(hsv, np.array(lo), np.array(hi)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, s, c = cv2.connectedComponentsWithStats(m)
    c_ = [i for i in range(1, n) if s[i, 4] >= 60 and ROI[0] < c[i][0] < ROI[1] and ROI[2] < c[i][1] < ROI[3]]
    if not c_: return None
    i = max(c_, key=lambda k: s[k, 4]); return [float(c[i][0]), float(c[i][1]), int(s[i, 4])]
async def main():
    tok = (api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"]).with_identity(f"cc-ovcal-{int(time.time())}")
           .with_grants(api.VideoGrants(room_join=True, room=ROOM, can_publish=False, can_subscribe=True)).to_jwt())
    room = rtc.Room()
    @room.on("track_subscribed")
    def on_track(track, pub, part):
        if part.identity != WHO or track.kind != rtc.TrackKind.KIND_VIDEO: return
        async def pump():
            async for ev in rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA):
                f = ev.frame; a = np.frombuffer(f.data, np.uint8).reshape(f.height, f.width, 4)
                latest["im"] = cv2.cvtColor(a, cv2.COLOR_RGBA2BGR); latest["t"] = time.time()
        asyncio.ensure_future(pump())
    await room.connect(os.environ["LIVEKIT_URL"], tok)
    while "im" not in latest: await asyncio.sleep(0.2)
    loop = asyncio.get_running_loop(); rows = []
    try:
        for k, (x, y) in enumerate(PTS):
            dx, dy = x - 38.8, y; n = math.hypot(dx, dy)
            d = await loop.run_in_executor(None, lambda: H("move-pose", "arm", "--position-mm", f"{x},{y},{Z}", "--approach", f"{dx/n:.4f},{dy/n:.4f},0",
                                                          "--jaw-yaw-degrees", YAW, "--speed-degrees-per-second", "12", "--expected-revision", "arm=0"))
            oc = d.get("completion", {}).get("outcome"); got = d.get("achieved", {}).get("position_mm")
            print("  ->", oc, got, flush=True)
            if oc != "completed": print("STOP", d.get("error")); break
            t0 = time.time(); await asyncio.sleep(1.5)
            while latest["t"] < t0 + 1.0: await asyncio.sleep(0.1)
            ims = []
            for _ in range(3): ims.append(latest["im"].copy()); await asyncio.sleep(0.3)
            cv2.imwrite(f"{OUT}/{TAG}_p{k}.jpg", ims[-1])
            row = {"tool": got}
            for nm, lo, hi in [("orange", (5, 120, 150), (30, 255, 255)), ("pink", (150, 70, 120), (179, 255, 255))]:
                ps = [p for p in (marker(im, lo, hi) for im in ims) if p]
                if ps:
                    row[nm] = [float(np.mean([p[0] for p in ps])), float(np.mean([p[1] for p in ps])), ps[-1][2]]
            print("  markers:", {k2: [round(x) for x in v2] for k2, v2 in row.items() if k2 != "tool"}, flush=True); rows.append(row)
    finally:
        await room.disconnect()
    json.dump(rows, open(f"{OUT}/rows_{TAG}.json", "w"), indent=1)
    for nm in ("orange", "pink"):
        rr = [r for r in rows if nm in r]
        print(f"== {nm}: {len(rr)} points")
        if len(rr) < 4: continue
        src = np.array([r["tool"][:2] for r in rr], np.float32); dst = np.array([r[nm][:2] for r in rr], np.float32)
        Hm, _ = cv2.findHomography(src, dst, 0); pr = cv2.perspectiveTransform(src[None], Hm)[0]
        err = np.linalg.norm(pr - dst, axis=1); Hi = np.linalg.inv(Hm)
        back = cv2.perspectiveTransform(dst[None], Hi)[0]; emm = np.linalg.norm(back - src, axis=1)
        print("  reproj px err:", np.round(err, 1).tolist(), " back-proj mm err:", np.round(emm, 1).tolist())
        # px per mm locally
        print("scale ~ px/mm:", np.linalg.norm(dst[0] - dst[1]) / np.linalg.norm(src[0] - src[1]))
        json.dump({"H_tool_to_px": Hm.tolist(), "marker": nm, "yaw": YAW, "z_plane_mm": float(np.mean([r['tool'][2] for r in rr]))}, open(f"{OUT}/homography_{TAG}_{nm}.json", "w"))
asyncio.run(main())
