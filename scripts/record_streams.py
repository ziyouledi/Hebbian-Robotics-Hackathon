"""Record LiveKit station camera streams to MP4 for demo-video footage (read-only subscriber, never moves the arm).

Subscribes to room `station-d57093ff42f6`, lists participants/tracks, and records the video track of
`overview-2` (plus every other video participant with --all) to ~/data/hebbian-demo/ (outside git):
  <YYYYmmdd-HHMMSS>[_<label>]_<participant>.mp4

Encoding: H.264 (yuv420p, +faststart) via ffmpeg if on PATH, else OpenCV mp4v. Frame rate is estimated from
the first ~3 s of the source (or --fps); frames are then placed on a constant-fps timeline by wall clock (dup/drop), so
the file duration matches real time.

  set -a; source .livekit.env; set +a
  uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
      python -I scripts/record_streams.py [--duration SEC] [--label NAME] [--overlay] [--all]

Ctrl-C stops and finalises the files.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from livekit import api, rtc

ROOM, MAIN = "station-d57093ff42f6", "overview-2"
OUT_DIR = Path.home() / "data/hebbian-demo"
FPS_PROBE_S = 3.0


class Recorder:
    def __init__(self, path: Path, who: str, label: str | None, overlay: bool, fixed_fps: float | None = None):
        self.path, self.who, self.label, self.overlay, self.fixed_fps = path, who, label, overlay, fixed_fps
        self.buf: list[tuple[float, np.ndarray]] = []
        self.fps: float | None = None
        self.size: tuple[int, int] | None = None
        self.t0 = 0.0
        self.written = 0
        self.received = 0
        self.proc: subprocess.Popen | None = None
        self.cv: cv2.VideoWriter | None = None

    def _open(self) -> None:
        w, h = self.size
        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{w}x{h}", "-r", f"{self.fps:g}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                 "-crf", "20", "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                 "-movflags", "+faststart", str(self.path)], stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
        print(f"[{self.who}] recording {w}x{h} @ {self.fps:g} fps -> {self.path}", flush=True)

    def _draw(self, img: np.ndarray, t: float) -> np.ndarray:
        if not self.overlay:
            return img
        txt = datetime.fromtimestamp(t).strftime("%Y-%m-%d %H:%M:%S.%f")[:-4] + " SGT"
        txt += f"  {self.label or ''} [{self.who}]".replace("  [", " [")
        s = max(0.5, img.shape[1] / 1600)
        th = max(1, int(round(2 * s)))
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, s, th)
        cv2.rectangle(img, (8, 8), (16 + tw, 18 + tht + 6), (0, 0, 0), -1)
        cv2.putText(img, txt, (12, 14 + tht), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), th, cv2.LINE_AA)
        return img

    def _emit(self, img: np.ndarray) -> None:
        if self.proc:
            try:
                self.proc.stdin.write(img.tobytes())
            except BrokenPipeError:
                pass
        else:
            self.cv.write(img)
        self.written += 1

    def _place(self, t: float, img: np.ndarray) -> None:
        if img.shape[1::-1] != self.size:
            img = cv2.resize(img, self.size)
        img = self._draw(img, t)
        target = int((t - self.t0) * self.fps) + 1  # frames that should exist after this one
        if target <= self.written:
            return  # ahead of the clock: drop
        while self.written < target:  # behind: duplicate to keep real-time duration
            self._emit(img)

    def _estimate(self) -> float:
        # mean rate over the probe, skipping the connect-time burst/gap (first ~0.5 s); the overview track is
        # variable-rate simulcast, so a median interval is unreliable
        if self.fixed_fps:
            return self.fixed_fps
        ts = [t for t, _ in self.buf]
        ts = [t for t in ts if t - ts[0] >= 0.5] or ts
        span = ts[-1] - ts[0]
        return float(min(60, max(1, round((len(ts) - 1) / span)))) if span > 0 and len(ts) > 2 else 10.0

    def add(self, img: np.ndarray, t: float) -> None:
        self.received += 1
        if self.fps is None:
            self.buf.append((t, img))
            span = t - self.buf[0][0]
            if (span < FPS_PROBE_S or len(self.buf) < 5) and not self.fixed_fps:
                return
            self.fps = self._estimate()
            self.size = (img.shape[1], img.shape[0])
            self.t0 = self.buf[0][0]
            self._open()
            for bt, bi in self.buf:
                self._place(bt, bi)
            self.buf.clear()
            return
        self._place(t, img)

    def close(self) -> None:
        if self.fps is None and self.buf:  # stopped before fps probe finished
            self.fps = self._estimate()
            self.size = (self.buf[0][1].shape[1], self.buf[0][1].shape[0])
            self.t0 = self.buf[0][0]
            self._open()
            for bt, bi in self.buf:
                self._place(bt, bi)
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
        elif self.cv:
            self.cv.release()
        if self.written:
            print(f"[{self.who}] saved {self.path} ({self.written} frames @ {self.fps:g} fps, "
                  f"{self.written / self.fps:.1f}s; {self.received} received)", flush=True)
        else:
            print(f"[{self.who}] no frames received, nothing written", flush=True)


async def run(a: argparse.Namespace) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    prefix = stamp + (f"_{a.label}" if a.label else "")
    tok = (api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
           .with_identity(f"cc-rec-{int(time.time())}")
           .with_grants(api.VideoGrants(room_join=True, room=ROOM, can_publish=False, can_subscribe=True)).to_jwt())
    room = rtc.Room()
    recs: dict[str, Recorder] = {}
    tasks: list[asyncio.Task] = []
    stop = asyncio.Event()

    def wanted(who: str) -> bool:
        return who == MAIN or a.all

    @room.on("track_subscribed")
    def on_track(track, pub, part):
        if track.kind != rtc.TrackKind.KIND_VIDEO or not wanted(part.identity) or stop.is_set():
            return
        key = f"{part.identity}_{pub.sid}" if part.identity in {r.who for r in recs.values()} else part.identity
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in key)
        rec = recs[key] = Recorder(OUT_DIR / f"{prefix}_{safe}.mp4", part.identity, a.label, a.overlay, a.fps)

        if pub.simulcasted:  # ask the SFU for the full-resolution layer (best effort)
            try:
                pub.set_video_quality(rtc.VideoQuality.VIDEO_QUALITY_HIGH)
            except Exception as e:  # noqa: BLE001
                print(f"[{part.identity}] could not request high layer: {e}", flush=True)

        async def pump():
            stream = rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA)
            try:
                async for ev in stream:
                    if stop.is_set():
                        break
                    f = ev.frame
                    img = cv2.cvtColor(np.frombuffer(f.data, np.uint8).reshape(f.height, f.width, 4),
                                       cv2.COLOR_RGBA2BGR)
                    rec.add(img, time.time())
            finally:
                await stream.aclose()
        tasks.append(asyncio.ensure_future(pump()))

    await room.connect(os.environ["LIVEKIT_URL"], tok)
    print(f"connected to {ROOM}; participants:", flush=True)
    for p in room.remote_participants.values():
        tr = ", ".join(f"{'video' if pub.kind == rtc.TrackKind.KIND_VIDEO else 'audio'}:"
                       f"{pub.name or pub.sid} {pub.width}x{pub.height}" for pub in p.track_publications.values())
        mark = " <- record" if wanted(p.identity) and any(
            pub.kind == rtc.TrackKind.KIND_VIDEO for pub in p.track_publications.values()) else ""
        print(f"  {p.identity}: [{tr or 'no tracks'}]{mark}", flush=True)
    if MAIN not in {p.identity for p in room.remote_participants.values()}:
        print(f"warning: {MAIN} not in room (yet); waiting for it", flush=True)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    print("recording" + (f" for {a.duration:g}s" if a.duration else " until Ctrl-C") + " ...", flush=True)
    try:
        await asyncio.wait_for(stop.wait(), a.duration) if a.duration else await stop.wait()
    except asyncio.TimeoutError:
        pass
    stop.set()
    print("stopping, finalising files ...", flush=True)
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await room.disconnect()
    for r in recs.values():
        r.close()
    if not recs:
        print("no matching video tracks were recorded", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=None, help="seconds to record (default: until Ctrl-C)")
    ap.add_argument("--label", default=None, help="name added to file names and overlay")
    ap.add_argument("--overlay", action="store_true", help="burn in timestamp + label")
    ap.add_argument("--fps", type=float, default=None, help="force output fps (default: auto from source)")
    ap.add_argument("--all", action="store_true", help="also record every other video participant (e.g. wrist)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
