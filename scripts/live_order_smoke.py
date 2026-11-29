"""Pretend to be a phone: stream an order clip to /ws/live, release, print what comes back.

    .venv/bin/python scripts/live_order_smoke.py artifacts/singlish_orders/uncle_06.mp3 [ws://127.0.0.1:8090/ws/live]
"""
import asyncio
import json
import subprocess
import sys
import time
import wave

import aiohttp


async def main(clip: str, url: str) -> None:
    pcm = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", clip, "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"],
                         capture_output=True, check=True).stdout
    reply = bytearray()
    async with aiohttp.ClientSession() as s, s.ws_connect(url) as ws:
        t0 = time.time()
        for i in range(0, len(pcm), 3200):       # 100 ms chunks, real-time pace, like the phone
            await ws.send_bytes(pcm[i:i + 3200])
            await asyncio.sleep(0.1)
        await ws.send_str(json.dumps({"type": "commit"}))
        t_commit = time.time()
        print(f"sent {len(pcm) / 32000:.1f}s of audio in {t_commit - t0:.1f}s, released")
        got_order = False
        while True:
            try:
                msg = await asyncio.wait_for(ws.receive(), 8)
            except asyncio.TimeoutError:
                break
            if msg.type == aiohttp.WSMsgType.BINARY:
                if not reply:
                    print(f"  +{time.time() - t_commit:.1f}s first reply audio")
                reply += msg.data
            elif msg.type == aiohttp.WSMsgType.TEXT:
                ev = json.loads(msg.data)
                print(f"  +{time.time() - t_commit:.1f}s {ev['type']} {json.dumps({k: v for k, v in ev.items() if k != 'type'})[:160]}")
                got_order |= ev["type"] == "order"
                if ev["type"] in ("error", "idle_close") or (got_order and ev["type"] == "done"):
                    break
            else:
                break
    if reply:
        out = "/tmp/live_reply.wav"
        with wave.open(out, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(bytes(reply))
        print(f"reply audio {len(reply) / 48000:.1f}s → {out}")


asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "ws://127.0.0.1:8090/ws/live"))
