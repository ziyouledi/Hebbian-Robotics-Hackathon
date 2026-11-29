"""One-shot speech-to-text for short spoken orders, via Volcengine Seed ASR (Doubao bigmodel).

Same binary WebSocket protocol as interview-copilot's `copilot/doubao.py`: every frame is a
4-byte header + 4-byte sequence + 4-byte length + gzipped payload; audio goes in as 16 kHz
mono 16-bit PCM. Here a whole clip (a few seconds from the phone) is sent at once and the
definite utterances are joined into one transcript.

Env: VOLC_ASR_API_KEY (required), VOLC_ASR_RESOURCE_ID (default volc.seedasr.sauc.duration).
Docs: https://docs.volcengine.com/docs/DoubaoVoice/bidirectional-streaming-automatic-speech-recognition-websocket
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import struct
import subprocess
import uuid

import certifi
import websockets

# python.org builds ship OpenSSL without root certificates; point at certifi unless the user set one.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

URL = "wss://openspeech.bytedance.com/api/v3/sauc/bigmodel_async"
FULL_REQUEST, AUDIO_ONLY = 0x1, 0x2
SERVER_RESPONSE, SERVER_ERROR = 0x9, 0xF
POSITIVE_SEQUENCE, LAST_WITH_SEQUENCE = 0x1, 0x3
SAMPLE_RATE = 16000
CHUNK_BYTES = SAMPLE_RATE * 2 // 5  # 200 ms of 16-bit mono


class AsrError(RuntimeError):
    pass


def to_pcm16k(audio: bytes) -> bytes:
    """Decode any container the phone sends (iOS audio/mp4, Android webm/opus, wav) to raw PCM."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "pipe:1"],
        input=audio,
        capture_output=True,
        timeout=20,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise AsrError(f"ffmpeg could not decode audio: {proc.stderr.decode(errors='replace')[:200]}")
    return proc.stdout


def _frame(msg_type: int, flags: int, payload: bytes, sequence: int) -> bytes:
    body = gzip.compress(payload)
    header = bytes([0x11, (msg_type << 4) | flags, 0x11, 0])
    return header + struct.pack(">i", sequence) + struct.pack(">I", len(body)) + body


def _parse(data: bytes) -> tuple[str | None, list[dict]]:
    """Return (error, utterances) for one server frame."""
    msg_type, flags = data[1] >> 4, data[1] & 0x0F
    gzipped = (data[2] & 0x0F) == 1
    offset = 4
    if msg_type == SERVER_ERROR:
        code = struct.unpack_from(">I", data, offset)[0]
        size = struct.unpack_from(">I", data, offset + 4)[0]
        return f"{code}: {data[offset + 8: offset + 8 + size].decode('utf-8', 'replace')}", []
    if msg_type != SERVER_RESPONSE:
        return None, []
    if flags & 0x1:
        offset += 4
    size = struct.unpack_from(">I", data, offset)[0]
    body = data[offset + 4: offset + 4 + size]
    if gzipped and body:
        body = gzip.decompress(body)
    if not body:
        return None, []
    payload = json.loads(body.decode("utf-8"))
    return None, (payload.get("result") or {}).get("utterances") or []


async def transcribe_pcm(
    pcm: bytes,
    *,
    hotwords: list[str] | tuple[str, ...] = (),
    api_key: str | None = None,
    resource_id: str | None = None,
    timeout_s: float = 15.0,
) -> str:
    api_key = api_key or os.environ.get("VOLC_ASR_API_KEY")
    if not api_key:
        raise AsrError("VOLC_ASR_API_KEY is not set")
    resource_id = resource_id or os.environ.get("VOLC_ASR_RESOURCE_ID", "volc.seedasr.sauc.duration")
    request = {
        "user": {"uid": "hebbian-barista"},
        "audio": {"format": "pcm", "codec": "raw", "rate": SAMPLE_RATE, "bits": 16, "channel": 1},
        "request": {
            "model_name": "bigmodel",
            "enable_itn": True,
            "enable_punc": True,
            "show_utterances": True,
            "result_type": "full",
            "end_window_size": 300,
            "enable_nonstream": True,
        },
    }
    if hotwords:
        request["request"]["corpus"] = {
            "context": json.dumps({"hotwords": [{"word": w} for w in hotwords]}, ensure_ascii=False)
        }

    async def _run() -> str:
        async with websockets.connect(
            URL,
            additional_headers={
                "X-Api-Key": api_key,
                "X-Api-Resource-Id": resource_id,
                "X-Api-Request-Id": str(uuid.uuid4()),
                "X-Api-Connect-Id": str(uuid.uuid4()),
            },
            max_size=None,
        ) as ws:
            seq = 1
            await ws.send(_frame(FULL_REQUEST, POSITIVE_SEQUENCE, json.dumps(request).encode(), seq))
            err, _ = _parse(await ws.recv())
            if err:
                raise AsrError(f"handshake failed: {err}")

            async def _send() -> None:
                nonlocal seq
                for i in range(0, len(pcm), CHUNK_BYTES):
                    seq += 1
                    await ws.send(_frame(AUDIO_ONLY, POSITIVE_SEQUENCE, pcm[i: i + CHUNK_BYTES], seq))
                seq += 1
                await ws.send(_frame(AUDIO_ONLY, LAST_WITH_SEQUENCE, b"", -seq))

            sender = asyncio.create_task(_send())
            latest: list[dict] = []
            try:
                async for data in ws:
                    err, utterances = _parse(data)
                    if err:
                        raise AsrError(err)
                    if utterances:
                        latest = utterances  # result_type=full: each frame carries the whole transcript
            except websockets.exceptions.ConnectionClosed:
                pass
            await sender
            return " ".join(u.get("text", "").strip() for u in latest if u.get("text")).strip()

    return await asyncio.wait_for(_run(), timeout=timeout_s)


def transcribe_audio(audio: bytes, *, hotwords: list[str] | tuple[str, ...] = ()) -> str:
    """Blocking helper for HTTP handler threads: any audio container → transcript text."""
    return asyncio.run(transcribe_pcm(to_pcm16k(audio), hotwords=hotwords))
