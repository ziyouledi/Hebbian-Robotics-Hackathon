"""WebSocket <-> stdio MCP bridge for XiaoZhi (reads MCP_ENDPOINT from .env).

Connects to XiaoZhi's private MCP WebSocket endpoint and relays JSON-RPC 2.0
messages to/from `python -m hackathon.mcp_barista` over stdio, with automatic
reconnect on drop. Never logs or prints the MCP_ENDPOINT URL.

Usage:
    # 1. Put MCP_ENDPOINT=wss://... in .env (never commit .env)
    # 2. Optional: ORDER_BASE_URL=https://<...>.trycloudflare.com (defaults to http://127.0.0.1:8090)
    .venv/bin/python scripts/mcp_pipe.py
"""

from __future__ import annotations

import asyncio
import os
import sys

import certifi
from dotenv import load_dotenv

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
import websockets  # noqa: E402


async def run_bridge(endpoint: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "hackathon.mcp_barista",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=sys.stderr,
        env=os.environ.copy(),
    )
    assert proc.stdin is not None and proc.stdout is not None

    try:
        async with websockets.connect(endpoint, ping_interval=20, ping_timeout=20, max_size=None) as ws:
            print("[mcp_pipe] Connected to XiaoZhi MCP endpoint -> ah-huat-barista", flush=True)

            async def ws_to_stdio() -> None:
                async for raw in ws:
                    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
                    for line in text.splitlines():
                        line = line.strip()
                        if line:
                            proc.stdin.write((line + "\n").encode("utf-8"))
                            await proc.stdin.drain()

            async def stdio_to_ws() -> None:
                while True:
                    line = await proc.stdout.readline()
                    if not line:
                        break
                    text = line.decode("utf-8").strip()
                    if text:
                        await ws.send(text)

            t1 = asyncio.create_task(ws_to_stdio())
            t2 = asyncio.create_task(stdio_to_ws())
            done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            for t in done:
                exc = t.exception()
                if exc is not None:
                    raise exc
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3)
            except asyncio.TimeoutError:
                proc.kill()


async def main() -> None:
    load_dotenv()
    endpoint = os.environ.get("MCP_ENDPOINT", "").strip()
    if not endpoint:
        raise SystemExit("MCP_ENDPOINT is empty. Add MCP_ENDPOINT=wss://... to .env and re-run.")

    backoff = 1.0
    while True:
        try:
            await run_bridge(endpoint)
            backoff = 1.0
            print("[mcp_pipe] Connection closed; reconnecting...", flush=True)
        except KeyboardInterrupt:
            return
        except Exception as exc:  # noqa: BLE001
            print(f"[mcp_pipe] Disconnected ({type(exc).__name__}); retrying in {backoff:.0f}s...", flush=True)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 15.0)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
