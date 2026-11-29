"""Live voice ordering: relay a phone's microphone to Seed realtime and back.

One phone WebSocket ↔ one SeedRealtime session (豆包实时音视频通话, wss://openspeech.bytedance.com/api/v3/realtime,
auth X-Api-App-ID + X-Api-Access-Key from SEED_RT_APP_ID / SEED_RT_ACCESS_TOKEN).

Phone → server: binary frames = 16 kHz mono int16 PCM while the button is held;
                text {"type": "commit"} when it is released.
Server → phone: binary frames = 24 kHz mono int16 PCM of the uncle's reply;
                text {"type": "speaking" | "cancel" | "reply" | "order" | "done" | "error", ...}.

Behaviour measured on 11-28 (Singlish TTS clips):
- After a commit Seed keeps waiting unless audio keeps flowing, so while the button is up the
  server streams silence ("open mic"), and stops the session after IDLE_CLOSE_S without speech.
- place_order takes drink (teh/kopi) + milk (none/less/normal/more), not a menu id: with 8 look-alike
  ids it said "Kopi C" but ordered teh_c in 2 of 3 runs; with the two fields, 11/12 representative
  clips right and its words always matched the order.
- With the instruction "first repeat the drink back, then call place_order" it starts talking
  ~0.3 s after the commit and calls place_order ~0.7 s after; after the tool result it does not
  speak again, so the spoken confirmation must come before the call.
- Its own transcript is poor ("teh C" → "this is you") even when the order is right, so the
  transcript is not shown to the customer.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from typing import Any, Awaitable, Callable

import certifi

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
import websockets  # noqa: E402

from hackathon.menu import Menu  # noqa: E402
from hackathon.orders import OrderQueue  # noqa: E402

SEED_RT_URL = "wss://openspeech.bytedance.com/api/v3/realtime"
FRAME_BYTES = 640  # 20 ms of 16 kHz int16, the packet size the doc asks for
SILENCE = base64.b64encode(b"\0" * FRAME_BYTES).decode()
IDLE_CLOSE_S = 30.0  # close the Seed session (it is billed by audio time) after this long without speech


DRINK_WORD = {"tea": "teh", "coffee": "kopi"}


def build_instructions(menu: Menu) -> str:
    lines = "\n".join(f"- {it.name}: {it.description}" for it in menu.items)
    return f"""You are the drinks auntie at a Singapore kopitiam stall; a robot arm makes the drinks.
Customers speak Singlish or English. You only sell these drinks:
{lines}
In Singlish "Teh" is tea, "Kopi" is coffee, "O" means no milk and "C" means evaporated milk; a plain
"Teh" or "Kopi" usually means with milk, so offer the C version. "Siew dai", "ga dai" and "kosong" are
about sugar; this stall does not adjust sugar, so say that briefly and offer the same drink.
When you know which drink they want, FIRST say one short friendly English sentence repeating it back,
THEN call place_order with drink = teh or kopi and milk = none (O), less, normal or more, exactly
matching what you said. One drink per call. If you are not sure which drink, ask one short question
instead of calling place_order. If they ask for something not on the menu, say so and name the menu.
Always answer in English, even if the customer uses another language. Keep every reply under 15 words."""


def build_tools(menu: Menu) -> list[dict]:
    # Two small choices instead of one enum of 8 look-alike ids: on 11-28 the model said
    # "one Kopi C for you" and then called place_order(menu_id="teh_c") in 2 of 3 runs.
    drinks = sorted({DRINK_WORD.get(it.base, it.base) for it in menu.items})
    milks = [m for m in ("none", "less", "normal", "more") if any(it.milk == m for it in menu.items)]
    return [{
        "type": "function",
        "name": "place_order",
        "description": "Queue one drink for the robot barista.",
        "parameters": {
            "type": "object",
            "properties": {
                "drink": {"type": "string", "enum": drinks, "description": "teh = tea, kopi = coffee"},
                "milk": {"type": "string", "enum": milks, "description": "none = O, normal = C"},
            },
            "required": ["drink", "milk"],
        },
    }]


def resolve_call(menu: Menu, args: dict):
    base = {v: k for k, v in DRINK_WORD.items()}.get(str(args.get("drink", "")).lower())
    return menu.find(base, str(args.get("milk", "")).lower()) if base else None


async def connect_seed(menu: Menu):
    ws = await websockets.connect(
        SEED_RT_URL,
        additional_headers={
            "X-Api-App-ID": os.environ["SEED_RT_APP_ID"],
            "X-Api-Access-Key": os.environ["SEED_RT_ACCESS_TOKEN"],
        },
        max_size=None,
        open_timeout=10,
    )
    await ws.send(json.dumps({"type": "session.create", "session": {
        "model": "1.3.0.0",
        "instructions": build_instructions(menu),
        "tools": build_tools(menu),
        "audio": {
            "input": {"format": {"type": "pcm", "rate": 16000}},
            "output": {"format": {"type": "pcm_s16le", "rate": 24000}},
        },
    }}))
    first = json.loads(await asyncio.wait_for(ws.recv(), 10))
    if first.get("type") != "session.created":
        await ws.close()
        raise RuntimeError(f"Seed realtime session not created: {first}")
    return ws


class LiveOrderSession:
    """Bridges one phone connection. `send_json` / `send_bytes` / `receive` talk to the phone, so
    the class does not depend on the web framework (tests drive it with plain asyncio queues)."""

    def __init__(
        self,
        menu: Menu,
        queue: OrderQueue,
        *,
        send_json: Callable[[dict], Awaitable[None]],
        send_bytes: Callable[[bytes], Awaitable[None]],
        receive: Callable[[], Awaitable[bytes | str | None]],
        seed_factory: Callable[[Menu], Awaitable[Any]] = connect_seed,
    ) -> None:
        self.menu, self.queue = menu, queue
        self._send_json, self._send_bytes, self._receive = send_json, send_bytes, receive
        self._seed_factory = seed_factory
        self._holding = False
        self._last_speech = time.monotonic()
        self._pending = b""
        self.orders: list[int] = []

    async def run(self) -> None:
        seed = await self._seed_factory(self.menu)
        tasks = [
            asyncio.create_task(self._phone_to_seed(seed)),
            asyncio.create_task(self._seed_to_phone(seed)),
            asyncio.create_task(self._open_mic(seed)),
        ]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in tasks:
                t.cancel()
            await seed.close()

    async def _phone_to_seed(self, seed) -> None:
        while True:
            msg = await self._receive()
            if msg is None:
                return  # phone disconnected
            if isinstance(msg, bytes):
                if not self._holding:
                    self._holding = True
                    await seed.send(json.dumps({"type": "response.cancel"}))  # barge-in
                self._last_speech = time.monotonic()
                self._pending += msg
                while len(self._pending) >= FRAME_BYTES:
                    chunk, self._pending = self._pending[:FRAME_BYTES], self._pending[FRAME_BYTES:]
                    await seed.send(json.dumps({"type": "input_audio_buffer.append",
                                                "audio": base64.b64encode(chunk).decode()}))
            else:
                if json.loads(msg).get("type") == "commit":
                    if self._pending:
                        await seed.send(json.dumps({"type": "input_audio_buffer.append",
                                                    "audio": base64.b64encode(self._pending).decode()}))
                        self._pending = b""
                    self._holding = False
                    self._last_speech = time.monotonic()
                    await seed.send(json.dumps({"type": "input_audio_buffer.commit"}))

    async def _open_mic(self, seed) -> None:
        """While the button is up, keep a 20 ms silence stream going so Seed carries on replying."""
        while True:
            await asyncio.sleep(0.02)
            if self._holding:
                continue
            if time.monotonic() - self._last_speech > IDLE_CLOSE_S:
                await self._send_json({"type": "idle_close"})
                return
            await seed.send(json.dumps({"type": "input_audio_buffer.append", "audio": SILENCE}))

    async def _seed_to_phone(self, seed) -> None:
        async for raw in seed:
            ev = json.loads(raw)
            t = ev.get("type", "")
            if t == "response.output_audio.delta":
                await self._send_bytes(base64.b64decode(ev.get("delta", "")))
            elif t == "response.created":
                await self._send_json({"type": "speaking"})
            elif t == "response.canceled":
                await self._send_json({"type": "cancel"})
            elif t == "response.output_text.done":
                await self._send_json({"type": "reply", "text": ev.get("text", "")})
            elif t == "response.done":
                await self._send_json({"type": "done"})
            elif t == "response.function_call_arguments.done":
                for call in ev.get("items", []):
                    await self._handle_call(seed, call)
            elif t == "error":
                await self._send_json({"type": "error", "detail": str(ev.get("error"))[:200]})

    async def _handle_call(self, seed, call: dict) -> None:
        result: dict[str, Any]
        try:
            args = json.loads(call.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        item = resolve_call(self.menu, args)
        if call.get("name") != "place_order" or item is None:
            result = {"ok": False, "error": "unknown drink"}
        else:
            order = self.queue.submit(item, source="voice-live")
            self.orders.append(order.id)
            result = {"ok": True, "order_id": order.id}
            await self._send_json({"type": "order", "order": self.queue.get(order.id)})
        await seed.send(json.dumps({"type": "conversation.item.create", "item": {
            "role": "tool", "call_id": call.get("call_id"),
            "content": [{"type": "input_text", "text": json.dumps(result)}],
        }}))


def live_available() -> bool:
    return bool(os.environ.get("SEED_RT_APP_ID") and os.environ.get("SEED_RT_ACCESS_TOKEN"))
