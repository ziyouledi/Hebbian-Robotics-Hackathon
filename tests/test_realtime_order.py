import asyncio
import base64
import json

import pytest

from hackathon.menu import load_menu
from hackathon.orders import OrderQueue
from hackathon.realtime_order import LiveOrderSession

MENU = load_menu()


class FakeSeed:
    """Answers a commit the way Seed did on 11-28: start speaking, stream audio, then call place_order."""

    def __init__(self, args: dict):
        self.args = args
        self.sent: list[dict] = []
        self.out: asyncio.Queue = asyncio.Queue()
        self.closed = False

    async def send(self, raw: str) -> None:
        ev = json.loads(raw)
        self.sent.append(ev)
        if ev["type"] == "input_audio_buffer.commit":
            for e in [
                {"type": "response.created"},
                {"type": "response.output_audio.delta", "delta": base64.b64encode(b"\1\0" * 240).decode()},
                {"type": "response.output_text.done", "text": "One Teh C coming up."},
                {"type": "response.function_call_arguments.done", "items": [
                    {"call_id": "c1", "name": "place_order", "arguments": json.dumps(self.args)}]},
            ]:
                await self.out.put(json.dumps(e))

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.closed:
            raise StopAsyncIteration
        return await self.out.get()

    async def close(self):
        self.closed = True


async def drive(args: dict):
    seed = FakeSeed(args)
    to_phone_json, to_phone_bytes = [], []
    inbox: asyncio.Queue = asyncio.Queue()
    q = OrderQueue(lambda o: "poured").start()

    async def fake_factory(_menu):
        return seed

    session = LiveOrderSession(MENU, q, send_json=lambda m: _append(to_phone_json, m),
                               send_bytes=lambda b: _append(to_phone_bytes, b),
                               receive=inbox.get, seed_factory=fake_factory)
    task = asyncio.create_task(session.run())
    await inbox.put(b"\0\0" * 800)          # 50 ms of speech
    await inbox.put(json.dumps({"type": "commit"}))
    await asyncio.sleep(0.3)
    await inbox.put(None)                    # phone hangs up
    await asyncio.wait_for(task, 2)
    q.stop()
    return seed, to_phone_json, to_phone_bytes, q, session


async def _append(lst, item):
    lst.append(item)


def test_place_order_queues_drink_and_answers_seed():
    seed, js, bs, q, session = asyncio.run(drive({"drink": "teh", "milk": "normal"}))
    orders = [m for m in js if m["type"] == "order"]
    assert len(orders) == 1 and orders[0]["order"]["item"]["id"] == "teh_c"
    assert session.orders == [orders[0]["order"]["order_id"]]
    assert bs and bs[0] == b"\1\0" * 240                      # reply audio forwarded to the phone
    tool = [e for e in seed.sent if e["type"] == "conversation.item.create"]
    assert tool and tool[0]["item"]["call_id"] == "c1" and json.loads(tool[0]["item"]["content"][0]["text"])["ok"]
    appended = [e for e in seed.sent if e["type"] == "input_audio_buffer.append"]
    assert len(appended) >= 3                                 # 1600 bytes of speech → 640-byte frames, plus silence
    assert seed.closed


def test_unknown_drink_is_not_queued():
    seed, js, _bs, q, session = asyncio.run(drive({"drink": "milo", "milk": "normal"}))
    assert not [m for m in js if m["type"] == "order"] and session.orders == []
    tool = [e for e in seed.sent if e["type"] == "conversation.item.create"]
    assert json.loads(tool[0]["item"]["content"][0]["text"])["ok"] is False


def test_drink_and_milk_resolve_to_every_menu_item():
    from hackathon.realtime_order import build_tools, resolve_call

    props = build_tools(MENU)[0]["parameters"]["properties"]
    assert props["drink"]["enum"] == ["kopi", "teh"] and props["milk"]["enum"] == ["none", "less", "normal", "more"]
    got = {resolve_call(MENU, {"drink": d, "milk": m}).id for d in ("teh", "kopi") for m in props["milk"]["enum"]}
    assert got == {i.id for i in MENU.items}
