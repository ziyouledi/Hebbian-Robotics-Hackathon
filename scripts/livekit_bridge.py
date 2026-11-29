"""Expose the SO-101 station's sensor readings (and optionally commands) over LiveKit.

RUA itself only publishes camera video to LiveKit. This bridge joins the same room as participant
`arm-bridge` and adds:

  READ  (always)  data packets on topic "arm/state" at --rate Hz (JSON, see `snapshot()`)
                  RPC "get_state" -> same JSON
                  RPC "stop"      -> stops the arm immediately (safety; open to every participant)
  WRITE (--mode readwrite, only for identities given with --writer)
                  RPC "move_joints" {"joints_degrees":[pan,lift,elbow,wrist_flex,wrist_roll], "speed_dps":15}
                  RPC "move_pose"   {"position_mm":[x,y,z], "approach":[ax,ay,az] | "down"|"forward",
                                     "jaw_yaw_degrees":0, "speed_dps":15}
                  RPC "gripper"     {"opening":0.0..0.95}
                  Each returns the station outcome JSON (completed / stopped_short / refused ...).

Writes go through the normal station path (hebbian-rua CLI, per-command lease, revision check), so the
station's own limits still apply; the bridge additionally caps speed and keeps poses inside a safety box.

Run (credentials from .livekit.env; the room is discovered from the running station):
  scripts/livekit_bridge serve                                  # read-only
  scripts/livekit_bridge serve --mode readwrite --writer friend # friend may also move the arm
  scripts/livekit_bridge token friend [--hours 4]               # print URL + room + token for a client
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from datetime import timedelta
from pathlib import Path

from livekit import api, rtc

PROJECT = Path(__file__).resolve().parent.parent
STATION = os.environ.get("HEBBIAN_STATION_URL", "http://127.0.0.1:8792")
RUA_CHECKOUT = Path(os.environ.get("RUA_CHECKOUT", Path.home() / "tools/rua-0.1.11"))
RUA_VERSION = os.environ.get("RUA_VERSION", "0.1.11")
ARM = "arm"
IDENTITY = "arm-bridge"
TOPIC = "arm/state"
MAX_SPEED = 20.0
BOX = {"x": (100.0, 420.0), "y": (-250.0, 250.0), "z": (60.0, 350.0)}


def load_env() -> None:
    f = PROJECT / ".livekit.env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'"))
    for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        if not os.environ.get(k):
            sys.exit(f"{k} missing (put it in .livekit.env)")


def http_json(path: str, method: str = "GET", body: dict | None = None) -> dict:
    req = urllib.request.Request(STATION + path, method=method,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=3) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


def station_room() -> str:
    """The station picks a random room per run; read it from its viewer token claims."""
    tok = http_json("/media/access-token")["token"]
    p = tok.split(".")[1]
    p += "=" * (-len(p) % 4)
    return json.loads(base64.urlsafe_b64decode(p))["video"]["room"]


def mint(identity: str, room: str, hours: float = 4.0, publish_data: bool = True) -> str:
    return (api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
            .with_identity(identity).with_name(identity).with_ttl(timedelta(hours=hours))
            .with_grants(api.VideoGrants(room_join=True, room=room, can_subscribe=True,
                                         can_publish=False, can_publish_data=publish_data))
            .to_jwt())


def snapshot() -> dict:
    s = http_json("/state")
    a = next(x for x in s["arms"] if x["arm"] == ARM)
    deg = lambda v: [round(math.degrees(j), 2) for j in v]  # noqa: E731
    tool = a.get("tool") or {}
    return {
        "t_unix_ns": int(a["sampled_unix_nano"]),
        "arm": ARM,
        "mode": a["mode"],
        "revision": a["revision"],
        "joint_names": s.get("joint_names"),
        "joints_degrees": deg(a["measured_joints"]),
        "joint_velocities_dps": deg(a["measured_joint_velocities"]),
        "joint_efforts": [round(e, 4) for e in a["measured_joint_efforts"]],
        "commanded_joints_degrees": deg(a["commanded_joints"]) if a.get("commanded_joints") else None,
        "gripper_opening": a.get("gripper_opening"),
        "tool_position_mm": [round(v * 1000, 1) for v in tool["position"]] if tool.get("position") else None,
        "tool_orientation": tool.get("orientation"),
        "active_command": a.get("active_command") is not None,
        "fault": a.get("fault"),
        "interlocks": a.get("interlocks"),
        "lease": s.get("lease"),
    }


def rua(*args: str) -> dict:
    p = subprocess.run(["uvx", "--from", f"hebbian-rua=={RUA_VERSION}", "hebbian-rua", *args],
                       cwd=RUA_CHECKOUT, capture_output=True, text=True, timeout=120)
    out = p.stdout.strip() or p.stderr.strip()
    try:
        d = json.loads(out)
    except json.JSONDecodeError:
        d = {"error": out[:800]}
    d["exit_code"] = p.returncode
    return d


def summarize(d: dict) -> dict:
    c = d.get("completion") or {}
    a = d.get("achieved") or {}
    return {"ok": d.get("exit_code") == 0 and c.get("outcome") == "completed",
            "outcome": c.get("outcome"), "detail": c.get("detail"), "gripper": c.get("gripper"),
            "achieved_joints_degrees": a.get("joints_degrees"), "achieved_position_mm": a.get("position_mm"),
            "pose_limited": d.get("pose_limited"), "error": d.get("error"), "exit_code": d.get("exit_code")}


class Bridge:
    def __init__(self, mode: str, writers: set[str], rate: float) -> None:
        self.mode, self.writers, self.rate = mode, writers, rate
        self.room: rtc.Room | None = None  # created inside the running event loop
        self.write_lock: asyncio.Lock | None = None

    def log(self, msg: str) -> None:
        print(time.strftime("%H:%M:%S"), msg, flush=True)

    def require_writer(self, data: rtc.RpcInvocationData) -> dict:
        if self.mode != "readwrite":
            raise rtc.RpcError(1403, "bridge is read-only")
        if data.caller_identity not in self.writers:
            raise rtc.RpcError(1403, f"'{data.caller_identity}' is not allowed to write")
        try:
            return json.loads(data.payload or "{}")
        except json.JSONDecodeError as e:
            raise rtc.RpcError(1400, f"payload is not JSON: {e}") from e

    async def run_cli(self, caller: str, *args: str) -> str:
        async with self.write_lock:  # one command at a time
            self.log(f"{caller}: $ hebbian-rua {' '.join(args)}")
            res = summarize(await asyncio.to_thread(rua, *args))
            self.log(f"  -> {res['outcome']} {res['detail'] or res['error'] or ''}")
            return json.dumps(res)

    def rev(self) -> str:
        return f"{ARM}={snapshot()['revision']}"

    def register(self) -> None:
        lp = self.room.local_participant

        @lp.register_rpc_method("get_state")
        async def get_state(data: rtc.RpcInvocationData) -> str:
            self.log(f"{data.caller_identity}: get_state")
            return json.dumps(await asyncio.to_thread(snapshot))

        @lp.register_rpc_method("stop")
        async def stop(data: rtc.RpcInvocationData) -> str:
            self.log(f"{data.caller_identity}: STOP")
            await asyncio.to_thread(http_json, f"/arms/{ARM}/stop", "POST", {})
            return json.dumps({"ok": True})

        @lp.register_rpc_method("move_joints")
        async def move_joints(data: rtc.RpcInvocationData) -> str:
            p = self.require_writer(data)
            j = p.get("joints_degrees")
            if not (isinstance(j, list) and len(j) == 5 and all(isinstance(v, (int, float)) for v in j)):
                raise rtc.RpcError(1400, "joints_degrees must be 5 numbers")
            speed = min(float(p.get("speed_dps", 15)), MAX_SPEED)
            return await self.run_cli(data.caller_identity, "move-joints", ARM, "--joints-degrees",
                                      ",".join(f"{v:.2f}" for v in j), "--speed-degrees-per-second",
                                      f"{speed:g}", "--expected-revision", self.rev())

        @lp.register_rpc_method("move_pose")
        async def move_pose(data: rtc.RpcInvocationData) -> str:
            p = self.require_writer(data)
            pos = p.get("position_mm")
            if not (isinstance(pos, list) and len(pos) == 3):
                raise rtc.RpcError(1400, "position_mm must be [x,y,z]")
            for k, ax in enumerate("xyz"):
                lo, hi = BOX[ax]
                if not lo <= float(pos[k]) <= hi:
                    raise rtc.RpcError(1422, f"{ax}={pos[k]} outside safety box {BOX[ax]}")
            app = p.get("approach", "down")
            app = app if isinstance(app, str) else ",".join(f"{float(v):.4f}" for v in app)
            speed = min(float(p.get("speed_dps", 15)), MAX_SPEED)
            return await self.run_cli(data.caller_identity, "move-pose", ARM, "--position-mm",
                                      ",".join(f"{float(v):.1f}" for v in pos), "--approach", app,
                                      "--jaw-yaw-degrees", f"{float(p.get('jaw_yaw_degrees', 0)):g}",
                                      "--speed-degrees-per-second", f"{speed:g}",
                                      "--expected-revision", self.rev())

        @lp.register_rpc_method("gripper")
        async def gripper(data: rtc.RpcInvocationData) -> str:
            p = self.require_writer(data)
            o = max(0.0, min(0.95, float(p.get("opening", 0.5))))
            return await self.run_cli(data.caller_identity, "gripper", ARM, f"{o:.3f}",
                                      "--expected-revision", self.rev())

    async def publish_loop(self) -> None:
        period, n = 1.0 / self.rate, 0
        while True:
            t0 = time.monotonic()
            try:
                msg = json.dumps(await asyncio.to_thread(snapshot)).encode()
                await self.room.local_participant.publish_data(msg, reliable=False, topic=TOPIC)
                n += 1
                if n % int(self.rate * 30) == 0:
                    self.log(f"published {n} state packets; participants: {sorted(self.room.remote_participants)}")
            except Exception as e:  # station restart etc.: keep going
                self.log(f"state publish failed: {e}")
                await asyncio.sleep(1.0)
            await asyncio.sleep(max(0.0, period - (time.monotonic() - t0)))

    async def run(self) -> None:
        self.room, self.write_lock = rtc.Room(), asyncio.Lock()
        room = station_room()

        @self.room.on("participant_connected")
        def _joined(p: rtc.RemoteParticipant) -> None:
            role = "writer" if self.mode == "readwrite" and p.identity in self.writers else "reader"
            self.log(f"joined: {p.identity} ({role})")

        await self.room.connect(os.environ["LIVEKIT_URL"], mint(IDENTITY, room, hours=12),
                                rtc.RoomOptions(auto_subscribe=False))
        self.register()  # RPC handlers need a connected local participant
        self.log(f"connected to room {room} as {IDENTITY}; mode={self.mode}; writers={sorted(self.writers) or '-'}; "
                 f"state on topic '{TOPIC}' at {self.rate:g} Hz")
        try:
            await self.publish_loop()
        finally:
            await self.room.disconnect()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--mode", choices=["read", "readwrite"], default="read")
    s.add_argument("--writer", action="append", default=[], help="participant identity allowed to write")
    s.add_argument("--rate", type=float, default=10.0, help="state publish rate, Hz")
    t = sub.add_parser("token")
    t.add_argument("identity")
    t.add_argument("--hours", type=float, default=4.0)
    a = ap.parse_args()
    load_env()
    if a.cmd == "token":
        room = station_room()
        print(json.dumps({"url": os.environ["LIVEKIT_URL"], "room": room,
                          "identity": a.identity, "token": mint(a.identity, room, a.hours)}, indent=1))
        return
    if a.mode == "readwrite" and not a.writer:
        sys.exit("--mode readwrite needs at least one --writer IDENTITY")
    try:
        asyncio.run(Bridge(a.mode, set(a.writer), a.rate).run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
