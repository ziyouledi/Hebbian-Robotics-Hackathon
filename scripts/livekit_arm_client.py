"""Example client for scripts/livekit_bridge.py (what a teammate runs on their machine).

Needs: pip install livekit   and the JSON printed by `scripts/livekit_bridge token <identity>`
saved as token.json (url, room, identity, token).

  python livekit_arm_client.py token.json watch                 # print arm state packets
  python livekit_arm_client.py token.json get_state
  python livekit_arm_client.py token.json stop
  python livekit_arm_client.py token.json gripper '{"opening":0.5}'
  python livekit_arm_client.py token.json move_joints '{"joints_degrees":[0,-60,10,100,-87],"speed_dps":15}'
  python livekit_arm_client.py token.json move_pose '{"position_mm":[250,0,150],"approach":"down","jaw_yaw_degrees":90}'
"""

import asyncio
import json
import sys

from livekit import rtc


async def main(cfg_path: str, method: str, payload: str = "{}") -> None:
    cfg = json.load(open(cfg_path))
    room = rtc.Room()
    if method == "watch":
        @room.on("data_received")
        def on_data(pkt: rtc.DataPacket) -> None:
            if pkt.topic == "arm/state":
                s = json.loads(pkt.data)
                print(s["mode"], "joints", s["joints_degrees"], "tool_mm", s["tool_position_mm"],
                      "gripper", round(s["gripper_opening"] or 0, 3), flush=True)

    await room.connect(cfg["url"], cfg["token"], rtc.RoomOptions(auto_subscribe=False))
    try:
        if method == "watch":
            await asyncio.Event().wait()
        else:
            res = await room.local_participant.perform_rpc(
                destination_identity="arm-bridge", method=method, payload=payload, response_timeout=90.0)
            print(json.dumps(json.loads(res), indent=1))
    except rtc.RpcError as e:
        print(f"RPC error {e.code}: {e.message}")
    finally:
        await room.disconnect()


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    asyncio.run(main(*sys.argv[1:4]))
