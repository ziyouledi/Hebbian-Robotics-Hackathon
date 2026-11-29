"""First powered check on a real SO-101: enable, hold, nudge wrist_roll by a few degrees and back.

Support the arm and keep the power cutoff in reach. The arm stays enabled and holding afterwards
(no torque drop); run `rua disable` or scripts/teach_poses.py (which disables) when done.
"""

from __future__ import annotations

import argparse
import asyncio
import math

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode


def fmt(js: list[float]) -> str:
    return " ".join(f"{math.degrees(j):+7.2f}" for j in js)


async def report(arm, label: str) -> None:
    st = await arm.state()
    print(f"[{label}] mode={st.mode.value} measured_deg={fmt(st.measured_joints)}")
    if st.commanded_joints is not None:
        err = [math.degrees(m - c) for m, c in zip(st.measured_joints, st.commanded_joints)]
        print(f"[{label}] measured-commanded_deg={' '.join(f'{e:+6.2f}' for e in err)}")


def show(label: str, res) -> None:
    print(
        f"[{label}] completed={res.completed} outcome={res.outcome} "
        f"was_limited={getattr(res, 'was_limited', None)} "
        f"stopped_short={getattr(res, 'stopped_short', None)} detail={res.detail}"
    )


async def main(server: str | None, nudge_deg: float, speed: float, hold_only: bool) -> None:
    async with StationClient(server) as station:
        await station.connect()
        name = await station.resolve_arm_name(None)
        arm = station.arm(name)
        await report(arm, "before")
        # Wait until the arm is at rest (enable trips on ~1-3 deg drift).
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 20.0
        ref = list((await arm.state()).measured_joints)
        still_since = loop.time()
        while True:
            await asyncio.sleep(0.1)
            cur = list((await arm.state()).measured_joints)
            if max(abs(a - b) for a, b in zip(cur, ref)) > math.radians(0.3):
                ref, still_since = cur, loop.time()
            elif loop.time() - still_since >= 2.0:
                print("[still] joints steady for 2s")
                break
            if loop.time() > deadline:
                print("[still] arm kept moving for 20s; not enabling")
                return
        async with station.holding_lease("first_enable_check", required_cameras=[]) as lease:
            if (await arm.state()).mode != ArmMode.holding:
                res = await arm.enable()
                show("enable", res)
                if not res.completed:
                    return
            for i in range(3):
                await asyncio.sleep(1.0)
                await report(arm, f"hold {i + 1}s")
            if hold_only:
                return
            start = list((await arm.state()).measured_joints)
            target = list(start)
            target[4] += math.radians(nudge_deg)
            res = await lease.arm(name).move_to_joints(target, max_joint_speed=speed)
            show(f"wrist_roll {nudge_deg:+.1f}deg", res)
            await report(arm, "after nudge")
            res = await lease.arm(name).move_to_joints(start, max_joint_speed=speed)
            show("wrist_roll back", res)
            await report(arm, "after return")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", default=None)
    p.add_argument("--nudge-deg", type=float, default=5.0)
    p.add_argument("--speed", type=float, default=0.3, help="max joint speed, rad/s")
    p.add_argument("--hold-only", action="store_true")
    a = p.parse_args()
    asyncio.run(main(a.server, a.nudge_deg, a.speed, a.hold_only))
