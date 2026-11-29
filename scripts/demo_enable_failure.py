"""Demo the SO-101 enable failure: record joints at ~50 Hz around one `arm.enable()` and print a timeline.

Run with the station up (rua serve ... --camera wrist=0) and the arm resting still on the table:

    .venv/bin/python scripts/demo_enable_failure.py            # one enable attempt (the arm WILL twitch)
    .venv/bin/python scripts/demo_enable_failure.py --dry-run  # record only, never enables

Sends exactly one command to the arm: `enable` (no motion, no gripper). If enable unexpectedly
succeeds, the arm is left holding its pose; disable it with `rua disable` while supporting it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

from hebbian_rua import StationClient
from hebbian_rua.client.contract.station_api import ArmMode

NAMES = ["pan", "lift", "elbow", "w_flex", "w_roll"]


def deg(js) -> list[float]:
    return [math.degrees(j) for j in js]


async def main(server: str | None, dry_run: bool, pre_s: float, post_s: float, out: Path) -> None:
    async with StationClient(server) as station:
        await station.connect()
        name = await station.resolve_arm_name(None)
        arm = station.arm(name)

        st = await arm.state()
        print(f"arm={name} mode={st.mode.value}")
        if st.mode == ArmMode.holding:
            print("Arm is already holding; disable it first (support the arm). Aborting.")
            return

        # 1) Wait until the arm is still (< 0.3 deg for 2 s), so a jump can't be blamed on hands.
        loop = asyncio.get_running_loop()
        ref, still_since, deadline = list(st.measured_joints), loop.time(), loop.time() + 20
        while loop.time() - still_since < 2.0:
            await asyncio.sleep(0.1)
            cur = list((await arm.state()).measured_joints)
            if max(abs(a - b) for a, b in zip(cur, ref)) > math.radians(0.3):
                ref, still_since = cur, loop.time()
            if loop.time() > deadline:
                print("Arm kept moving for 20 s; let go of it and retry.")
                return
        print("Arm still for 2 s (<0.3 deg). Starting recording.")

        # 2) Sample joint state in the background while we enable.
        samples: list[tuple[float, str, list[float]]] = []
        t0 = time.monotonic()
        stop = asyncio.Event()

        async def sampler() -> None:
            while not stop.is_set():
                s = await arm.state()
                samples.append((time.monotonic() - t0, s.mode.value, deg(s.measured_joints)))
                await asyncio.sleep(0.02)

        task = asyncio.create_task(sampler())
        await asyncio.sleep(pre_s)
        t_enable = time.monotonic() - t0
        result_text = "dry run: enable NOT sent"
        if not dry_run:
            async with station.holding_lease("demo_enable_failure", required_cameras=[]):
                print(f"t={t_enable:5.2f}s  >>> sending arm.enable()")
                res = await arm.enable()
                result_text = f"completed={res.completed} outcome={res.outcome} detail={res.detail}"
                print(f"t={time.monotonic() - t0:5.2f}s  <<< {result_text}")
                await asyncio.sleep(post_s)
        else:
            await asyncio.sleep(post_s)
        stop.set()
        await task

    # 3) Timeline: print only when mode changes or any joint moved > 0.5 deg since last print.
    base = samples[0][2]
    print("\n   t(s)  mode        " + " ".join(f"{n:>8}" for n in NAMES) + "   (deg change vs start)")
    last = None
    for t, mode, j in samples:
        delta = [a - b for a, b in zip(j, base)]
        if last is None or mode != last[0] or max(abs(a - b) for a, b in zip(delta, last[1])) > 0.5:
            mark = "  <- enable sent" if last is not None and last[2] < t_enable <= t else ""
            print(f"{t:7.2f}  {mode:<10} " + " ".join(f"{d:+8.1f}" for d in delta) + mark)
            last = (mode, delta, t)
    end = [a - b for a, b in zip(samples[-1][2], base)]
    print("\nNet change: " + ", ".join(f"{n} {d:+.1f}" for n, d in zip(NAMES, end)))
    print(f"Result: {result_text}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {"t_enable": t_enable, "result": result_text, "names": NAMES,
             "samples": [{"t": t, "mode": m, "joints_deg": j} for t, m, j in samples]},
            indent=1,
        )
    )
    print(f"Raw samples saved to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default=None)
    p.add_argument("--dry-run", action="store_true", help="record only; never send enable")
    p.add_argument("--pre", type=float, default=1.0, help="seconds recorded before enable")
    p.add_argument("--post", type=float, default=2.0, help="seconds recorded after enable returns")
    p.add_argument("--out", type=Path, default=Path("traces/enable_demo") / f"enable_{int(time.time())}.json")
    a = p.parse_args()
    asyncio.run(main(a.server, a.dry_run, a.pre, a.post, a.out))
