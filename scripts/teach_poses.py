"""Teach poses on the real SO-101: hand-guide the arm, record each pose by name (read-only capture).

  uv run -q --with livekit --with livekit-api python -I scripts/teach_poses.py SET            # interactive
  uv run -q --with livekit --with livekit-api python -I scripts/teach_poses.py SET --capture cup_grasp   # one shot
  uv run -q --with livekit --with livekit-api python -I scripts/teach_poses.py SET --list
  uv run -q --with livekit --with livekit-api python -I scripts/teach_poses.py SET --derive
  uv run -q --with livekit --with livekit-api python -I scripts/teach_poses.py SET --goto cup_grasp --dry-run

Capture never moves the arm. --release sends `disable` (torque OFF, the arm goes limp: support it!) and
`h` / the end of the session can send `enable` (hold); both ask for confirmation. --goto without --dry-run
moves the arm (raised approach at z 150, <=15 deg/s, then exact move-joints) after confirmation.
Files: motions/teach/SET/<pose>/ + motions/teach/SET/poses.json (+ derived.json).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

from hackathon.real import teach as T

ROOT = T.ROOT
ROOM, WHO = "station-d57093ff42f6", "overview-2"


def load_env() -> None:
    """.livekit.env + .env into os.environ (values never printed)."""
    for f in (ROOT / ".livekit.env", ROOT / ".env"):
        if not f.exists():
            continue
        for ln in f.read_text().splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                os.environ.setdefault(k.removeprefix("export ").strip(), v.strip().strip('"').strip("'"))


async def _overview_frame(timeout: float = 15.0):
    import cv2
    import numpy as np
    from livekit import api, rtc
    tok = (api.AccessToken(os.environ["LIVEKIT_API_KEY"], os.environ["LIVEKIT_API_SECRET"])
           .with_identity(f"cc-teach-{int(time.time())}")
           .with_grants(api.VideoGrants(room_join=True, room=ROOM, can_publish=False, can_subscribe=True)).to_jwt())
    room, frames, done = rtc.Room(), [], asyncio.Event()

    @room.on("track_subscribed")
    def on_track(track, pub, part):
        if part.identity != WHO or track.kind != rtc.TrackKind.KIND_VIDEO:
            return

        async def pump():
            async for ev in rtc.VideoStream(track, format=rtc.VideoBufferType.RGBA):
                f = ev.frame
                frames.append(cv2.cvtColor(np.frombuffer(f.data, np.uint8).reshape(f.height, f.width, 4),
                                           cv2.COLOR_RGBA2BGR))
                if len(frames) >= 8:
                    done.set()
                    break
        asyncio.ensure_future(pump())

    await room.connect(os.environ["LIVEKIT_URL"], tok)
    try:
        await asyncio.wait_for(done.wait(), timeout)
    finally:
        await room.disconnect()
    return frames[-1]


def overview_frame():
    return asyncio.run(_overview_frame())


def confirm(q: str) -> bool:
    return input(f"{q} [type yes]: ").strip().lower() == "yes"


def torque(cmd: str) -> None:
    print("$ " + T.cli_line([cmd, "arm"]))
    code, out = T.run_rua([cmd, "arm"])
    if code != 0:
        print(f"  !!! torque NOT changed: `{cmd}` exit {code} {json.dumps(out)[:300]}"
              f"{'  (lease held elsewhere: release it / stop the other client)' if code == 4 else ''}")
    else:
        print(f"  ok: torque {'OFF (arm is limp)' if cmd == 'disable' else 'ON (holding)'}")


def do_capture(a, pose: str) -> None:
    rec = T.capture_pose(a.set, pose, gemini=not a.no_gemini, note=a.note,
                         overview_fn=None if a.no_overview else overview_frame)
    t = rec["tool"]["position_mm"]
    det = {k: (round(v["u"]), round(v["v"])) for k, v in rec["overview_px"].items() if v}
    print(f"SAVED {a.set}/{pose}: tool {t} mm, grip {rec['gripper_opening']}, joints {rec['joints_deg']}")
    print(f"  hsv px {det}  gemini {list(((rec.get('gemini') or {}).get('points') or {}).keys())}")
    print(f"  -> {T.TEACH_DIR / a.set / pose}/  and  {T.poses_path(a.set)}")


def interactive(a) -> None:
    print(__doc__.split("Capture never")[0])
    print("Suggested poses (in order):", ", ".join(f"{i + 1}={n}" for i, n in enumerate(T.SUGGESTED)))
    print("Move the arm (by hand if released, or with the jog page http://127.0.0.1:8095), then type a pose name or\n"
          "its number and Enter. Commands: l=list, d=derive, h=enable/hold torque, r=release (disable), q=quit.")
    if a.release and confirm("Send `disable` (torque OFF - the arm will go limp; hold it)?"):
        torque("disable")
    done = {r["pose"] for r in T.load_poses(a.set)}
    while True:
        nxt = next((n for n in T.SUGGESTED if n not in done), "")
        s = input(f"\npose name [{nxt}] (l/d/h/r/q): ").strip()
        if s in ("q", "quit", "exit"):
            break
        if s == "l":
            print(T.table(T.load_poses(a.set)))
            continue
        if s == "d":
            do_derive(a)
            continue
        if s == "h":
            if confirm("Send `enable` (torque ON, hold current pose)?"):
                torque("enable")
            continue
        if s == "r":
            if confirm("Send `disable` (torque OFF - the arm will go limp; hold it)?"):
                torque("disable")
            continue
        if s.isdigit() and 1 <= int(s) <= len(T.SUGGESTED):
            s = T.SUGGESTED[int(s) - 1]
        s = s or nxt
        try:
            do_capture(a, T.check_name(s))
            done.add(s)
        except Exception as e:  # noqa: BLE001
            print(f"capture FAILED: {type(e).__name__}: {e}")
    if confirm("Send `enable` now to hold the arm (torque ON)?"):
        torque("enable")


def do_derive(a) -> None:
    Hm = T.load_homography(a.homography)
    d = T.derive(T.load_poses(a.set), Hm)
    d["homography_file"] = str(a.homography or T.CURRENT_H) if Hm is not None else None
    p = T.TEACH_DIR / a.set / "derived.json"
    p.write_text(json.dumps(d, indent=1))
    print("\n".join(d["summary"]) or "(no poses)")
    print(f"-> {p}")


def do_goto(a) -> None:
    rec = T.get_pose(a.set, a.goto)
    code, st = T.run_rua(["state"])
    if code != 0:
        sys.exit(f"state failed: {st}")
    plan = T.goto_plan(rec, st["arms"][0], z_up=a.z_up, speed=a.speed, open_first=a.open_first)
    g = rec.get("gripper_opening")
    if g is not None and g < T.OPEN_FOR_APPROACH - 0.05 and not a.open_first:
        print(f"WARNING: recorded gripper is closed ({g:.2f}) and the gripper is NOT opened before descending "
              "(right for cup_on_plate while carrying the cup; for a grasp pose use --open-first)")
    print(f"Replay plan for {a.set}/{a.goto} ({'DRY-RUN' if a.dry_run else 'LIVE'}):")
    for args in plan:
        print("  " + T.cli_line(args))
    if not a.dry_run and not confirm("Execute this on the REAL arm (workspace clear, lease free)?"):
        sys.exit("aborted")
    log = T.execute_plan(plan, T.run_rua, dry_run=a.dry_run)
    if any(s.get("abort") for s in log):
        sys.exit(1)
    print("done" if not a.dry_run else "dry-run done (only preview-pose was executed)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("set")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--derive", action="store_true")
    ap.add_argument("--goto", metavar="POSE")
    ap.add_argument("--capture", metavar="POSE", help="capture one pose non-interactively and exit")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--release", action="store_true", help="send `disable` (torque off) first, with confirmation")
    ap.add_argument("--no-gemini", action="store_true")
    ap.add_argument("--no-overview", action="store_true")
    ap.add_argument("--note", default="")
    ap.add_argument("--homography", default=None, help="H_tool_to_px json (default motions/ovcal/current.json if present)")
    ap.add_argument("--open-first", action="store_true",
                    help="--goto: open the gripper to 0.6 at the raised point before descending (grasp poses)")
    ap.add_argument("--z-up", type=float, default=T.APPROACH_Z)
    ap.add_argument("--speed", type=float, default=T.MAX_SPEED)
    a = ap.parse_args()
    a.set = T.check_name(a.set)
    load_env()
    if a.list:
        print(T.table(T.load_poses(a.set)))
    elif a.derive:
        do_derive(a)
    elif a.goto:
        do_goto(a)
    elif a.capture:
        do_capture(a, T.check_name(a.capture))
    else:
        interactive(a)


if __name__ == "__main__":
    main()
