"""Record arm motions and replay them on the SO-101 through the RUA CLI.

  scripts/motion record NAME [--hand]   sample joints + gripper at 20 Hz until you press Enter.
        --hand: turn torque OFF first (support the arm!) so you can move it by hand;
                torque is turned back ON at the end, holding wherever you left it.
        without --hand: records whatever moves the arm (viewer Manual mode, CLI commands).
  scripts/motion play NAME [--speed DEG_S] [--dry-run]
        replay key poses as one action sequence (default 30 deg/s per joint).
        --dry-run: compile only, nothing moves.
  scripts/motion list | show NAME

Motions are saved in motions/NAME.json (joint order: pan, lift, elbow, wrist_flex, wrist_roll).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import select
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
MOTIONS = PROJECT / "motions"
RUA_CHECKOUT = Path(os.environ.get("RUA_CHECKOUT", Path.home() / "tools/rua-0.1.11"))
RUA_VERSION = os.environ.get("RUA_VERSION", "0.1.11")
STATION = os.environ.get("HEBBIAN_STATION_URL", "http://127.0.0.1:8792")
ARM = "arm"


def cli(*args: str, check: bool = True) -> dict:
    cmd = ["uvx", "--from", f"hebbian-rua=={RUA_VERSION}", "hebbian-rua", *args]
    print("$ hebbian-rua " + " ".join(args), flush=True)
    p = subprocess.run(cmd, cwd=RUA_CHECKOUT, capture_output=True, text=True)
    out = p.stdout.strip() or p.stderr.strip()
    try:
        data = json.loads(out) if out else {}
    except json.JSONDecodeError:
        data = {"raw": out}
    if check and p.returncode != 0:
        sys.exit(f"  failed (exit {p.returncode}): {out[:600]}")
    return data


def arm_state() -> dict:
    with urllib.request.urlopen(f"{STATION}/state", timeout=2) as r:
        s = json.load(r)
    return next(a for a in s["arms"] if a["arm"] == ARM)


def record(name: str, hand: bool) -> None:
    MOTIONS.mkdir(exist_ok=True)
    path = MOTIONS / f"{name}.json"
    if path.exists():
        sys.exit(f"{path} exists; pick another name")
    a = arm_state()
    if hand:
        if a["mode"] != "disabled":
            input("Hand mode: SUPPORT THE ARM with your hand, then press Enter to turn torque off...")
            cli("disable", ARM)
        print("Torque is off. Move the arm by hand.")
    elif a["mode"] != "holding":
        print(f"note: arm is {a['mode']}; recording anyway")
    print(f"● Recording '{name}' at 20 Hz — press Enter to stop.")
    samples, t0 = [], time.time()
    while True:
        a = arm_state()
        samples.append({
            "t": round(time.time() - t0, 3),
            "joints_degrees": [round(math.degrees(j), 2) for j in a["measured_joints"]],
            "gripper_opening": a.get("gripper_opening"),
        })
        if select.select([sys.stdin], [], [], 0.05)[0]:
            sys.stdin.readline()
            break
    path.write_text(json.dumps({"name": name, "hand": hand, "samples": samples}, indent=0))
    print(f"■ Saved {len(samples)} samples ({samples[-1]['t']:.1f} s) to {path.relative_to(PROJECT)}")
    print(f"  {len(keyframes(samples))} key poses")
    if hand:
        input("Keep the arm still, then press Enter to turn torque back on (holds where it is)...")
        cli("enable", ARM)
    print(f"  replay: scripts/motion play {name}   (or --dry-run first)")


def keyframes(samples: list[dict], joint_deg: float = 3.0, grip: float = 0.05) -> list[dict]:
    keys = [samples[0]]
    for s in samples[1:]:
        k = keys[-1]
        dj = max(abs(a - b) for a, b in zip(s["joints_degrees"], k["joints_degrees"]))
        dg = abs((s["gripper_opening"] or 0) - (k["gripper_opening"] or 0))
        if dj > joint_deg or dg > grip:
            keys.append(s)
    if keys[-1] is not samples[-1]:
        keys.append(samples[-1])
    return keys


def play(name: str, speed: float, dry_run: bool) -> None:
    data = json.loads((MOTIONS / f"{name}.json").read_text())
    keys = keyframes(data["samples"])
    steps = []
    for k in keys:
        arm = {"goal": {"joints_degrees": k["joints_degrees"]},
               "max_joint_speed_degrees_per_second": speed}
        if k["gripper_opening"] is not None:
            arm["gripper_opening"] = round(min(0.95, max(0.0, k["gripper_opening"])), 3)
        steps.append({"arms": {ARM: arm}})
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"steps": steps}, f)
        seq = f.name
    print(f"'{name}': {len(keys)} key poses at {speed:g} deg/s (sequence file {seq})")
    if dry_run:
        out = cli("compilation", "compile", seq, check=False)
        print("  compiled OK — nothing moved" if "id" in json.dumps(out) and "rejected" not in json.dumps(out).lower()
              else f"  compile result: {json.dumps(out)[:800]}")
        return
    a = arm_state()
    if a["mode"] != "holding":
        sys.exit(f"arm is {a['mode']}; enable it first (hebbian-rua enable arm)")
    first = keys[0]["joints_degrees"]
    off = max(abs(x - y) for x, y in zip(first, [math.degrees(j) for j in a["measured_joints"]]))
    print(f"  the arm will first move {off:.0f} deg (largest joint) to the recording's start pose")
    out = cli("action-sequence", "run", seq, "--expected-revision", f"{ARM}={a['revision']}", check=False)
    print("  result:", json.dumps(out)[:600])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record"); r.add_argument("name"); r.add_argument("--hand", action="store_true")
    p = sub.add_parser("play"); p.add_argument("name"); p.add_argument("--speed", type=float, default=30.0)
    p.add_argument("--dry-run", action="store_true")
    sub.add_parser("list")
    s = sub.add_parser("show"); s.add_argument("name")
    a = ap.parse_args()
    if a.cmd == "record":
        record(a.name, a.hand)
    elif a.cmd == "play":
        play(a.name, a.speed, a.dry_run)
    elif a.cmd == "list":
        for f in sorted(MOTIONS.glob("*.json")):
            d = json.loads(f.read_text()); sm = d["samples"]
            print(f"{f.stem:<20} {sm[-1]['t']:6.1f} s  {len(keyframes(sm)):3d} key poses  {'hand' if d.get('hand') else 'driven'}")
    elif a.cmd == "show":
        d = json.loads((MOTIONS / f"{a.name}.json").read_text())
        for k in keyframes(d["samples"]):
            print(f"t={k['t']:6.2f}s  joints={k['joints_degrees']}  gripper={k['gripper_opening']}")


if __name__ == "__main__":
    main()
