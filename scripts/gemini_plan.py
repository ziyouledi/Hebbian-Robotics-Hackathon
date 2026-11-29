"""Gemini as the brain: "make me a coffee" -> plan of tasks/*.json -> run them via scripts/run_task.py.

  .venv/bin/python scripts/gemini_plan.py "make me a coffee" --no-vision                 # plan only
  .venv/bin/python scripts/gemini_plan.py "make me a coffee" --no-vision --execute offline
  .venv/bin/python scripts/gemini_plan.py "put the coffee bag in the cup" --execute dry-run
With the overview frame (needs LiveKit) and live execution (asks for confirmation unless --yes):
  set -a; source .livekit.env; set +a
  uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy --with pydantic \
      --with google-genai python -I scripts/gemini_plan.py "make me a coffee" --execute live
Each task runs as its own run_task.py subprocess (same interpreter); execution stops on the first failed task.
Plan + per-task exit codes: /tmp/rua-agent/plans/<run>/plan.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hackathon.real.planner import MODE_FLAG, PlanError, execute_plan, format_plan, load_catalogue, plan  # noqa: E402


def load_env(*files: str) -> None:
    import os

    for f in files:
        fp = ROOT / f
        if not fp.exists():
            continue
        for line in fp.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def grab_frame(rig_path: str):
    """One overview frame via LiveKit, or None (with a warning) if unavailable."""
    try:
        from hackathon.real.overview import LiveKitOverview
        from hackathon.real.rig import Rig

        ov = LiveKitOverview.from_rig(Rig.load(rig_path), identity_prefix="cc-planner", first_frame_timeout=10.0)
        try:
            return ov.frames(1, settle=0.3)[-1]
        finally:
            ov.close()
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: no overview frame ({type(e).__name__}: {str(e)[:120]}); planning without vision", flush=True)
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("instruction")
    ap.add_argument("--execute", choices=sorted(MODE_FLAG), default=None, help="run the plan (default: plan only)")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation for --execute live")
    ap.add_argument("--no-vision", action="store_true", help="do not send an overview frame")
    ap.add_argument("--model", default=None)
    ap.add_argument("--rig", default="configs/rig.json")
    ap.add_argument("--run", default=time.strftime("%H%M%S"))
    a = ap.parse_args()
    load_env(".env", ".livekit.env")

    cat = load_catalogue()
    frame = None if a.no_vision else grab_frame(a.rig)
    try:
        p = plan(a.instruction, cat, frame, model=a.model)
    except PlanError as e:
        print(f"PLAN REJECTED: {e}")
        return 3
    print(format_plan(p, a.instruction), flush=True)
    out = Path(f"/tmp/rua-agent/plans/{a.run}")
    out.mkdir(parents=True, exist_ok=True)
    rec = {"instruction": a.instruction, "model": p.model, "latency_s": p.latency_s, "used_frame": p.used_frame,
           "summary": p.summary, "steps": [asdict(s) for s in p.steps], "mode": a.execute, "results": []}
    (out / "plan.json").write_text(json.dumps(rec, indent=1))
    if not a.execute or not p.steps:
        return 0
    if a.execute == "live" and not a.yes:
        if input(f"Run {len(p.steps)} task(s) LIVE on the arm? [y/N] ").strip().lower() not in ("y", "yes"):
            print("aborted by user")
            return 1
    rec["results"] = execute_plan(p, a.execute, a.run, log=lambda m: print("\n" + m, flush=True))
    (out / "plan.json").write_text(json.dumps(rec, indent=1))
    rc = next((r["rc"] for r in rec["results"] if r["rc"] != 0), 0)
    print("\nPLAN " + ("DONE" if rc == 0 else "STOPPED") + "  " +
          "  ".join(f"{r['task']}:{'ok' if r['rc'] == 0 else 'rc' + str(r['rc'])}({r['s']}s)" for r in rec["results"])
          + f"  files: {out}")
    return 0 if rc == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
