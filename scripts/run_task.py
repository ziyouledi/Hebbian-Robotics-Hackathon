"""Run a declarative task (tasks/<TASK>.json) built from hackathon.real.skills.

  .venv/bin/python scripts/run_task.py cup_to_macbook --offline              # fake arm + synthetic overview, no I/O
  .venv/bin/python scripts/run_task.py bag_into_cup --dry-run                # real state/preview reads, NO motion
  .venv/bin/python scripts/run_task.py pour_black_cup --until grasp --set pour_z=150
  .venv/bin/python scripts/run_task.py cup_to_macbook --from place --state /tmp/rua-agent/tasks/<run>/state.json
Live (overview needs LiveKit):
  set -a; source .livekit.env; set +a
  uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy --with pydantic \
      --with google-genai python -I scripts/run_task.py cup_to_macbook --dry-run
Frames, log, state.json, result.json: /tmp/rua-agent/tasks/<task>_<run>/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hackathon.real.rig import Rig, Rua  # noqa: E402
from hackathon.real.skills import Ctx, default_point_fn  # noqa: E402
from hackathon.real.tasks import load_task, parse_set, run_task  # noqa: E402


def load_env(*files: str) -> None:
    """KEY=VALUE files -> os.environ (setdefault; values never printed). As grasp_bag.py."""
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


def build_offline(task: dict, rig: Rig, out: Path, params: dict) -> Ctx:
    from hackathon.real.fakes import FakeArm, FakeScene, fake_point_fn
    from hackathon.real.overview import OverviewGeometry

    off = task.get("offline", {})
    arm = FakeArm(start=off.get("start_mm", (300, 20, 120)), opening=off.get("opening", 0.5))
    geo = OverviewGeometry.from_rig(rig)
    scene = FakeScene(rig, geo, off.get("feature_px"), arm, handle_off_radial_deg=float(params.get("_fake_handle_deg", 0)))
    g120 = OverviewGeometry(geo.H, 120.0, geo.kz)   # clear cup: the fallback XY seen by a fake Gemini
    pts = {"cup_opening": g120.px([274.0, -21.0], 87.0), "pink_plate": g120.px([274.0, -21.0], 12.0)}
    return Ctx(rig, arm, scene, out, point_fn=fake_point_fn(pts), params=params, sleep=lambda s: None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--dry-run", action="store_true", help="real arm reads (state, preview-pose); no motion")
    ap.add_argument("--offline", action="store_true", help="fake arm + synthetic overview (implies dry run)")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--until", default=None)
    ap.add_argument("--set", action="append", default=[], help="KEY=VAL task param override (JSON or a,b,c)")
    ap.add_argument("--state", default=None, help="state.json to resume from (with --from)")
    ap.add_argument("--run", default=time.strftime("%H%M%S"))
    ap.add_argument("--rig", default="configs/rig.json")
    ap.add_argument("--no-overview", action="store_true")
    a = ap.parse_args()
    task = load_task(a.task)
    params = {**task.get("params", {}), **parse_set(a.set)}
    out = Path(f"/tmp/rua-agent/tasks/{task['name']}_{a.run}")
    rig = Rig.load(a.rig)
    ov = None
    if a.offline:
        ctx = build_offline(task, rig, out, params)
    else:
        load_env(".env", ".livekit.env")
        if not a.no_overview:
            try:
                from hackathon.real.overview import LiveKitOverview

                ov = LiveKitOverview.from_rig(rig)
            except Exception as e:  # noqa: BLE001
                print(f"WARNING: no overview camera ({type(e).__name__}: {e})", flush=True)
        ctx = Ctx(rig, Rua(rig, dry_run=a.dry_run), ov, out, point_fn=default_point_fn, params=params)
        ctx.arm._arm.sink = ctx.sink
    if a.state:
        ctx.load_state(Path(a.state))
    try:
        rep = run_task(task, ctx, start=a.start, until=a.until)
    finally:
        ctx.close()
        if ov is not None:
            ov.close()
    print("=" * 70)
    for c in rep["commands"]:
        if c["kind"] != "preview-pose":
            print(f"[{c['skill']}] {c['cmd']}")
    print("=" * 70)
    print(f"RESULT {rep['result']} {json.dumps(rep.get('abort')) if rep.get('abort') else ''}  files: {out}")
    return 0 if rep["result"] != "ABORT" else 2


if __name__ == "__main__":
    sys.exit(main())
