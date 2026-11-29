"""Grab one overview frame, locate all scene objects with ONE Gemini call, print px + robot XY, save annotated image.

No arm motion. Examples:
  uv run -q --no-sync --with livekit --with livekit-api python scripts/gemini_locate.py
  .venv/bin/python scripts/gemini_locate.py --image /tmp/rua-agent/gem/f_1.jpg --z cup_opening=130 --z pink_plate=101
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from hackathon.real.gemini_scene import DEFAULT_MAX_WIDTH, DEFAULT_THINKING, locate_scene_ex  # noqa: E402


def load_env(*names: str) -> None:
    for n in names:
        fp = ROOT / n
        if fp.exists():
            for line in fp.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="use this image instead of grabbing a live overview frame")
    ap.add_argument("--objects", help="comma-separated labels (default: all DEFAULT_OBJECTS)")
    ap.add_argument("--model", help="default: $GEMINI_LOCATE_MODEL, then gemini_scene default")
    ap.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    ap.add_argument("--crop", help="u0,v0,u1,v1 workspace crop in full-frame px")
    ap.add_argument("--thinking", default=str(DEFAULT_THINKING), help="0 (budget), minimal/low/..., or 'none'")
    ap.add_argument("--timeout", type=float, default=6.0)
    ap.add_argument("--z", action="append", default=[], help="object height for XY mapping: MM or label=MM")
    ap.add_argument("--out", default="/tmp/rua-agent/gem/gemini_locate.jpg")
    a = ap.parse_args()
    load_env(".env", ".livekit.env")

    if a.image:
        im = cv2.imread(a.image)
        if im is None:
            sys.exit(f"cannot read {a.image}")
    else:
        from hackathon.real.overview import LiveKitOverview
        from hackathon.real.rig import Rig
        ov = LiveKitOverview.from_rig(Rig.load())
        try:
            im = ov.frames(1, settle=0.3)[-1]
        finally:
            ov.close()
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(Path(a.out).with_name("gemini_locate_raw.jpg")), im)

    th: str | int | None = None if a.thinking == "none" else (int(a.thinking) if a.thinking.lstrip("-").isdigit() else a.thinking)
    crop = [int(v) for v in a.crop.split(",")] if a.crop else None
    objs = a.objects.split(",") if a.objects else None
    r = locate_scene_ex(im, objs, model=a.model, max_width=a.max_width, crop=crop, thinking=th, timeout_s=a.timeout)

    geo = None
    zdef, zmap = None, {}
    for s in a.z:
        if "=" in s:
            k, v = s.split("=", 1)
            zmap[k] = float(v)
        else:
            zdef = float(s)
    try:
        from hackathon.real.overview import OverviewGeometry
        from hackathon.real.rig import Rig
        geo = OverviewGeometry.from_rig(Rig.load())
    except Exception as e:  # noqa: BLE001
        print(f"(no homography: {e})")

    print(f"model {r.model}  latency {r.latency_s:.2f} s  attempts {r.attempts}" + (f"  ERROR {r.error}" if r.error else ""))
    print(f"{'label':<14} {'u':>7} {'v':>7} {'conf':>5}   robot XY mm @ z")
    a_im = im.copy()
    for lb, (u, v, c) in r.points.items():
        xy = ""
        if geo is not None:
            z = zmap.get(lb, zdef if zdef is not None else geo.z_ref)
            x, y = geo.xy([u, v], z)
            xy = f"({x:7.1f}, {y:7.1f}) @ z{z:g}"
        print(f"{lb:<14} {u:7.1f} {v:7.1f} {c:5.2f}   {xy}")
        cv2.drawMarker(a_im, (int(u), int(v)), (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(a_im, lb, (int(u) + 8, int(v) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(a_im, f"{r.model} {r.latency_s:.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, a_im)
    print(f"annotated -> {a.out}")
    return 0 if r.points else 1


if __name__ == "__main__":
    sys.exit(main())
