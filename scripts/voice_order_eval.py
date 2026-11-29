"""Compare spoken-order pipelines on the same clips (see scripts/gen_singlish_orders.py).

  asr+text : Seed ASR transcript → chat model maps the text to menu candidates
  audio    : an audio-capable Seed model listens to the clip and returns candidates directly

    # keys come from .env: VOLC_ASR_API_KEY, ARK_API_KEY (and GEMINI_API_KEY for audio:gemini)
    .venv/bin/python scripts/voice_order_eval.py                       # all pipelines
    .venv/bin/python scripts/voice_order_eval.py --only audio:doubao-seed-2-0-mini-260428
    .venv/bin/python scripts/voice_order_eval.py --only audio:gemini --only asr+text --workers 1   # on site, needs GEMINI_API_KEY

Reported per pipeline: top-1 correct, correct among candidates, how often only one
candidate is offered, off-menu clips correctly rejected, latency p50/p90.
"""

from __future__ import annotations

from dotenv import load_dotenv

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hackathon.asr import transcribe_audio  # noqa: E402
from hackathon.menu import load_menu  # noqa: E402
from hackathon.order_parse import parse_order, parse_order_audio  # noqa: E402

PIPELINES = ["asr+text", "audio:doubao-seed-2-0-lite-260428", "audio:doubao-seed-2-0-mini-260428"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, default=Path("artifacts/singlish_orders"))
    ap.add_argument("--only", action="append", help="pipeline name(s) to run")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path("logs/voice_order_eval.json"))
    args = ap.parse_args()
    load_dotenv()
    menu = load_menu()
    clips = json.loads((args.clips / "manifest.json").read_text())

    def run(pipe: str, clip: dict) -> dict:
        audio = (args.clips / clip["file"]).read_bytes()
        t0 = time.time()
        try:
            if pipe == "asr+text":
                r = parse_order(transcribe_audio(audio, hotwords=menu.asr_hotwords), menu)
            elif pipe == "audio:gemini":
                os.environ["AUDIO_PROVIDER"] = "gemini"
                r = parse_order_audio(audio, menu)
            else:
                os.environ["AUDIO_PROVIDER"] = "ark"
                os.environ["ARK_AUDIO_MODEL"] = pipe.split(":", 1)[1]
                r = parse_order_audio(audio, menu)
            ids, heard, err = [c.item.id for c in r.candidates], r.heard, None
        except Exception as exc:  # noqa: BLE001
            ids, heard, err = [], "", str(exc)[:200]
        exp = clip["expected"]
        return {**clip, "pipeline": pipe, "heard": heard, "candidates": ids, "secs": round(time.time() - t0, 2),
                "error": err, "top1": (ids[:1] == [exp]) if exp else not ids, "in_list": (exp in ids) if exp else not ids}

    rows = []
    for pipe in args.only or PIPELINES:
        with ThreadPoolExecutor(args.workers) as pool:
            rows += list(pool.map(lambda c: run(pipe, c), clips))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2, ensure_ascii=False))

    for pipe in args.only or PIPELINES:
        rs = [r for r in rows if r["pipeline"] == pipe]
        on = [r for r in rs if r["expected"]]
        off = [r for r in rs if not r["expected"]]
        secs = sorted(r["secs"] for r in rs)
        print(f"\n== {pipe}")
        print(f"  top-1 correct {sum(r['top1'] for r in on)}/{len(on)} | correct among candidates "
              f"{sum(r['in_list'] for r in on)}/{len(on)} | single candidate offered "
              f"{sum(len(r['candidates']) == 1 for r in on)}/{len(on)} | off-menu rejected "
              f"{sum(r['top1'] for r in off)}/{len(off)} | errors {sum(1 for r in rs if r['error'])}")
        print(f"  latency p50 {secs[len(secs) // 2]}s p90 {secs[int(len(secs) * 0.9)]}s")
        for r in rs:
            if not r["in_list"] or r["error"]:
                print(f"  ✗ {r['file']:14} {r['text']!r:45} heard={r['heard']!r} got={r['candidates']} {r['error'] or ''}")


if __name__ == "__main__":
    main()
