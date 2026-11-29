"""How good is Gemini's world-coordinate judgement, and is it improving? (no arm motion, no Gemini calls)

Prints: pair dataset spans, the current camera model's world error on all pairs, a fresh refit (focal free only when
the spans allow) with leave-one-group-out world error, the refit history (motions/ovcal/selfcal_refits.jsonl),
per-object bias LOO (motions/ovcal/gemini_bias.json) and logged user corrections. Plot -> --plot PNG.

  .venv/bin/python scripts/gemini_selfcal_report.py [--refit] [--plot motions/gemini_log/selfcal_report.png]
  (--refit appends to selfcal_refits.jsonl and writes motions/ovcal/camera_pose_selfcal_candidate.json ONLY if the
   LOO error beats the current model; promoting it requires re-running scripts/fit_gemini_bias.py in the same step)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hackathon.real import selfcal  # noqa: E402
from hackathon.real.camera_pose import load_pose  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--plot", default="")
    a = ap.parse_args(argv)
    pairs = selfcal.all_pairs()
    src = {}
    for p in pairs:
        src[p["source"]] = src.get(p["source"], 0) + 1
    print(f"pairs: {len(pairs)} {src} spans {selfcal.spans([p['xyz_mm'] for p in pairs])} "
          f"free-focal gate {selfcal.FREE_F} -> {selfcal.free_focal_ok([p['xyz_mm'] for p in pairs])}")
    cur = selfcal.loo_current(load_pose(), pairs)
    print(f"current camera_pose_gemini.json: world xy error on pairs rms {cur['mm_rms']} mm, median {cur['mm_median']} mm (in-sample)")
    if a.refit:
        rec = selfcal.refit_and_record()
    else:
        r = selfcal.refit_from_pairs(pairs)
        rec = {k: v for k, v in r.items() if k != "cam"}
    print(f"refit: focal {'FREE' if rec['focal_free'] else 'pinned'} f={rec['focal_px']} reproj {rec['rms_px']} px, "
          f"LOO world {rec['loo_mm_rms']} mm rms (max {rec['loo_mm_max']}), n={rec['n']} groups={rec['n_groups']}"
          + (f" -> improves={rec['improves']} candidate={rec['candidate']}" if a.refit else ""))
    hist = [json.loads(l) for l in selfcal.REFITS.read_text().splitlines()] if selfcal.REFITS.exists() else []
    print(f"refit history ({len(hist)}):")
    for h in hist:
        print(f"  {h['time']} n={h['n']} f={h['focal_px']} ({'free' if h['focal_free'] else 'pinned'}) LOO {h['loo_mm_rms']} mm "
              f"vs current {h['current_model_mm_rms']} mm improves={h['improves']}")
    try:
        bias = json.loads((ROOT / "motions/ovcal/gemini_bias.json").read_text())
        print(f"per-object bias (fitted {bias.get('fitted_at')}):")
        for k, v in bias["objects"].items():
            print(f"  {k:16s} n={v.get('n')} scenes={v.get('n_scenes')} offset {[round(x, 1) for x in v.get('offset', [])]} "
                  f"LOO {v.get('loo_rms') and round(v['loo_rms'], 1)} mm {v.get('confidence')} user_adjust {v.get('user_adjust_mm')}")
    except Exception as e:  # noqa: BLE001
        print(f"bias: {e}")
    ua = selfcal.load_rows(kind="user_adjust")
    gr = selfcal.load_rows(kind="grasp")
    print(f"user corrections logged: {len(ua)}; grasp samples: {len(gr)}")
    for r in ua:
        print(f"  {r['time']} {r['object']} {r['adjust_mm']} {r.get('note', '')}")
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        xs = list(range(len(hist))) + [len(hist)]
        ys = [h["loo_mm_rms"] for h in hist] + [rec["loo_mm_rms"]]
        cs = [h["current_model_mm_rms"] for h in hist] + [cur["mm_rms"]]
        ax.plot(xs, ys, "o-", label="refit LOO world error (mm)")
        ax.plot(xs, cs, "s--", label="current model error on pairs (mm)")
        ax.set_xlabel("refit #"); ax.set_ylabel("mm"); ax.set_title("Gemini world-coordinate accuracy (overview)")
        ax.legend(); fig.tight_layout(); fig.savefig(a.plot, dpi=120)
        print(f"plot -> {a.plot}")


if __name__ == "__main__":
    main()
