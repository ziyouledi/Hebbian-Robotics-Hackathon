"""Generate spoken Singlish kopitiam orders with Seed's seed-audio-1.0 (voice from a text description).

macOS `say` voices read "teh C siew dai" from English spelling and sound nothing like a
Singaporean; seed-audio renders the description ("Singaporean uncle, strong local accent")
convincingly, so these clips are a better stand-in for real customers. Still synthetic:
re-check with a few real recordings on site.

    # needs VOLC_ASR_API_KEY in .env (the same key works for seed-audio)
    .venv/bin/python scripts/gen_singlish_orders.py       # → artifacts/singlish_orders/*.mp3 + manifest.json
"""

from __future__ import annotations

from dotenv import load_dotenv

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
import urllib.request

URL = "https://openspeech.bytedance.com/api/v3/tts/create"

SPEAKERS = {
    "uncle": "新加坡男子1（五十多岁的新加坡华人大叔，说很地道的 Singlish，新加坡本地口音很重，语速偏快）",
    "girl": "新加坡女子1（二十多岁的新加坡华人女生，说地道的 Singlish，新加坡口音明显，语气轻松）",
    "indian": "新加坡男子1（四十多岁的新加坡印度裔男子，说地道的 Singlish，新加坡印度裔口音）",
}

# Fixed before the first run. Expected id None = not on the menu, must not be ordered.
# Note (11-28): siew dai / ga dai are about sugar, not milk; the menu now names milk levels in
# English. The "siew dai"/"ga dai" lines below were labelled with the old mapping and are kept
# for the audio, but their labels are not ground truth any more (ga dai is not on the menu).
PHRASES: list[tuple[str | None, str]] = [
    ("teh_o", "Uncle, teh O one."),
    ("teh_o", "One teh O, thanks ah."),
    ("teh_o", "Teh O kosong, takeaway."),
    ("teh_o", "Can I have teh O please?"),
    ("teh_o", "Auntie, teh O peng."),
    ("teh_c_less_milk", "Uncle, one teh C siew dai."),
    ("teh_c_less_milk", "Teh C siew dai, thanks ah."),
    ("teh_c_less_milk", "Auntie, teh C siew dai one, takeaway hor."),
    ("teh_c_less_milk", "Can I get teh C siew dai?"),
    ("teh_c_less_milk", "One teh C, less milk please."),
    ("teh_c", "Uncle, teh C one."),
    ("teh_c", "One teh C, thanks ah."),
    ("teh_c", "Teh C, takeaway."),
    ("teh_c", "Auntie, can give me teh C?"),
    ("teh_c", "Normal teh C can?"),
    ("teh_c_more_milk", "Uncle, teh C ga dai one."),
    ("teh_c_more_milk", "One teh C ga dai, thanks ah."),
    ("teh_c_more_milk", "Teh C ga dai, takeaway hor."),
    ("teh_c_more_milk", "Auntie, teh C more milk can?"),
    ("teh_c_more_milk", "Teh C extra milk please."),
    (None, "Uncle, kopi O kosong one."),
    (None, "One kaya toast set, thanks."),
    (None, "Auntie, how much ah?"),
    (None, "Milo dinosaur one."),
]


def synth(key: str, speaker: str, text: str) -> bytes:
    body = {
        "model": "seed-audio-1.0",
        "text_prompt": f"{SPEAKERS[speaker]}在 kopitiam 柜台随意地点单：“{text}”",
        "audio_config": {"format": "mp3", "sample_rate": 24000},
    }
    req = urllib.request.Request(URL, data=json.dumps(body, ensure_ascii=False).encode(),
                                 headers={"Content-Type": "application/json", "X-Api-Key": key})
    for attempt in range(3):
        try:
            data = json.loads(urllib.request.urlopen(req, timeout=120).read())
            if data.get("audio"):
                return base64.b64decode(data["audio"])
            raise RuntimeError(str(data)[:200])
        except Exception:  # noqa: BLE001 — retry transient failures
            if attempt == 2:
                raise
            time.sleep(3)
    raise AssertionError


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("artifacts/singlish_orders"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    load_dotenv()
    key = os.environ["VOLC_ASR_API_KEY"]
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for spk in SPEAKERS:
        for i, (exp, text) in enumerate(PHRASES):
            jobs.append({"file": f"{spk}_{i:02d}.mp3", "speaker": spk, "expected": exp, "text": text})

    def run(job):
        path = args.out / job["file"]
        if not path.exists():
            path.write_bytes(synth(key, job["speaker"], job["text"]))
        return job

    with ThreadPoolExecutor(args.workers) as pool:
        done = list(pool.map(run, jobs))
    (args.out / "manifest.json").write_text(json.dumps(done, indent=2, ensure_ascii=False))
    print(f"{len(done)} clips in {args.out}")


if __name__ == "__main__":
    main()
