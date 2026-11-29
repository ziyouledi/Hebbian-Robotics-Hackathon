# Hebbian-Robotics-Hackathon

Project repository for **Hebbian x Gemini Robotics and Physical AI Hackathon 2026** (RUA SDK + Google Gemini + SO-101).

## Local Setup (Apple Silicon macOS 14+)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[sim,vision]"
cp .env.example .env
# Fill in GEMINI_API_KEY in .env
```

### Liquid Segmentation Weights (optional)

The vision pipeline (`src/hackathon/vision.py`) auto-loads a LabPics-trained liquid segmentation model from `artifacts/liquid_seg.onnx` when present. Weights are **not** in Git; download them from the GitHub Release:

```bash
gh release download liquid-seg-v1 -R ziyouledi/Hebbian-Robotics-Hackathon -D artifacts/
shasum -a 256 artifacts/liquid_seg.onnx
# expect 23e1e3e22dcbabc4aa33bf906ac9db0609e8958ca5eb35334c66ff38d4686ea1
```

Without the file, `mode="auto"` falls back to blue-backdrop / reference detection.

- Model: ResNet18 U-Net, input `1x3x256x256` → mask `1x1x256x256`, ONNX opset 17 (53.5 MB)
- Trained on real LabPics Medical photos ([Zenodo 4736111](https://zenodo.org/records/4736111)): val IoU 0.639, Dice 0.780, meniscus-height MAE 10.95%
- ~24 ms / frame on Mac CPU (OpenCV DNN)
- Provenance and full metrics: `configs/labpics_liquid_metrics.json`. To retrain, see `scripts/train_labpics_liquid.py` and `slurm/train_labpics_liquid.sbatch` (the dataset downloads automatically from Zenodo).

### Run the Gemini Agent

Start a local RUA station (`rua serve ...`), then run:

```bash
source .venv/bin/activate
python -m hackathon.agent --model <GEMINI_MODEL_ID> --camera sim_overview "Pick up the block"
```

### Phone Ordering (scan QR, tap or speak)

Off by default; the simulator and HUD do not need it. With `--order-port 8090` the HUD also starts a
phone ordering server on that port and can open a Cloudflare quick tunnel to it. Only the ordering routes live on 8090, so the tunnel never exposes the
HUD's `/api/stop`, `/api/roi` or camera stream.

```bash
brew install cloudflared ffmpeg            # once
pip install -e ".[sim,vision,order]"
python -m hackathon.hud_server --level-camera "<iPhone camera name>" --order-port 8090 --tunnel
# open http://127.0.0.1:8080, the QR code for customers is in the left panel
```

- Tap a drink: queued directly with its `target_fill_ratio` from `configs/menu.json`.
- Hold to talk (live, default when `SEED_RT_APP_ID` / `SEED_RT_ACCESS_TOKEN` are set): the phone streams
  its microphone over `/ws/live` to Seed realtime, which answers by voice like a kopitiam uncle and calls
  `place_order(drink, milk)`; that call is what puts the drink in the queue. 11-28 on 12 representative
  Singlish TTS clips (tea and coffee, sugar words, one off-menu question): 11/12 right, speaking ~0.3 s and
  ordering ~0.7 s after release. `scripts/live_order_smoke.py <clip>` exercises it without a phone.
- Hold to talk (fallback when live is unavailable): a model listens to the clip and returns up to three menu candidates (Gemini when
  `GEMINI_API_KEY` is set, otherwise Ark `doubao-seed-2-0-lite`); the customer confirms one, or
  picks among several, before it is queued. `VOICE_PIPELINE=asr+text` switches to Seed ASR
  followed by a text model.
- 11-28 on 72 synthetic Singlish clips: listening directly got 55/60 orders right and rejected
  12/12 off-menu phrases but Ark took 6-21 s per clip; ASR + text took ~5.5 s but got 40/60.
  First thing on site: `scripts/voice_order_eval.py --only audio:gemini --only asr+text --workers 1`.
- Orders run one at a time. Before each one the HUD says which cup to set out (plain water, for teh and
  kopi) and waits for "Cup ready"; then the item's steps from `configs/menu.json` run under one lease:
  `steep_tea_bag(beverage="tea" | "coffee")`, then `pour_milk_until` for the C drinks.
- Try the phone page without the robot: `python -m hackathon.order_server --fake-robot --tunnel`.
- Voice accuracy check: `scripts/gen_singlish_orders.py` makes Singlish clips with Seed TTS,
  `scripts/voice_order_eval.py` scores the pipelines on them.

## Cluster Setup (`soc-cluster`, NUS SoC Slurm)

1. Sync code from Mac:
   ```bash
   bash scripts/sync_to_cluster.sh
   ```
2. On `soc-cluster`, environment lives at `~/software/rua-stack/.venv` and outputs go to `~/data/hebbian-hackathon/`.
3. Submit GPU jobs via Slurm:
   ```bash
   sbatch slurm/train_template.sbatch
   ```
