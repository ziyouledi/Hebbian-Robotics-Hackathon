<p align="center">
  <img src="docs/media/title.jpg" width="820" alt="Ah Huat Barista: 阿发咖啡厅, SO-101 robot barista">
</p>

<h3 align="center">A kopitiam auntie in robot form: order Kopi in Singlish, an SO-101 arm makes it.</h3>

<p align="center">
  <a href="https://www.youtube.com/watch?v=oEAKpeHmhR0"><b>▶ 1-minute demo</b></a> ·
  <a href="docs/SUBMISSION.md">Full write-up &amp; iteration log</a> ·
  <a href="src/hackathon/real/README.md">Real-arm notes</a> ·
  Built at the <b>Hebbian × Gemini Robotics &amp; Physical AI Hackathon 2026</b>
</p>

<p align="center">
  <img alt="Hebbian RUA" src="https://img.shields.io/badge/Hebbian-RUA%200.1.11-1f5c4a">
  <img alt="Gemini" src="https://img.shields.io/badge/Google-Gemini-4285F4">
  <img alt="SO-101" src="https://img.shields.io/badge/arm-SO--101-c8462b">
  <img alt="MuJoCo" src="https://img.shields.io/badge/sim-MuJoCo-555">
  <img alt="LiveKit" src="https://img.shields.io/badge/video-LiveKit-ff6b6b">
</p>

---

<img src="docs/media/mascot.png" width="120" align="right" alt="Auntie mascot">

**Ah Huat Barista (阿发咖啡厅)** is a Singapore coffee shop counter run by a hobby-grade 5-DOF arm. A customer scans a QR
code, says *"Auntie, one Kopi C!"*, and the order goes through a Gemini planner to skills on a real SO-101 driven by
Hebbian's RUA station. Two cameras watch the table: Gemini finds the objects, and colour tags plus a calibrated
homography turn its pixels into millimetres. Every motion is previewed, checked against its `CommandResult` and
gated on what the encoders actually measured, because this arm sags 4 to 10 mm under its own weight.

<table>
<tr>
<td width="50%"><img src="docs/media/kopitiam.jpg" alt="kopitiam counter"></td>
<td width="50%"><img src="docs/media/order.jpg" alt="hold to order in Singlish"></td>
</tr>
<tr>
<td align="center"><sub>The shop: 8 kopitiam drinks, each a list of skill steps with its own milk fill target (<code>configs/menu.json</code>)</sub></td>
<td align="center"><sub>Scan, hold, speak Singlish: the auntie answers and places the order</sub></td>
</tr>
</table>

## On the real arm

<table>
<tr>
<td width="50%"><img src="docs/media/bag_drop.gif" alt="bag pick and drop, 4x"></td>
<td width="50%"><img src="docs/media/pour.gif" alt="scoop grasp and carry, 4x"></td>
</tr>
<tr>
<td align="center"><sub><b>Bag drop</b> (run B5): pick the drip bag off the rack, carry, release into the clear cup. 4×</sub></td>
<td align="center"><sub><b>Scoop</b>: grasp by the green-taped handle, lift it off the box, carry it over the cup. 4×</sub></td>
</tr>
</table>

Real SO-101, 29 Nov 2026. Details and logs for every run are in [`docs/SUBMISSION.md`](docs/SUBMISSION.md#results-real-so-101-2026-11-29).

| What | Result |
|---|---|
| Bag drop, taught pose (`scripts/taught_bag.py`) | B1 and B5: bag landed inside the cup (B5 logged `BAG_DROPPED`) |
| Pour and return (`scripts/taught_cup_to_plate.py`) | 4 pours (A10, A11, A13, A16). Measured wrist roll +119.6° against a 120° command; A16 had no handle slip |
| Bag drop, fully autonomous (`scripts/grasp_bag.py`) | 1/1, about 50 s end to end, drop cup located by Gemini |
| Gemini scene locate (`gemini-3.8-flash`, thinking off) | 2.7 s per call on the bench, 1 to 6 px error, 7 objects in one call |
| Singlish voice order (Seed realtime) | 11/12 test clips right; order placed ~0.7 s after the customer lets go |
| Liquid segmentation (ResNet18 U-Net, ONNX) | val IoU 0.639, Dice 0.780; ~24 ms per frame on a laptop CPU |
| Unit tests (`pytest tests/real`, fake arm, no hardware) | 182 passed |

## How it works

```
 phone (QR + mic)                       overview phone      wrist cam
      │  Singlish speech                  (LiveKit)        (rua serve)
      ▼                                        │                │
 order_server ──► Seed realtime "auntie"       └───────┬────────┘
      │           place_order(drink, milk)             ▼
      ▼                                     Perception: HSV tags + homography
 order queue ──► Gemini planner ──► tasks/*.json      + parallax kz, Gemini one-shot
                 (order → plan)          │            scene locate, BumpDetector
                                         ▼                     │
                     Skills: preflight → locate → grasp → lift → carry / pour → drop → retreat
                     Reacher: command → read measured pose → re-command (sag feed-forward)
                     Gates: encoder & overview residual ≤ 3 mm, stopped_short on close, slip
                                         │
                                         ▼
                     Hebbian RUA station: lease, preview-pose, --expected-revision,
                     CommandResult (completed / was_limited / stopped_short)
                                         │
                                         ▼
                                   SO-101 (real)
```

**1. Ordering.** `order_server.py` serves the phone page on its own port, so the public tunnel never reaches the
HUD's `/api/stop` or camera routes. Hold-to-talk streams the mic over `/ws/live` to a realtime voice model that
answers like a kopitiam auntie and calls `place_order(drink, milk)`; that tool call is the only way a drink enters
the queue. If realtime is down, Gemini listens to the clip and returns up to three menu candidates for the customer
to confirm (55/60 right, 12/12 off-menu phrases rejected on 72 synthetic Singlish clips).

**2. Gemini as the brain.** `real/planner.py` turns an order into a plan over `tasks/*.json`; `run_task` runs it.
`real/gemini_scene.py` points at every object in one call (`[y, x]` in 0 to 1000, mapped back through the ROI crop).
We benchmarked eight Gemini models on the same prompt and picked `gemini-3.8-flash` with thinking off: default
thinking took 14 to 23 s per locate, and the smallest models invented objects. The skills are also exposed as RUA
`RobotTools` (`real/tools.py`) and through an MCP server (`mcp_barista.py`).

**3. Measure, don't trust.** The commanded z sags 4 to 10 mm, so every target is in *measured* tool coordinates:
send, read the encoder pose, re-command with the error, and carry the residual forward. z always finishes on a
downward move and is held constant near the object, so the arm never presses a cup away.

**4. The camera is a metric sensor.** A 7-point grid (`scripts/ov_calib.py`) fits a homography from tool XY to the
fingertip marker with ≤ 1.5 mm error. A parallax term `kz` (px per mm of height) places features that sit above or
below the calibration plane. If the phone is bumped, `BumpDetector` stops with "overview camera moved?".

**5. Gates, not hope.** Each phase has a measurable gate. For the gripper close, `stopped_short` is the *success*
signal (the jaws hit something), and the opening must stay above ~0.02 after the lift or the cup goes back down. A
failed gate raises `SkillAbort` with an instruction for the human; if the arm is holding something it keeps holding.

**6. Knowing when the cup is full.** The arm needs to stop at the line without stickers on a cup that goes to the
customer. A U-Net trained on public LabPics photos finds the liquid zero-shot on our cup, and the cup's own rim is
the ruler: depth over rim width, `q = d / a`, maps to millilitres, so the reading survives camera moves.

<p align="center"><img src="docs/media/liquid_level.png" width="820" alt="input, segmentation, rim-normalised volume"></p>

<table>
<tr>
<td width="45%"><img src="docs/media/pour_anim.jpg" alt="the arm stops at the line"></td>
<td>The closed pour loop (<code>pour_milk_until</code>) runs in the MuJoCo barista scene with wrist-camera servoing.
Weights: <code>artifacts/liquid_seg.onnx</code> from the <code>liquid-seg-v1</code> release (see Setup); training
script <code>scripts/train_labpics_liquid.py</code>, run on the NUS SoC Slurm cluster.</td>
</tr>
</table>

## Honest limitations

- **Gemini's points are not yet accurate enough to grasp from on their own.** The overview phone moved during the
  day, so without a fresh calibration Gemini's pixel-to-robot mapping was 25 to 50 mm off. The successful runs used
  hand-taught poses with small human corrections, and every Gemini prediction is logged next to the pose actually
  used (`motions/gemini_log/`).
- On the real arm the pour is a motion without liquid; the liquid-level loop is closed in simulation only.
- Next: automatic re-calibration (`scripts/auto_calib.py`) so Gemini's points can replace taught poses.

## Repository layout

```
src/hackathon/
  order_server.py, realtime_order.py, menu.py, orders.py   phone ordering, Singlish voice, queue
  real/      rig (RUA backend), overview + locate + gemini_scene (perception), skills, tasks,
             planner (Gemini), tools (RobotTools), teach (hand-taught poses), camera_pose
  vision.py  liquid segmentation + level        mujoco_sim.py, skills.py, agent.py   sim + Gemini agent
  hud_server.py   kopitiam console: queue, STOP, cameras, QR        mcp_barista.py   MCP server
tasks/       declarative JSON tasks (bag_into_cup, pour_black_cup, cup_to_macbook)
motions/     taught poses and Gemini coordinate logs
configs/     menu, rig, objects, scene, calibration poses, LabPics metrics
scripts/     station start, calibration, grasp/pour/bag flows, demo_full.sh, voice eval, training
tests/       unit tests with a fake arm and synthetic frames (tests/real: no hardware, no network)
docs/        SUBMISSION.md (full results, lessons, iteration log), DEMO_SCRIPT.md, livekit.md
```

## Setup and running

Full real-arm commands (station, calibration, grasp, bag, pour, task runner, jog page) are in
[`docs/SUBMISSION.md#how-to-run`](docs/SUBMISSION.md#how-to-run). Clear the workspace before any command that moves
the arm.

### Local Setup (Apple Silicon macOS 14+)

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

### Cluster Setup (`soc-cluster`, NUS SoC Slurm)

1. Sync code from Mac:
   ```bash
   bash scripts/sync_to_cluster.sh
   ```
2. On `soc-cluster`, environment lives at `~/software/rua-stack/.venv` and outputs go to `~/data/hebbian-hackathon/`.
3. Submit GPU jobs via Slurm:
   ```bash
   sbatch slurm/train_template.sbatch
   ```

## Team

**Xiao Xiao · Ziyuan Lum · Yangyu Song · Yanchun Shi**, Singapore.
Built with the Hebbian RUA SDK, Google Gemini, LiveKit, OpenCV and MuJoCo.
