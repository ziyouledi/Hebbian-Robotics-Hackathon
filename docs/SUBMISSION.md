# Hebbian x Gemini Robotics and Physical AI Hackathon 2026: Submission

## Title

Options considered:

1. **Barista-101: Gemini-guided manipulation on a real SO-101**
2. Measure, Don't Trust: closed-loop grasping on a sagging 5-DOF arm with Gemini scene understanding
3. Make Me a Coffee: from one Gemini call to a coffee-bag drop on a real SO-101

**Chosen: "Barista-101: Gemini-guided manipulation on a real SO-101"**

## Pitch

Barista-101 is a coffee-station assistant for a low-cost SO-101 arm. A fixed overhead phone camera and the wrist
camera stream over LiveKit. A single Gemini call (`gemini-3.8-flash`, thinking off, about 3-5 s) locates every
object on the table. Colour-tag tracking, a parallax-corrected homography and encoder-measured poses turn those
pixels into millimetre-accurate grasps, which run through the Hebbian RUA station. On the real arm today it picked
a black cup up by its handle and set it on a raised platform. It also picked a coffee drip bag off a rack and
dropped it into a clear cup that Gemini had located, with no human help. Each motion is checked: it is previewed
first, its `CommandResult` is inspected, and a slip check follows. Our goal is "make me a coffee": Gemini plans a
sequence of these skills and the arm carries it out.

**Final results (real arm, 29 Nov afternoon):** from hand-taught poses, the arm poured from the black cup three
times (runs A10, A11 and A13): grasp, carry, rotate wrist_roll LEFT by a measured +119.6 degrees over the clear cup,
and return. It also dropped the coffee bag into the clear cup (run B1). The Gemini planner turns an order into a
plan over `tasks/*.json`. Gemini scene locate takes about 3.7 s and its coordinates are logged, but without a fresh
calibration its pixel-to-robot mapping is 25-50 mm off, so the final runs used taught poses with human-in-the-loop
corrections (see "Honest limitations").

## Demo video

**Final video: `~/data/hebbian-demo/submission_final.mp4`** (local file, kept out of Git; 1:58, 1920x1080). Title card
"Barista-101: Gemini-planned coffee on a real SO-101", then "1) Coffee bag → cup" (run B5, 16:32:20-16:34:10, from the
`FULLDEMO` recording) and "2) Pour 120° & return" (run A10, 16:13:24-16:15:22, from `taskA9_pour`; the A16 recording
`FULLDEMO2` was still being written at the deadline). Overview camera left, wrist camera right, 2x speed. Cut by
`/tmp/demo_final/seg.sh` + `mk.py` (PIL title/caption PNGs, ffmpeg hstack/vstack, no drawtext).

### Full flow result (real SO-101, 16:32-16:41)

- **B5** (`scripts/taught_bag.py`): the coffee bag was grasped from the rack from the hand-taught pose `bag_grasp2`
  (`motions/teach/teach1/bag_grasp2/`), carried, and dropped into the clear cup: `BAG_DROPPED`, 16:32:20-16:34:07.
- **A16** (`scripts/taught_cup_to_plate.py`): black cup gripped (close `stopped_short`, opening 0.0249), carried,
  poured with a LEFT wrist_roll of 120° (measured deltas 29.7 / 59.7 / 89.5 / **+119.6°**), and returned:
  `POURED_AND_RETURNED`, 16:39:49-16:41:21. No handle slip after the fix: slow carry speeds, a 5 mm deeper grasp,
  and an absolute slip rule (instead of a relative one).

Earlier cut: `~/data/hebbian-demo/submission_demo.mp4`
`~/data/hebbian-demo/submission_demo.mp4` (local file, kept out of Git; 2:57, 1920x1080). It is cut from the
recordings in `~/data/hebbian-demo/`: a title card, then run B1 (coffee bag into the clear cup, 15:57:48-16:01:36),
then run A10 (black cup grasp, carry, LEFT 120 degree pour, return, 16:13:24-16:15:22). Each segment shows the
overhead camera next to the wrist camera at 2x speed, with the recorder's timestamp overlay.

## Problem

A hobby-grade 5-DOF arm with an oblique phone camera makes precise manipulation hard. We hit four problems:

- **Commanded poses are wrong.** Under gravity the arm sags 4-10 mm in z from the commanded pose, and x can be off
  by up to 8 mm at the edge of its reach. The encoder-measured pose agrees with an external camera to about 1 mm.
- **The camera is oblique.** A feature sitting above or below the calibration plane appears shifted in the image
  (parallax). A flat homography therefore puts the gripper several mm off.
- **The arm has only 5 DOF.** Not every approach direction and jaw yaw can be reached at every XY. Approaches must
  be radial from the pan axis, and some poses come back `was_limited`.
- **Contact is fragile.** A press-down pushes the cup away. A cup lifted by its handle swings. A drip bag can slip
  out of a pinch.

## Approach

1. **Measure, don't trust.** Every target is in *measured* tool coordinates. The arm sends a command, reads the
   encoder pose it actually reached, and re-commands with the error. The leftover error is carried forward as a
   feed-forward correction. Every z move ends on a downward move, and near the object the commanded z is held
   constant: the arm never presses down.
2. **Overview camera as the metric sensor.** A homography maps measured tool XY to the fingertip marker pixel. We
   fitted it by driving the arm through a 7-point grid (`scripts/ov_calib.py`); its error is 1.5 mm or less. On
   top of it sits a parallax model (`kz`, in px/mm of height), so features at other heights land in the right place.
3. **Hybrid perception.** HSV colour tags (a green tape strip on the cup handle, orange and pink fingertip
   markers) give fast, pixel-precise tracking. Gemini handles everything without a tag (the clear cup, plate, bag,
   rack and box) in one multi-object pointing call, with sanity gates against the configured positions.
4. **Ground truth from the human hand.** The user hand-guides the gripper to the ideal grasp.
   `scripts/capture_truth.py` records the measured pose plus both camera views. Object profiles
   (`configs/objects/*.json`) store the offsets.
5. **Skills plus declarative tasks.** Small primitives (`preflight`, `locate`, `grasp`, `lift`, `carry_to`,
   `pour`, `place`, `drop`, `release`, `retreat`) share one context. JSON tasks in `tasks/` chain them, so
   changing a scene means editing data, not forking a script.

## System architecture

```
  +------------------+     +------------------------+
  | Overview phone   |     | Wrist camera (USB, on  |
  | (top-down, fixed)|     | gripper) via rua serve |
  | LiveKit:         |     | --camera wrist=0       |
  | "overview-2"     |     +-----------+------------+
  +--------+---------+                 |
           |    LiveKit room (station-...) |
           +---------------+---------------+
                           v
  +-------------------------------------------------------------+
  | Perception  (src/hackathon/real/overview.py, locate.py,     |
  |              gemini_scene.py)                               |
  |  - HSV blobs: green handle strip, orange/pink jaw markers   |
  |  - Homography (z105, yaw92) + parallax kz -> robot XY (mm)  |
  |  - Gemini one-shot scene locate (gemini-3.8-flash,          |
  |    thinking budget 0): cup, handle, plate, bag, rack, box   |
  |  - BumpDetector (camera moved?), wrist-camera gates         |
  +----------------------------+--------------------------------+
                               v
  +-------------------------------------------------------------+
  | Skills + tasks (real/skills.py, real/tasks.py, tasks/*.json)|
  |  preflight -> locate -> grasp(side_handle | top_pinch) ->   |
  |  lift -> carry_to / pour -> place / drop -> retreat         |
  |  Reacher: command, read measured pose, re-command           |
  |  Gates: encoder residual, overview residual, wrist width,   |
  |         slip (gripper opening), SkillAbort keeps holding    |
  |  Gemini RobotTools: real/tools.py (locate/grasp/place)      |
  +----------------------------+--------------------------------+
                               v
  +-------------------------------------------------------------+
  | Hebbian RUA 0.1.11  (rua serve, hebbian-rua CLI / Station-  |
  |  Client; leases, preview-pose, --expected-revision,         |
  |  CommandResult: completed / was_limited / stopped_short)    |
  +----------------------------+--------------------------------+
                               v
                     +-------------------+
                     |  SO-101 arm (real)|
                     +-------------------+
```

## How Gemini is used

- **Scene localisation** (`src/hackathon/real/gemini_scene.py`, `scripts/gemini_locate.py`). One call returns
  pixel points for all requested objects. Gemini returns `[y, x]` normalised to 0-1000; we map these back to
  full-frame pixels, after an optional ROI crop and downscale before upload. A height-aware homography then turns
  the pixels into robot XY. The default is `gemini-3.8-flash` with `thinking_budget=0`, which `$GEMINI_LOCATE_MODEL`
  can override (separately from the planner's `$GEMINI_MODEL`).
- **Model benchmark.** Every model got the same prompt, located all objects in one call, ran with thinking off,
  and received a 640 px wide image. Pixel error is measured against the HSV detector on the green strip.

  | Model | Latency (bench / live) | Px error | Notes |
  |---|---|---|---|
  | **gemini-3.8-flash** | 2.7 s / 3.2-5.4 s | 1-6 px | Valid JSON 3/3. **Chosen.** |
  | gemini-4-neon | 6.4 s / 5-8 s | 1.4-6 px | |
  | gemini-4-hydrogen | 4.3-4.9 s | 7-10 px | |
  | gemini-4-carbon | 3.8 s | 2.5 px | |
  | gemini-4-argon | 5.9 s | 1.4-2.5 px | |
  | gemini-3.7-flash | 3.3 s | 1.8-3.9 px | |
  | gemini-3.5-flash, gemini-3.5-flash-lite | ~1.5 s | - | Hallucinated objects that were not in the scene. |
  | gemini-3.1-flash-lite | 1.3 s | - | Valid JSON only 1/3. |

  With default thinking, `gemini-4-neon` took 14-23 s per locate. One call without a timeout took 77 s.
- **Live detection overrides config.** The default label set is `black_cup`, `green_strip`, `cup_opening`,
  `pink_plate`, `coffee_bag`, `white_rack` and `macbook_box`. For example, the clear cup
  (`configs/scene/clear_cup.json`) is located by pointing at `cup_opening` with `pink_plate` as an anchor. Gates reject a point more than 45 mm from its anchor
  or more than 60 mm from the configured position; a rejected point falls back to `fallback_xy_mm`. The coffee-bag
  run used this to find its drop target.
- **Agent tools.** `src/hackathon/real/tools.py` exposes `locate_object`, `grasp_object` and `place_object` as
  RUA `RobotTools` for a Gemini agent. The sim agent (`src/hackathon/agent.py`) uses the
  `GeminiInteractionRobotTools` from `hebbian_rua.client.llm.gemini`. - **Planner.** Gemini turns an order or instruction into a plan over `tasks/*.json`, which `run_task` executes.
  Only kopi is supported today.
- **Coordinate log.** Before each taught-pose run, the Gemini scene locate is logged against the pose actually
  used (`motions/gemini_log/*.json`, `README.md`). This is how we measured the 25-50 mm mapping error.

## How RUA is used

- **Station:** `scripts/start_station.sh` runs `uvx --from hebbian-rua==0.1.11 rua serve
  --so101-config-directory <shared registry> --camera wrist=0`. It reads the LiveKit credentials from
  `.livekit.env`, and the station publishes the wrist video to LiveKit.
- **Commands:** every arm command goes through the `hebbian-rua` CLI. The `Rua` backend in
  `src/hackathon/real/rig.py` covers `state`, `camera`, `preview-pose`, `move-pose`, `move-joints` and `gripper`.
  An `ArmBackend` protocol lets a `StationClient` / `lease.arm()` backend replace it. The sim skills
  (`src/hackathon/skills.py`) use `StationClient` / `LeasedArm` directly.
- **Leases:** only one controller at a time. We release Viewer manual mode before running autonomously, and check
  `hebbian-rua lease status`. `stop` needs no lease. The jog UI never takes or steals a lease.
- **preview-pose:** every skill previews its key poses (read-only IK) before moving, including in dry-run mode.
- **Revisions:** motion commands pass `--expected-revision arm=<rev>`.
- **CommandResult checks:**
  - An unexpected `stopped_short` during a move aborts the skill.
  - `was_limited` is logged.
  - For the gripper close, `stopped_short` is the *success* signal: the jaws hit the object. The grasp then also
    checks that the gripper opening stays above about 0.02 after the lift (the slip check).
- **Dry run:** `Rua(dry_run=True)` blocks every verb except `state`, `camera` and `preview-pose`. All scripts and
  `run_task.py` support it.

## Results (real SO-101, 2026-11-29)

| Task | Status | Key numbers |
|---|---|---|
| Cup-handle grasp from overview camera (`scripts/grasp_handle_ov.py`) | Done | 3 of the last 4 grasp closes held the cup (runs 7 and 9, and pour run 3). Pour run 3 slipped during the carry, which led to the new slip gate. Pour run 2 was aborted by a gate before closing, so it is not counted. Homography error <=1.5 mm. In iter 7 the gripper closed at measured z 104.3 mm, the close returned `stopped_short` at opening 0.038, and the opening was 0.036 after the lift. Gates: encoder <=3 mm, overview residual <=3 mm. |
| Cup grasp and place on raised platform (MacBook box, 67 mm) (`scripts/grasp_handle_ov.py --place-to`; task-runner version `tasks/cup_to_macbook.json` in progress) | Done | Surface z 67 mm. Destination tool XY (326.6, -128.0). The set-down lowers in steps and detects contact. 1/1 (run 9). TODO: place error (not measured). |
| Coffee drip bag: pick from rack, drop into clear cup (`scripts/grasp_bag.py`, `tasks/bag_into_cup.json`) | Done, fully autonomous | Tilted top-down pinch. Descent in 5 mm steps on measured z, never more than 12 mm below the target. Sag feed-forward 8 mm. The drop cup is located by Gemini. 1/1 autonomous, about 50 s end to end. An earlier attempt was aborted before the grasp because of descent sag, which led to the measured-z descent. |
| Gemini scene localisation (`scripts/gemini_locate.py`) | Done | `gemini-3.8-flash`, thinking off: about 3-5 s per call, 1-6 px error. With default thinking, `gemini-4-neon` took 14-23 s, and one call without a timeout took 77 s. |
| **Taught-pose cup pour** (`scripts/taught_cup_to_plate.py --grasp-pose cup_grasp_a10 --lift-test --pour-ccw 120 --pour-left-mm 10`) | **Done, 3 pours** (A10, A11, A13) | Grasp from the hand-taught pose `cup_grasp_a10`. Grip gate: the close must return `stopped_short` with opening >= 0.018 (A10 0.0356, A11 0.0363, A13 0.0207), plus a test lift checked on the wrist camera. Carry to the pour pose about 10 mm to the gripper's left of the clear cup (measured tool (253.0, -4.7, 204)), then rotate wrist_roll LEFT in 30 degree steps. The measured deltas were 29.6 / 59.6 / 89.7 / **119.6** degrees. Return and put back in steps. The open-guard opens the gripper only once the cup is measured back at its spot. A10 and A11 finished with `POURED_AND_RETURNED` (A10 16:13:29-16:15:18). In A13 the cup was lowered to within about 1 mm of its spot, but the last put-back step was rejected by IK (jaw yaw not reachable), so the script aborted while still holding the cup and did not release it blindly. |
| **Taught-pose bag drop** (`scripts/taught_bag.py`) | **Done** (B1) | 15:57-16:01. Taught `bag_grasp`; the close returned `stopped_short` at opening 0.0712. Stepped lift with increasing tilt, hold, then carry to the pre-drop pose (measured (295.2, 12.5, 160.8)). The user confirmed the release, the gripper opened, and the bag landed inside the clear cup. The drop pose is saved as `bag_drop` in `motions/teach/teach1/poses.json`. `scripts/demo_full.sh` chains bag drop then pour. |
| Gemini planner: order -> plan (`tasks/*.json` -> `run_task`) | Done | Gemini picks a sequence of tasks for an order or instruction. Only kopi is supported today; any other drink gets an empty plan. |
| Gemini locate logged against taught grasps (`motions/gemini_log/`) | Done (measured) | `gemini-3.8-flash`, about 3.7 s per scene locate. The predicted grasp XY differed from the actual taught grasp by 25 mm (A10) and 36 mm (A11), and up to about 50 mm overall, because the overview calibration was stale after the camera moved. |
| Pour: grasp black cup, carry over clear cup, tilt, return (`scripts/grasp_handle_ov.py --pour-at`, `tasks/pour_black_cup.json`) | Superseded by the taught-pose pour above | Safety gates added: the advance aborts if the strip moves more than 3 mm (`--strip-move-mm`); a lateral re-centre runs if the handle fraction in the jaw is below 0.3 (`--frac-min`); a post-lift check puts the cup back if the opening drops by more than 0.004 (`--max-open-drop`). In pour run 3 the cup slipped during the carry. Pour run 2 was aborted by a gate before closing. The pour command is `--pour-at 248.8,-3.3,160`, computed from the clear cup located by Gemini at (289, -4). The pour height and yaws (137 -> 182) are estimates. No complete pour has been logged yet. |
| Declarative task runner (`scripts/run_task.py`) | In progress | `--offline` (fake arm), `--dry-run`, `--until`, `--from` resume. Tasks are JSON (YAML if PyYAML is installed). |
| Auto camera calibration (`scripts/auto_calib.py`) | In progress (not yet in repo) | Manual `scripts/ov_calib.py` works today. |
| "Make me a coffee" end to end (planner -> taught-pose bag drop + pour) | Planner done; live full flow being attempted at the deadline | `scripts/demo_full.sh` chains B then A. The demo video is the fallback. |
| Sim: MuJoCo barista scene | Pre-event work (see commits 6d57696..14a91ab) | Wrist-camera visual servoing, liquid-level vision, ONNX liquid segmentation trained on NUS SoC Slurm. TODO: cite metrics from `configs/labpics_liquid_metrics.json` if wanted. |

Unit tests: `.venv/bin/python -m pytest tests/real` runs with a fake arm and synthetic frames, with no hardware or
network. 182 passed after the merge to main. The order-server test is excluded: it needs `aiohttp`, from a teammate's code.

## Honest limitations

- **Gemini coordinates are not accurate enough on their own here.** Gemini points at the right objects in about
  3.7 s, but the pixel-to-robot mapping is 25-50 mm off without a fresh overview calibration. The overhead phone
  moved during the day. The successful runs therefore used hand-taught poses (`motions/teach/teach1/poses.json`),
  with small human-in-the-loop offsets (for example `--shift-right-mm`, `--pour-left-mm`) and a human confirming the
  bag release. Every Gemini prediction is logged next to the pose that was actually used, in
  `motions/gemini_log/`.
- The pour is a gesture with an empty cup; no liquid was poured.
- A13's final put-back step was rejected by IK. The arm stopped holding the cup about 1 mm above its spot and did
  not release it.

## Lessons learned

- **Fast carry speeds make the handle slip.** Before A16 the cup slipped in the jaw during fast carries. Slowing
  the carry, grasping 5 mm deeper, and using an absolute slip threshold fixed it (A16: no slip, +119.6° pour).
- **Gemini's handle estimate is biased.** Compared with the hand-taught grasp, Gemini's handle point is about 15 mm
  too close to the base and 20-30 mm too far left (see `motions/gemini_log/scene_viz_164043_topdown.png`). A
  per-scene bias correction or a fresh overview calibration is needed before using it without taught poses.
- **Sag: trust the encoder, not the command.** The commanded z sags 4-10 mm, depending on pose and direction (about
  4-5 mm upright, 7-10 mm when extended and rolled). All three early handle attempts missed. In run 3, the jaws swept in
  about 10 mm low. Earlier, run 1 put the jaws 13 mm low from demo joint deltas, and run 2
  diverged in joint space. The fix was command -> read measured -> re-command, plus feed-forward, finishing z on a downward
  move. Near the object, z is held constant and never pressed down.
- **Oblique-camera parallax.** A flat homography at z=105 is only right for features at that height. A green strip
  15 mm lower shifts by about 5 mm in x and y. We model this with a constant `kz` (px per mm of height, measured on the rig), applied per
  object through `parallax_h_mm`. If the phone is bumped, everything is off, so `BumpDetector` aborts with
  "overview camera moved?".
- **5-DOF approach constraints.** A horizontal approach has to be radial from the pan axis at (38.8, 0) mm. Lateral
  moves at full reach come back `was_limited`. Rolling the wrist 90 degrees hides the tag behind a finger. Joint
  deltas from a demo don't transfer to a different arm configuration: they put the jaws 13 mm low. Cartesian
  offsets from ground truth do transfer.
- **Gates, not hope.** Every phase has a measurable gate:
  - encoder residual and overview residual (3 mm or less);
  - wrist-view cup width and handle position in the jaw;
  - `stopped_short` on close;
  - gripper opening after lift (slip);
  - object-motion detection during the slow final approach (the advance aborts if the strip moves more than
    3 mm). This is new for the pour flow and still being validated live.
  A failed gate raises `SkillAbort` with an instruction for the human. If the arm is holding something, it keeps
  holding rather than releasing blindly.
- **Gemini latency is a config choice.** With default thinking, a locate took 14-23 s, and up to 77 s without a
  timeout. With thinking off and the fastest accurate model, it takes about 3-5 s at 1-6 px. The smallest models
  were faster but hallucinated objects or returned invalid JSON.
- **Humans give the best ground truth.** Hand-guiding the arm to the ideal grasp and recording it worked where
  pure visual servoing kept converging to the wrong depth.

## Iteration log: failures we learned from

| Failure | Fix |
|---|---|
| **Sag.** Commanded z sagged 4-10 mm. The jaws swept in low, and an early coffee-bag attempt was aborted before the grasp. | Every z target is now *measured*: the arm descends in steps, re-reading the encoder, with a sag feed-forward. z finishes on a downward move and never presses down. |
| **Parallax.** The oblique phone put features at other heights several mm off a flat homography. | We moved to a near-top-down overview camera, added the `kz` parallax model and a per-object `parallax_h_mm`, and re-fitted the homography (<=1.5 mm). |
| **Nudge.** The approach pushed the cup, and put-back nudged it by 8-15 mm. | A strip-motion gate aborts the advance if the handle strip moves more than 3 mm (`--strip-move-mm`). The final approach is slow and at constant z. |
| **Slip.** The cup slipped out during the carry (pour run 3). | Handle centring in the jaw: a lateral re-centre runs if the handle fraction is below 0.3. A post-lift check puts the cup back if the opening drops by more than 0.004. Further slip checks run during the carry. |
| **Camera bump.** The overview phone moved at about 14:15, and every target shifted. | `BumpDetector` aborts with "overview camera moved?". We recalibrated with `scripts/ov_calib.py`, and automatic recalibration (`scripts/auto_calib.py`) plus taught poses (`scripts/teach_poses.py`) are in progress. |

## What's next

- Refresh the overview calibration automatically so that Gemini's points can replace taught poses (today they are 25-50 mm off).
- "Make me a coffee": Gemini plans a task (a sequence of skills) from natural language and runs it through
  `run_task` / `RealArmSkills`.
- Automatic overview calibration (`scripts/auto_calib.py`) so that a bumped phone recovers without a manual grid.
- Use the declarative task runner for every flow, and add more objects (a measuring jug, a kettle).
- Move the liquid-level vision from the sim to the real side camera to close the loop on pouring.

## Team and credits

- TODO: team name and members (names, roles, contacts).
- Workflow: a human product owner sets the goals, gives ground-truth demos and judges safety. A Claude "team lead"
  agent orchestrates sub-agents for arm iteration, perception and code/tests.
- Built with the Hebbian RUA SDK (`hebbian-rua` 0.1.11), Google Gemini (`google-genai`), LiveKit, OpenCV and
  MuJoCo.

## How to run

Prerequisites: the SO-101 is calibrated in the shared registry, `.livekit.env` exists, and `GEMINI_API_KEY` is set
in `.env`. Clear the workspace before any command that moves the arm. Run everything from the repo root.

```bash
set -a; source .livekit.env; set +a              # every LiveKit/overview command below needs this

# 1. Station (wrist camera + LiveKit). Viewer: http://127.0.0.1:8793/viewer/
scripts/start_station.sh

# 2. Gemini scene locate (no motion)
uv run -q --no-sync --with livekit --with livekit-api python scripts/gemini_locate.py
.venv/bin/python scripts/gemini_locate.py --image /tmp/rua-agent/gem/f_1.jpg --z cup_opening=130 --z pink_plate=101

# 3. Cup-handle grasp (overview-guided). --until pre = advance to the pre-grasp height, evaluate gates, retreat.
uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
    python -I scripts/grasp_handle_ov.py --run 1 [--until pre] 2>/tmp/rua-agent/iter/lk_stderr.log
#    ...and set it down on the MacBook box (MOVES THE ARM)
uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
    python -I scripts/grasp_handle_ov.py --run 2 --place-to 326.6,-128.0 2>/tmp/rua-agent/iter/lk_stderr.log
#    ...pour gesture (in progress; X,Y computed from the clear cup located by Gemini at (289,-4)): carry to x,y at commanded z, roll through --pour-yaws, return and put back
uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
    python -I scripts/grasp_handle_ov.py --run 3 --pour-at 248.8,-3.3,160 2>/tmp/rua-agent/iter/lk_stderr.log

# 4. Coffee bag: rack -> clear cup. --until all/locate locates the cup with Gemini by default
#    (it shells out to `uv run --with livekit ...` for the overview frame); --drop-xy X,Y skips Gemini (manual fallback).
.venv/bin/python scripts/grasp_bag.py --dry-run                 # print every command, move nothing
.venv/bin/python scripts/grasp_bag.py --until locate            # Gemini cup locate only, no motion
.venv/bin/python scripts/grasp_bag.py --until grasp
.venv/bin/python scripts/grasp_bag.py --until lift
.venv/bin/python scripts/grasp_bag.py --until all               # full autonomous run, Gemini drop target
.venv/bin/python scripts/grasp_bag.py --until all --drop-xy 276,-22   # fallback: fixed drop XY

# 4b. Final taught-pose flows (MOVE THE ARM): bag drop, then the LEFT 120 degree pour and put-back
.venv/bin/python scripts/taught_bag.py --run B1
.venv/bin/python scripts/taught_cup_to_plate.py --run A10 --grasp-pose cup_grasp_a10 --lift-test --pour-ccw 120 --pour-left-mm 10
scripts/demo_full.sh B2 A12 [--dry-run]                         # chains both

# 5. Declarative tasks (in progress). Live runs need the uv form (the .venv has no livekit).
.venv/bin/python scripts/run_task.py cup_to_macbook --offline       # fake arm + synthetic overview
.venv/bin/python scripts/run_task.py bag_into_cup --dry-run         # real reads, no motion
.venv/bin/python scripts/run_task.py pour_black_cup --until grasp --set pour_z=150
uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy --with pydantic \
    --with google-genai python -I scripts/run_task.py cup_to_macbook --dry-run

# 6. Tooling
uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
    python -I scripts/capture_truth.py NAME          # read-only ground-truth capture
uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
    python -I scripts/jog_page.py [--dry-run] [--port 8095]   # http://127.0.0.1:8095/
uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
    python -I scripts/ov_calib.py 105 92             # MOVES THE ARM: 7-point homography grid

# 7. Tests (no hardware)
.venv/bin/python -m pytest tests/real

# Sim (pre-event work)
python scripts/run_sim_barista.py --self-test
.venv/bin/mjpython scripts/run_sim_barista.py --viewer --hud-port 8080
```

Outputs (frames, `log.txt`, `result.json`, `state.json`) go to `/tmp/rua-agent/...`. Details are in
`src/hackathon/real/README.md` and `docs/livekit.md`.
