# Barista-101: 2-minute demo video script

## Recorded fallback video (ready)

`~/data/hebbian-demo/submission_demo.mp4` (local file, not in Git; 2:57, 1920x1080, overhead and wrist cameras
side by side at 2x speed):

| Video time | Content | Source recording (time of day) |
|---|---|---|
| 0:00-0:04 | Title card: "Barista-101: Gemini-guided SO-101: 1) coffee bag into cup 2) pour 120 degrees & return" | - |
| 0:04-1:58 | Run B1: taught-pose pick of the coffee bag, stepped lift, carry, release into the clear cup | `20261129-155420_taskB_bag_*` 15:57:48-16:01:36 |
| 1:58-2:57 | Run A10: black cup grasp (grip gate: opening >= 0.018 + `stopped_short`), carry, wrist_roll LEFT +119.6 degrees measured, return, put back with open-guard | `20261129-160927_taskA9_pour_*` 16:13:24-16:15:22 |

Real results to narrate: the cup pour succeeded three times (A10, A11, A13; A13 stopped holding the cup about 1 mm
above its spot when IK rejected the last put-back step). The bag drop succeeded (B1). The Gemini planner works
(order -> plan). Gemini scene locate takes about 3.7 s with `gemini-3.8-flash`, and its coordinates are logged in
`motions/gemini_log/`. Honest limitation: without a fresh calibration the pixel-to-robot mapping is 25-50 mm off, so
the runs used taught poses with human-in-the-loop corrections.

## Original shot plan (live shoot)

**Cameras:**

- **OV:** the overhead phone, LiveKit `overview-2`. Record it on the phone, or screen-record it from the jog page or
  the LiveKit viewer.
- **SIDE:** a second phone on a tripod, at table height, 45 degrees to the arm.
- **SCREEN:** a Mac screen recording of the terminal and the annotated frames in `/tmp/rua-agent/...`.

**Before recording:**

- The station is running (`scripts/start_station.sh`).
- Viewer manual mode is released.
- `hebbian-rua lease status` shows that no other controller holds the lease.
- The workspace is clear.
- `set -a; source .livekit.env; set +a` has been run in the terminal.
- The commands below that MOVE THE ARM are marked [MOVES].

Total time: about 120 s. Times are targets; trim in the edit.

| # | Time | Shot | Narration | Command / source |
|---|---|---|---|---|
| 1 | 0:00-0:08 | SIDE wide: the SO-101, black cup with green-taped handle, drip-bag rack, clear cup on pink plate, MacBook box. Title card "Barista-101". | "This is Barista-101: a five-degree-of-freedom SO-101, Hebbian RUA, and Gemini, working toward 'make me a coffee'." | (none) |
| 2 | 0:08-0:20 | SCREEN: the annotated Gemini locate image with all objects marked. Overlay the terminal timing. | "One Gemini call finds everything on the table: the black cup, its handle tag, the clear cup and plate, the drip bag, the rack and the box. We benchmarked the Gemini family. Gemini 3.8 Flash with thinking off takes about three to five seconds and lands within a few pixels." | `uv run -q --no-sync --with livekit --with livekit-api python scripts/gemini_locate.py` |
| 3 | 0:20-0:32 | Split: SIDE close-up of the arm sagging under load / SCREEN log line "cmd z ... measured z ...". | "The challenge: under gravity this arm sags four to ten millimetres from where it's told to go. So we never trust the command. We read the encoder, re-command, and treat the measured pose as the truth." | Log from step 4 or 5 (`/tmp/rua-agent/...`) |
| 4 | 0:32-0:58 | OV top-down, then SIDE close-up on the jaws: the gripper advances at constant height, closes on the green handle, lifts, and places the cup on the MacBook box. | "The overhead camera plus a parallax-corrected homography gives us the handle to within millimetres. We approach horizontally with no press-down, and close where we stand. The station reports 'stopped short': the jaws hit the handle. The gripper stays open after the lift, so no slip. Then the cup goes up onto a 67-millimetre platform." | [MOVES] `uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy python -I scripts/grasp_handle_ov.py --run <n> --place-to 326.6,-128.0 2>/tmp/rua-agent/iter/lk_stderr.log` (rehearse with `--until pre` first). The task-runner version (`run_task.py cup_to_macbook`, uv form plus `--with pydantic --with google-genai`) is in progress. |
| 5 | 0:58-1:25 | SIDE close-up: the tilted pinch on the drip bag at the rack, the stepped lift with increasing tilt, carry, drop into the clear cup. OV inset showing Gemini's cup point. | "Next, fully autonomous: pick a coffee drip bag off the rack. The grasp pose came from a hand-guided ground truth. The descent steps down on the measured height, and the lift tilts in steps so the bag clears the rack. Gemini located the cup, and in it goes." | [MOVES] `.venv/bin/python scripts/grasp_bag.py --until all` (Gemini locates the drop cup by default; check it first with `--until locate`). Fallback without Gemini: `--drop-xy 276,-22` |
| 6 | 1:25-1:42 | SIDE: the pour flow. Grasp the black cup, carry it over the clear cup, tilt, return. *Only if a live run succeeds; otherwise show the dry-run log and the gate abort message.* | "Pouring is in progress. We grasp the cup, carry it over, tilt, and bring it back. Safety gates guard each step: a slow final approach that aborts if the handle moves, centring the handle in the jaw, and a slip check after the lift. If a gate fails, the arm holds and asks the human." | [MOVES] `uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy python -I scripts/grasp_handle_ov.py --run <n> --pour-at 248.8,-3.3,160 2>/tmp/rua-agent/iter/lk_stderr.log` (X,Y computed from the clear cup located by Gemini at (289, -4); re-locate if the cup has moved). The task-runner version is `run_task.py pour_black_cup --dry-run` (uv form). Safe fallback: show the dry-run log. |
| 7 | 1:42-1:52 | SCREEN: the jog page (`http://127.0.0.1:8095/`) and a `tasks/*.json` file. | "Behind it: ground-truth capture by hand-guiding the arm, a web jog UI, and skills composed by declarative tasks. A new scene is a data edit, not a new script." | `uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy python -I scripts/jog_page.py --dry-run` |
| 8 | 1:52-2:00 | SIDE wide, arm at rest, end card (team, "Hebbian RUA + Gemini + SO-101"). | "Next: say 'make me a coffee', and Gemini plans the whole sequence of skills. Built by a human product owner and a team of Claude agents. Thanks!" | (none) |

## Notes for the shoot

- Record each segment as its own take; it doesn't need to be one continuous run. Shots 4 and 5 are the money
  shots, so get at least one clean take of each before attempting shot 6.
- Run every [MOVES] command with `--dry-run` first, and keep a hand near the viewer STOP button. `stop` needs no
  lease.
- If the overhead phone gets bumped, `BumpDetector` aborts with "overview camera moved?". Re-run
  `scripts/ov_calib.py 105 92` [MOVES] before continuing.
- Shot 6 (pour): use run A10 (16:13:24-16:15:22 in `20261129-160927_taskA9_pour_*`); A11 (16:16:50-16:18:40) is a backup take.
- TODO: add team names to the end card.
