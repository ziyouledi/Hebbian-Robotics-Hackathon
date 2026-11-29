# Goal: grasp the black cup using its green sticker (wrist-camera visual servoing)

Status (2026-11-29 ~13:20 SGT): plan written, not started. The arm is enabled and holding high at about
x=209, y=-100, z=215 mm (joints [30.6,-54.0,11.9,72.7,-66.3]), gripper 45% open.
Earlier attempts and what we learned are listed at the bottom.

## Setup (already running; see memory note real-arm-setup)
- The station is started by `scripts/start_station.sh` (RUA 0.1.11, shared registry `~/tools/so101-arm-configs`,
  `--camera wrist=0`, LiveKit from `.livekit.env`). The viewer is at http://127.0.0.1:8793/viewer/.
- LiveKit cameras: see `docs/livekit.md`. The room has `wrist` and `overview-2` (overhead phone cam from a teammate,
  shows gripper/cup/handle from above; best view to verify a lift). One-off grab: `scripts/livekit_grab`.
- CLI: `H = uvx --from hebbian-rua==0.1.11 hebbian-rua` (run from `~/tools/rua-0.1.11`).
  **Show the user every command** and say which ones move the arm. Use `--expected-revision arm=<rev>` and
  `--speed-degrees-per-second` of 10–20 near objects. Run `H lease status` before acting:
  another session (a fork) or the viewer may also drive the arm, so make sure only one controller is active.
- Green detector for the REAL camera: HSV (40,40,60)–(86,255,255), open 5x5 / close 7x7, blobs >= 1500 px,
  choose the blob nearest the target pixel. The script is `scripts/greendet.py` (copied from /tmp); later move it into `src/hackathon/vision.py`.
  The sim thresholds (S>=80) miss most of the real sticker. Note that a green T-shirt or other background green can false-trigger.
- The wrist camera is rigid with the gripper, so the fingers always appear at the bottom centre of the image (1280x720).
  The pixel just beyond the fingertip gap is about (660, 440). Recheck this from a snapshot.

## Scene facts
- The black cup has a green tag or sticker folded over its rim (it looked like a tea-bag-style tag hanging on the rim).
  Last seen to the robot's left front, around x~390–420, y~+90..+110. Rim height is unknown (z~100–130?).
- A small white box sits directly in front of the cup (between the gripper and the cup when approaching horizontally),
  next to a larger white box.
- Pan sign: +pan moves the tool toward -Y (to the right). The base pan axis is at about (38.8, 0, 62.4) mm.

## Approach: top-down rim grasp at the sticker
1. **Camera upright, look down from high up.** Move to x=380, y=+100, z=260 with `--approach down`, choosing a jaw yaw
   that keeps wrist_roll near -87° so the camera is upright (preview first; avoid the -164° roll that rotates the image).
   Snapshot and detect green. If it is not found, scan pan ±15° in 5° steps.
2. **Measure the image Jacobian in mm** with two probe moves (+15 mm in X, then +15 mm in Y, using `move-pose`
   with the same orientation). This gives a 2x2 px/mm matrix at this height. Do not reuse the sim numbers.
3. **Centre the sticker in XY** on the target pixel (fingertip gap) with corrections of at most 20 mm per step, until the
   error is under 20 px.
4. **Descend while servoing.** Step z down 20 mm, re-detect, re-centre (re-measure the Jacobian once lower down,
   since it scales with depth). Stop when the sticker/rim fills the gap between the fingertips, or on a move
   `stopped_short` (contact). Never go below z=rim_estimate-15 mm.
5. **Grasp the rim.** Open to about 0.5–0.6 so the jaws straddle the cup wall plus the tag, descend the last 10–15 mm, then
   close to 0.0. Success means `completion.gripper.kind == stopped_short` (contact) and the opening stays above 0.
6. **Lift** 40 mm slowly (10°/s) and snapshot. If the cup comes up, place it back (reverse) or move it to a target.
7. Fold this into `scripts/grasp_green.py`, with a dry-run flag that only previews, then record a demo with `scripts/rec`.

Open questions for the user: cup diameter, wall thickness and rim height. Is the white box allowed to be moved?
Should the cup be grasped by the rim (top-down, recommended) or by its body from the side
(needs an opening wider than the cup)?

## Earlier attempts (13:00–13:15)
- Using the hand demo `motions/wave.json` grasp pose [-15.42,10.57,31.7,-32.8,-164.69] directly: the arm reached it
  with no contact, but the sticker was about 160 px left and 80 px above the fingertip gap, i.e. several cm off, so the
  gripper was not closed. The demo pose alone is not accurate enough.
- Horizontal approach with wrist_roll -164°: the image is rotated about 90°, so pan maps mostly to image v. Gain probes
  were unreliable when the sticker was partly occluded. Hence the camera-upright top-down plan above.
- `scripts/aim_green.py` is a pan/wrist_flex servo prototype that has not been run. It uses the old sim thresholds;
  update it to the real HSV thresholds before use.

## Progress 13:40 — closed loop working (scripts/grasp_green.py)
- The user placed the cup ON the small white box (the user prefers this), sticker facing the robot. It is visible from the 45° view
  pose (170,0,190, approach 0.707,0,-0.707, yaw 90).
- Horizontal grasp, camera upright: the approach must be RADIAL from the pan axis (38.8,0); `orient()` in the script handles this,
  with jaw yaw 0 → wrist_roll -87 (upright). The start pose 300,30,170 is reachable; 280,* is not.
- Run `--start 300,30,170 --stop-before-close`: probes, then 4 iterations, converged to err (13,18) px at tool (310,36,92), all moves
  completed with no contact. BUT the cup is still a few cm beyond the fingertips: the area>=26000 "in jaws" test fires too
  early. The z-probe was weak (+10 commanded, about -1 achieved, at the reach limit), so the dv/dz gain was unreliable.
- NEXT: replace the area threshold with a parallax depth estimate. Probe +10 mm along the approach, and use
  sqrt(A1/A2) = d2/d1 → d1 = 10/(1 - sqrt(A1/A2)). Advance in 10 mm steps until depth ≈ camera-to-fingertip offset + 1–2 cm
  (measure the offset once), or a move is not completed (contact). Then close, verify contact plus sticker-moves-with-gripper
  after a 30 mm lift, and put the cup back. Re-probe dv/dz away from the reach limit.
- The arm is left holding at about (310,36,92), fully open, beside the cup.

## User requirement 13:45 — grasp the HANDLE with the gripper rotated 90°
- When grasping, turn the gripper sideways: rotate wrist_roll by 90° (jaw yaw 0 → 90; roll about -87° → about +3°),
  then clamp the cup's HANDLE. The green strip on the front of the cup is probably on or near the handle; confirm with the user.
- Implementation: keep the camera-upright alignment and the depth approach (roll -87, image easy to servo). Just before the final
  approach and close, `move-joints` with only wrist_roll changed by +90 (or -90 if it leaves the calibrated range
  -165..171°), at 15°/s. Re-snapshot (the image is now rotated 90°, so only check the green blob is still between the jaws),
  advance the last 10–20 mm, close, verify, lift 30 mm, verify, put back.
- Add flag `--grasp-roll-deg 90` to scripts/grasp_green.py.
- 13:47 user confirmed: the green sticker IS ON THE HANDLE. The order the user wants: (1) FIND the sticker first (search/scan until it is
  detected and centred), (2) then run the coarse main path ("大线") toward it, (3) fine-tune with the camera, rotate 90°, clamp the handle.
  Step (1) needs a scan routine: from the 45° view pose (170,0,190) or the horizontal start (300,30,170), sweep pan in ±5° steps
  until green >= 1500 px is detected, then derive the coarse target from the pan angle and image offset.

## Progress 14:05 — phases 1–3 run; creeping toward handle
- `--until fine` works: SEARCH (found at pan -6.9°), COARSE (pan gain -18.8 px/deg), FINE (du/dlat +5.7, dv/dz +1.7 px/mm).
  The depth stop is unreliable (it fired at an estimated 96 mm while still far away).
- Roll +90 right at the cup: the strip becomes hidden behind a finger (camera off-axis). Rolled back; the strip is intact.
- In the image, the fingertip-gap centre is about u≈825 (full res), NOT 660; the fingertips are at about v≈470–520.
- Manual creep with scripts/step.py (copy of /tmp/rua-agent/step.py) (relative radial move plus snapshot): x 304→354 mm at z≈85, no contact reported.
  The strip width barely grows (183→253 px), so the box or strip may be being pushed, or the arm is not yet close. Lateral moves
  are "limited" at this pose. The 15°-down tilted approach (0.956,0.132,-0.259) is reachable to x=365 with yaw 0 AND yaw 90.
- Asked the user for a side view: how many cm from the fingertips to the handle, and is anything being pushed.

## 14:20 — FIRST SUCCESSFUL CLAMP via the user's hand demo (motions/handle_grasp.json)
- Demo key poses: pre-grasp rolled [-7.16,12.85,52.45,-68.84,5.12] (tool ≈ 345,40,100) → grasp [-6.98,16.19,52.01,-68.93,5.12]
  (≈ 346,40,93) → close → lift [-6.89,10,51.83,-69.45,5.03] (≈ 348,40,116). Gripper preset 0.5.
- Replay: close returned stopped_short at 0.055 (holding); opening stayed 0.049 after a 21 mm lift. The wrist image shows black handle
  material between the fingers, but the user's hand was touching the cup, so an unaided lift is not yet confirmed.
- The rolled camera hides the strip behind a finger. The grasp TCP is about 346,40,93 when the strip is centred at (~720,380) upright at x≈304.
- NEXT: confirm unaided lift; put the cup back (reverse: grasp pose, gripper 0.5, pre-grasp, back off); then generalise:
  servo upright with the camera → apply the demo's offset (upright-aligned pose → rolled grasp pose) → close → verify.

## STATE AT HANDOFF (2026-11-29 ~14:25 SGT) — start here in a new session
- Arm: enabled and holding, CLAMPED ON THE CUP HANDLE, lifted to tool ≈ (348,40,116), joints ≈ [-7.3,11.5,52.4,-68.9,5.2],
  gripper ≈ 0.05 (stopped_short = holding). Not yet confirmed whether the user's hand helped lift; ask the user first.
- Station: scripts/start_station.sh (background); viewer pnpm start:viewer in ~/tools/rua-0.1.11 (http://127.0.0.1:8793/viewer/).
- Put back: move-joints -6.98,16.19,52.01,-68.93,5.12 → gripper 0.5 → move-joints -7.16,12.85,52.45,-68.84,5.12 →
  back off radially (scripts/step.py -40 10) → roll upright (wrist_roll -86.9).
- Tools: scripts/grasp_green.py (phases search/coarse/fine work; the --until grasp phase is NOT trusted: bad depth stop,
  lift check always passes); scripts/step.py FWD [DZ] [DLAT] --tag NAME (relative radial move + snapshot + green box);
  scripts/greendet.py; scripts/motion (record --hand / play / show); motions/handle_grasp.json = the user's handle-grasp demo.
- NEXT TASK: rewrite phase 4 in grasp_green.py: after FINE (upright, strip centred), record the tool pose; apply the demo
  offset (upright aligned pose → rolled grasp pose [≈346,40,93], roll +92°), close, check stopped_short plus opening > 0.02
  after lift, and check that sticker pixels stay constant after the lift (rigid). Verify on the real arm; then test with the cup moved 2–3 cm.

## Session 2026-11-29 ~13:30–13:55: scripts/grasp_handle.py iterations (all 3 FAILED to clamp)
- Cup put back after the demo clamp; ref view taught at joints [-7.3,-7.5,73.8,-64.3,-87] → motions/handle_ref.json (u668 v341 A9650). Likely STALE: failed runs nudged the cup.
- Run1: Cartesian align converged, but demo JOINT deltas from a different arm shape put the jaws 13 mm low (z 82.8 vs 95.6).
- Run2: joint-space align diverged (servo ~1° deadband + load; 2° probes unreliable). Abandoned.
- Run3: Cartesian align + demo Cartesian offsets + sag re-command. The jaws first swept in ~10 mm low (sag 7–10 mm when extended
  and rolled vs 4–5 upright) and closed at z 91 (target 95.2) without aborting. Missed.
- Facts: measured-vs-commanded z error is 4–10 mm and depends on pose and direction; image gains at the ref are ~5 px/mm lateral and ~5.8 px/mm z,
  and depth from area is ~103 mm. Height is a scene constant: use the demo z, do not infer it from v.
- User feedback: spatial perception must be fixed first. Plan: no-contact perception metric (align from 6–8 perturbed starts →
  spread of the implied handle position), rolled-view axis check plus a positive/negative template gate, feed-forward sag at a standoff, enter high,
  abort if more than 2.5 mm off. Gemini key still EMPTY (needed for the submission).

## Overview camera + spatial calibration (2026-11-29 ~14:10) — NEW BASIS FOR GRASPING
- The user added a fixed top-down phone camera, published in the LiveKit room `station-d57093ff42f6` as participant `overview-2`.
  It is not in `hebbian-rua camera list`. Read it with `scripts/lk_overview_grab.py ROOM WHO OUT.jpg [N]`
  (`set -a; source .livekit.env; set +a; uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy python -I ...`).
- Markers on the gripper: ORANGE-YELLOW on the upper fingertip, facing up when the wrist is rolled (yaw 92). Overview HSV (5,120,150)-(30,255,255), ROI u 450–950, v 300–660.
  PINK is on the fixed-finger side, facing up when upright (yaw 0). HSV (150,70,120)-(179,255,255). BLUE is unusable (it clashes with the milk carton).
- Homographies (measured tool XY → marker px): `motions/ovcal/homography_z105_yaw92_orange.json` (rolled, err <=1.5 mm, 1.87 px/mm)
  and `homography_z105_pink.json` (upright; the pink is offset several cm from the tool point, so do not use it for the handle).
  They were made by `scripts/ov_calib.py Z YAW` (7-point grid outside the box, x 262–300).
- KEY RESULTS: the encoder-measured tool position agrees with the external camera to ~1 mm, so MEASURED poses are trustworthy and COMMANDED ones are not
  (z sag 4–10 mm, x up to 8 mm at reach edge). Strip centre → rolled tool XY = (350.2, 37.2). The demo clamp tool (347, 40.8) projects
  onto the strip centre (~5 mm off), so the overview + rolled homography reproduces the demo ground truth.

## 14:31 — scripts/grasp_handle_ov.py: 2 clamps + lifts (iter 5, 7)
- Overview phone moved ~14:15 -> recalibrated (motions/ovcal/homography_z105_yaw92_orange.json; old = *_cam1.json).
- Target = H^-1(strip) + 10 mm radial + parallax correction (kz (-0.3,-0.8) px/mm, h 15 mm -> ~+5 x, -5 y).
- Approach: z settled at the standoff only; constant commanded z near the handle (no z-decreasing moves); close at pre z ~103-104 measured.
- Gates: encoder<=3 mm, bias-corrected overview residual<=3 mm, wrist cup width >=0.93*227, wrist handle frac in [0.15,0.7].
- iter7: pre/close z 104.3 -> 107.1 after close, stopped_short 0.038, lift opening 0.036. Put-back nudges the cup 8-15 mm (it swings when lifted by the handle).
- Config: configs/objects/cup_handle.json, configs/rig.json. place() not yet tested for a lateral move.
