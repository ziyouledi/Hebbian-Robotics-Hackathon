# Gemini calibration of the real-arm demo (overview-2 camera)

All corrections run with the arm parked out of the overview view (home `(200, 0, 220)` or the bag hold pose), on one
fresh `overview-2` frame, before any pick motion. Entry point: `scripts/gemini_calib.py` (camera + Gemini only, no arm
I/O). The pick scripts call it with `--gemini` / `--gemini-clear`; `scripts/demo_gemini.sh` turns everything on,
`scripts/demo_full.sh` uses the fixed taught poses.

| object | prompt label | method | applied to | cap | on failure |
|---|---|---|---|---|---|
| coffee bag | `coffee_bag` (2 calls, spread <= 8 px) | absolute: `pixel_to_world(px, z50)` + bias + `user_adjust_mm` | `bag_grasp2` (`--shift-xy`) | 20 mm | `--gemini-fallback-xy` (-16.5, -0.5) |
| black cup handle | `handle_strip` + `black_cup` rim | absolute, rim model: rim centre (z125) + 29 mm toward the strip (z110) | `cup_grasp_a22` (right/deeper) | 10 mm (demo) | taught pose |
| clear cup | `cup_opening` (2 calls, spread <= 15 px) | **relative** to a reference frame, z80 | bag DROP + cup POUR | 60 mm | **abort the pick** (no fallback: the cup is not there) |

Green tag / HSV checks are logged only (user 17:59); Gemini alone decides.

## Clear-cup centre: the relative-shift method

Reference (`motions/gemini_calib/reference_clear.json` + `.jpg`): the overview frame of 18:08:36 with Gemini's
clear-cup point `(545.3, 384.1)` px. In arm coordinates that cup centre is the pose `clear_cup_center` in
`motions/teach/teach1/poses.json`, commanded `(329.8, 19.9, 200)`, measured `(330.8, 17.3, 194.5)`. The user confirmed
at 18:12 that the hover was centred over the cup.

`bag_drop` and `cup_on_plate` (pour) were proven with the clear cup centred at `proven_center_xy = (295.2, 12.5)`.
Their offsets from the cup centre are kept and re-based on the new centre:

```
delta     = pixel_to_world(px_now, z80) - pixel_to_world(px_ref, z80)      # Gemini now vs reference frame, same prompt
total     = (center_xy - proven_center_xy) + delta                         # = (34.6, 7.4) + delta
drop/pour = taught pose xy + total, approach re-aimed radially from the pan axis (5-DOF)
```

The constant Gemini bias cancels in `delta` (same camera, prompt and z). `|delta| < 4 mm` counts as in place, so
`delta = 0` and only the base shift is applied.

**Cross-check**: the pink plate centroid (HSV) shift between the reference frame and now (`pixel_to_world` at z20) must
agree with `delta` within 10 mm, otherwise a WARN is printed and logged (`plate_check`). For example, the 18:08 move
measured Gemini (+34.6, +7.4) against the plate (+38.5, +5.1).

**Abort** (the pick does not start) if the two Gemini calls disagree, `|delta| > 60 mm`, or Gemini or the frame fails.

The annotated frame is written to `/tmp/rua-agent/gemini_calib/clear_<HHMMSS>_annot.jpg`. Each run is logged to
`motions/gemini_log/calib_clear_*.json`, and user-labelled samples go to `motions/gemini_log/selfcal_runs.jsonl`.

## Re-referencing

* **The clear cup is moved on purpose and the user confirms a new centre.** Hover the empty arm above Gemini's estimate,
  get confirmation, then update `center_xy` in `reference_clear.json` and `clear_cup_center` in `poses.json`. Re-save
  the reference with the cup at that centre:
  `.venv/bin/python scripts/gemini_calib.py --target clear --save-reference` (arm parked). `center_xy` and
  `proven_center_xy` are carried over automatically.
* **The camera moved**: every pixel reference is invalid. Re-save all references (clear cup as above, and the
  bag/cup with `--save-reference`) with the objects at their proven places, and re-fit `gemini_bias.json`
  (`scripts/fit_gemini_bias.py`). Also check `motions/ovcal/camera_pose_gemini` (`camera_pose.py`).

## Autonomous recovery (demo_gemini.sh)

| failure | recovery | bound |
|---|---|---|
| `BAG_MISSED` (empty close) | the script already opened and withdrew; re-detect with Gemini, grasp 3 mm lower per retry | 2 retries |
| cup close NO-GO (not stopped_short or opening < 0.018) | the script already released and backed out; re-detect the handle, retry | 2 retries |
| doubtful grip (carry drop > 0.008) | the script already did the guarded put-back; re-detect, re-grasp | once |
| bag not dropped / any other abort | stop the chain and report | - |

Safety is unchanged: OPEN_GUARD (never open a held cup away from the put-back spot), close/slip gates, preview before
every move.
