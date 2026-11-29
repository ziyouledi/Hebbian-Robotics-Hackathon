# hackathon.real: real SO-101 grasp library

Overview-camera grasping driven by an object profile (`configs/objects/<name>.json`) and the rig config
(`configs/rig.json`). Modules: `rig` (config, `SafetyBox`, `Rua` CLI backend), `overview` (LiveKit frames,
homography + parallax, blobs, bump detection), `locate` (HSV / Gemini pointing), `motion` (`Reacher`:
encoder-measured reaching), `grasp` (profiles, `compute_targets`, `grasp_and_lift`, `place`), `tools`
(`RealArmTools` for a Gemini agent). Units are mm and degrees. Every pose is the encoder-MEASURED tool point.
Measured poses are accurate to about 1 mm. Commanded poses sag 4-10 mm in z, so z always finishes on a downward
move, and near the object the commanded z is held constant (no press-down).

## Adding a new object (for example a measuring-jug handle or a coffee drip-bag tab)

1. Copy `configs/objects/_schema_example.json` to `configs/objects/jug_handle.json`. Delete the `_doc` block, or
   keep it, because `_` keys are ignored. Every field is explained there. Files starting with `_` are never loaded
   by name.
2. Measure and fill in:
   - **Feature colour**: put a coloured sticker on the grasp point. Set `target_hsv` (OpenCV HSV lo/hi) and
     `target_min_area`, checked on an overview frame inside `rig.overview_roi`.
   - **Height**: set `z_pre`, the measured tool z where the jaws enclose the feature, and `z_floor`. Set
     `parallax_h_mm`, how far the visible sticker sits below the marker plane (z_ref about 101). The overview phone
     is oblique, so features at other heights need the kz parallax correction.
   - **Jaw orientation**: `jaw_yaw_deg` is 92 (rolled; the overview sees the orange fingertip marker, so
     `marker_hsv` is orange and the homography is `homography_z105_yaw92_orange.json`) or 0 (upright; pink marker,
     which needs an upright homography).
   - **Offsets**: set `deep_mm` (along the pan-axis-to-feature direction) and `lat_right_mm` (to the gripper's
     right). Take both from ground truth (step 3).
   - **Safety**: set `standoff_*`, `target_x_max`, optionally `expected_xy` and `expected_radius_mm`, and
     `place.z_never_below`.
   - **Wrist gates**: set `hold_cup_width_px` and `wrist_centre_band` to `null` unless you have measured them for
     this object.
3. **Ground truth** (read-only, the arm is not commanded): release the lease or Viewer manual mode as needed, then
   hand-place the gripper where it should close.

   ```bash
   set -a; source .livekit.env; set +a
   uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
       python -I scripts/capture_truth.py jug_handle_1
   ```

   The script reads the measured pose and the overview and writes `motions/truth/jug_handle_1/truth.json`. Its
   `green.ideal_minus_strip_radial_mm` gives `fwd` and `left`, which map to `deep_mm = fwd` and
   `lat_right_mm = -left`.

   Caveat (derived from the code, not yet checked against a real capture): capture_truth uses the flat
   homography. `compute_targets` adds the parallax shift on top of `deep_mm` and `lat_right_mm`. So with
   `parallax_h_mm > 0`, the exact values are `deep_mm = fwd - shift·u` and `lat_right_mm = -(left - shift·l)`,
   where `shift = compute_targets(...).parallax_shift_mm`, `u` is the radial direction and `l = (-uy, ux)`.
   With `parallax_h_mm: 0` the direct mapping is exact. Repeat 2-3 captures and use the median.
4. **Dry run**: the pipeline computes and prints every command but sends no motion. `Rua._run` blocks every
   non-read verb.

   ```python
   from hackathon.real.rig import Rig, Rua
   from hackathon.real.overview import LiveKitOverview, OverviewGeometry
   from hackathon.real.grasp import find_profile, grasp_and_lift
   rig = Rig.load(); prof = find_profile("jug_handle")
   ov = LiveKitOverview.from_rig(rig)          # needs .livekit.env + `uv run --with livekit --with livekit-api`
   try:
       res = grasp_and_lift(prof, rig, Rua(rig, dry_run=True), ov, until="target", out_dir="/tmp/rua-agent/jug/0")
   finally:
       ov.close()
   print(res.result, res.targets)               # then until="pre" / "all", still dry_run=True
   ```

   Check `/tmp/rua-agent/jug/0/ov_*.jpg`. The cyan cross is the target. Only then use `dry_run=False` with
   `until="pre"`, and finally `until="all"`.

## Skills and tasks (compose, do not fork scripts)

`skills.py` has small primitives that share one `Ctx`: rig, arm backend, overview, log/run dir, dry run, and
`holding` (the held object and its grasp/held poses). The primitives are `preflight`, `locate`, `goto_ready`,
`grasp` (dispatches on the profile: `side_handle` or `top_pinch`), `lift`, `carry_to`, `pour`, `place`, `drop`,
`release` and `retreat`. Each one:

- previews its key poses (`hebbian-rua preview-pose`, which is read-only, so it also runs in dry run);
- records every command in `Ctx.commands` and `log.txt`;
- raises `SkillAbort(skill, reason, instruction, arm_state)` after leaving the arm safe.

While the arm holds an object, an abort means it keeps holding: no blind release.

A task is a JSON file in `tasks/` (YAML also works if PyYAML is installed). It has `params` and a list of
`steps` (`id`, `skill`, `args`). Args can reference other values:

- `$param:KEY` is a task param. Override it with `--set KEY=VAL`.
- `$locate:OBJ` is live perception. It runs `locate(OBJ)` and overrides the config.
- `$grasp_xy` is where the held object was picked up.
- `$dest:NAME` is the held profile's `place.destinations[NAME]`.

```bash
.venv/bin/python scripts/run_task.py cup_to_macbook --offline           # fake arm + synthetic overview
.venv/bin/python scripts/run_task.py bag_into_cup --dry-run             # real reads, no motion
.venv/bin/python scripts/run_task.py pour_black_cup --until grasp --set pour_z=150
.venv/bin/python scripts/run_task.py cup_to_macbook --from place --state /tmp/rua-agent/tasks/<run>/state.json
```

Output goes to `/tmp/rua-agent/tasks/<task>_<run>/`: `log.txt`, `result.json` (steps and commands) and
`state.json` (used by `--from`).

**Add a new task**: copy `tasks/cup_to_macbook.json` and change the steps. Put any number a human may want to tune
under `params`. Start with a `preflight` step, so a bad scene aborts before anything moves and gives a human
instruction (for example "rotate the cup so the handle points at the arm"). Run it with `--offline`, then
`--dry-run`, then live with `--until <first step>`. No script edits are needed.

**Add a new object**:

- **Graspable object**: add `configs/objects/<name>.json`, following the section above. Set
  `"grasp_type": "side_handle"` or `"top_pinch"`. If unset, the type is inferred: `grasp_pose.approach` means
  `top_pinch` and `target_hsv` means `side_handle`.
  - `side_handle` uses the GraspRun fields plus `place` (`carry_z_min`, `release_z_expected`, `z_step`,
    `start_above_mm`, `lower_speed`, `destinations`).
  - `top_pinch` uses `grasp_pose`, `hover_dz_mm`, `sag_ff_mm`, `descend`, `lift_poses`, `drop`, `ready_pose`
    and `return_waypoints` (see `coffee_bag.json`).
- **Perception-only object** (a drop or pour target): add `configs/scene/<name>.json` with
  `"kind": "gemini_point"` (see `clear_cup.json`). It needs the labels, the point and anchor heights, gates and a
  `fallback_xy_mm`.
- **New grasp style**: add `_grasp_<type>` in `skills.py` and a branch in `grasp()`.

## Teaching poses

Hand-guide the arm to a target, then record it by name. These records are ground truth for calibration and give
exact waypoints for replay. The library is `teach.py` and the CLI is `scripts/teach_poses.py`. Capturing never
moves the arm.

```bash
R="uv run -q --with livekit --with livekit-api python -I scripts/teach_poses.py"
$R SET                     # interactive: Enter = next suggested (cup_grasp, cup_on_plate, bag_grasp, ...)
                           #   l list, d derive, h enable (hold), r disable (limp), q quit
$R SET --release           # ask, then `disable` so you can move the arm by hand (support it!)
$R SET --capture cup_grasp # one-shot capture
$R SET --list              # table of the poses in the set
$R SET --derive            # derived.json: tool minus object offsets (radial fwd/left + z)
$R SET --goto cup_grasp --dry-run   # print the safe replay; without --dry-run it asks, then moves
```

Each pose is written to `motions/teach/SET/<pose>/`: `record.json`, `state.json` (compact and raw), `wrist.jpg`,
`overview_raw.jpg` and `overview.jpg` (annotated). The pose is also added to `motions/teach/SET/poses.json`;
re-capturing a name replaces it. A record holds:

- the joints (deg), the tool `position_mm`, orientation and quaternion, and the gripper opening;
- HSV detections in raw overview px: the green strip (centroid and `axis_deg`), the pink plate (the largest pink
  blob), the pink jaw sticker and the orange marker;
- the Gemini `locate_scene` points (`$GEMINI_LOCATE_MODEL`, default gemini-3.8-flash). Use `--no-gemini` to skip
  them.

No homography is needed. If `motions/ovcal/current.json` (`H_tool_to_px`) exists, the px are also mapped to mm.
`--derive` measures `cup_grasp` and `cup_standoff` against the green strip, `cup_on_plate` and `pour_*` against the
pink plate, and `bag_grasp` against Gemini `coffee_bag`. With no homography it stores only px.

The `--goto` replay runs these steps at 15 deg/s or less:

1. preview-pose at the raised point and at the final point;
2. lift to z 150 at the current XY;
3. only with `--open-first` (grasp poses): open the gripper to 0.6 if the record is closed. By default the gripper
   is untouched until the end, so `cup_on_plate` keeps holding the cup;
4. travel at z 150 with the recorded approach vector and jaw yaw;
5. `move-joints` to the recorded joints;
6. set the recorded gripper opening.

A preview with more than 2 mm position error aborts the replay. So does a move that fails, is limited or stops
short; such a move also sends `stop`. Always run `--dry-run` first, which executes only the previews. Check the
annotated `overview.jpg`: the cup or gripper can hide the strip or the plate.

The jog page (`scripts/jog_page.py`) has a "Teach: save pose as" box, which takes a set and a name. It runs the same
capture (`teach_poses.py SET --capture NAME`).

## Recalibrating the overview after a bump

`BumpDetector` aborts with "overview camera moved?" when the marker error jumps. Re-fit the homography.
`scripts/ov_calib.py` MOVES THE ARM through a grid of 7 XY points at fixed z, so clear the workspace and hold the
lease first.

```bash
uv run -q --with livekit --with livekit-api --with opencv-python-headless --with numpy \
    python -I scripts/ov_calib.py 105 92      # z, yaw -> /tmp/rua-agent/ovcal/homography_z105_yaw92_<marker>.json
```

Copy the result into `motions/ovcal/` and point `configs/rig.json` `homography` at it. Re-check
`homography_z_ref` against the file's `z_plane_mm`, and re-run a dry run with `until="target"`.

## Tests

`.venv/bin/python -m pytest tests/real` runs without hardware or network, using a fake arm, a fake runner and
synthetic frames.
