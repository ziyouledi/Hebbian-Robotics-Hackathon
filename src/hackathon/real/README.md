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
