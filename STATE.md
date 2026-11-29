# Project State Note (Saved 2026-11-29 08:06 SGT)

## Done & Verified Locally
- **Sticker + Wrist-Camera Eye-in-Hand Visual Servoing (`src/hackathon/vision.py`, `src/hackathon/skills.py`, `src/hackathon/mujoco_sim.py`)**:
  - Added `<camera name="wrist_cam">` on `gripper_link` (`wrist_camera_board_joint`), matte **neon-green** stickers on the 70ml scoop handle and clear cup base, an **orange** tab on the coffee bag (when both were green the scoop strip was mistaken for the coffee bag on the wide bag scan), matte **neon-magenta** sticker on the tea bag tab, and cyan coaster zone ring on the tray.
  - Implemented sub-millisecond HSV + moments `detect_color_sticker()` and 2-step closed-loop Eye-in-Hand centering (`_visual_servo_vertical_wrist`).
  - Implemented **Vertical-Jaw Align (`wrist_roll = -87°`) -> Eccentric Straddle (`+6.2mm` left-perp, `-5.5mm` Z) -> `90°` `wrist_roll` Rotation -> Snug & Clamp** on the 70ml scoop handle.
  - Implemented automatic horizontal `CupROI` recentering (`_maybe_track_cup_base_sticker`) + world `(dx, dy)` cup shift propagation (`_estimate_cup_shift_mm`) from the cup's neon-green base sticker.
  - Added plug-and-play `ONNXLiquidSegmenter` (`cv2.dnn.readNetFromONNX`) in `src/hackathon/vision.py` that auto-activates when `artifacts/liquid_seg.onnx` is present.
  - **Passed Judge-Perturbation Audit (`scripts/verify_perturbation_sim.py`)**:
    - Simultaneously **swapped Coffee & Tea boxes**, shifted 70ml scoop `(+14, +22)mm`, and shifted clear cup `+16mm`:
    - Correctly identified & steeped swapped Coffee bag (`coffee_strength=1.00, tea_strength=0.00`),
    - Auto-recentered `CupROI` (`[225, 415] -> [322, 512]`),
    - Grasped displaced scoop and poured into displaced cup (`True cup fill = 68.3%`, **`Scoop STL collisions = 0`, min clearance = `+0.52mm`, `Cup wall hits = 0`**).
- **LabPics Real-Photo Liquid Segmentation ONNX (`scripts/train_labpics_liquid.py`, `slurm/export_labpics_liquid.sbatch`, `configs/labpics_liquid_metrics.json`)**:
  - **Training Job `1220673`** (`xgpf9` Tesla T4) completed all 28 epochs on `933` real LabPics Train + `279` real LabPics Val images and saved `liquid_seg_best.pt` (Epoch 18: `IoU=0.6387`, `Dice=0.7795`, `Meniscus MAE=10.95%`; Epoch 10 `Meniscus MAE=9.49%`), failing only at ONNX export because PyTorch 2.15 defaults `dynamo=True` (missing `onnxscript`).
  - Patched `scripts/train_labpics_liquid.py` (`dynamo=False`, static `scale_factor=2.0` upsampling, ORT + OpenCV-DNN verification, `--export-only`) and ran **Export Job `1221181`** (`xgpe1` TITAN RTX, `COMPLETED` `0:0` in `00:00:54`).
  - Pulled `/home/x/xiaox/data/hebbian-hackathon/artifacts/labpics_liquid/liquid_seg.onnx` (53.48 MB, opset 17, ORT diff `3.81e-6`, OpenCV-DNN diff `5.72e-6`) to local `artifacts/liquid_seg.onnx` (gitignored) and verified local `LiquidAnalyzer` (`active_mode=blue_bg+onnx`, `24.25 ms` / `41.2 FPS` on Mac CPU).

## Active Asynchronous Cluster Job (`soc-cluster`)
- None (`squeue` empty; all cluster artifacts completed and pulled locally).

## Next Steps (On-Site at Lorong AI)
1. Pack physical props with matte stickers applied: neon-green strip on 70ml grey scoop handle (over foam tape), orange dot on Coffee white box/bag (re-measure its hue under venue light), neon-magenta dot on Tea white box/bag, neon-green base strip at `0–6mm` bottom of clear cups, plus royal-blue backdrop card.
2. Follow the Sunday 09:00–17:00 Level 1 -> Level 5 progressive video capture ladder in `PLAN.md` (`scripts/teach_poses.py` first on real SO-101 hardware).
