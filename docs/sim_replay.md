# Sim replay of real taught runs (ideal vs reality)

`scripts/sim_replay_real.py` re-runs a real taught run's arm commands in MuJoCo and compares the simulated tool
pose with the encoder-measured pose the real arm reported. It runs headless and in-process, and it makes no
`hebbian-rua` or station calls, so it is safe to run while the real arm is in use.

```bash
.venv/bin/python scripts/sim_replay_real.py --run B11 --run A18 --run A21 --run B10 [--video] \
    [--out ~/data/hebbian-demo/sim_replay/]
```

- Input: `/tmp/rua-agent/taught/<RUN>/log.txt`. Each `$ hebbian-rua move-pose/move-joints/gripper` line is
  paired with the next `-> ... completed measured [x, y, z]` line.
- Model: `hackathon.mujoco_sim.build_barista_mjspec()` plus a `tool` site at the URDF `gripper_frame_link`.
  Contacts are off and the props float, so only the arm is simulated.
- IK: the script's own DLS solver for position, approach and jaw yaw. It is checked against every station
  `preview-pose` answer in the logs (median joint difference about 0.15 deg). Targets the solver can't reach
  within 2 mm / 3 deg are flagged and left out of the stats.
- Motion: the station's profile settings: the per-command speed cap, 5 rad/s^2 acceleration, and settling
  within 0.05 rad for 0.15 s.
- Output per run, in `~/data/hebbian-demo/sim_replay/<RUN>/` (outside git):
  - `_replay.csv`: cmd, sim and real xyz, dx/dy/dz, and durations;
  - `_replay.png`;
  - `_summary.json`: per-phase errors, z sag, real-only stop events and the timing ratio;
  - with `--video`, `_sim_vs_real.mp4`. This is side by side with the overview recording if one covers the
    run's time window, otherwise sim only.
- Caveat: the sim servos (kp=180, kv=14) are a model choice, so read the sim sag as "near ideal", not as a
  calibrated prediction.
