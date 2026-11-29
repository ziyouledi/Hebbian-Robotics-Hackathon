# Gemini predictions vs actual grasp poses

| run | time | source | object: xy_pred (fwd/right mm) | actual |
|---|---|---|---|---|
| predict_161155 | 2026-11-29 16:11:55 | livekit overview-2 | cup_handle: [314.2, -130.6] (12.0/20.0); coffee_bag: [319.8, 137.0] (1.0/3.0); clear_cup: [286.8, 23.5] (-7.9/-11.4) | |
| A9 | [681.0, 136.1] -> [300.9, -111.2] | [681.6, 139.0] | [307.1, -119.4, 108.8] | 10.3 | ABORT: empty grip (close kind reached, opening 0.0114), user-stopped over pour |
| A10 | [681.0, 139.0] -> [300.3, -109.8] | [681.8, 139.7] | [313.9, -131.2, 110.2] | 25.4 | POURED_AND_RETURNED |
| A11 | [679.7, 160.6] -> [296.0, -99.0] | [683.6, 165.9] | [313.6, -131.0, 109.4] | 36.5 | POURED_AND_RETURNED |
| calib_cup_170352 | 2026-11-29 17:03:52 | calib | gemini [697.6, 144.7] hsv [703.2, 148.5] ref None | dpx None dmm None -> SKIP  (error: RuntimeError: no reference motions/gemini_calib/reference_cup.json (run --save-reference in the proven scene)) | |
