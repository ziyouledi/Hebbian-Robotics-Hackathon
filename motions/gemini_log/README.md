# Gemini predictions vs actual grasp poses

| run | time | source | object: xy_pred (fwd/right mm) | actual |
|---|---|---|---|---|
| predict_161155 | 2026-11-29 16:11:55 | livekit overview-2 | cup_handle: [314.2, -130.6] (12.0/20.0); coffee_bag: [319.8, 137.0] (1.0/3.0); clear_cup: [286.8, 23.5] (-7.9/-11.4) | |
| A9 | [681.0, 136.1] -> [300.9, -111.2] | [681.6, 139.0] | [307.1, -119.4, 108.8] | 10.3 | ABORT: empty grip (close kind reached, opening 0.0114), user-stopped over pour |
| A10 | [681.0, 139.0] -> [300.3, -109.8] | [681.8, 139.7] | [313.9, -131.2, 110.2] | 25.4 | POURED_AND_RETURNED |
| A11 | [679.7, 160.6] -> [296.0, -99.0] | [683.6, 165.9] | [313.6, -131.0, 109.4] | 36.5 | POURED_AND_RETURNED |
| calib_cup_170352 | 2026-11-29 17:03:52 | calib | gemini [697.6, 144.7] hsv [703.2, 148.5] ref None | dpx None dmm None -> SKIP  (error: RuntimeError: no reference motions/gemini_calib/reference_cup.json (run --save-reference in the proven scene)) | |
| calib_cup_171943 | 2026-11-29 17:19:43 | absolute | gemini [700.2, 145.4] hsv [703.3, 147.8] ref None | dpx None dmm [-0.1, 0.1] -> SKIP  (|d| 0.1 < 4.0 mm (in place)) | |
| calib_bag_171947 | 2026-11-29 17:19:47 | absolute | gemini [454.4, 551.2] hsv None ref None | dpx None dmm [-1.1, -0.1] -> SKIP  (|d| 1.1 < 4.0 mm (in place)) | |
| calib_bag_173129 | 2026-11-29 17:31:29 | absolute | gemini None hsv None ref None | dpx None dmm None -> SKIP  (error: RuntimeError: gemini: no point) | |
| calib_bag_173142 | 2026-11-29 17:31:42 | calib | gemini None hsv None ref None | dpx None dmm None -> SKIP  (error: RuntimeError: gemini: no point) | |
| calib_bag_173207 | 2026-11-29 17:32:07 | absolute | gemini [456.3, 562.0] hsv None ref None | dpx None dmm [-5.5, 4.3] -> APPLY --shift-xy=-5.5,4.3 (ok) | |
| calib_bag_173221 | 2026-11-29 17:32:21 | calib | gemini [458.9, 561.2] hsv None ref None | dpx None dmm None -> SKIP  (error: RuntimeError: no reference motions/gemini_calib/reference_bag.json (run --save-reference in the proven scene)) | |
| calib_bag_173457 | 2026-11-29 17:34:57 | absolute | gemini [462.7, 563.8] hsv None ref None | dpx None dmm [-18.3, -1.0] -> SKIP  (WARN object moved a lot (18.3 > 15.0 mm), re-teach) | |
| B11 | 2026-11-29 17:37 | bag live | gemini avg raw (-7.35, +3.75) + user_adjust (-9.1, -4.2) -> --shift-xy=-16.5,-0.5 | grasp measured (325.4, 139.8, 47.5), close stopped_short 0.0862 -> BAG_DROPPED (12 moves, smoothed) | |
