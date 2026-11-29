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
| calib_cup_174328 | 2026-11-29 17:43:28 | absolute | gemini [686.1, 152.6] hsv [687.2, 152.3] ref None | dpx None dmm [4.5, 9.2] -> APPLY --shift-right-mm=-10.2 --deeper-mm=-0.1 (ok) | |
| calib_cup_174844 | 2026-11-29 17:48:44 | absolute | gemini [687.4, 152.6] hsv [687.2, 152.3] ref None | dpx None dmm [0.7, 2.2] -> SKIP  (|d| 2.3 < 4.0 mm (in place)) | |
| calib_bag_175307 | 2026-11-29 17:53:07 | absolute | gemini [231.7, 286.2] hsv None ref None | dpx None dmm [202.4, -65.0] -> SKIP  (WARN object moved a lot (212.6 > 20.0 mm), re-teach) | |
| calib_cup_175333 | 2026-11-29 17:53:33 | absolute | gemini [687.4, 162.0] hsv [686.2, 159.0] ref None | dpx None dmm [6.7, 6.1] -> APPLY --shift-right-mm=-8.4 --deeper-mm=3.3 (ok) | |
| calib_bag_175359 | 2026-11-29 17:53:59 | absolute | gemini [462.1, 571.0] hsv None ref None | dpx None dmm [-20.3, 2.5] -> SKIP  (detectors disagree) | |
| calib_cup_175420 | 2026-11-29 17:54:20 | absolute | gemini [688.6, 160.6] hsv [686.2, 159.3] ref None | dpx None dmm [1.7, 6.0] -> APPLY --shift-right-mm=-6.1 --deeper-mm=-1.1 (ok) | |
| calib_bag_175442 | 2026-11-29 17:54:42 | absolute | gemini [458.2, 566.6] hsv None ref None | dpx None dmm [-17.0, 1.7] -> APPLY --shift-xy=-17.0,1.7 (ok) | |
| calib_cup_175623 | 2026-11-29 17:56:23 | absolute | gemini [686.1, 160.6] hsv [686.6, 159.1] ref None | dpx None dmm [0.9, 6.9] -> APPLY --shift-right-mm=-6.6 --deeper-mm=-2.2 (ok) | |
| calib_bag_175856 | 2026-11-29 17:58:56 | absolute | gemini [608.6, 435.6] hsv None ref None | dpx None dmm [-47.3, -109.2] -> SKIP  (WARN object moved a lot (119.0 > 20.0 mm), re-teach) | |
| calib_cup_175928 | 2026-11-29 17:59:28 | absolute | gemini [670.7, 200.2] hsv [676.8, 148.1] ref None | dpx None dmm [15.3, 13.9] -> SKIP  (WARN object moved a lot (20.7 > 10.0 mm), re-teach) | |
| calib_cup_180014 | 2026-11-29 18:00:14 | absolute | gemini [675.8, 149.0] hsv [676.8, 147.6] ref None | dpx None dmm [11.8, 2.3] -> SKIP  (WARN object moved a lot (12.0 > 10.0 mm), re-teach) | |
| calib_cup_180047 | 2026-11-29 18:00:47 | absolute | gemini [686.1, 160.6] hsv [680.9, 160.9] ref None | dpx None dmm [2.5, 6.2] -> APPLY --shift-right-mm=-6.6 --deeper-mm=-0.5 (ok) | |
