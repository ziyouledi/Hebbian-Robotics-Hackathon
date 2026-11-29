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
| calib_clear_180748 | 2026-11-29 18:07:48 | save-reference | gemini [602.9, 406.1] hsv None ref None | dpx None dmm None -> SKIP  (error: RuntimeError: reference not saved: detectors disagree {'gemini_px': [602.9, 406.1], 'calls': [[605.4, 406.8], [597.8, 403.9], [602.9, 406.1]], 'call_spread_px': 8.1, 'agree': False}) | |
| calib_clear_180758 | 2026-11-29 18:07:58 | calib | gemini [603.5, 405.0] hsv None ref None | dpx None dmm None -> SKIP  (error: RuntimeError: no reference motions/gemini_calib/reference_clear.json) | |
| calib_clear_180817 | 2026-11-29 18:08:17 | save-reference | gemini [602.9, 404.6] hsv None ref [602.9, 404.6] | dpx None dmm None -> REFERENCE  (saved motions/gemini_calib/reference_clear.json) | |
| calib_clear_180828 | 2026-11-29 18:08:28 | calib | gemini [602.9, 405.7] hsv None ref [602.9, 404.6] | dpx None dmm [-0.4, 0.6] -> INPLACE  (|d| 0.7 < 4.0 mm) | |
| calib_clear_180836 | 2026-11-29 18:08:36 | calib | gemini [545.3, 384.1] hsv None ref [602.9, 404.6] | dpx None dmm [34.6, 7.4] -> APPLY --clear-shift=34.6,7.4 (ok) | |
| calib_clear_181519 | 2026-11-29 18:15:19 | calib | gemini [544.6, 383.8] hsv None ref [545.3, 384.1] | dpx None dmm [0.4, 0.1] -> INPLACE --clear-shift=34.6,7.4 (|d| 0.4 < 4.0 mm) | |
| calib_clear_181542 | 2026-11-29 18:15:42 | calib | gemini [542.1, 382.3] hsv None ref [545.3, 384.1] | dpx None dmm [2.2, 0.1] -> INPLACE --clear-shift=34.6,7.4 (|d| 2.2 < 4.0 mm) | |
| calib_clear_181610 | 2026-11-29 18:16:10 | calib | gemini [543.4, 380.9] hsv None ref [545.3, 384.1] | dpx None dmm [2.0, -1.0] -> INPLACE --clear-shift=34.6,7.4 (|d| 2.3 < 4.0 mm) | |
| calib_bag_181619 | 2026-11-29 18:16:19 | absolute | gemini [408.3, 575.6] hsv None ref None | dpx None dmm [3.6, 20.6] -> SKIP  (WARN object moved a lot (21.0 > 20.0 mm), re-teach) | |
| calib_clear_181648 | 2026-11-29 18:16:48 | calib | gemini [545.3, 387.4] hsv None ref [545.3, 384.1] | dpx None dmm [-1.1, 1.7] -> INPLACE --clear-shift=34.6,7.4 (|d| 2.0 < 4.0 mm) | |
| calib_clear_181707 | 2026-11-29 18:17:07 | calib | gemini [544.0, 381.6] hsv None ref [545.3, 384.1] | dpx None dmm [1.5, -0.9] -> INPLACE --clear-shift=34.6,7.4 (|d| 1.7 < 4.0 mm) | |
| calib_clear_181731 | 2026-11-29 18:17:31 | calib | gemini [544.0, 384.1] hsv None ref [545.3, 384.1] | dpx None dmm [0.6, 0.4] -> INPLACE --clear-shift=34.6,7.4 (|d| 0.7 < 4.0 mm) | |
| calib_clear_181757 | 2026-11-29 18:17:57 | calib | gemini [544.6, 382.3] hsv None ref [545.3, 384.1] | dpx None dmm [1.0, -0.7] -> INPLACE --clear-shift=34.6,7.4 (|d| 1.2 < 4.0 mm) | |
| calib_bag_181812 | 2026-11-29 18:18:12 | absolute | gemini [410.2, 578.2] hsv None ref None | dpx None dmm [1.9, 21.2] -> APPLY --shift-xy=1.9,21.2 (ok) | |
| calib_bag_181930 | 2026-11-29 18:19:30 | absolute | gemini [455.0, 584.3] hsv None ref None | dpx None dmm [-21.3, 10.7] -> APPLY --shift-xy=-21.3,10.7 (ok) | |
| calib_clear_181953 | 2026-11-29 18:19:53 | calib | gemini [543.4, 384.1] hsv None ref [545.3, 384.1] | dpx None dmm [0.9, 0.6] -> INPLACE --clear-shift=34.6,7.4 (|d| 1.1 < 4.0 mm) | |
| calib_clear_182013 | 2026-11-29 18:20:13 | calib | gemini [542.1, 382.0] hsv None ref [545.3, 384.1] | dpx None dmm [2.3, -0.1] -> INPLACE --clear-shift=34.6,7.4 (|d| 2.3 < 4.0 mm) | |
| calib_bag_182023 | 2026-11-29 18:20:23 | absolute | gemini [459.5, 582.5] hsv None ref None | dpx None dmm [-22.8, 8.5] -> APPLY --shift-xy=-22.8,8.5 (ok) | |
| calib_cup_182051 | 2026-11-29 18:20:51 | absolute | gemini [683.5, 160.6] hsv [682.7, 160.3] ref None | dpx None dmm [3.7, 6.7] -> APPLY --shift-right-mm=-7.6 --deeper-mm=0.3 (ok) | |
| calib_clear_182101 | 2026-11-29 18:21:01 | calib | gemini [541.4, 382.3] hsv None ref [545.3, 384.1] | dpx None dmm [2.5, 0.3] -> INPLACE --clear-shift=34.6,7.4 (|d| 2.5 < 4.0 mm) | |
| calib_clear_182116 | 2026-11-29 18:21:16 | calib | gemini [542.1, 386.3] hsv None ref [545.3, 384.1] | dpx None dmm [0.8, 2.1] -> INPLACE --clear-shift=34.6,7.4 (|d| 2.3 < 4.0 mm) | |
| calib_bag_182125 | 2026-11-29 18:21:25 | absolute | gemini None hsv None ref None | dpx None dmm None -> SKIP  (error: RuntimeError: gemini: no point) | |
| calib_cup_182306 | 2026-11-29 18:23:06 | absolute | gemini [682.2, 160.6] hsv [683.5, 160.5] ref None | dpx None dmm [4.0, 6.9] -> APPLY --shift-right-mm=-7.9 --deeper-mm=0.5 (ok) | |
| calib_clear_182315 | 2026-11-29 18:23:15 | calib | gemini [761.6, 330.5] hsv None ref [545.3, 384.1] | dpx None dmm [-89.0, -97.2] -> ABORT  (clear-cup calls disagree) | |
| calib_cup_182356 | 2026-11-29 18:23:56 | absolute | gemini [683.5, 162.7] hsv [683.3, 160.6] ref None | dpx None dmm [6.8, 5.4] -> APPLY --shift-right-mm=-7.9 --deeper-mm=3.7 (ok) | |
| calib_clear_182403 | 2026-11-29 18:24:03 | calib | gemini [544.6, 385.6] hsv None ref [545.3, 384.1] | dpx None dmm [-0.2, 1.0] -> INPLACE --clear-shift=34.6,7.4 (|d| 1.0 < 4.0 mm) | |
| calib_bag_182711 | 2026-11-29 18:27:11 | absolute | gemini [585.6, 564.5] hsv None ref None | dpx None dmm [-77.3, -37.7] -> SKIP  (WARN object moved a lot (86.0 > 30.0 mm), re-teach) | |
| calib_clear_182719 | 2026-11-29 18:27:19 | calib | gemini [481.9, 400.7] hsv None ref [545.3, 384.1] | dpx None dmm [24.8, 27.8] -> APPLY --clear-shift=59.4,35.2 (ok) | |
| calib_bag_182731 | 2026-11-29 18:27:31 | absolute | gemini [590.1, 558.0] hsv None ref None | dpx None dmm [-77.5, -42.1] -> SKIP  (WARN object moved a lot (88.2 > 30.0 mm), re-teach) | |
| calib_cup_182919 | 2026-11-29 18:29:19 | absolute | gemini [691.2, 157.0] hsv [693.3, 159.9] ref None | dpx None dmm [1.9, 3.9] -> APPLY --shift-right-mm=-4.3 --deeper-mm=0.0 (ok) | |
| calib_clear_183105 | 2026-11-29 18:31:05 | calib | gemini [476.2, 423.4] hsv None ref [545.3, 384.1] | dpx None dmm [19.7, 40.7] -> APPLY --clear-shift=54.3,48.1 (ok) | |
| calib_bag_183116 | 2026-11-29 18:31:16 | absolute | gemini None hsv None ref None | dpx None dmm None -> SKIP  (error: RuntimeError: gemini: no point) | |
| calib_bag_183137 | 2026-11-29 18:31:37 | absolute | gemini [697.6, 160.6] hsv None ref None | dpx None dmm [5.5, -303.2] -> SKIP  (WARN object moved a lot (303.3 > 30.0 mm), re-teach) | |
| calib_bag_183150 | 2026-11-29 18:31:50 | absolute | gemini None hsv None ref None | dpx None dmm None -> SKIP  (error: RuntimeError: gemini: no point) | |
| calib_bag_183214 | 2026-11-29 18:32:14 | absolute | gemini None hsv None ref None | dpx None dmm None -> SKIP  (error: RuntimeError: gemini: no point) | |
| calib_clear_184218 | 2026-11-29 18:42:18 | calib | gemini [477.4, 424.1] hsv None ref [545.3, 384.1] | dpx None dmm [18.9, 40.6] -> APPLY --clear-shift=53.5,48.0 (ok) | |
| calib_bag_184229 | 2026-11-29 18:42:29 | absolute | gemini [639.4, 611.6] hsv None ref None | dpx None dmm [-117.1, -31.7] -> SKIP  (WARN object moved a lot (121.3 > 120.0 mm), re-teach) | |
| calib_bag_184320 | 2026-11-29 18:43:20 | absolute | gemini [640.6, 613.8] hsv None ref None | dpx None dmm [-118.3, -31.0] -> APPLY --shift-xy=-118.3,-31.0 (ok) | |
| calib_clear_184332 | 2026-11-29 18:43:32 | calib | gemini [476.8, 424.8] hsv None ref [545.3, 384.1] | dpx None dmm [18.9, 41.2] -> APPLY --clear-shift=53.5,48.6 (ok) | |
| calib_bag_184344 | 2026-11-29 18:43:44 | absolute | gemini [641.9, 615.2] hsv None ref None | dpx None dmm [-119.3, -30.8] -> APPLY --shift-xy=-119.3,-30.8 (ok) | |
| calib_bag_184410 | 2026-11-29 18:44:10 | absolute | gemini [641.9, 614.5] hsv None ref None | dpx None dmm [-119.1, -31.1] -> APPLY --shift-xy=-119.1,-31.1 (ok) | |
| calib_clear_184426 | 2026-11-29 18:44:26 | calib | gemini [477.4, 424.4] hsv None ref [545.3, 384.1] | dpx None dmm [18.7, 40.8] -> APPLY --clear-shift=53.3,48.2 (ok) | |
| calib_bag_184438 | 2026-11-29 18:44:38 | absolute | gemini [642.6, 612.0] hsv None ref None | dpx None dmm [-118.7, -32.5] -> APPLY --shift-xy=-118.7,-32.5 (ok) | |
| calib_cup_184455 | 2026-11-29 18:44:55 | absolute | gemini [689.9, 158.4] hsv [693.2, 159.9] ref None | dpx None dmm [0.9, 4.7] -> APPLY --shift-right-mm=-4.6 --deeper-mm=-1.3 (ok) | |
| calib_clear_184506 | 2026-11-29 18:45:06 | calib | gemini [475.5, 428.4] hsv None ref [545.3, 384.1] | dpx None dmm [18.3, 43.3] -> APPLY --clear-shift=52.9,50.7 (ok) | |
| calib_bag_184536 | 2026-11-29 18:45:36 | absolute | gemini [640.0, 614.2] hsv None ref None | dpx None dmm [-118.1, -30.7] -> APPLY --shift-xy=-118.1,-30.7 (ok) | |
| calib_clear_184550 | 2026-11-29 18:45:50 | calib | gemini [476.8, 427.0] hsv None ref [545.3, 384.1] | dpx None dmm [18.1, 42.2] -> APPLY --clear-shift=52.7,49.6 (ok) | |
| calib_bag_184605 | 2026-11-29 18:46:05 | absolute | gemini [638.7, 615.6] hsv None ref None | dpx None dmm [-117.9, -29.6] -> APPLY --shift-xy=-117.9,-29.6 (ok) | |
| calib_cup_184750 | 2026-11-29 18:47:50 | absolute | gemini [693.8, 160.6] hsv [693.6, 160.0] ref None | dpx None dmm [1.0, 5.3] -> APPLY --shift-right-mm=-5.2 --deeper-mm=-1.4 (ok) | |
| calib_clear_184759 | 2026-11-29 18:47:59 | calib | gemini [476.2, 424.1] hsv None ref [545.3, 384.1] | dpx None dmm [19.4, 41.0] -> APPLY --clear-shift=54.0,48.4 (ok) | |
| calib_cup_190157 | 2026-11-29 19:01:57 | absolute | gemini [681.0, 164.2] hsv [684.1, 167.9] ref None | dpx None dmm [2.4, 10.6] -> SKIP  (WARN object moved a lot (10.9 > 10.0 mm), re-teach) | |
| calib_clear_190204 | 2026-11-29 19:02:04 | calib | gemini [476.8, 422.6] hsv None ref [545.3, 384.1] | dpx None dmm [19.6, 40.1] -> APPLY --clear-shift=54.2,47.5 (ok) | |
| calib_bag_190223 | 2026-11-29 19:02:23 | absolute | gemini [481.3, 425.5] hsv None ref None | dpx None dmm [20.1, -73.7] -> APPLY --shift-xy=20.1,-73.7 (ok) | |
| calib_clear_190238 | 2026-11-29 19:02:38 | calib | gemini [728.3, 349.2] hsv None ref [545.3, 384.1] | dpx None dmm [17.5, 44.7] -> APPLY --clear-shift=52.1,52.1 (Gemini calls disagree -> pink plate centroid shift; ok) | |
| calib_bag_190251 | 2026-11-29 19:02:51 | absolute | gemini [481.3, 422.6] hsv None ref None | dpx None dmm [21.1, -75.2] -> APPLY --shift-xy=21.1,-75.2 (ok) | |
| calib_clear_190314 | 2026-11-29 19:03:14 | calib | gemini [992.6, 273.6] hsv None ref [545.3, 384.1] | dpx None dmm [17.7, 44.5] -> APPLY --clear-shift=52.3,51.9 (Gemini calls disagree -> pink plate centroid shift; ok) | |
| calib_bag_190322 | 2026-11-29 19:03:22 | absolute | gemini [478.1, 422.6] hsv None ref None | dpx None dmm [22.7, -74.2] -> APPLY --shift-xy=22.7,-74.2 (ok) | |
| calib_clear_190343 | 2026-11-29 19:03:43 | calib | gemini [995.8, 271.8] hsv None ref [545.3, 384.1] | dpx None dmm [-191.5, -209.9] -> ABORT  (clear cup moved 284.2 > 60.0 mm) | |
| calib_bag_190351 | 2026-11-29 19:03:51 | absolute | gemini [478.1, 424.1] hsv None ref None | dpx None dmm [22.2, -73.4] -> APPLY --shift-xy=22.2,-73.4 (ok) | |
| calib_clear_190425 | 2026-11-29 19:04:25 | calib | gemini [481.3, 421.9] hsv None ref [545.3, 384.1] | dpx None dmm [17.8, 38.4] -> APPLY --clear-shift=52.4,45.8 (ok) | |
