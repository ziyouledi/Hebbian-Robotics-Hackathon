"""Task B from the taught bag_grasp pose (motions/teach/teach1/poses.json), encoder-only.

transit high -> hover (+30) -> measured-z step-down to the taught z -> close 0 (stopped_short check) ->
stepped lift (taught orientation) -> HOLD pose (or --drop-pose taught name: carry and drop).

  .venv/bin/python scripts/taught_bag.py --run B1 [--dry-run] [--hold 230,60,175]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import taught_cup_to_plate as T  # noqa: E402  (H/move/gripper/preview/state helpers)
from taught_cup_to_plate import Abort, log  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


BAG_MIN = 0.013   # empty close = 0.0114 (reached); B7 held at 0.0185 -> gripped/lost threshold


def soft_move(T, p, o, speed, tag, min_open=None):
    """After the grasp: StoppedShort is NOT fatal (user, B6) - log, re-read state, continue; abort only if the bag is lost."""
    try:
        got = T.move(p, o, speed, tag)
    except Abort as e:
        got = T.pos()
        log(f"  {tag}: stopped short ({str(e)[:90]}) -> continuing from {got}")
    o_ = T.opening()
    min_open = BAG_MIN if min_open is None else min_open
    if o_ < min_open:
        raise Abort(f"bag lost at {tag} (opening {o_:.4f} < {min_open})")
    return got


def tilt_o(x, y, tilt_deg, yaw):
    az = math.atan2(y - T.PAN[1], x - T.PAN[0]); t = math.radians(tilt_deg)
    return {"approach": [math.sin(t) * math.cos(az), math.sin(t) * math.sin(az), -math.cos(t)], "jaw_yaw_degrees": yaw}


def do_drop(T, out, dp, od, pre_d, hold, yaw, a, res):
    """hold -> tilt-50 pre-drop (+10) -> drop pose (commanded, B1) -> release -> rise -> back to the hold pose."""
    if T.opening() < BAG_MIN:
        raise Abort("no bag in the gripper")
    T.move(*pre_d, 8, "pre drop")
    got = T.move(dp, od, 6, "drop pose")
    log(f"at drop: measured {got}, opening {T.opening():.4f}")
    T.H("camera", "snapshot", "--out", str(out / "wrist_predrop.jpg"), "wrist")
    T.gripper(a.open)
    time.sleep(1.0)
    T.H("camera", "snapshot", "--out", str(out / "wrist_dropped.jpg"), "wrist")
    T.move([dp[0], dp[1], dp[2] + 30.0], od, 6, "rise 30")
    T.move(hold[:3], tilt_o(hold[0], hold[1], hold[3], yaw), 8, "retreat")
    res["result"] = "BAG_DROPPED"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--poses", default="motions/teach/teach1/poses.json")
    ap.add_argument("--hover-dz", type=float, default=30.0)
    ap.add_argument("--sag-ff", type=float, default=8.0)
    ap.add_argument("--lift-z", default="64,80,100")
    ap.add_argument("--hold", default="240,60,175,75", help="tool x,y,z,tilt to hold the bag at")
    ap.add_argument("--drop-pose", default="bag_drop", help="taught pose to drop at ('' = grasp and hold only)")
    ap.add_argument("--open", type=float, default=0.6)
    ap.add_argument("--from-hold", action="store_true", help="bag already held: carry to --drop-pose and release")
    ap.add_argument("--top-z", type=float, default=110.0, help="highest z of the taught grasp orientation (reach limit)")
    ap.add_argument("--grasp-pose", default="bag_grasp", help="pose name in poses.json (bag_grasp2 = hand-corrected)")
    ap.add_argument("--resume-holding", action="store_true", help="bag already gripped (stopped-short lift): continue lift/transit/drop")
    ap.add_argument("--max-low-mm", type=float, default=6.0, help="accept a grasp up to this far below the taught z (no up-correct)")
    ap.add_argument("--gemini", action="store_true", help="opt-in: Gemini absolute (+user_adjust) correction onto --grasp-pose")
    ap.add_argument("--gemini-max-mm", type=float, default=20.0)
    ap.add_argument("--gemini-fallback-time", type=float, default=0.0, help="epoch of the pre-flight that produced --gemini-fallback-xy")
    ap.add_argument("--bag-wrong-below", type=float, default=0.020, help="stopped_short close below this = not the bag")
    ap.add_argument("--grasp-yaw", type=float, default=None, help="override the jaw yaw (rack rotated)")
    ap.add_argument("--grasp-tilt", type=float, default=None, help="override the approach tilt from vertical (deg, radial)")
    ap.add_argument("--grasp-dz", type=float, default=0.0, help="shift the taught grasp z (retry: -3 per attempt)")
    ap.add_argument("--lean", action="store_true", help="minimal waypoints: axis move to 20 mm short + <= 2 fine steps")
    ap.add_argument("--gemini-clear", action="store_true", help="opt-in: shift the drop pose by Gemini's clear-cup move")
    ap.add_argument("--clear-max-mm", type=float, default=60.0)
    ap.add_argument("--gemini-fallback-xy", default="", help="shift used when Gemini gives no correction, e.g. -16.5,-0.5")
    ap.add_argument("--grip-test", action="store_true", help="close, report, re-open IN PLACE and withdraw (no lift)")
    ap.add_argument("--fine", action="store_true", help="old fine-stepped motion (default: few key points, 17:36)")
    ap.add_argument("--axis", type=float, default=0.0, help="enter/exit along the grasp approach axis this far (mm), e.g. 75")
    ap.add_argument("--retract-mm", type=float, default=0.0, help="after the lift, retract this far back along the approach before rising")
    ap.add_argument("--shift-xy", default="", help="shift the taught bag grasp by dx,dy mm")
    ap.add_argument("--drop-above", type=float, default=20.0)
    ap.add_argument("--bag-min-open", type=float, default=BAG_MIN, help="gripped/lost threshold (default 0.013)")
    a = ap.parse_args()
    globals()["BAG_MIN"] = a.bag_min_open
    T.DRY = a.dry_run
    out = Path(f"/tmp/rua-agent/taught/{a.run}"); out.mkdir(parents=True, exist_ok=True)
    T.LOGF = open(out / "log.txt", "a")
    P = {p["pose"]: p for p in json.loads((ROOT / a.poses).read_text())["poses"]}
    B = P[a.grasp_pose]
    b, ob = list(B["tool"]["position_mm"]), B["tool"]["orientation"]
    if a.grasp_dz:                              # autonomous retry after BAG_MISSED: grasp a bit lower
        b[2] += a.grasp_dz
    clear_sh = None
    clear_info = None
    gem_abort = None
    if a.gemini_clear and a.drop_pose:          # the clear cup moved -> drop pose follows it (no fallback: abort)
        dec, sh, calib = T.run_clear_calib(a.clear_max_mm)
        log(f"GEMINI CLEAR: {calib} -> {dec} shift {sh}")
        clear_info = dict(decision=dec, shift=sh, calib=calib)
        clear_sh = sh if any(sh) else None
    gem = None
    if a.gemini and not (a.from_hold or a.resume_holding):   # opt-in Gemini (absolute + user_adjust) onto --grasp-pose
        flags, calib = T.run_gemini_calib("bag", a.grasp_pose, a.gemini_max_mm)
        log(f"GEMINI: {calib} -> flags '{flags}'")
        gem = dict(calib=calib, flags=flags)
        for f in flags.split():
            k, _, v = f.partition("=")
            if k == "--shift-xy":
                dx, dy = (float(q) for q in v.split(","))
                if a.shift_xy:
                    ox, oy = (float(q) for q in a.shift_xy.split(","))
                    dx, dy = dx + ox, dy + oy
                a.shift_xy = f"{dx},{dy}"
        import re
        mt = re.search(r"target=\(([-\d.]+),([-\d.]+)\)", calib)
        if mt and clear_info and clear_info.get("decision") in ("APPLY", "INPLACE"):
            cc = (T.CLEAR_PROVEN_CENTER[0] + clear_info["shift"][0], T.CLEAR_PROVEN_CENTER[1] + clear_info["shift"][1])
            bt = (float(mt.group(1)), float(mt.group(2)))
            if math.dist(bt, cc) < 40.0:     # B16 dry-run: Gemini 'bag' = the bag still sitting in the clear cup
                gem_abort = (f"Gemini bag target {bt} is {math.dist(bt, cc):.0f} mm from the clear-cup centre "
                             f"{tuple(round(v, 1) for v in cc)}: the bag is still IN the clear cup -> reset the props")
        if gem_abort:
            pass
        elif not flags and "moved a lot" in calib:   # B14: Gemini found the bag 86 mm away -> fixed fallback grabbed the clear cup
            gem_abort = f"Gemini located the bag beyond the {a.gemini_max_mm:g} mm cap ({calib[:110]}) -> not picking at the old spot"
        elif not flags:
            age = time.time() - a.gemini_fallback_time if a.gemini_fallback_time else None
            if a.gemini_fallback_xy and not a.shift_xy and (not a.gemini_fallback_time or age <= 60.0):
                a.shift_xy = a.gemini_fallback_xy
            elif a.gemini_fallback_time:
                gem_abort = f"Gemini failed and the pre-flight is {age:.0f} s old (> 60 s) -> not picking"
            elif not a.shift_xy:
                gem_abort = "Gemini failed and no fresh pre-flight fallback -> not picking (never the old fixed spot)"
            log(f"GEMINI: no correction applied (SKIP / > cap / failed) -> fallback shift '{a.shift_xy or 'none'}'")
    if a.shift_xy:                              # e.g. Gemini relative correction; approach re-aimed radially (5-DOF)
        sx, sy = (float(v) for v in a.shift_xy.split(","))
        b = [b[0] + sx, b[1] + sy, b[2]]
        hz = math.hypot(*ob["approach"][:2]); rx, ry = b[0] - T.PAN[0], b[1] - T.PAN[1]; rn = math.hypot(rx, ry)
        ob = dict(ob, approach=[hz * rx / rn, hz * ry / rn, ob["approach"][2]])
        log(f"bag grasp shifted by ({sx}, {sy}) -> {b}, approach {ob['approach']}")
    if a.grasp_yaw is not None or a.grasp_tilt is not None:   # rack rotated (B15: -73 deg) -> rotate the jaws with it
        a._yaw_keep = ob["jaw_yaw_degrees"]      # transfers/hold/drop keep the taught yaw (hold unreachable at 56.5)
        tilt0 = math.degrees(math.acos(max(-1.0, min(1.0, -ob["approach"][2]))))
        ob = tilt_o(b[0], b[1], a.grasp_tilt if a.grasp_tilt is not None else tilt0,
                    a.grasp_yaw if a.grasp_yaw is not None else ob["jaw_yaw_degrees"])
        log(f"bag grasp orientation override: tilt {a.grasp_tilt} yaw {a.grasp_yaw} -> {ob}")
    hold = [float(v) for v in a.hold.split(",")]
    lifts = [float(v) for v in a.lift_z.split(",")]
    res = {"run": a.run, "result": None}
    try:
        if gem_abort:
            raise Abort(gem_abort)
        if clear_info:
            res["clear"] = clear_info
            if clear_info["decision"] not in ("APPLY", "INPLACE"):
                raise Abort(f"clear cup not located / moved too far ({clear_info['decision']}): not picking")
        cur = T.pos()
        log(f"start {cur}; bag_grasp {b} opening(taught) {B['gripper_opening']}")
        yaw = getattr(a, "_yaw_keep", ob["jaw_yaw_degrees"])
        tin = [([b[0], b[1], 150.0], tilt_o(b[0], b[1], 60, yaw)), ([b[0], b[1], 130.0], tilt_o(b[0], b[1], 40, yaw)),
               ([b[0], b[1], a.top_z], ob)]
        rb = b
        pre_out = []
        if a.retract_mm:                          # B4: retract straight back along the approach at the lift top, then rise
            hz_ = math.hypot(*ob["approach"][:2]); ux_, uy_ = ob["approach"][0] / hz_, ob["approach"][1] / hz_
            rb = [b[0] - a.retract_mm * ux_, b[1] - a.retract_mm * uy_, b[2]]
            rx_, ry_ = rb[0] - T.PAN[0], rb[1] - T.PAN[1]; rn_ = math.hypot(rx_, ry_)
            ob_r = dict(ob, approach=[hz_ * rx_ / rn_, hz_ * ry_ / rn_, ob["approach"][2]])
            pre_out = [([rb[0], rb[1], lifts[-1]], ob_r)]
        tout = pre_out + [([rb[0], rb[1], 120.0], tilt_o(rb[0], rb[1], 40, yaw)), ([rb[0], rb[1], 140.0], tilt_o(rb[0], rb[1], 50, yaw)),
                ([285.0, 110.0, 160.0], tilt_o(285.0, 110.0, 60, yaw)), (hold[:3], tilt_o(hold[0], hold[1], hold[3], yaw))]
        AX = ob["approach"]
        L = lambda t: [b[0] - t * AX[0], b[1] - t * AX[1], b[2] - t * AX[2]]   # back along the approach axis
        ax_steps = [a.axis * k / 5 for k in range(5, 0, -1)] if a.axis else []   # e.g. 75,60,45,30,15
        if a.lean and a.axis:          # 18:15 lead: one axis move to 20 mm short, then <= 2 fine descent steps
            ax_steps = [a.axis, 20.0]
        # user 17:42: keep the FINE grasp phase (axis entry steps, 5 mm descent loop); smooth transfers only
        if a.axis:   # bag_grasp2: the taught orientation is reachable only along its own approach line near the rack
            E = L(a.axis)
            tin = [([E[0], E[1], 150.0], tilt_o(E[0], E[1], 60, yaw)), ([E[0], E[1], 135.0], tilt_o(E[0], E[1], 40, yaw))]
            tout = [([E[0], E[1], 135.0], tilt_o(E[0], E[1], 40, yaw)), ([E[0], E[1], 150.0], tilt_o(E[0], E[1], 50, yaw)),
                    ([285.0, 110.0, 160.0], tilt_o(285.0, 110.0, 60, yaw)), (hold[:3], tilt_o(hold[0], hold[1], hold[3], yaw))]
            if not a.fine:             # one transfer in (home -> above the rack), two out (rise+tilt, hold)
                tin = tin[1:]
                tout = [tout[1], tout[3]]
        for k, (p_, o_) in enumerate(tin):
            T.preview(p_, o_, f"in{k}")
        if a.axis:
            for t in ax_steps + [0.0]:
                T.preview(L(t), ob, f"axis{t:.0f}")
        else:
            T.preview([b[0], b[1], b[2] + a.hover_dz], ob, "hover")
            T.preview(b, ob, "grasp")
            for z in lifts:
                T.preview([b[0], b[1], z], ob, f"lift{z:.0f}")
        for k, (p_, o_) in enumerate(tout):
            T.preview(p_, o_, f"out{k}")
        if a.drop_pose:
            Dp = P[a.drop_pose]
            dp, od = Dp.get("commanded_mm") or Dp["tool"]["position_mm"], Dp["tool"]["orientation"]
            if clear_sh:
                dp = [dp[0] + clear_sh[0], dp[1] + clear_sh[1], dp[2]]; od = T.reaim(od, dp)
                log(f"drop pose follows the clear cup by {clear_sh} -> {[round(v, 1) for v in dp]}")
                try:
                    T.preview(dp, od, "drop (shifted)")
                except Abort:                  # 5-DOF reach: re-tilt the shifted drop until reachable
                    for tilt in (35, 40, 45, 50, 55, 60):   # closest to the proven 30 first
                        try:
                            o_ = tilt_o(dp[0], dp[1], tilt, od["jaw_yaw_degrees"]); T.preview(dp, o_, f"drop tilt {tilt}")
                            od = o_; log(f"drop orientation re-tilted to {tilt} deg"); break
                        except Abort:
                            continue
            yaw_d = od["jaw_yaw_degrees"]
            pre_d = ([dp[0], dp[1], dp[2] + 10.0], tilt_o(dp[0], dp[1], 50, yaw_d))
            T.preview(*pre_d, "pre drop (tilt 50)")
            T.preview(dp, od, "drop")
        if a.dry_run:
            res["result"] = "DRY_OK"
            return
        if a.from_hold:
            if not a.drop_pose:
                raise Abort("--from-hold needs --drop-pose")
            o = T.opening()
            log(f"from hold: {T.pos()} opening {o:.4f}")
            if o < BAG_MIN:
                raise Abort("no bag in the gripper")
            do_drop(T, out, dp, od, pre_d, hold, yaw, a, res)
            return
        if a.resume_holding:
            sag = a.sag_ff
        else:
            T.gripper(a.open)
            for k, (p_, o_) in enumerate(tin):
                T.move(p_, o_, (12 if k == 0 else 8) if a.fine else 20, f"in{k}")
            if a.axis:
                for t in ax_steps:
                    p_ = L(t)
                    got = T.move([p_[0], p_[1], p_[2] + a.sag_ff], ob, 10 if t == ax_steps[0] else 5, f"axis in {t:.0f}")
                zc = L(ax_steps[-1])[2] + a.sag_ff
            else:
                got = T.move([b[0], b[1], b[2] + a.hover_dz + a.sag_ff], ob, 10, "hover")
                zc = b[2] + a.hover_dz + a.sag_ff
            zfloor = b[2] - 12.0
            for k in range(2 if a.lean else 20):
                if got[2] <= b[2] + 1.0:
                    break
                zc = max(zfloor, zc - min(10.0 if a.lean else 5.0, got[2] - b[2]))
                got = T.move([b[0], b[1], zc], ob, 4, f"down{k}")
                if zc <= zfloor:
                    break
            while got[2] < b[2] - a.max_low_mm and zc < b[2] + 15:   # overshoot > max_low_mm only (B10: +3.6 up-correct jumped +12)
                zc += b[2] - got[2]
                got = T.move([b[0], b[1], zc], ob, 3, "up-correct")
            log(f"at grasp: measured {got} vs taught {b} (xy {math.dist(got[:2], b[:2]):.1f}, dz {got[2] - b[2]:+.1f}), cmd z {zc:.1f}")
            res["grasp_measured"] = got
            T.H("camera", "snapshot", "--out", str(out / "wrist_pre.jpg"), "wrist")
            g = T.gripper(0.0)
            time.sleep(0.5)
            o1 = T.opening()
            log(f"CLOSE: kind {g.get('kind')} opening {o1:.4f} (taught {B['gripper_opening']})")
            T.H("camera", "snapshot", "--out", str(out / "wrist_closed.jpg"), "wrist")
            wrong = g.get("kind") == "stopped_short" and o1 < a.bag_wrong_below   # B14: clear-cup rim = 0.0157
            if wrong:
                log(f"WRONG OBJECT? close {o1:.4f} < {a.bag_wrong_below} (bag 0.077-0.086) -> open in place, withdraw, abort")
            if a.grip_test or wrong or g.get("kind") != "stopped_short" or o1 < BAG_MIN:
                # empty close: get safely out; StoppedShort on the exit is NOT fatal (near the reach limit)
                T.gripper(a.open)
                if a.axis:
                    for t in ax_steps[::-1]:
                        p_ = L(t); soft_move(T, [p_[0], p_[1], p_[2] + (zc - got[2])], ob, 5, f"axis out {t:.0f}", min_open=0.0)
                    for p_, o_ in tin[::-1]:
                        soft_move(T, p_, o_, 10, "exit up", min_open=0.0)
                else:
                    soft_move(T, [b[0], b[1], zc + a.hover_dz], ob, 6, "retreat up", min_open=0.0)
                res["result"] = "GRIP_TEST" if a.grip_test else ("BAG_WRONG_OBJECT" if wrong else "BAG_MISSED")
                res["close"] = {"kind": g.get("kind"), "opening": o1}
                log(f"BAG_MISSED: close {g.get('kind')} opening {o1:.4f}; opened and withdrawn to {T.pos()}")
                return
            sag = zc - got[2]
        lift_pts = [L(t) for t in ax_steps[::-1]] if a.axis else [[b[0], b[1], z] for z in lifts]
        if a.resume_holding:            # B6: resume after a stopped-short lift; skip lift points already below us
            cur_ = T.pos()
            lift_pts = [q for q in lift_pts if q[2] > cur_[2] + 3.0]
            log(f"RESUME holding at {cur_}, opening {T.opening():.4f}; remaining lift points {[[round(v, 1) for v in q] for q in lift_pts]}")
        for p_ in lift_pts:
            z = p_[2]
            got = soft_move(T, [p_[0], p_[1], z + sag], ob, 5, f"lift{z:.0f}")
            o = T.opening()
            log(f"  lift z {z}: measured {got[2]:.1f} opening {o:.4f}")
            if o < BAG_MIN:
                raise Abort("bag lost during the lift")
        for k, (p_, o_) in enumerate(tout):
            got = soft_move(T, [p_[0], p_[1], p_[2] + sag], o_, 6 if a.fine else 12, f"out{k}")
            o = T.opening()
            log(f"  {p_} measured {got} opening {o:.4f}")
            if o < BAG_MIN:
                raise Abort("bag lost while moving to the hold pose")
        o = T.opening()
        log(f"HOLD at {got}, opening {o:.4f}")
        T.H("camera", "snapshot", "--out", str(out / "wrist_hold.jpg"), "wrist")
        res["result"] = "HOLDING_BAG" if o >= BAG_MIN else "BAG_LOST"
        if a.drop_pose and o >= BAG_MIN:
            do_drop(T, out, dp, od, pre_d, hold, yaw, a, res)
    except Abort as e:
        res["result"] = f"ABORT: {e}"
        log(f"ABORT: {e}")
    finally:
        if a.gemini:
            T.log_selfcal(dict(run=a.run, time=time.strftime("%F %T"), target="bag", pose=a.grasp_pose, gemini=gem,
                               grasp_measured=res.get("grasp_measured"), close=res.get("close"), result=res.get("result")))
        (out / "result.json").write_text(json.dumps(res, indent=1, default=str))
        log(f"RESULT {res['result']}  files: {out}")


if __name__ == "__main__":
    main()
