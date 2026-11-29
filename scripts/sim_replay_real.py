#!/usr/bin/env python3
"""Replay a real SO-101 taught run (/tmp/rua-agent/taught/<RUN>/log.txt) in MuJoCo and measure the sim-to-real gap.

Headless, in-process, and it never talks to a station: no `hebbian-rua` call is made, so it is safe while
another session drives the real arm.

Model: `hackathon.mujoco_sim.build_barista_mjspec()` (the repo's sim plant: SO-101 soft-gripper URDF + the
same position servos kp=180/kv=14) with a `tool` site at the URDF `gripper_frame_link` (the RUA tool point).
Props get gravity compensation and contacts are disabled, so the replay is arm-only (the scene's props sit at
sim layout positions, not the taught ones).

IK: own damped least-squares solver on position + approach (tool +Z) + jaw yaw (RUA convention: yaw is the
angle of tool +X about the approach, measured from world +X projected onto the plane normal to the approach,
sign-flipped; world +Y is the reference when the approach is within ~18 deg of +-X). It is validated against every `preview-pose ... joints [...]` station answer found in the logs.

Motion: the station's settings from so101-common.toml: a synchronized trapezoid with the per-command
`--speed-degrees-per-second` cap, accel 5 rad/s^2, then settle until every joint is within 0.05 rad for
0.15 s (2 s timeout -> stopped_short).

Usage:
    .venv/bin/python scripts/sim_replay_real.py --run B11 --run A18 --run A21 --run B10 [--video] \
        [--out ~/data/hebbian-demo/sim_replay/]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

RUNS_DIR = Path("/tmp/rua-agent/taught")
DEFAULT_OUT = Path("~/data/hebbian-demo/sim_replay").expanduser()
RECORDINGS_DIR = Path("~/data/hebbian-demo").expanduser()

# Station motion settings (hebbian-rua profiles/so101-common.toml)
ACCEL = 5.0
SETTLE_ERR = 0.05
SETTLE_DWELL = 0.15
SETTLE_TIMEOUT = 2.0
GRIPPER_DEG = (-12.1, 126.2)  # target deg = a + b * value (fit to logged gripper targets/measurements)
IK_FLAG_MM = 2.0
IK_FLAG_DEG = 3.0

# ---------------------------------------------------------------------------------------------- parsing

_TS = r"(\d\d:\d\d:\d\d)"
_CMD = re.compile(_TS + r" \$ hebbian-rua (move-pose|move-joints|gripper|preview-pose) arm (.*)$")
_RES = re.compile(
    _TS + r"\s+-> (.*?):? (completed|stopped_short|was_limited|failed|refused)\b"
    r"(?: measured \[([^\]]+)\])?(.*)$"
)
_PREV = re.compile(
    _TS + r"\s+preview (.*?) \[([^\]]+)\]: err ([\d.]+) mm ([\d.]+) deg joints \[([^\]]+)\] -> (\w+)"
)
_START = re.compile(r"start \[([^\]]+)\]")


def _floats(s: str) -> list[float]:
    return [float(v) for v in s.replace(" ", "").split(",") if v]


def _secs(ts: str) -> int:
    h, m, s = (int(v) for v in ts.split(":"))
    return h * 3600 + m * 60 + s


def _opt(args: str, name: str) -> str | None:
    m = re.search(r"--" + name + r" (\S+)", args)
    return m.group(1) if m else None


def _parse_args(kind: str, args: str) -> dict:
    out: dict = {}
    if kind in ("move-pose", "preview-pose"):
        out["target_mm"] = _floats(_opt(args, "position-mm") or "")
        ap = _opt(args, "approach")
        out["approach"] = _floats(ap) if ap else None
        yaw = _opt(args, "jaw-yaw-degrees")
        out["yaw_deg"] = float(yaw) if yaw else None
    elif kind == "move-joints":
        out["joints_deg"] = _floats(_opt(args, "joints-degrees") or "")
    elif kind == "gripper":
        out["value"] = float(args.split()[0])
    sp = _opt(args, "speed-degrees-per-second")
    out["speed_dps"] = float(sp) if sp else None
    return out


def parse_log(text: str) -> dict:
    """Parse a taught-run log into ordered arm commands (+ real results), station IK previews and start pose."""
    commands: list[dict] = []
    previews: list[dict] = []
    start = None
    pending: dict | None = None
    pending_preview: dict | None = None
    for line in text.splitlines():
        if start is None and (m := _START.search(line)):
            start = _floats(m.group(1))
        if m := _CMD.match(line):
            ts, kind, args = m.groups()
            if kind == "preview-pose":
                pending_preview = {"t": _secs(ts), **_parse_args(kind, args)}
                continue
            if pending is not None:  # previous command never got a result line
                commands.append(pending)
            pending = {
                "t_cmd": _secs(ts), "kind": kind, "label": "", "status": "no_result",
                "t_res": None, "real_mm": None, "gripper_kind": None, **_parse_args(kind, args),
            }
            continue
        if (m := _PREV.match(line)) and pending_preview is not None:
            ts, label, pos, err_mm, err_deg, joints, verdict = m.groups()
            previews.append({
                **pending_preview, "label": label, "err_mm": float(err_mm), "err_deg": float(err_deg),
                "joints_deg": _floats(joints), "verdict": verdict,
            })
            pending_preview = None
            continue
        if (m := _RES.match(line)) and pending is not None:
            ts, label, status, measured, extra = m.groups()
            pending.update(label=label.strip(), status=status, t_res=_secs(ts))
            if measured:
                pending["real_mm"] = _floats(measured)
            if km := re.search(r"'kind': '(\w+)'", extra or ""):
                pending["gripper_kind"] = km.group(1)
            commands.append(pending)
            pending = None
    if pending is not None:
        commands.append(pending)
    for i, c in enumerate(commands):
        c["idx"] = i
    return {"commands": commands, "previews": previews, "start_mm": start}


def assign_phases(commands: list[dict]) -> None:
    """transfer / approach / grasp / carry / pour from labels plus the gripper holding state."""
    holding = False
    for c in commands:
        lab = c["label"].lower()
        if c["kind"] == "gripper":
            closing = c["value"] < 0.3
            c["phase"] = "grasp" if closing or holding else "transfer"
            holding = closing
            continue
        if any(k in lab for k in ("pour", "roll", "drop", "tilt")):
            c["phase"] = "pour"
        elif any(k in lab for k in ("down", "up-correct", "grasp z", "at grasp")):
            c["phase"] = "grasp"
        elif holding:
            c["phase"] = "carry"
        elif any(k in lab for k in ("axis in", "standoff z", "adv", "standoff")) and "high" not in lab:
            c["phase"] = "approach"
        else:
            c["phase"] = "transfer"


# ---------------------------------------------------------------------------------------------- sim


class SimArm:
    def __init__(self) -> None:
        import mujoco

        from hackathon.mujoco_sim import build_barista_mjspec

        self.mj = mujoco
        spec = build_barista_mjspec()
        spec.body("gripper_link").add_site(
            name="tool", pos=[-0.000777061, 0.000848136, -0.106683131], quat=[0, 0, 1, 0]
        )
        self.model = spec.compile()
        m = self.model
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        arm_bodies = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")}
        for b in range(1, m.nbody):  # props float in place (arm-only replay)
            root = m.body_rootid[b]
            if m.body_jntnum[root] and m.jnt_type[m.body_jntadr[root]] == mujoco.mjtJoint.mjJNT_FREE:
                m.body_gravcomp[b] = 1.0
        del arm_bodies
        self.data = mujoco.MjData(m)
        self.kin = mujoco.MjData(m)
        self.site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tool")
        self.lo = m.jnt_range[:5, 0].copy()
        self.hi = m.jnt_range[:5, 1].copy()
        self.renderer = None
        self.frames: list[np.ndarray] = []
        self.overlay = ""

    # -- kinematics
    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.kin.qpos[:5] = q
        self.mj.mj_kinematics(self.model, self.kin)
        return self.kin.site_xpos[self.site] * 1000.0, self.kin.site_xmat[self.site].reshape(3, 3).copy()

    @staticmethod
    def yaw_of(R: np.ndarray) -> float:
        x, z = R[:, 0], R[:, 2]
        # world +X projected onto the plane normal to the approach; world +Y when the approach is near +-X
        # (fit to station previews: approach x 0.93 still uses +X, 0.998 uses +Y)
        ref = np.array([1.0, 0, 0]) if abs(z[0]) < 0.95 else np.array([0, 1.0, 0])
        e1 = ref - z * (ref @ z)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(z, e1)
        return -math.degrees(math.atan2(x @ e2, x @ e1))

    def pose_err(self, q, pos, appr, yaw) -> np.ndarray:
        p, R = self.fk(q)
        r = [*(p - pos)]
        if appr is not None:
            r += list(np.degrees(R[:, 2] - appr))
        if yaw is not None:
            r.append((self.yaw_of(R) - yaw + 180.0) % 360.0 - 180.0)
        return np.array(r)

    def ik(self, pos, appr, yaw, seed) -> tuple[np.ndarray, float, float]:
        pos = np.asarray(pos, float)
        appr = None if appr is None else np.asarray(appr, float) / np.linalg.norm(appr)
        best = None
        seeds = [np.asarray(seed, float)]
        alt = seeds[0].copy()
        alt[4] += math.pi if alt[4] < 0 else -math.pi
        seeds.append(alt)
        for yaw_c in ([yaw, yaw + 180.0] if yaw is not None else [None]):
            for s in seeds:
                q = np.clip(s.copy(), self.lo, self.hi)
                lam = 1e-2
                for _ in range(200):
                    r = self.pose_err(q, pos, appr, yaw_c)
                    if np.linalg.norm(r) < 1e-3:
                        break
                    J = np.zeros((len(r), 5))
                    for j in range(5):
                        dq = np.zeros(5)
                        dq[j] = 1e-5
                        J[:, j] = (self.pose_err(q + dq, pos, appr, yaw_c) - r) / 1e-5
                    step = np.linalg.solve(J.T @ J + lam * np.eye(5), -J.T @ r)
                    qn = np.clip(q + step, self.lo, self.hi)
                    if np.linalg.norm(self.pose_err(qn, pos, appr, yaw_c)) < np.linalg.norm(r):
                        q, lam = qn, max(lam / 3, 1e-6)
                    else:
                        lam *= 5
                        if lam > 1e6:
                            break
                r = self.pose_err(q, pos, appr, yaw_c)
                cost = np.linalg.norm(r[:3]) + np.linalg.norm(r[3:]) + 0.05 * np.degrees(np.abs(q - seed).sum())
                if best is None or cost < best[0]:
                    best = (cost, q, float(np.linalg.norm(r[:3])), float(np.abs(r[3:]).max(initial=0.0)))
        return best[1], best[2], best[3]

    # -- dynamics
    def reset(self, q) -> None:
        self.data.qpos[:5] = q
        self.data.qvel[:] = 0
        self.data.ctrl[:5] = q
        self.mj.mj_forward(self.model, self.data)
        for _ in range(500):  # let it sag onto its servos
            self._step()

    def _step(self) -> None:
        self.mj.mj_step(self.model, self.data)
        if self.renderer is not None and self.data.time >= self._next_frame:
            self._next_frame += 1.0 / self.fps
            self.renderer.update_scene(self.data, camera=self.cam)
            frame = self.renderer.render()[:, :, ::-1].copy()
            import cv2

            for k, txt in enumerate(self.overlay.split("\n")):
                cv2.putText(frame, txt, (10, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            self.frames.append(frame)

    def move(self, q1, speed_dps, gripper_rad=None) -> tuple[float, str]:
        m, d = self.model, self.data
        dt = m.opt.timestep
        q0 = d.ctrl[:5].copy()
        if gripper_rad is not None:
            g0 = float(d.ctrl[5])
            q1 = q0
        delta = np.abs(q1 - q0)
        dmax = float(delta.max()) if gripper_rad is None else abs(gripper_rad - g0)
        v = math.radians(speed_dps or 143.0)
        if gripper_rad is not None:
            v = 3.0
        if dmax < v * v / ACCEL:
            T = 2 * math.sqrt(dmax / ACCEL) if dmax > 0 else 0.0
            vp = ACCEL * T / 2
        else:
            T = dmax / v + v / ACCEL
            vp = v
        ta = vp / ACCEL if vp > 0 else 0.0

        def s_of(t):
            if dmax == 0 or t >= T:
                return 1.0
            if t < ta:
                x = 0.5 * ACCEL * t * t
            elif t > T - ta:
                x = dmax - 0.5 * ACCEL * (T - t) ** 2
            else:
                x = 0.5 * ACCEL * ta * ta + vp * (t - ta)
            return x / dmax

        t0 = d.time
        while d.time - t0 < T:
            s = s_of(d.time - t0)
            if gripper_rad is None:
                d.ctrl[:5] = q0 + s * (q1 - q0)
            else:
                d.ctrl[5] = g0 + s * (gripper_rad - g0)
            self._step()
        if gripper_rad is None:
            d.ctrl[:5] = q1
        else:
            d.ctrl[5] = gripper_rad
        tr = d.time
        inside = 0.0
        status = "completed"
        while True:
            err = np.abs(d.qpos[:5] - d.ctrl[:5]).max()
            if gripper_rad is not None:
                err = max(err, abs(d.qpos[5] - gripper_rad))
            inside = inside + dt if err < SETTLE_ERR else 0.0
            if inside >= SETTLE_DWELL:
                break
            if d.time - tr > SETTLE_TIMEOUT:
                status = "stopped_short"
                break
            self._step()
        return d.time - t0, status

    def tool_pose(self) -> np.ndarray:
        self.mj.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site] * 1000.0

    def start_video(self, fps=25) -> None:
        self.renderer = self.mj.Renderer(self.model, 480, 640)
        self.cam = self.mj.MjvCamera()
        self.cam.lookat[:] = [0.22, 0.0, 0.12]
        self.cam.distance = 0.85
        self.cam.azimuth = 200
        self.cam.elevation = -25
        self.fps = fps
        self._next_frame = self.data.time


# ---------------------------------------------------------------------------------------------- replay


def validate_ik(sim: SimArm, previews: list[dict]) -> dict:
    rows = []
    for p in previews:
        if p.get("approach") is None or p.get("yaw_deg") is None:
            continue
        ref = np.radians(p["joints_deg"])
        q, perr, aerr = sim.ik(p["target_mm"], p["approach"], p["yaw_deg"], ref)
        rows.append(float(np.degrees(np.abs(q - ref)).max()))
    if not rows:
        return {"n": 0}
    return {"n": len(rows), "max_joint_diff_deg": round(max(rows), 2), "median_joint_diff_deg": round(float(np.median(rows)), 2)}


def nearest_seed(previews, target, cur):
    best, bd = cur, 1e9
    for p in previews:
        dd = float(np.linalg.norm(np.subtract(p["target_mm"], target)))
        if dd < bd:
            best, bd = np.radians(p["joints_deg"]), dd
    return best if bd < 40.0 else cur


def replay(run: str, runs_dir: Path, out_root: Path, video: bool) -> dict:
    log = (runs_dir / run / "log.txt").read_text(errors="replace")
    parsed = parse_log(log)
    cmds, previews = parsed["commands"], parsed["previews"]
    assign_phases(cmds)
    out = out_root / run
    out.mkdir(parents=True, exist_ok=True)

    sim = SimArm()
    ikval = validate_ik(sim, previews)
    rest = np.array([-0.0037, -1.8435, 1.5765, 1.3296, -1.5536])
    q_start = rest
    if parsed["start_mm"] is not None:  # best-effort: position-only IK of the logged start pose from rest
        q_start, _, _ = sim.ik(parsed["start_mm"], None, None, rest)
    sim.reset(q_start)
    if video:
        sim.start_video()

    rows = []
    for c in cmds:
        q_now = sim.data.ctrl[:5].copy()
        cmd_mm = ik_pos_err = ik_ang_err = None
        if c["kind"] == "move-pose":
            seed = nearest_seed(previews, c["target_mm"], q_now)
            q1, ik_pos_err, ik_ang_err = sim.ik(c["target_mm"], c["approach"], c["yaw_deg"], seed)
            cmd_mm = np.array(c["target_mm"])
            sim.overlay = f"{run} #{c['idx']} {c['phase']}: {c['label']}"
            dur, st = sim.move(q1, c["speed_dps"])
        elif c["kind"] == "move-joints":
            q1 = np.radians(c["joints_deg"])
            cmd_mm = sim.fk(q1)[0]
            sim.overlay = f"{run} #{c['idx']} {c['phase']}: {c['label']} (joints)"
            dur, st = sim.move(q1, c["speed_dps"])
        else:
            sim.overlay = f"{run} #{c['idx']} gripper {c['value']}"
            dur, st = sim.move(None, None, math.radians(GRIPPER_DEG[0] + GRIPPER_DEG[1] * c["value"]))
        sim_mm = sim.tool_pose()
        real = np.array(c["real_mm"]) if c["real_mm"] else None
        flagged = ik_pos_err is not None and (ik_pos_err > IK_FLAG_MM or ik_ang_err > IK_FLAG_DEG)
        row = {
            "idx": c["idx"], "t": str(timedelta(seconds=c["t_cmd"])), "kind": c["kind"], "label": c["label"],
            "phase": c["phase"], "speed_dps": c["speed_dps"], "real_status": c["status"],
            "gripper_kind": c["gripper_kind"] or "", "sim_status": st,
            "ik_pos_err_mm": None if ik_pos_err is None else round(ik_pos_err, 2),
            "ik_ang_err_deg": None if ik_ang_err is None else round(ik_ang_err, 2), "ik_flag": flagged,
            "real_dur_s": None if c["t_res"] is None else c["t_res"] - c["t_cmd"], "sim_dur_s": round(dur, 2),
        }
        for tag, v in (("cmd", cmd_mm), ("sim", sim_mm), ("real", real)):
            for k, ax in enumerate("xyz"):
                row[f"{tag}_{ax}"] = None if v is None else round(float(v[k]), 2)
        if real is not None and cmd_mm is not None:
            d = real - sim_mm
            row.update(dx=round(d[0], 2), dy=round(d[1], 2), dz=round(d[2], 2), d=round(float(np.linalg.norm(d)), 2),
                       real_sag_z=round(real[2] - cmd_mm[2], 2), sim_sag_z=round(sim_mm[2] - cmd_mm[2], 2))
        rows.append(row)

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / f"{run}_replay.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    summary = summarize(run, rows, ikval)
    (out / f"{run}_summary.json").write_text(json.dumps(summary, indent=2))
    plot(run, rows, out / f"{run}_replay.png", summary)
    if video and sim.frames:
        write_video(run, sim, cmds, out / f"{run}_sim_vs_real.mp4")
    return summary


def summarize(run: str, rows: list[dict], ikval: dict) -> dict:
    good = [r for r in rows if r.get("d") is not None and not r["ik_flag"]]
    flagged = [r for r in rows if r["ik_flag"]]

    def stats(rs):
        if not rs:
            return None
        d = np.array([r["d"] for r in rs])
        return {"n": len(rs), "mean_mm": round(float(d.mean()), 2), "max_mm": round(float(d.max()), 2),
                "mean_dz_mm": round(float(np.mean([r["dz"] for r in rs])), 2)}

    phases = {}
    for ph in ("transfer", "approach", "grasp", "carry", "pour"):
        s = stats([r for r in good if r["phase"] == ph])
        if s:
            phases[ph] = s
    worst = max(phases, key=lambda p: phases[p]["mean_mm"]) if phases else None
    real_sag = [r["real_sag_z"] for r in good]
    sim_sag = [r["sim_sag_z"] for r in good]
    timed = [r for r in rows if r["real_dur_s"] is not None]
    rt, st = sum(r["real_dur_s"] for r in timed), sum(r["sim_dur_s"] for r in timed)
    timing_by_phase = {}
    for ph in phases:
        tp = [r for r in timed if r["phase"] == ph]
        s_ = sum(r["sim_dur_s"] for r in tp)
        if s_ > 0:
            timing_by_phase[ph] = round(sum(r["real_dur_s"] for r in tp) / s_, 2)
    return {
        "run": run, "ik_validation_vs_station_previews": ikval, "overall": stats(good), "per_phase": phases,
        "worst_phase": worst,
        "z_sag": {
            "real_minus_cmd_mean_mm": round(float(np.mean(real_sag)), 2) if real_sag else None,
            "real_minus_cmd_min_mm": round(float(np.min(real_sag)), 2) if real_sag else None,
            "sim_minus_cmd_mean_mm": round(float(np.mean(sim_sag)), 2) if sim_sag else None,
            "note": "sim sag depends on the sim's arbitrary kp=180/kv=14 servos",
        },
        "real_events_without_sim_counterpart": [
            {"idx": r["idx"], "label": r["label"], "real": r["real_status"], "gripper_kind": r["gripper_kind"],
             "sim": r["sim_status"]}
            for r in rows
            if r["real_status"] != "completed" or r["gripper_kind"] == "stopped_short"
        ],
        "sim_stopped_short": [r["idx"] for r in rows if r["sim_status"] != "completed"],
        "ik_flagged_excluded": [
            {"idx": r["idx"], "label": r["label"], "ik_pos_err_mm": r["ik_pos_err_mm"], "ik_ang_err_deg": r["ik_ang_err_deg"],
             "d": r.get("d")}
            for r in flagged
        ],
        "timing": {"real_s": rt, "sim_s": round(st, 1), "ratio_real_over_sim": round(rt / st, 2) if st else None,
                   "per_phase_ratio": timing_by_phase, "note": "real timestamps have 1 s resolution"},
    }


def plot(run: str, rows: list[dict], path: Path, summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rs = [r for r in rows if r.get("cmd_x") is not None]
    idx = [r["idx"] for r in rs]
    fig, axs = plt.subplots(4, 1, figsize=(13, 12), sharex=True)
    for k, ax in enumerate("xyz"):
        a = axs[k]
        a.plot(idx, [r[f"cmd_{ax}"] for r in rs], "k--", lw=1, label="commanded")
        a.plot(idx, [r[f"sim_{ax}"] for r in rs], "b.-", label="sim")
        ri = [r["idx"] for r in rs if r["real_x"] is not None]
        a.plot(ri, [r[f"real_{ax}"] for r in rs if r["real_x"] is not None], "r.-", label="real (encoders)")
        a.set_ylabel(f"{ax} (mm)")
        if ax == "z":
            for r in rs:
                if r.get("real_sag_z") is not None and r["real_sag_z"] < -4:
                    a.axvspan(r["idx"] - 0.4, r["idx"] + 0.4, color="orange", alpha=0.25)
            a.set_title("z (orange = real sags > 4 mm below command)", fontsize=9)
        for r in rs:
            if r["ik_flag"]:
                a.axvline(r["idx"], color="grey", ls=":", lw=1)
    axs[0].legend(loc="best", fontsize=8)
    e = [r for r in rs if r.get("d") is not None]
    xi = np.array([r["idx"] for r in e])
    w = 0.25
    axs[3].bar(xi - w, [abs(r["dx"]) for r in e], w, label="|dx|")
    axs[3].bar(xi, [abs(r["dy"]) for r in e], w, label="|dy|")
    axs[3].bar(xi + w, [r["dz"] for r in e], w, color="orange", label="dz (real-sim, signed)")
    axs[3].plot(xi, [r["d"] for r in e], "k.", label="|real-sim|")
    axs[3].axhline(0, color="k", lw=0.5)
    axs[3].set_ylabel("real - sim (mm)")
    axs[3].set_xlabel("command index")
    axs[3].legend(fontsize=8, ncol=4)
    phase_colors = {"transfer": "#eee", "approach": "#dfe", "grasp": "#fdd", "carry": "#ddf", "pour": "#ffd"}
    for r in rows:
        for a in axs:
            a.axvspan(r["idx"] - 0.5, r["idx"] + 0.5, color=phase_colors.get(r["phase"], "#fff"), alpha=0.35, lw=0)
    o = summary["overall"] or {}
    fig.suptitle(
        f"{run}: real vs sim replay | mean |d| {o.get('mean_mm')} mm, max {o.get('max_mm')} mm, "
        f"real z sag {summary['z_sag']['real_minus_cmd_mean_mm']} mm, timing real/sim "
        f"{summary['timing']['ratio_real_over_sim']}\nbackground: transfer grey, approach green, grasp red, "
        f"carry blue, pour yellow; dotted = IK-infeasible target (excluded)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def find_overview(run_day: str, t0: int, t1: int) -> tuple[Path, float] | None:
    for f in sorted(RECORDINGS_DIR.glob("*overview-2.mp4")):
        m = re.match(r"(\d{8})-(\d{6})_", f.name)
        if not m or m.group(1) != run_day:
            continue
        hh, mm, ss = int(m.group(2)[:2]), int(m.group(2)[2:4]), int(m.group(2)[4:])
        start = hh * 3600 + mm * 60 + ss
        try:
            dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                        "csv=p=0", str(f)], capture_output=True, text=True, timeout=20).stdout)
        except (ValueError, subprocess.SubprocessError):
            continue
        if start <= t0 and start + dur >= t1:
            return f, t0 - start
    return None


def write_video(run: str, sim: SimArm, cmds: list[dict], path: Path) -> None:
    import cv2

    tmp = path.with_suffix(".sim.mp4")
    h, w = sim.frames[0].shape[:2]
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), sim.fps, (w, h))
    for fr in sim.frames:
        vw.write(fr)
    vw.release()
    t0, t1 = cmds[0]["t_cmd"], max(c["t_res"] or c["t_cmd"] for c in cmds)
    ov = find_overview(datetime.now().strftime("%Y%m%d"), t0, t1)
    if ov is None:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt",
                        "yuv420p", str(path)], check=False, timeout=300)
        print(f"[{run}] no overview recording covers {timedelta(seconds=t0)}-{timedelta(seconds=t1)}: sim-only video")
    else:
        f, off = ov
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-ss", f"{off:.1f}", "-t",
                        f"{t1 - t0 + 2}", "-i", str(f), "-filter_complex",
                        "[1:v]scale=-2:480[r];[0:v][r]hstack=inputs=2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(path)], check=False, timeout=300)
        print(f"[{run}] side-by-side with {f.name} @ +{off:.0f}s (sim timeline is not wall-time aligned)")
    tmp.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--video", action="store_true")
    a = ap.parse_args()
    out = a.out.expanduser()
    for run in a.run:
        s = replay(run, a.runs_dir, out, a.video)
        o = s["overall"] or {}
        print(f"[{run}] mean|d| {o.get('mean_mm')} max {o.get('max_mm')} mm; real z sag "
              f"{s['z_sag']['real_minus_cmd_mean_mm']} (sim {s['z_sag']['sim_minus_cmd_mean_mm']}); worst "
              f"{s['worst_phase']}; timing {s['timing']['ratio_real_over_sim']}; IK {s['ik_validation_vs_station_previews']}; "
              f"flagged {[f['idx'] for f in s['ik_flagged_excluded']]} -> {out / run}")


if __name__ == "__main__":
    main()
