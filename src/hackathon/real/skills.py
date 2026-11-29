"""Composable real-arm skills sharing one `Ctx`. Tasks (tasks/*.json, scripts/run_task.py) are lists of these.

Primitives: preflight, locate, goto_ready, grasp (side_handle | top_pinch), lift, carry_to, pour, place, drop,
release, retreat. Each one previews its key poses (`hebbian-rua preview-pose`, read-only) before moving, logs every
hebbian-rua command (Ctx.commands + log.txt), checks outcomes, and raises `SkillAbort` (with a human instruction when
the human can fix it) after leaving the arm safe. Returns a `SkillResult`.

Numbers and order of operations are ported from the live-tested scripts (they win where the library differed):
  * side_handle: scripts/grasp_handle_ov.py (radial constant-z advance, close in place, gates, verify lift,
    place_on_surface stepped descent, pour). The GraspRun stage methods are reused; the standoff is built from the
    PRE-parallax target and the lift gate is dz > 0.5 * lift_mm, as in the script.
  * top_pinch: scripts/grasp_bag.py (hover, measured-z step-down descent, close, stepped lift with increasing tilt,
    carry + drop, return waypoints). These moves bypass Reacher/rig.limits (tilted approach, z 44-178), as the script.
Units: mm, degrees. All "cmd" values are COMMANDED poses; "meas" values are encoder-measured.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from hackathon.real.grasp import GraspProfile, GraspRun
from hackathon.real.locate import HsvLocator
from hackathon.real.motion import Reacher
from hackathon.real.overview import FrameSource, OverviewGeometry
from hackathon.real.rig import ROOT, Abort, ArmBackend, Rig, fmt, fmt_approach, log

PREVIEW_MAX_ERR_MM = 3.0
SLIP_OPENING = 0.02            # grasp_handle_ov.py: "cup slipped" below this opening


class SkillAbort(Abort):
    """A skill refused to continue. The arm was left safe (`arm_state` says how). `instruction` is for the human."""

    def __init__(self, skill: str, msg: str, *, instruction: str | None = None, arm_state: str = "unchanged"):
        super().__init__(f"{skill}: {msg}")
        self.skill, self.reason, self.instruction, self.arm_state = skill, msg, instruction, arm_state


@dataclass
class SkillResult:
    skill: str
    ok: bool = True
    data: dict[str, Any] = field(default_factory=dict)
    commands: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self), default=str))


@dataclass
class Held:
    obj: str
    grasp_type: str
    grasp_cmd: list[float]
    held_cmd: list[float]
    held_meas: list[float]
    ff: list[float]
    yaw: float
    standoff_xy: list[float] | None = None
    target_xy: list[float] | None = None
    az_deg: float | None = None


# ---------------------------------------------------------------- helpers
def approach_vec(tilt_deg: float, az_deg: float) -> list[float]:
    t, a = math.radians(tilt_deg), math.radians(az_deg)
    return [math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), -math.cos(t)]


def arc_mid(rig: Rig, a: Sequence[float], b: Sequence[float], mode: str = "chord") -> list[float]:
    """Constant-radius arc midpoint about the pan axis. 'chord' = place_on_surface, 'angle' = the pour carry."""
    P = rig.pan_axis_mm
    r = 0.5 * (math.hypot(a[0] - P[0], a[1] - P[1]) + math.hypot(b[0] - P[0], b[1] - P[1]))
    if mode == "angle":
        a1, a2 = math.atan2(a[1] - P[1], a[0] - P[0]), math.atan2(b[1] - P[1], b[0] - P[0])
        return [P[0] + r * math.cos(0.5 * (a1 + a2)), P[1] + r * math.sin(0.5 * (a1 + a2))]
    mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]
    n = math.hypot(mid[0] - P[0], mid[1] - P[1])
    return [P[0] + (mid[0] - P[0]) * r / n, P[1] + (mid[1] - P[1]) * r / n]


def handle_angle_deg(rig: Rig, handle_xy: Sequence[float], body_xy: Sequence[float]) -> float:
    """Angle between (cup body -> handle) and (cup body -> pan axis). 0 = handle points straight at the arm."""
    P = rig.pan_axis_mm
    h = math.atan2(handle_xy[1] - body_xy[1], handle_xy[0] - body_xy[0])
    p = math.atan2(P[1] - body_xy[1], P[0] - body_xy[0])
    return math.degrees((h - p + math.pi) % (2 * math.pi) - math.pi)


def dark_blob_near(im: np.ndarray, near_uv: Sequence[float], roi: Sequence[int], v_max: int = 60,
                   min_area: int = 800, max_dist_px: float = 150.0) -> list[float] | None:
    """Centroid of the dark (black cup body) blob nearest the handle feature, inside the overview roi."""
    import cv2

    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx((hsv[..., 2] < v_max).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _, s, c = cv2.connectedComponentsWithStats(m)
    u0, u1, v0, v1 = roi
    cs = [i for i in range(1, n) if s[i, 4] >= min_area and u0 < c[i][0] < u1 and v0 < c[i][1] < v1
          and math.hypot(c[i][0] - near_uv[0], c[i][1] - near_uv[1]) < max_dist_px]
    if not cs:
        return None
    i = min(cs, key=lambda k: math.hypot(c[k][0] - near_uv[0], c[k][1] - near_uv[1]))
    return [float(c[i][0]), float(c[i][1])]


def load_object(name: str) -> tuple[dict, str]:
    """Object profile JSON by name: configs/objects/<name>.json (graspable) or configs/scene/<name>.json."""
    for d in ("configs/objects", "configs/scene"):
        p = ROOT / d / f"{name}.json"
        if p.exists():
            raw = {k: v for k, v in json.loads(p.read_text()).items() if not k.startswith("_")}
            return raw, str(p)
    raise SkillAbort("profile", f"no object profile {name!r} in configs/objects or configs/scene")


def grasp_type(raw: dict) -> str:
    if raw.get("grasp_type"):
        return raw["grasp_type"]
    if raw.get("kind") == "gemini_point":
        return "none"
    if "grasp_pose" in raw and "approach" in raw["grasp_pose"]:
        return "top_pinch"
    if "target_hsv" in raw:
        return "side_handle"
    raise SkillAbort("profile", "cannot infer grasp_type (set 'grasp_type': side_handle | top_pinch)")


def default_point_fn(im: np.ndarray, labels: Sequence[str]) -> dict[str, list[float]]:
    """Gemini pointing via hackathon.real.gemini_scene.locate_scene -> {label: [u, v]} (full-frame px)."""
    from hackathon.real.gemini_scene import locate_scene

    pts = locate_scene(im, objects=list(labels))
    return {k: [float(v[0]), float(v[1])] for k, v in (pts or {}).items() if v is not None}


class RecordingArm:
    """ArmBackend proxy: records every hebbian-rua motion/preview command (as the CLI line) into the Ctx."""

    def __init__(self, arm: ArmBackend, ctx: "Ctx"):
        self._arm, self._ctx = arm, ctx

    @property
    def dry_run(self) -> bool:
        return self._arm.dry_run

    def __getattr__(self, k):
        return getattr(self._arm, k)

    def _rev(self) -> str:
        r = self._ctx.rig.expected_revision
        return f" --expected-revision {r}" if r else ""

    def move_pose(self, pos_mm, approach, yaw_deg, speed_dps):
        a = self._ctx.rig.arm
        self._ctx.record("move-pose", f"move-pose {a} --position-mm {','.join(f'{v:.1f}' for v in pos_mm)} "
                         f"--approach {fmt_approach(approach)} --jaw-yaw-degrees {yaw_deg:g} "
                         f"--speed-degrees-per-second {speed_dps:g}{self._rev()}",
                         pos=[round(v, 1) for v in pos_mm], approach=[round(v, 4) for v in approach], yaw=yaw_deg,
                         speed=speed_dps)
        return self._arm.move_pose(pos_mm, approach, yaw_deg, speed_dps)

    def move_joints(self, joints_deg, speed_dps=10.0):
        self._ctx.record("move-joints", f"move-joints {self._ctx.rig.arm} {','.join(f'{v:.2f}' for v in joints_deg)} "
                         f"--speed-degrees-per-second {speed_dps:g}{self._rev()}", joints=list(joints_deg))
        return self._arm.move_joints(joints_deg, speed_dps)

    def gripper(self, opening):
        self._ctx.record("gripper", f"gripper {self._ctx.rig.arm} {opening:g}{self._rev()}", value=opening)
        return self._arm.gripper(opening)

    def preview_pose(self, pos_mm, approach, yaw_deg):
        self._ctx.record("preview-pose", f"preview-pose {self._ctx.rig.arm} --position-mm "
                         f"{','.join(f'{v:.1f}' for v in pos_mm)} --approach {fmt_approach(approach)} "
                         f"--jaw-yaw-degrees {yaw_deg:g}", pos=[round(v, 1) for v in pos_mm])
        fn = getattr(self._arm, "preview_pose", None)
        return fn(pos_mm, approach, yaw_deg) if fn else None


# ---------------------------------------------------------------- context
@dataclass
class Ctx:
    rig: Rig
    arm: Any                                   # ArmBackend (wrapped in RecordingArm)
    overview: FrameSource | None = None
    out_dir: Path = Path("/tmp/rua-agent/tasks/run")
    point_fn: Callable[[np.ndarray, Sequence[str]], dict] | None = None
    params: dict[str, Any] = field(default_factory=dict)
    holding: Held | None = None
    located: dict[str, dict] = field(default_factory=dict)
    commands: list[dict] = field(default_factory=list)
    reachers: dict[str, Reacher] = field(default_factory=dict)
    skill: str = "-"
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self):
        if not isinstance(self.arm, RecordingArm):
            self.arm = RecordingArm(self.arm, self)
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.geo = OverviewGeometry.from_rig(self.rig)
        self._logf = open(self.out_dir / "log.txt", "a")

    @property
    def dry_run(self) -> bool:
        return bool(self.arm.dry_run)

    def sink(self, line: str) -> None:
        self._logf.write(line + "\n")
        self._logf.flush()

    def log(self, msg: str) -> None:
        log(msg, self.sink)

    def record(self, kind: str, cmd: str, **kw) -> None:
        self.commands.append({"kind": kind, "skill": self.skill, "cmd": "hebbian-rua " + cmd, **kw})

    def gate(self, ok: bool, msg: str, instruction: str | None = None, arm_state: str = "holding position") -> None:
        if ok:
            return
        if self.dry_run:
            self.log(f"[DRY] {self.skill} gate would fail: {msg}")
            return
        raise SkillAbort(self.skill, msg, instruction=instruction, arm_state=arm_state)

    def preview(self, pos, approach, yaw, what: str = "") -> float | None:
        """Read-only IK preview. Abort (before any motion) if the pose is not reachable within 3 mm."""
        if len(approach) < 3 or approach[2] == 0:   # radial side_handle moves go through the rig safety box
            try:
                self.rig.limits.check(pos)
            except Abort as e:
                raise SkillAbort(self.skill, f"{what} pose {fmt(pos)}: {e}", arm_state="unchanged",
                                 instruction="the target is outside the rig safety box; check the --set values")
        r = self.arm.preview_pose(pos, approach, yaw)
        if r is None:
            self.log(f"  preview {what} {fmt(pos)}: backend has no preview (skipped)")
            return None
        try:
            err = float(r["outcome"]["pose"]["position_error_mm"])
        except (KeyError, TypeError, ValueError):
            if self.dry_run:
                self.log(f"  [DRY] preview {what} {fmt(pos)}: no result ({str(r)[:120]})")
                return None
            raise SkillAbort(self.skill, f"preview-pose failed for {what} {fmt(pos)}: {str(r)[:200]}")
        self.log(f"  preview {what} {fmt(pos)}: position error {err:.1f} mm")
        if err >= PREVIEW_MAX_ERR_MM:
            raise SkillAbort(self.skill, f"{what} pose {fmt(pos)} not reachable (preview error {err:.1f} mm)",
                             instruction="move the object closer to the arm or change the target", arm_state="unchanged")
        return err

    def opening(self) -> float:
        return float(self.arm.state().get("gripper_opening", 0.0))

    def wrist(self, tag: str):
        import cv2

        p = self.out_dir / f"wrist_{tag}.jpg"
        got = self.arm.snapshot("wrist", p)
        return cv2.imread(str(got)) if got else None

    def reacher(self, obj: str, yaw: float) -> Reacher:
        if obj not in self.reachers:
            self.reachers[obj] = Reacher(self.arm, self.rig, yaw=yaw, sink=self.sink)
        return self.reachers[obj]

    # -- persistence (for --from)
    def save_state(self, path: Path | None = None) -> Path:
        p = Path(path or self.out_dir / "state.json")
        d = {"holding": asdict(self.holding) if self.holding else None, "located": self.located,
             "ff": {k: list(r.ff) for k, r in self.reachers.items()}, "params": self.params}
        p.write_text(json.dumps(d, indent=1, default=str))
        return p

    def load_state(self, path: Path) -> None:
        d = json.loads(Path(path).read_text())
        self.located = d.get("located") or {}
        self.holding = Held(**d["holding"]) if d.get("holding") else None
        for k, ff in (d.get("ff") or {}).items():
            raw, _ = load_object(k)
            self.reacher(k, float(raw.get("jaw_yaw_deg", 92.0))).ff = list(ff)

    def close(self) -> None:
        self.save_state()
        self._logf.close()


def _begin(ctx: Ctx, name: str) -> int:
    ctx.skill = name
    ctx.log(f"== SKILL {name}")
    return len(ctx.commands)


def _result(ctx: Ctx, name: str, start: int, **data) -> SkillResult:
    return SkillResult(name, True, data, [c["cmd"] for c in ctx.commands[start:]])


def _held(ctx: Ctx, kind: str | None = None) -> Held:
    if ctx.holding is None:
        raise SkillAbort(ctx.skill, "not holding anything")
    if kind and ctx.holding.grasp_type != kind:
        raise SkillAbort(ctx.skill, f"needs a {kind} grasp, holding {ctx.holding.obj} ({ctx.holding.grasp_type})")
    return ctx.holding


def _handle_profile(raw: dict, tune: dict | None = None) -> GraspProfile:
    d = {**raw, **(tune or {})}
    d.pop("place", None)
    prof = GraspProfile.model_validate(d)
    # script rules: lift ok if dz > 0.5 * lift_mm; the scene check runs on the pre-parallax target (in locate)
    return prof.model_copy(update={"min_lift_dz_mm": 0.5 * prof.lift_mm, "expected_xy": None})


# ---------------------------------------------------------------- locate
def locate(ctx: Ctx, obj: str, expect_xy: Sequence[float] | None = None, expect_radius_mm: float = 25.0,
           tune: dict | None = None) -> SkillResult:
    """Where is `obj`? side_handle: green strip -> grasp target + standoff (tune = profile overrides, e.g. deep_mm);
    gemini_point scene objects: Gemini point with gates, else the config XY; top_pinch: the taught grasp pose."""
    i0 = _begin(ctx, f"locate({obj})")
    raw, _ = load_object(obj)
    kind = grasp_type(raw)
    if kind == "none":
        info = _locate_gemini_point(ctx, obj, raw)
    elif kind == "side_handle":
        info = _locate_handle(ctx, obj, raw, expect_xy, expect_radius_mm, tune)
    else:   # top_pinch: the taught grasp pose is the location (perception-free, recorded truth)
        g = raw["grasp_pose"]["tool_mm"]
        info = {"xy": [g[0], g[1]], "source": "config"}
    ctx.located[obj] = info
    ctx.log(f"LOCATED {obj}: {fmt(info['xy'])} ({info['source']})")
    return _result(ctx, "locate", i0, obj=obj, **info)


def handle_targets(rig: Rig, geo: OverviewGeometry, prof: GraspProfile, feature_px: Sequence[float],
                   expect_xy: Sequence[float] | None = None, expect_radius_mm: float = 25.0) -> dict:
    """Pure: strip px -> target T (radial deep/lat on the FLAT strip XY, + parallax shift) and standoff S built from
    the PRE-parallax target, exactly as grasp_handle_ov.py (the library's compute_targets builds S post-parallax)."""
    sk = "locate"
    sxy = geo.xy(feature_px)
    ux, uy = rig.radial(sxy)
    T0 = [sxy[0] + prof.deep_mm * ux + prof.lat_right_mm * uy, sxy[1] + prof.deep_mm * uy - prof.lat_right_mm * ux]
    if expect_xy is not None and (math.dist(T0, expect_xy) > expect_radius_mm or T0[0] > 384):
        raise SkillAbort(sk, f"target {fmt(T0)} > {expect_radius_mm} mm from {list(expect_xy)}: scene changed",
                         instruction=f"put the cup back near {list(expect_xy)} (or --set the task's expect_xy)")
    tu, tv = rig.radial(T0)
    back = max(prof.standoff_back_mm, (T0[0] - prof.standoff_x_mm) / tu)
    S = [T0[0] - back * tu, T0[1] - back * tv]
    if S[0] > prof.standoff_x_max:
        raise SkillAbort(sk, f"standoff x {S[0]:.1f} too close to the box")
    shift = [0.0, 0.0]
    if prof.parallax_h_mm:
        s2 = geo.xy(feature_px, z=geo.z_ref - prof.parallax_h_mm)
        shift = [s2[0] - sxy[0], s2[1] - sxy[1]]
    T = [T0[0] + shift[0], T0[1] + shift[1]]
    if math.hypot(*shift) > 20 or T[0] > 384:
        raise SkillAbort(sk, "parallax correction implausible / target out of range")
    return {"xy": T, "feature_px": list(feature_px[:2]), "strip_mm": sxy, "target_pre_parallax": T0,
            "parallax_shift_mm": shift, "standoff_xy": S}


def _locate_handle(ctx: Ctx, obj: str, raw: dict, expect_xy, expect_radius_mm, tune: dict | None = None) -> dict:
    """Green strip (HSV, 3 overview frames) -> handle_targets + handle orientation for the preflight."""
    if ctx.overview is None:
        raise SkillAbort(ctx.skill, "no overview camera", instruction="start the overview phone stream")
    prof = _handle_profile(raw, tune)
    rig, geo = ctx.rig, ctx.geo
    ims = ctx.overview.frames(3)
    det = HsvLocator(prof.target_hsv[0], prof.target_hsv[1], prof.target_min_area, rig.overview_roi).locate(ims)
    if det is None:
        raise SkillAbort(ctx.skill, "green strip not found in overview",
                         instruction="make sure the cup handle's green strip is visible to the overview camera")
    t = handle_targets(rig, geo, prof, det.uv, expect_xy, expect_radius_mm)
    ctx.log(f"strip px {fmt(det.uv)} -> {fmt(t['strip_mm'])} mm; TARGET {fmt(t['target_pre_parallax'])} -> parallax "
            f"{fmt(t['parallax_shift_mm'])} -> {fmt(t['xy'])}; STANDOFF {fmt(t['standoff_xy'])}")
    body_px = dark_blob_near(ims[-1], det.uv, rig.overview_roi)
    body_xy = geo.xy(body_px, z=geo.z_ref - prof.parallax_h_mm) if body_px else None
    feat_xy = geo.xy(det.uv, z=geo.z_ref - prof.parallax_h_mm)
    ang = handle_angle_deg(rig, feat_xy, body_xy) if body_xy else None
    return {**t, "source": "hsv", "body_px": body_px, "handle_angle_deg": ang}


def _locate_gemini_point(ctx: Ctx, obj: str, raw: dict) -> dict:
    """Gemini cup point + plate anchor -> XY (marker-plane parallax model), gates, config fallback with WARNING."""
    fb = list(raw["fallback_xy_mm"])
    info: dict[str, Any] = {"fallback_xy": fb}
    if ctx.overview is None or ctx.point_fn is None:
        ctx.log(f"WARNING: no overview/pointing for {obj}; using config XY {fb}")
        return {**info, "xy": fb, "source": "config"}
    im = ctx.overview.frames(1)[-1]
    t0 = time.time()
    try:
        pts = ctx.point_fn(im, raw["labels"])
    except Exception as e:  # noqa: BLE001
        ctx.log(f"WARNING: pointing failed ({type(e).__name__}); using config XY {fb}")
        return {**info, "xy": fb, "source": "config"}
    info["latency_s"] = round(time.time() - t0, 2)
    pl, al = raw["point_label"], raw.get("anchor_label")
    if pl not in pts:
        ctx.log(f"WARNING: no {pl} point; using config XY {fb}")
        return {**info, "xy": fb, "source": "config"}
    g = OverviewGeometry(ctx.geo.H, raw["marker_plane_z_mm"], ctx.geo.kz)
    xy = g.xy(pts[pl], z=raw["point_z_mm"])
    axy = g.xy(pts[al], z=raw["anchor_z_mm"]) if al and al in pts else None
    info.update(point_px=pts[pl], anchor_px=pts.get(al), point_xy=xy, anchor_xy=axy)
    reasons = []
    if al and (axy is None or math.dist(xy, axy) > raw["max_point_to_anchor_mm"]):
        reasons.append(f"{pl}-{al} {None if axy is None else round(math.dist(xy, axy))} mm")
    if math.dist(xy, fb) > raw["max_from_config_mm"]:
        reasons.append(f"{math.dist(xy, fb):.0f} mm from config")
    if reasons:
        ctx.log(f"WARNING: pointed {obj} rejected ({'; '.join(reasons)}); using config {fb}")
        return {**info, "xy": fb, "source": "config"}
    return {**info, "xy": xy, "source": "gemini"}


# ---------------------------------------------------------------- preflight
def preflight(ctx: Ctx, obj: str, max_handle_angle_deg: float = 10.0, abort_handle_angle_deg: float | None = 35.0,
              on_unknown: str = "warn", expect_xy: Sequence[float] | None = None,
              ready_tol_mm: float = 25.0) -> SkillResult:
    """Scene check before any motion: arm healthy + holding; side_handle: handle orientation vs radial
    (> max_handle_angle_deg: WARNING; > abort_handle_angle_deg: abort with the human instruction; set
    abort_handle_angle_deg = max_handle_angle_deg for a strict check); top_pinch: arm at the ready pose.

    The angle comes from the overview: dark cup-body blob centroid -> green strip, both projected at one height.
    The oblique camera makes this approximate: the two good live grasps read 13 deg (iter/9) and 21 deg (iter/7),
    so a strict 10 deg abort would have refused them."""
    i0 = _begin(ctx, f"preflight({obj})")
    r = ctx.arm.check_health("preflight")
    st = ctx.arm.state()
    if r.get("interlocks") or r.get("mode", "holding") != "holding":
        raise SkillAbort(ctx.skill, f"arm not holding / interlocks: {r.get('mode')} {r.get('interlocks')}",
                         instruction="enable the arm (holding mode) and clear interlocks")
    raw, _ = load_object(obj)
    kind = grasp_type(raw)
    data: dict[str, Any] = {"grasp_type": kind, "tool": st["tool"]["position_mm"]}
    if kind == "side_handle":
        info = ctx.located.get(obj) or locate(ctx, obj, expect_xy=expect_xy).data
        ctx.skill = f"preflight({obj})"
        ang = info.get("handle_angle_deg")
        data["handle_angle_deg"] = ang
        msg = "rotate the cup so the handle points at the arm"
        if ang is None:
            ctx.log(f"WARNING: handle orientation unknown (cup body not found); {msg} if it does not")
            if on_unknown == "abort":
                raise SkillAbort(ctx.skill, "handle orientation unknown", instruction=msg)
        elif abort_handle_angle_deg is not None and abs(ang) > abort_handle_angle_deg:
            raise SkillAbort(ctx.skill, f"handle is {ang:+.0f} deg off radial (abort above {abort_handle_angle_deg})",
                             instruction=msg)
        elif abs(ang) > max_handle_angle_deg:
            ctx.log(f"WARNING: handle {ang:+.0f} deg off radial (> {max_handle_angle_deg}); {msg} if the grasp fails")
        else:
            ctx.log(f"handle {ang:+.1f} deg from radial: OK")
    elif kind == "top_pinch" and "ready_pose" in raw:
        rp = raw["ready_pose"]["measured_mm"]
        d = math.dist(st["tool"]["position_mm"], rp)
        data["ready_dist_mm"] = d
        if d > ready_tol_mm:
            raise SkillAbort(ctx.skill, f"not at the {obj} ready pose {rp} (now {st['tool']['position_mm']}, {d:.0f} mm)",
                             instruction=f"replay/jog the arm to the {obj} ready pose first (no blind branch flips)")
    return _result(ctx, "preflight", i0, **data)


# ---------------------------------------------------------------- goto_ready
def goto_ready(ctx: Ctx, name: str, via_waypoints: bool = False, speed: float = 12.0) -> SkillResult:
    """Go to the object's taught ready pose. Only along its return_waypoints (via_waypoints=True, e.g. after a drop);
    otherwise it only VERIFIES that the arm is already there (moving there blind could flip the elbow branch)."""
    i0 = _begin(ctx, f"goto_ready({name})")
    raw, _ = load_object(name)
    if "ready_pose" not in raw:
        raise SkillAbort(ctx.skill, f"{name} has no ready_pose")
    rp, yaw = raw["ready_pose"], raw["grasp_pose"]["jaw_yaw_deg"]
    cur = ctx.arm.state()["tool"]["position_mm"]
    if math.dist(cur, rp["measured_mm"]) <= 25.0:
        ctx.log("already at the ready pose")
        return _result(ctx, "goto_ready", i0, moved=False)
    if not via_waypoints:
        raise SkillAbort(ctx.skill, f"not at the ready pose {rp['measured_mm']} (now {cur})",
                         instruction=f"replay/jog the arm to the {name} ready pose first")
    wps = raw.get("return_waypoints", []) + [rp]
    for W in wps:
        ctx.preview(W["tool_mm"], approach_vec(W["tilt_deg"], W["az_deg"]), yaw, "return waypoint")
    got = None
    for W in wps:
        got = ctx.arm.move_pose(W["tool_mm"], approach_vec(W["tilt_deg"], W["az_deg"]), yaw, speed)
    ctx.sleep(raw.get("final_pause_s", 2.0))
    return _result(ctx, "goto_ready", i0, moved=True, measured=got)


# ---------------------------------------------------------------- grasp
def grasp(ctx: Ctx, obj: str, **kw) -> SkillResult:
    raw, _ = load_object(obj)
    kind = grasp_type(raw)
    if ctx.holding is not None:
        raise SkillAbort(f"grasp({obj})", f"already holding {ctx.holding.obj}")
    if kind == "side_handle":
        return _grasp_side_handle(ctx, obj, raw, **kw)
    if kind == "top_pinch":
        return _grasp_top_pinch(ctx, obj, raw, **kw)
    raise SkillAbort(f"grasp({obj})", f"{obj} is not graspable ({kind})")


def _grasp_side_handle(ctx: Ctx, obj: str, raw: dict, expect_xy=None, tune: dict | None = None) -> SkillResult:
    """grasp_handle_ov.py: standoff -> check -> radial constant-z advance -> pre gates -> wrist centring (raise only)
    -> close in place -> verify lift (lift_mm). Ends HOLDING at the lifted pose."""
    i0 = _begin(ctx, f"grasp({obj})")
    if ctx.overview is None:
        raise SkillAbort(ctx.skill, "no overview camera", instruction="start the overview phone stream")
    prof = _handle_profile(raw, tune)
    run = GraspRun(prof, ctx.rig, ctx.arm, ctx.overview, ctx.geo, out_dir=ctx.out_dir / f"grasp_{obj}", sink=ctx.sink)
    run.R = ctx.reacher(obj, prof.jaw_yaw_deg)
    arm, R = ctx.arm, run.R
    phase = "init"
    try:
        arm.check_health("start")
        st = arm.state()
        phase = "target"
        run.targets(run.locate())
        # one detection (run.feature_px): script standoff from the PRE-parallax target + the scene check
        info = {**ctx.located.get(obj, {}), **handle_targets(ctx.rig, ctx.geo, prof, run.feature_px, expect_xy),
                "source": "hsv"}
        ctx.located[obj] = info
        run.S = info["standoff_xy"]
        if math.dist(run.T, info["xy"]) > 0.5:
            raise SkillAbort(ctx.skill, f"target mismatch library {fmt(run.T)} vs script {fmt(info['xy'])}")
        ux, uy = ctx.rig.radial(run.S)
        ctx.preview([*run.S, prof.z_standoff], (ux, uy, 0.0), prof.jaw_yaw_deg, "standoff")
        tx, ty = ctx.rig.radial(run.T)
        ctx.preview([*run.T, prof.z_pre], (tx, ty, 0.0), prof.jaw_yaw_deg, "pre")
        ctx.preview([*run.T, prof.z_pre + prof.lift_mm], (tx, ty, 0.0), prof.jaw_yaw_deg, "lift")
        phase = "standoff"
        got = run.standoff(st)
        mc = run.check(got)
        phase = "advance"
        got, mk, trend = run.advance(got, mc)
        phase = "pre"
        got, mp = run.pre(mk, trend)
        phase = "centre"
        got, grasp_cmd = run.centre(got)
        phase = "close"
        gl = run.close_and_lift(got, grasp_cmd, mp)
        phase = "lift"
    except Abort as e:
        if phase == "close":   # close_and_lift covers close + lift; GraspRun.stage knows which one failed
            phase = run.res.phase
        ctx.log(f"ABORT at {phase}: {e}")
        state = "holding position"
        if phase in ("advance", "pre", "centre", "close"):
            try:   # abort table (grasp_handle_ov.py): open if closing, raise 8 mm, retreat to the standoff
                if not arm.raw_state().get("fault"):
                    cur = arm.state()["tool"]["position_mm"]
                    if phase == "close":
                        arm.gripper(prof.gripper_open)
                    R.command([cur[0], cur[1], cur[2] + 8.0 + R.ff[2]], speed=6)
                    run.retreat()
                    state = "retreated to the standoff"
            except Abort as e2:
                ctx.log(f"raise/retreat failed: {e2}")
        elif phase == "lift":
            state = "HOLDING the object (abort during lift)"
        run.finish()
        if isinstance(e, SkillAbort):
            e.arm_state = state
            raise
        raise SkillAbort(ctx.skill, f"{phase}: {e}", arm_state=state) from e
    run.finish()
    lift_cmd = [grasp_cmd[0], grasp_cmd[1], grasp_cmd[2] + prof.lift_mm]
    ctx.holding = Held(obj, "side_handle", list(grasp_cmd), lift_cmd, list(gl), list(R.ff), prof.jaw_yaw_deg,
                       standoff_xy=list(run.S), target_xy=list(run.T))
    return _result(ctx, "grasp", i0, obj=obj, grasp_type="side_handle", target_xy=run.T, standoff_xy=run.S,
                   grasp_cmd=grasp_cmd, lifted=gl, stages=run.res.to_dict()["stages"])


def _grasp_top_pinch(ctx: Ctx, obj: str, C: dict, wrist_gate: bool | None = None) -> SkillResult:
    """grasp_bag.py: open, hover (rise first), measured-z <=5 mm step descent (stop at target+1, never command below
    target-12, correct only upward), wrist gate, close. Ends HOLDING at the grasp pose (follow with lift)."""
    i0 = _begin(ctx, f"grasp({obj})")
    arm = ctx.arm
    G = C["grasp_pose"]
    tx, ty, tz = G["tool_mm"]
    appr0, yaw = G["approach"], G["jaw_yaw_deg"]
    az = math.degrees(math.atan2(appr0[1], appr0[0]))
    st = arm.state()
    zh = tz + C["hover_dz_mm"]
    ctx.preview([tx, ty, zh + C["sag_ff_mm"]], appr0, yaw, "hover")
    ctx.preview([tx, ty, tz], appr0, yaw, "grasp")
    phase = "open"
    try:
        if st["gripper_opening"] < 0.55:
            arm.gripper(C["gripper_open"])
        phase = "hover"
        cur = st["tool"]["position_mm"]
        ff = [0.0, 0.0, C["sag_ff_mm"]]
        if cur[2] < zh - 2:   # rise first, straight up
            got = arm.move_pose([cur[0], cur[1], zh + ff[2]], appr0, yaw, 6)
        got = arm.move_pose([tx, ty, zh + ff[2]], appr0, yaw, 6)
        ff[0], ff[1] = tx - got[0], ty - got[1]
        if got[2] < zh - 2:
            got = arm.move_pose([tx + ff[0], ty + ff[1], zh + ff[2] + (zh - got[2])], appr0, yaw, 5)
        ctx.wrist("10_hover")
        phase = "descend"
        zc = zh + ff[2] + (got[2] < zh - 2) * (zh - got[2])
        zc = max(zc, got[2] + ff[2])
        D = C["descend"]
        zmin_cmd = tz - D["never_below_target_mm"]
        for k in range(20):
            if got[2] <= tz + 1.0:
                break
            step = min(D["step_mm"], got[2] - tz)
            zc = max(zc - step, zmin_cmd)
            got = arm.move_pose([tx + ff[0], ty + ff[1], zc], appr0, yaw, D["speed"])
            ctx.log(f"  descend {k}: cmd z {zc:.1f} measured z {got[2]:.1f} (target {tz})")
            if zc <= zmin_cmd and got[2] > tz + 1.0:
                raise SkillAbort(ctx.skill, f"reached command floor {zmin_cmd:.1f} with measured z {got[2]:.1f}: blocked?",
                                 instruction="check that nothing blocks the gripper above the bag")
        if got[2] < tz - 1.5:   # overshoot: correct upward only
            zc += (tz - got[2])
            got = arm.move_pose([tx + ff[0], ty + ff[1], zc], appr0, yaw, 4)
        phase = "check"
        ctx.wrist("20_pregrasp")
        use_gate = C.get("wrist_gate", True) if wrist_gate is None else wrist_gate
        if use_gate:
            ctx.log("WARNING: wrist bag gate requested but not ported (profile has wrist_gate false); skipped")
        phase = "close"
        g = arm.gripper(0.0)
        ctx.sleep(0.4)
        o = ctx.opening()
        ctx.log(f"CLOSE kind {g.get('kind')} opening {o:.3f}")
        ctx.wrist("30_closed")
        ctx.gate(g.get("kind") == "stopped_short" and o >= C["min_opening_held"], "close did not stop on the bag",
                 instruction="check the bag is standing in the rack slot")
    except Abort as e:
        ctx.log(f"ABORT at {phase}: {e} (arm holds where it is)")
        if isinstance(e, SkillAbort):
            e.arm_state = "holding position (no retreat, as grasp_bag.py)"
            raise
        raise SkillAbort(ctx.skill, f"{phase}: {e}", arm_state="holding position") from e
    grasp_cmd = [tx + ff[0], ty + ff[1], zc]
    ctx.holding = Held(obj, "top_pinch", grasp_cmd, grasp_cmd, list(got), ff, yaw, az_deg=az)
    return _result(ctx, "grasp", i0, obj=obj, grasp_type="top_pinch", grasp_cmd=grasp_cmd, measured=got, ff=ff)


# ---------------------------------------------------------------- lift
def lift(ctx: Ctx, mm: float | None = None) -> SkillResult:
    """top_pinch: the profile's stepped lift (increasing tilt) with slip checks. side_handle: raise the held pose
    by `mm` (single command, no convergence under load)."""
    i0 = _begin(ctx, "lift")
    H = _held(ctx)
    C, _ = load_object(H.obj)
    if H.grasp_type == "top_pinch":
        poses = C["lift_poses"]
        for L in poses:
            ctx.preview([L["tool_mm"][0] + H.ff[0], L["tool_mm"][1] + H.ff[1], L["tool_mm"][2] + H.ff[2]],
                        approach_vec(L["tilt_deg"], H.az_deg), H.yaw, "lift")
        got = H.held_meas
        for k, L in enumerate(poses):
            cmd = [L["tool_mm"][0] + H.ff[0], L["tool_mm"][1] + H.ff[1], L["tool_mm"][2] + H.ff[2]]
            got = ctx.arm.move_pose(cmd, approach_vec(L["tilt_deg"], H.az_deg), H.yaw, C["lift_speed"])
            o = ctx.opening()
            ctx.wrist(f"4{k}_lift")
            ctx.log(f"  lift {k}: measured {got} opening {o:.3f}")
            ctx.gate(o >= C["min_opening_held"], "bag slipped (opening dropped)", arm_state="holding position")
            H.held_cmd, H.held_meas = cmd, list(got)
        return _result(ctx, "lift", i0, measured=got)
    mm = float(mm if mm is not None else C.get("lift_mm", 10.0))
    cmd = [H.held_cmd[0], H.held_cmd[1], H.held_cmd[2] + mm]
    ux, uy = ctx.rig.radial(cmd)
    ctx.preview(cmd, (ux, uy, 0.0), H.yaw, "lift")
    got = ctx.reacher(H.obj, H.yaw).command(cmd, speed=6)
    ctx.gate(ctx.opening() > SLIP_OPENING, "cup slipped on lift")
    H.held_cmd, H.held_meas = cmd, list(got)
    return _result(ctx, "lift", i0, measured=got)


# ---------------------------------------------------------------- carry
def _carry(ctx: Ctx, R: Reacher, frm: Sequence[float], xy: Sequence[float], z_cmd: float, speed: float,
           mode: str, tag: str) -> list[float]:
    got: list[float] = []
    for wp in (arc_mid(ctx.rig, frm, xy, mode), list(xy)):
        got = R.command([wp[0], wp[1], z_cmd], speed=speed)
        r1 = ctx.arm.check_health(tag)
        o = ctx.opening()
        ctx.log(f"  carry wp {fmt(wp)} measured {fmt(got)} opening {o:.3f} efforts {r1.get('measured_joint_efforts')}")
        ctx.gate(o >= SLIP_OPENING, "cup slipped during carry")
    return got


def carry_to(ctx: Ctx, xy: Sequence[float], z: float, speed: float = 8.0, mode: str = "chord") -> SkillResult:
    """Constant-radius arc (via the mid waypoint) at COMMANDED z `z` from the held XY to `xy` (side_handle)."""
    i0 = _begin(ctx, "carry_to")
    H = _held(ctx, "side_handle")
    R = ctx.reacher(H.obj, H.yaw)
    for wp in (arc_mid(ctx.rig, H.held_cmd, xy, mode), list(xy)):
        ux, uy = ctx.rig.radial(wp)
        ctx.preview([wp[0], wp[1], z], (ux, uy, 0.0), H.yaw, "carry")
    got = _carry(ctx, R, H.held_cmd, xy, z, speed, mode, "carry")
    H.held_cmd, H.held_meas = [xy[0], xy[1], z], got
    return _result(ctx, "carry_to", i0, measured=got)


# ---------------------------------------------------------------- pour
def pour(ctx: Ctx, at_xy: Sequence[float], z: float, yaws: Sequence[float] = (137.0, 182.0), speed: float = 10.0,
         hold_s: float = 2.0, back_mm: float = 0.0) -> SkillResult:
    """grasp_handle_ov.py --pour-at: raise to commanded z at the grasp XY, arc to at_xy (minus back_mm radially),
    roll the jaw through `yaws`, hold, unroll back to the grasp yaw, arc back over the grasp XY."""
    i0 = _begin(ctx, "pour")
    H = _held(ctx, "side_handle")
    R = ctx.reacher(H.obj, H.yaw)
    if back_mm:
        ux, uy = ctx.rig.radial(at_xy)
        at_xy = [at_xy[0] - back_mm * ux, at_xy[1] - back_mm * uy]
    px, py = at_xy
    hi = [H.grasp_cmd[0], H.grasp_cmd[1], z]
    mid = arc_mid(ctx.rig, hi, at_xy, "angle")
    for p, y in [(hi, H.yaw), ([*mid, z], H.yaw)] + [([px, py, z], y) for y in [H.yaw, *yaws]]:
        ux, uy = ctx.rig.radial(p)
        ctx.preview(p, (ux, uy, 0.0), y, f"pour yaw {y:g}")
    ctx.log("== POUR: raise")
    R.command(hi, speed=6)
    g = _carry(ctx, R, hi, at_xy, z, 8.0, "angle", "pour-carry")
    ctx.wrist("70_over_cup")
    for y in yaws:
        ctx.log(f"  tilt: jaw yaw {y}")
        g = R.command([px, py, z], speed=speed, yaw=y)
        ctx.arm.check_health("pour-tilt")
    ctx.wrist("71_poured")
    ctx.sleep(hold_s)
    for y in list(reversed(list(yaws)[:-1])) + [H.yaw]:
        ctx.log(f"  untilt: jaw yaw {y}")
        g = R.command([px, py, z], speed=speed, yaw=y)
        ctx.arm.check_health("pour-untilt")
    ctx.gate(ctx.opening() >= SLIP_OPENING, "cup lost after pour")
    for wp in (mid, hi[:2]):
        g = R.command([wp[0], wp[1], z], speed=8)
        ctx.arm.check_health("pour-return")
    H.held_cmd, H.held_meas = hi, list(g)
    return _result(ctx, "pour", i0, pour_xy=[px, py], z_cmd=z, yaws=list(yaws), measured=g)


# ---------------------------------------------------------------- place
def place(ctx: Ctx, xy: Sequence[float], stepped: bool = True, z_expected: float | None = None) -> SkillResult:
    """side_handle place. stepped (place_on_surface): carry at measured carry_z_min, arc, lower in z_step steps from
    z_expected+start_above with contact detection near z_expected, open, slide 50 mm back radially, rise 40, return to
    the standoff XY at carry height. Not stepped: the tested put-back (lower to grasp z + 1, open, rise 10)."""
    i0 = _begin(ctx, "place")
    H = _held(ctx, "side_handle")
    O, _ = load_object(H.obj)
    P = O["place"]
    R = ctx.reacher(H.obj, H.yaw)
    rig = ctx.rig
    if not stepped:
        rz = H.grasp_cmd[2] + 1.0
        if rz < P["z_never_below"]:
            raise SkillAbort(ctx.skill, f"release z {rz:.1f} below {P['z_never_below']}")
        R.command([xy[0], xy[1], rz], speed=5)
        ctx.arm.gripper(O["gripper_open"])
        ctx.wrist("70_released")
        R.command([xy[0], xy[1], rz + 10.0], speed=5)
        ctx.holding = None
        return _result(ctx, "place", i0, released_at=[xy[0], xy[1], rz])
    eff_hold = ctx.arm.raw_state().get("measured_joint_efforts")
    sag = H.held_cmd[2] - H.held_meas[2]
    zc = P["carry_z_min"] + sag
    z_exp = P["release_z_expected"] if z_expected is None else z_expected
    ur0 = rig.radial(xy)
    back0 = [xy[0] - 50 * ur0[0], xy[1] - 50 * ur0[1]]
    for p in ([*H.held_cmd[:2], zc], [*arc_mid(rig, H.held_cmd, xy), zc], [xy[0], xy[1], zc],
              [xy[0], xy[1], z_exp], [back0[0], back0[1], z_exp + 2.0], [back0[0], back0[1], z_exp + 42.0]):
        ux, uy = rig.radial(p)
        ctx.preview(p, (ux, uy, 0.0), H.yaw, "place")
    ctx.log(f"PLACE: holding efforts {eff_hold}, sag {sag:.1f}; carry cmd z {zc:.1f}")
    R.command([H.held_cmd[0], H.held_cmd[1], zc], speed=6)
    ctx.gate(ctx.opening() >= SLIP_OPENING, "cup slipped (opening < 0.02) after raising to carry height")
    g = _carry(ctx, R, H.held_cmd, xy, zc, P["carry_speed"], "chord", "carry")
    ctx.wrist("90_hover")
    zcmd = zc - (g[2] - (z_exp + P.get("start_above_mm", 10.0)))
    got = R.command([xy[0], xy[1], zcmd], speed=5)
    ctx.log(f"  above contact: measured {fmt(got)}")
    contact = False
    for k in range(12):
        prev = got
        zcmd -= P["z_step"]
        got = R.command([xy[0], xy[1], zcmd], speed=P.get("lower_speed", 4))
        e = ctx.arm.raw_state().get("measured_joint_efforts")
        follow = prev[2] - got[2]
        ctx.log(f"  lower step {k}: cmd z {zcmd:.1f} measured z {got[2]:.1f} (moved {follow:.1f}) efforts {e}")
        if got[2] < z_exp - 5.0:
            raise SkillAbort(ctx.skill, f"measured z {got[2]:.1f} more than 5 mm below expected release; holding",
                             arm_state="HOLDING the object above the surface")
        near = abs(got[2] - z_exp) <= 4.0
        if near and ((eff_hold and e and abs(e[1]) < 0.6 * abs(eff_hold[1]) and abs(eff_hold[1]) > 6)
                     or follow < 1.0 or ctx.dry_run):
            contact = True
            break
    if not contact:
        raise SkillAbort(ctx.skill, "no contact detected within the lowering window; holding",
                         arm_state="HOLDING the object above the surface")
    ctx.wrist("91_contact")
    ctx.arm.gripper(O["gripper_open"])
    ctx.sleep(0.5)
    ctx.wrist("92_released")
    ctx.holding = None
    ur = rig.radial(xy)
    back = [xy[0] - 50 * ur[0], xy[1] - 50 * ur[1]]
    R.command([back[0], back[1], zcmd + 2.0], speed=5)                              # slide the open jaws off
    R.command([back[0], back[1], min(zcmd + 42.0, rig.limits.z[1] - 2.0)], speed=8)  # then up
    S = H.standoff_xy
    if S is not None:   # back to the standoff at carry height (the retreat skill finishes the descent)
        R.command([S[0], S[1], P["carry_z_min"] + R.ff[2]], speed=10)
    ctx._last_standoff = (H.obj, S, H.yaw)
    return _result(ctx, "place", i0, contact={"measured": got, "cmd_z": zcmd}, standoff_xy=S)


# ---------------------------------------------------------------- drop
def drop(ctx: Ctx, at_xy: Sequence[float] | None = None) -> SkillResult:
    """grasp_bag.py carry + drop: tilted approach toward the cup azimuth, tool shifted back by bag_offset so the bag
    hangs over the rim centre; carry at carry_z, lower to the drop z, open, rise 13 mm (wrist limit)."""
    i0 = _begin(ctx, "drop")
    H = _held(ctx, "top_pinch")
    C, _ = load_object(H.obj)
    D = C["drop"]
    P = ctx.rig.pan_axis_mm
    fallback = list(D["cup_rim_xy_mm"])

    def plan(cup):
        azc = math.degrees(math.atan2(cup[1] - P[1], cup[0] - P[0]))
        t = math.radians(D["tilt_deg"])
        off = D.get("bag_offset_mm", D["bag_hang_mm"] * math.sin(t))
        dx, dy = cup[0] - off * math.cos(math.radians(azc)), cup[1] - off * math.sin(math.radians(azc))
        zdrop = D["cup_rim_z_mm"] + D["bag_hang_mm"] * math.cos(t) + D["above_rim_mm"]
        return dx, dy, zdrop, approach_vec(D["tilt_deg"], azc)

    cup = list(at_xy) if at_xy is not None else fallback
    dx, dy, zdrop, appr = plan(cup)
    ff2 = H.ff[2]
    try:
        ctx.preview([dx, dy, D["carry_z_mm"] + ff2], appr, H.yaw, "carry")
        ctx.preview([dx, dy, zdrop + 8.0], appr, H.yaw, "drop")
    except SkillAbort:
        if cup == fallback:
            raise
        ctx.log(f"WARNING: drop pose at {fmt(cup)} not reachable (preview); using config {fallback}")
        cup = fallback
        dx, dy, zdrop, appr = plan(cup)
        ctx.preview([dx, dy, zdrop + 8.0], appr, H.yaw, "drop")
    ctx.log(f"DROP target rim {fmt(cup)} -> tool ({dx:.1f},{dy:.1f}) pinch z {zdrop:.0f}, carry z {D['carry_z_mm']}")
    arm = ctx.arm
    arm.move_pose([dx, dy, D["carry_z_mm"] + ff2], appr, H.yaw, D["carry_speed"])
    ctx.gate(ctx.opening() >= C["min_opening_held"], "bag slipped during carry")
    arm.move_pose([dx, dy, zdrop + ff2], appr, H.yaw, 5)
    ctx.wrist("50_over_cup")
    arm.gripper(C["gripper_open"])
    ctx.sleep(0.5)
    ctx.wrist("51_dropped")
    got = arm.move_pose([dx, dy, zdrop + ff2 + 13.0], appr, H.yaw, 6)
    ctx.holding = None
    ctx.log("DROPPED; rose 13 mm (wrist limit above)")
    return _result(ctx, "drop", i0, cup_xy=cup, tool_xy=[dx, dy], z_cmd=zdrop + ff2, measured=got)


# ---------------------------------------------------------------- release / retreat
def release(ctx: Ctx) -> SkillResult:
    """Open the gripper in place (the held object's gripper_open)."""
    i0 = _begin(ctx, "release")
    H = _held(ctx)
    C, _ = load_object(H.obj)
    ctx.arm.gripper(C["gripper_open"])
    ctx.holding = None
    return _result(ctx, "release", i0)


def retreat(ctx: Ctx) -> SkillResult:
    """side_handle: back to the standoff (z_pre + 2, then z_standoff) as the script's RETREAT block."""
    i0 = _begin(ctx, "retreat")
    if ctx.holding is not None:
        raise SkillAbort(ctx.skill, f"still holding {ctx.holding.obj}: place/release first")
    last = getattr(ctx, "_last_standoff", None)
    obj, S, yaw = last if last else (None, None, None)
    if S is None:
        obj = next((k for k, v in ctx.located.items() if v.get("standoff_xy")), None)
        if obj is None:
            raise SkillAbort(ctx.skill, "no standoff known")
        S, yaw = ctx.located[obj]["standoff_xy"], 92.0
    raw, _ = load_object(obj)
    prof = _handle_profile(raw)
    R = ctx.reacher(obj, yaw)
    ux, uy = ctx.rig.radial(S)
    ctx.preview([S[0], S[1], prof.z_standoff], (ux, uy, 0.0), prof.jaw_yaw_deg, "standoff")
    R.go([S[0], S[1], prof.z_pre + 2], speed=8, tries=2, tol_xy=3, tol_z=(-3, 3))
    got = R.go([S[0], S[1], prof.z_standoff], speed=10, tries=1)
    return _result(ctx, "retreat", i0, measured=got)


SKILLS: dict[str, Callable[..., SkillResult]] = {
    "preflight": preflight, "locate": locate, "goto_ready": goto_ready, "grasp": grasp, "lift": lift,
    "carry_to": carry_to, "pour": pour, "place": place, "drop": drop, "release": release, "retreat": retreat,
}
