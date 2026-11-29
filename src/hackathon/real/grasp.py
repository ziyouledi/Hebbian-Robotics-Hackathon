"""Generic overview-camera grasp pipeline (extracted from scripts/grasp_handle_ov.py) driven by a GraspProfile JSON.

Stages: locate -> target (radial-frame offset + parallax) -> standoff -> check -> advance -> pre (gates) ->
centre (wrist hook) -> close -> verify lift -> [putback | hold] ; place() is separate. Every stage logs measured
values into GraspResult.stages. dry_run computes and prints every command but sends no motion (enforced in Rua).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from hackathon.real.locate import Detection, GeminiLocator, HsvLocator, Locator
from hackathon.real.motion import Reacher
from hackathon.real.overview import BumpDetector, FrameSource, OverviewGeometry, hsv_blob, median_blob
from hackathon.real.rig import ROOT, Abort, ArmBackend, Rig, fmt, log, radial_offset


# ---------------------------------------------------------------- profile
class PlaceProfile(BaseModel):
    model_config = ConfigDict(extra="ignore")
    carry_z_min: float = 120.0
    carry_speed: float = 10.0
    release_z: float = 36.0
    z_never_below: float = 26.0


class GraspProfile(BaseModel):
    """Object-specific grasp parameters. Unknown keys and `_doc`/`_comment*` keys are ignored."""

    model_config = ConfigDict(extra="ignore")
    name: str = "object"
    # gripper pose / heights (mm, deg; tool frame = encoder-MEASURED tool point)
    jaw_yaw_deg: float = 92.0
    z_pre: float = 103.0
    z_floor: float = 97.0
    z_standoff: float = 110.0
    standoff_back_mm: float = 40.0
    standoff_x_mm: float = 307.0            # standoff at least this far back in x (clear of obstacles)
    standoff_x_max: float = 312.0
    # target = feature XY + deep_mm radially + lat_right_mm to the gripper's right + world dx/dy
    deep_mm: float = 10.0
    lat_right_mm: float = 0.0
    dx_mm: float = 0.0
    dy_mm: float = 0.0
    parallax_h_mm: float = 15.0             # feature height BELOW the marker calibration plane
    # perception
    locator: Literal["hsv", "gemini"] = "hsv"
    gemini_query: str | None = None
    target_hsv: list[list[int]] = Field(default_factory=lambda: [[40, 60, 60], [86, 255, 255]])
    target_min_area: int = 150
    marker_hsv: list[list[int]] = Field(default_factory=lambda: [[5, 120, 150], [30, 255, 255]])
    marker_min_area: int = 60
    expected_xy: list[float] | None = None  # scene sanity: abort if target is farther than expected_radius_mm
    expected_radius_mm: float = 25.0
    target_x_max: float = 384.0
    max_parallax_shift_mm: float = 20.0
    # wrist checks (None disables)
    hold_ref_image: str | None = None
    hold_cup_width_px: float | None = None
    cup_w_min_ratio: float = 0.93
    wrist_fixed_finger_x: float = 575.0
    wrist_moving_finger_x: float = 1100.0
    wrist_band_y: list[int] = Field(default_factory=lambda: [400, 680])
    wrist_centre_band: list[float] | None = None
    wrist_z_step_mm: float = 3.0
    wrist_camera: str = "wrist"
    # gates
    gate_mm: float = 3.0                    # encoder->target and bias-corrected marker->target
    marker_gate_mm: float = 8.0             # raw marker->target
    gate_drift_mm: float = 5.0              # marker drift pre -> grasp
    ov_corr_max_mm: float = 0.0             # max overview-based XY correction (0 = encoder only)
    max_z_drop_on_close_mm: float = 5.0
    # gripper
    gripper_open: float = 0.5
    gripper_close: float = 0.0
    min_hold_opening: float = 0.02
    lift_mm: float = 20.0
    min_lift_dz_mm: float = 12.0
    place: PlaceProfile = Field(default_factory=PlaceProfile)

    @classmethod
    def load(cls, path: str | Path) -> "GraspProfile":
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        d = json.loads(p.read_text())
        d = {k: v for k, v in d.items() if not k.startswith("_")}
        d.setdefault("name", p.stem)
        return cls.model_validate(d)


def find_profile(name: str, directory: Path = ROOT / "configs/objects") -> GraspProfile:
    if name.startswith("_") or "/" in name:
        raise ValueError(f"invalid profile name {name!r}")
    return GraspProfile.load(directory / f"{name}.json")


def make_locator(prof: GraspProfile, rig: Rig) -> Locator:
    """Profile `locator` field -> Locator (HSV default; Gemini needs gemini_query)."""
    if prof.locator == "gemini":
        if not prof.gemini_query:
            raise ValueError(f"profile {prof.name}: locator 'gemini' needs gemini_query")
        return GeminiLocator(prof.gemini_query, roi=rig.overview_roi)
    return HsvLocator(prof.target_hsv[0], prof.target_hsv[1], prof.target_min_area, rig.overview_roi)


# ---------------------------------------------------------------- wrist helpers (from grasp_handle_ov.py)
def dark_width_px(im: np.ndarray | None) -> int | None:
    """Width of the largest dark blob (the black cup) in a rolled wrist frame; ~1/distance."""
    import cv2

    if im is None:
        return None
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx((hsv[..., 2] < 70).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, _, s, c = cv2.connectedComponentsWithStats(m)
    cs = [i for i in range(1, n) if s[i, 4] > 5000 and 250 < c[i][0] < 900 and 150 < c[i][1] < 600]
    return int(s[max(cs, key=lambda k: s[k, 4]), 2]) if cs else None


def gap_position(im: np.ndarray | None, prof: GraspProfile) -> dict | None:
    """Target colour position along the closing axis as a fraction of the finger gap (0 fixed, 1 moving)."""
    import cv2

    if im is None:
        return None
    fx, mx = prof.wrist_fixed_finger_x, prof.wrist_moving_finger_x
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array(prof.target_hsv[0]), np.array(prof.target_hsv[1]))
    m[:prof.wrist_band_y[0]] = 0; m[prof.wrist_band_y[1]:] = 0; m[:, :int(fx)] = 0; m[:, int(mx):] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(m)
    if len(xs) < 150:
        return None
    x = float(np.median(xs))
    return {"x": x, "frac": (x - fx) / (mx - fx), "n": int(len(xs))}


def wrist_similarity(a, b) -> float | None:
    import cv2

    if a is None or b is None:
        return None

    def prep(im):
        g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (9, 9), 0).astype(np.float32)
        h, w = g.shape
        return g[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    x, y = prep(a), prep(b)
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-6))


# ---------------------------------------------------------------- pure target computation
@dataclass
class Targets:
    feature_px: list[float]
    feature_xy_flat: list[float]     # H^-1(px) on the calibration plane (no parallax)
    feature_xy: list[float]          # with parallax (feature at z_ref - parallax_h)
    parallax_shift_mm: list[float]
    target_xy: list[float]
    standoff_xy: list[float]


def compute_targets(prof: GraspProfile, rig: Rig, geo: OverviewGeometry, feature_px: Sequence[float]) -> Targets:
    # Same order as scripts/grasp_handle_ov.py (pinned by tests): radial offset from the FLAT feature XY, then add the
    # parallax shift of the feature (it lies parallax_h below the marker calibration plane).
    flat = geo.xy(feature_px)
    fxy = geo.xy(feature_px, z=geo.z_ref - prof.parallax_h_mm) if prof.parallax_h_mm else list(flat)
    shift = [fxy[0] - flat[0], fxy[1] - flat[1]]
    t = radial_offset(rig, flat, prof.deep_mm, prof.lat_right_mm)
    t = [t[0] + prof.dx_mm + shift[0], t[1] + prof.dy_mm + shift[1]]
    if math.hypot(*shift) > prof.max_parallax_shift_mm:
        raise Abort(f"parallax shift {fmt(shift)} implausible")
    if t[0] > prof.target_x_max:
        raise Abort(f"target x {t[0]:.1f} > {prof.target_x_max}")
    if prof.expected_xy is not None and math.hypot(t[0] - prof.expected_xy[0], t[1] - prof.expected_xy[1]) \
            > prof.expected_radius_mm:
        raise Abort(f"target {fmt(t)} > {prof.expected_radius_mm} mm from expected {prof.expected_xy}: scene changed?")
    ux, uy = rig.radial(t)
    back = max(prof.standoff_back_mm, (t[0] - prof.standoff_x_mm) / ux)
    s = [t[0] - back * ux, t[1] - back * uy]
    if s[0] > prof.standoff_x_max:
        raise Abort(f"standoff x {s[0]:.1f} > {prof.standoff_x_max}")
    return Targets(list(feature_px[:2]), flat, fxy, shift, t, s)


# ---------------------------------------------------------------- result
@dataclass
class GraspResult:
    profile: str
    result: str = "INCOMPLETE"
    phase: str = "init"
    held: bool = False
    dry_run: bool = False
    abort: str | None = None
    targets: dict | None = None
    stages: dict[str, Any] = field(default_factory=dict)
    out_dir: str | None = None

    def to_dict(self) -> dict:
        return json.loads(json.dumps(asdict(self), default=str))


# ---------------------------------------------------------------- pipeline
WristHook = Callable[[np.ndarray | None, GraspProfile], dict]


def default_wrist_gate(im, prof: GraspProfile) -> dict:
    """Pre-close wrist gate: object width vs the demo hold view (disabled when hold_cup_width_px is None)."""
    if prof.hold_cup_width_px is None:
        return {"ok": True, "skipped": True}
    w = dark_width_px(im)
    return {"ok": w is not None and w >= prof.cup_w_min_ratio * prof.hold_cup_width_px, "width_px": w,
            "ratio": None if w is None else w / prof.hold_cup_width_px}


class GraspRun:
    """State for one grasp/place sequence. Use grasp_and_lift()/place() rather than this class directly."""

    def __init__(self, prof: GraspProfile, rig: Rig, arm: ArmBackend, overview: FrameSource,
                 geo: OverviewGeometry, *, locator: Locator | None = None, out_dir: str | Path | None = None,
                 wrist_gate: WristHook | None = default_wrist_gate, bump: BumpDetector | None = None,
                 sink: Callable[[str], None] | None = None):
        self.p, self.rig, self.arm, self.ov, self.geo = prof, rig, arm, overview, geo
        self.locator = locator or make_locator(prof, rig)
        if out_dir is None:   # the wrist gates need snapshot files: default to a per-run tmp folder
            out_dir = Path("/tmp/rua-agent/real") / time.strftime("%H%M%S")
        self.out = Path(out_dir)
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
        self._logf = open(self.out / "log.txt", "a") if self.out else None
        self.sink = sink or (lambda line: (self._logf.write(line + "\n"), self._logf.flush()) if self._logf else None)
        self.wrist_gate = wrist_gate
        self.bump = bump or BumpDetector()
        self.R = Reacher(arm, rig, yaw=prof.jaw_yaw_deg, sink=self.sink)
        self.res = GraspResult(prof.name, dry_run=arm.dry_run, out_dir=str(self.out) if self.out else None)
        self.T: list[float] | None = None
        self.S: list[float] | None = None
        self.feature_px: list[float] | None = None
        self.zc: float = prof.z_pre          # constant commanded z near the object (set at advance)
        self.Tp: list[float] | None = None   # converged pre XY (target + clipped overview correction)

    # -- helpers
    def log(self, msg: str) -> None:
        log(msg, self.sink)

    def gate(self, ok: bool, msg: str, result: str | None = None) -> None:
        if ok:
            return
        if self.arm.dry_run:
            self.log(f"[DRY] gate would fail: {msg}")
            return
        if result:
            self.res.result = result
        raise Abort(msg)

    def stage(self, name: str, **vals) -> None:
        self.res.phase = name
        self.res.stages.setdefault(name, {}).update(vals)

    def wrist(self, tag: str):
        if self.out is None:
            return None
        import cv2

        p = self.out / f"wrist_{tag}.jpg"
        got = self.arm.snapshot(self.p.wrist_camera, p)
        return cv2.imread(str(got)) if got else None

    def measure(self, tag: str, tool: Sequence[float] | None = None, target: Sequence[float] | None = None) -> dict:
        """Overview: marker (tool) + feature. All px->mm conversions use the parallax model at the right height."""
        ims = self.ov.frames(3)
        roi = self.rig.overview_roi
        mk = median_blob([hsv_blob(im, *self.p.marker_hsv, self.p.marker_min_area, roi) for im in ims])
        det = self.locator.locate(ims, near=self.feature_px)
        r: dict[str, Any] = {"marker_px": mk.uv if mk else None, "feature_px": det.uv if det else None}
        if mk and tool is not None:
            r["marker_mm"] = self.geo.xy(mk.uv, z=tool[2])
            p = self.geo.px(tool[:2], tool[2])
            r["pred_px"] = p
            r["pred_err_px"] = math.hypot(mk.u - p[0], mk.v - p[1])
            r["d_ov_minus_enc_mm"] = [r["marker_mm"][0] - tool[0], r["marker_mm"][1] - tool[1]]
            if target is not None:
                r["marker_to_target_mm"] = math.hypot(r["marker_mm"][0] - target[0], r["marker_mm"][1] - target[1])
        if self.out is not None:
            self._annotate(ims[-1], tag, mk, det, r, target)
        self.log(f"  [ov {tag}] " + json.dumps({k: (np.round(v, 1).tolist() if isinstance(v, list) else round(v, 2))
                                                 for k, v in r.items() if v is not None}))
        return r

    def _annotate(self, im, tag, mk, det, r, target):
        import cv2

        im = im.copy()
        if det and det.bbox:
            x, y, w, h = det.bbox
            cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 0), 2)
        if mk:
            x, y, w, h = mk.bbox
            cv2.rectangle(im, (x, y), (x + w, y + h), (0, 0, 255), 2)
        if r.get("pred_px"):
            p = r["pred_px"]
            cv2.drawMarker(im, (int(p[0]), int(p[1])), (255, 0, 255), cv2.MARKER_CROSS, 24, 2)
        if target is not None:
            p = self.geo.px(target[:2])
            cv2.drawMarker(im, (int(p[0]), int(p[1])), (255, 255, 0), cv2.MARKER_TILTED_CROSS, 24, 2)
        cv2.putText(im, tag, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        cv2.imwrite(str(self.out / f"ov_{tag}.jpg"), im)

    # -- stages
    def locate(self) -> Detection:
        self.stage("locate")
        det = self.locator.locate(self.ov.frames(3))
        if det is None:
            raise Abort("target feature not found in overview")
        self.feature_px = det.uv
        self.stage("locate", feature_px=det.uv, source=det.source, area=det.area)
        return det

    def targets(self, det: Detection) -> Targets:
        self.stage("target")
        tg = compute_targets(self.p, self.rig, self.geo, det.uv)
        self.T, self.S = tg.target_xy, tg.standoff_xy
        self.res.targets = asdict(tg)
        self.log(f"feature px {fmt(tg.feature_px)} -> flat {fmt(tg.feature_xy_flat)} -> parallax {fmt(tg.feature_xy)} "
                 f"mm; TARGET {fmt(tg.target_xy)} STANDOFF {fmt(tg.standoff_xy)}")
        return tg

    def standoff(self, st: dict) -> list[float]:
        self.stage("standoff")
        p, R, S = self.p, self.R, self.S
        g = st.get("gripper_opening", 0.0)
        if not (p.gripper_open - 0.05 <= g <= p.gripper_open + 0.05):
            self.arm.gripper(p.gripper_open)
        cur = st["tool"]["position_mm"]
        if cur[2] < p.z_standoff - 3:
            R.go([cur[0], cur[1], p.z_standoff], speed=15, tol_xy=5, lead=0, tries=1)
        R.go([S[0], S[1], p.z_standoff], speed=15, tol_xy=1.5, tol_z=(-1.5, 2.0))
        got = R.go([S[0], S[1], p.z_pre], speed=10, tries=4)
        self.arm.check_health("standoff")
        self.stage("standoff", measured=got, ff=list(R.ff))
        return got

    def check(self, got) -> dict:
        self.stage("check")
        mc = self.measure("10_standoff", tool=got, target=self.T)
        if mc.get("marker_px") and not self.arm.dry_run:
            b = self.bump.check(self.geo, got, mc["marker_px"])
            mc["bump"] = b
        self.wrist("10_standoff")
        self.stage("check", **mc)
        return mc

    def advance(self, got, mc) -> tuple[list[float], dict, list]:
        self.stage("advance")
        p, R, S, T = self.p, self.R, self.S, self.T
        # constant commanded z from here on (sag/backlash settled at the standoff with a downward move)
        self.zc = p.z_pre + R.ff[2]
        trend = [(got[0], *mc["d_ov_minus_enc_mm"])] if mc.get("d_ov_minus_enc_mm") else []
        steps = max(4, int(math.ceil(math.hypot(T[0] - S[0], T[1] - S[1]) / 10.0)))
        mk: dict = mc
        for k in range(1, steps + 1):
            f = k / steps
            q = [S[0] + f * (T[0] - S[0]), S[1] + f * (T[1] - S[1]), p.z_pre]
            got, self.zc = R.go_flat(q, self.zc, p.z_pre - 2.0, speed=10, tries=2, tol_xy=2.0)
            mk = self.measure(f"2{k}_adv", tool=got, target=T)
            if mk.get("d_ov_minus_enc_mm"):
                trend.append((got[0], *mk["d_ov_minus_enc_mm"]))
            self.arm.check_health(f"adv{k}")
        self.stage("advance", steps=steps, trend=trend)
        return got, mk, trend

    def pre(self, mk, trend) -> tuple[list[float], dict]:
        self.stage("pre")
        p, R, T = self.p, self.R, self.T
        d = mk.get("d_ov_minus_enc_mm") or [0.0, 0.0]
        corr = [max(-p.ov_corr_max_mm, min(p.ov_corr_max_mm, -v)) for v in d]
        self.Tp = [T[0] + corr[0], T[1] + corr[1]]
        got, self.zc = R.go_flat(self.Tp, self.zc, p.z_pre - 2.0, speed=8, tries=3, tol_xy=1.0)
        mp = self.measure("30_pre", tool=got, target=T)
        wg = self.wrist_gate(self.wrist("30_pre"), p) if self.wrist_gate else {"ok": True, "skipped": True}
        # the homography extrapolates beyond its calibration x-range: fit the overview-encoder trend along the
        # advance and gate the RESIDUAL (sudden deviations), not the raw discrepancy.
        resid = bias = None
        if mp.get("d_ov_minus_enc_mm") and len(trend) >= 4:
            tr = np.array(trend)
            px_, py_ = np.polyfit(tr[:, 0], tr[:, 1], 1), np.polyfit(tr[:, 0], tr[:, 2], 1)
            bias = [float(np.polyval(px_, got[0])), float(np.polyval(py_, got[0]))]
            om = mp["marker_mm"]
            resid = math.hypot(om[0] - bias[0] - T[0], om[1] - bias[1] - T[1])
        enc = math.hypot(got[0] - T[0], got[1] - T[1])
        self.stage("pre", measured=got, ov=mp, wrist=wg, ov_bias=bias, resid_mm=resid, encoder_to_target_mm=enc,
                   ov_corr=corr, ff=list(R.ff))
        self.log(f"PRE gate: marker->target {mp.get('marker_to_target_mm')} resid {resid} enc->target {enc:.1f} "
                 f"z {got[2]:.1f} wrist {wg}")
        m2t = mp.get("marker_to_target_mm")
        self.gate(m2t is not None and m2t <= p.marker_gate_mm and resid is not None and resid <= p.gate_mm,
                  "pre gate: overview marker not over the target", "ABORT_GATE")
        self.gate(bool(wg.get("ok")), f"wrist gate failed: {wg}", "ABORT_WRIST")
        return got, mp

    def centre(self, got) -> tuple[list[float], list[float]]:
        """Optional wrist-view centring along the closing axis (z steps), then the drift gate."""
        p, R = self.p, self.R
        self.stage("centre")
        cmd = [self.Tp[0] + R.ff[0], self.Tp[1] + R.ff[1], self.zc]
        hp = None
        if p.wrist_centre_band is not None:
            band = p.wrist_centre_band
            hp = gap_position(self.wrist("38_centre_0"), p)
            for k in range(4):
                self.log(f"WRIST centre check {k}: z {got[2]:.1f} pos {hp}")
                if hp is not None and band[0] <= hp["frac"] <= band[1]:
                    break
                if hp is None:
                    self.gate(False, "wrist: target not visible between the fingers", "ABORT_WRIST")
                    break
                if hp["frac"] < band[0]:
                    # would need lowering: never press down near the object
                    raise Abort("target too close to the fixed finger; NOT lowering (no z-decreasing moves near it)")
                cmd = [cmd[0], cmd[1], cmd[2] + p.wrist_z_step_mm]   # near the moving finger -> raise
                got = R.command(cmd, speed=5)
                self.arm.check_health("centre")
                hp = gap_position(self.wrist(f"38_centre_{k + 1}"), p)
            self.gate(hp is not None and band[0] <= hp["frac"] <= band[1], f"wrist centring failed: {hp}",
                      "ABORT_WRIST")
        self.stage("centre", measured=got, cmd=cmd, gap=hp)
        return got, cmd

    def close_and_lift(self, got, grasp_cmd, mp) -> list[float]:
        p = self.p
        mg = self.measure("40_grasp", tool=got, target=self.T)
        drift = None
        if mg.get("marker_mm") and mp.get("marker_mm"):
            drift = math.hypot(mg["marker_mm"][0] - mp["marker_mm"][0], mg["marker_mm"][1] - mp["marker_mm"][1])
        enc = math.hypot(got[0] - self.T[0], got[1] - self.T[1])
        self.stage("centre", drift_mm=drift, encoder_to_target_mm=enc)
        self.gate(drift is not None and drift <= p.gate_drift_mm and enc <= p.gate_mm,
                  f"pre-close gate: drift {drift} enc {enc:.1f}", "ABORT_GATE")
        self.stage("close")
        g = self.arm.gripper(p.gripper_close)
        time.sleep(0.5)
        st1 = self.arm.state()
        o1, z1 = st1.get("gripper_opening", 0.0), st1["tool"]["position_mm"][2]
        self.stage("close", gripper=g, opening=o1, z_before=got[2], z_after=z1)
        self.log(f"CLOSE: kind {g.get('kind')} opening {o1:.3f} z {got[2]:.1f} -> {z1:.1f}")
        if got[2] - z1 > p.max_z_drop_on_close_mm:
            self.log(f"WARNING: z dropped > {p.max_z_drop_on_close_mm} mm on closing")
        w1 = self.wrist("50_closed")
        self.gate(g.get("kind") == "stopped_short" and o1 >= p.min_hold_opening,
                  f"close did not stop on the object (kind={g.get('kind')} opening {o1:.3f})", "FAIL_EMPTY_CLOSE")
        self.stage("lift")
        gl = self.R.command([grasp_cmd[0], grasp_cmd[1], grasp_cmd[2] + p.lift_mm], speed=6)
        time.sleep(1.0)
        self.arm.check_health("lifted")
        o2 = self.arm.state().get("gripper_opening", 0.0)
        sim = wrist_similarity(w1, self.wrist("60_lifted"))
        dz = gl[2] - got[2]
        self.stage("lift", measured=gl, dz=dz, opening=o2, wrist_ncc=sim)
        ok = o2 > p.min_hold_opening and dz > p.min_lift_dz_mm
        self.log(f"LIFT: dz {dz:.1f} opening {o2:.3f} wrist NCC {sim} -> {'held' if ok else 'FAIL'}")
        self.gate(ok, "lift verification failed", "FAIL_LIFT")
        self.res.held = ok and not self.arm.dry_run
        self.res.result = "DRY_RUN_OK" if self.arm.dry_run else "HELD"
        return gl

    def putback(self, got, grasp_cmd) -> None:
        self.stage("putback")
        self.R.command([grasp_cmd[0], grasp_cmd[1], grasp_cmd[2] + 1.0], speed=5)
        self.arm.gripper(self.p.gripper_open)
        self.wrist("70_released")
        self.res.held = False
        self.R.command([grasp_cmd[0], grasp_cmd[1], grasp_cmd[2] + 6.0], speed=6)   # rise; no press-down

    def retreat(self, upright: bool = False) -> None:
        if self.S is None:
            return
        p, R, S = self.p, self.R, self.S
        self.log("== RETREAT")
        R.go([S[0], S[1], p.z_pre + 2], speed=8, tries=2, tol_xy=3, tol_z=(-3, 3))
        R.go([S[0], S[1], p.z_standoff], speed=10, tries=1)
        if upright:
            R.command([S[0], S[1], p.z_standoff + R.ff[2]], speed=15, yaw=0.0)

    def finish(self) -> GraspResult:
        if self.out is not None:
            (self.out / "result.json").write_text(json.dumps(self.res.to_dict(), indent=1))
        self.log(f"RESULT {self.res.result} phase {self.res.phase} held {self.res.held}")
        if self._logf:
            self._logf.close()
            self._logf = None
        return self.res


def grasp_and_lift(prof: GraspProfile, rig: Rig, arm: ArmBackend, overview: FrameSource,
                   geo: OverviewGeometry | None = None, *, until: Literal["target", "check", "pre", "all"] = "all",
                   then: Literal["hold", "putback"] = "hold", upright: bool = False, **kw) -> GraspResult:
    """Run the pipeline. then="hold": leave the object lifted (follow with place()); "putback": release it in place.

    Abort table (from grasp_handle_ov.py): abort during lift -> leave the arm HOLDING (no retreat);
    during close -> open, raise 8 mm, retreat; during advance/pre/centre -> raise 8 mm, retreat.
    """
    run = GraspRun(prof, rig, arm, overview, geo or OverviewGeometry.from_rig(rig), **kw)
    got: list[float] | None = None
    try:
        run.stage("init")
        arm.check_health("start")
        st = arm.state()
        run.stage("init", tool=st["tool"]["position_mm"], gripper=st.get("gripper_opening"))
        run.targets(run.locate())
        if until == "target":
            run.res.result = "STOPPED_AT_TARGET"
            run.S = None   # nothing moved: no retreat
            return run.res
        got = run.standoff(st)
        mc = run.check(got)
        if until == "check":
            run.res.result = "STOPPED_AT_CHECK"
            return run.res
        got, mk, trend = run.advance(got, mc)
        got, mp = run.pre(mk, trend)
        if until == "pre":
            run.res.result = "STOPPED_AT_PRE"
            return run.res
        got, grasp_cmd = run.centre(got)
        run.close_and_lift(got, grasp_cmd, mp)
        if then == "putback":
            run.putback(got, grasp_cmd)
            run.res.result = "PUTBACK" if not arm.dry_run else "DRY_RUN_OK"
        else:
            run.S = None   # holding: do not retreat at grasp height with the object
        return run.res
    except Abort as e:
        run.res.abort = str(e)
        if run.res.result in ("INCOMPLETE", "HELD"):
            run.res.result = f"ABORT@{run.res.phase}"
        run.log(f"ABORT at {run.res.phase}: {e}")
        phase = run.res.phase
        if phase == "lift":
            run.log("arm left HOLDING (abort during lift)")
            run.S = None
        elif phase in ("advance", "pre", "centre", "close") and run.S is not None:
            try:
                r = arm.raw_state()
                if not r.get("fault"):
                    cur = arm.state()["tool"]["position_mm"]
                    if phase == "close":
                        arm.gripper(prof.gripper_open)
                    run.R.command([cur[0], cur[1], cur[2] + 8.0 + run.R.ff[2]], speed=6)
            except Abort as e2:
                run.log(f"raise failed: {e2}")
                run.S = None
        else:   # init/locate/target/standoff/check: script behaviour is no retreat (arm is clear of the object)
            run.S = None
        return run.res
    finally:
        try:
            if run.S is not None and run.res.phase not in ("init", "locate", "target") and not run.res.held:
                run.retreat(upright)
        except Abort as e:
            run.log(f"retreat aborted: {e}")
        finally:
            run.finish()


def place(prof: GraspProfile, rig: Rig, arm: ArmBackend, target_xy: Sequence[float], z: float | None = None, *,
          reacher: Reacher | None = None, sink: Callable[[str], None] | None = None) -> dict:
    """Carry the held object to target_xy at >= carry_z_min, descend to z (default release_z), open, rise.

    The rig box's z-floor is replaced by place.z_never_below for this stage (placing goes lower than grasping);
    x/y limits still apply.
    """
    pp = prof.place
    z = pp.release_z if z is None else z
    if z < pp.z_never_below:
        raise Abort(f"place z {z} below z_never_below {pp.z_never_below}")
    box = rig.limits.with_z((pp.z_never_below, max(rig.limits.z[1], pp.carry_z_min + 20)))
    R = reacher or Reacher(arm, rig, yaw=prof.jaw_yaw_deg, sink=sink)
    out: dict[str, Any] = {"target_xy": list(target_xy), "release_z": z}
    st = arm.state()
    cur = st["tool"]["position_mm"]
    carry = max(pp.carry_z_min, cur[2])
    box.check([target_xy[0], target_xy[1], z])
    box.check([target_xy[0], target_xy[1], carry])
    log(f"PLACE: carry z {carry:.1f} -> over {fmt(target_xy)} -> release z {z:.1f}", sink)
    out["up"] = R.command([cur[0], cur[1], carry + R.ff[2]], speed=pp.carry_speed, box=box)
    out["over"] = R.go([target_xy[0], target_xy[1], carry], speed=pp.carry_speed, tol_xy=3, tries=2, box=box)
    out["down"] = R.go([target_xy[0], target_xy[1], z], speed=6, tol_xy=3, tries=2, z_floor=pp.z_never_below, box=box)
    out["gripper"] = arm.gripper(prof.gripper_open)
    out["rise"] = R.go([target_xy[0], target_xy[1], carry], speed=8, tol_xy=5, tries=1, box=box)
    arm.check_health("placed")
    out["result"] = "DRY_RUN_OK" if arm.dry_run else "PLACED"
    return out
