"""Rig configuration (configs/rig.json) and a thin, logging wrapper around the `hebbian-rua` CLI.

Units: everything here is in millimetres / degrees (CLI convention), not SI.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CLI = ("uvx", "--from", "hebbian-rua==0.1.11", "hebbian-rua")
DEFAULT_CLI_CWD = Path.home() / "tools/rua-0.1.11"


class Abort(Exception):
    """A stage refused to continue. The pipeline catches it and runs the abort/retreat table."""


def log(msg: str, sink: Callable[[str], None] | None = None) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if sink is not None:
        sink(line)


def fmt(v: Sequence[float]) -> str:
    return "(" + ", ".join(f"{x:.1f}" for x in v) + ")"


def fmt_approach(a: Sequence[float]) -> str:
    """CLI approach string as the scripts print it: radial -> 'ux,uy,0'; tilted -> all three at .4f."""
    z = a[2] if len(a) > 2 else 0.0
    return f"{a[0]:.4f},{a[1]:.4f}," + ("0" if z == 0 else f"{z:.4f}")


# ---------------------------------------------------------------- safety box
@dataclass(frozen=True)
class SafetyBox:
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]

    def check(self, p: Sequence[float]) -> None:
        for k, ax in enumerate("xyz"):
            lo, hi = getattr(self, ax)
            if not lo <= p[k] <= hi:
                raise Abort(f"{ax}={p[k]:.1f} outside safety box {(lo, hi)}")

    def with_z(self, z: tuple[float, float]) -> "SafetyBox":
        return SafetyBox(self.x, self.y, z)


# ---------------------------------------------------------------- rig config
@dataclass
class Rig:
    room: str
    overview_participant: str
    homography: Path
    homography_z_ref: float
    overview_roi: tuple[int, int, int, int]       # u0, u1, v0, v1
    parallax_kz_px_per_mm: tuple[float, float]
    pan_axis_mm: tuple[float, float]
    limits: SafetyBox
    effort_warn: float = 20.0
    cli: tuple[str, ...] = DEFAULT_CLI
    cli_cwd: Path = DEFAULT_CLI_CWD
    arm: str = "arm"
    expected_revision: str = "arm=0"
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path = ROOT / "configs/rig.json") -> "Rig":
        path = Path(path)
        if not path.is_absolute():
            path = ROOT / path
        d = json.loads(path.read_text())
        return cls.from_dict(d)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Rig":
        lim = d["limits_mm"]
        hom = Path(d["homography"])
        known = {"room", "overview_participant", "homography", "homography_z_ref", "overview_roi",
                 "parallax_kz_px_per_mm", "pan_axis_mm", "limits_mm", "effort_warn", "cli", "cli_cwd", "arm",
                 "expected_revision"}
        return cls(
            room=d["room"],
            overview_participant=d["overview_participant"],
            homography=hom if hom.is_absolute() else ROOT / hom,
            homography_z_ref=float(d["homography_z_ref"]),
            overview_roi=tuple(int(v) for v in d["overview_roi"]),  # type: ignore[arg-type]
            parallax_kz_px_per_mm=tuple(float(v) for v in d["parallax_kz_px_per_mm"]),  # type: ignore[arg-type]
            pan_axis_mm=tuple(float(v) for v in d["pan_axis_mm"]),  # type: ignore[arg-type]
            limits=SafetyBox(tuple(lim["x"]), tuple(lim["y"]), tuple(lim["z"])),  # type: ignore[arg-type]
            effort_warn=float(d.get("effort_warn", 20.0)),
            cli=tuple(d.get("cli", DEFAULT_CLI)),
            cli_cwd=Path(d["cli_cwd"]).expanduser() if "cli_cwd" in d else DEFAULT_CLI_CWD,
            arm=d.get("arm", "arm"),
            expected_revision=d.get("expected_revision", "arm=0"),
            extra={k: v for k, v in d.items() if k not in known and not k.startswith("_")},
        )

    def radial(self, p: Sequence[float]) -> tuple[float, float]:
        """Unit vector from the shoulder-pan axis toward p (XY). The tool lies in this plane."""
        dx, dy = p[0] - self.pan_axis_mm[0], p[1] - self.pan_axis_mm[1]
        n = math.hypot(dx, dy)
        if n < 1e-6:
            raise Abort("point on the pan axis: radial direction undefined")
        return dx / n, dy / n


def radial_offset(rig: Rig, p: Sequence[float], fwd: float, right: float = 0.0) -> list[float]:
    """p + fwd along the radial direction + right to the gripper's RIGHT (facing outward).

    Matches grasp_handle_ov.py: T = s + deep*u + lat*(uy, -ux).
    """
    ux, uy = rig.radial(p)
    return [p[0] + fwd * ux + right * uy, p[1] + fwd * uy - right * ux]


# ---------------------------------------------------------------- arm backend
class ArmBackend(Protocol):
    """What the motion/grasp layers need from the arm. `Rua` (CLI) implements it; a lease.arm() backend could too."""

    dry_run: bool

    def state(self) -> dict: ...
    def raw_state(self) -> dict: ...
    def move_pose(self, pos_mm: Sequence[float], approach: Sequence[float], yaw_deg: float,
                  speed_dps: float) -> list[float]: ...
    def move_joints(self, joints_deg: Sequence[float], speed_dps: float = 10.0) -> dict: ...
    def gripper(self, opening: float) -> dict: ...
    def snapshot(self, camera: str, out: str | Path) -> Path | None: ...
    def check_health(self, tag: str) -> dict: ...


READ_VERBS = {"state", "camera", "preview-pose"}   # preview-pose is read-only (IK only)


class Rua:
    """`hebbian-rua` CLI wrapper. Prints every command. In dry_run, only read verbs are executed.

    All motion goes through `_run`, the single choke point that enforces dry_run.
    """

    def __init__(self, rig: Rig, *, dry_run: bool = False, sink: Callable[[str], None] | None = None,
                 runner: Callable[..., subprocess.CompletedProcess] = subprocess.run, timeout: float = 120.0):
        self.rig, self.dry_run, self.sink, self.runner, self.timeout = rig, dry_run, sink, runner, timeout
        self._dry_pose: list[float] | None = None
        self._dry_grip: float | None = None

    # -- choke point
    def _run(self, *args: str, quiet: bool = False) -> dict:
        verb = args[0]
        motion = verb not in READ_VERBS
        if not quiet or motion:
            log(("[DRY] " if self.dry_run and motion else "") + "$ hebbian-rua " + " ".join(args), self.sink)
        if self.dry_run and motion:
            return {"_dry": True}
        p = self.runner([*self.rig.cli, *args], cwd=self.rig.cli_cwd, capture_output=True, text=True,
                        timeout=self.timeout)
        out = (p.stdout or "").strip()
        try:
            d = json.loads(out) if out else {}
        except json.JSONDecodeError:
            d = {"raw": out[:400]}
        if not isinstance(d, dict):
            d = {"raw": d} if d is not None else {}
        if p.returncode != 0 and not d:
            try:
                d = json.loads((p.stderr or "").strip())
            except json.JSONDecodeError:
                d = {"error": (p.stderr or "").strip()[:400]}
        d["_exit"] = p.returncode
        return d

    # -- reads
    @staticmethod
    def _arm0(d: dict) -> dict:
        arms = d.get("arms") if isinstance(d, dict) else None
        if not arms:
            raise Abort(f"state read failed: {d.get('error') or d.get('raw') or d}")
        return arms[0]

    def raw_state(self) -> dict:
        return self._arm0(self._run("state", "--raw", quiet=True))

    def state(self) -> dict:
        st = self._arm0(self._run("state", quiet=True))
        if self.dry_run and self._dry_pose is not None:   # dry run: pretend we got where we were sent
            st = json.loads(json.dumps(st))
            st["tool"]["position_mm"] = list(self._dry_pose)
            if self._dry_grip is not None:
                st["gripper_opening"] = self._dry_grip
        return st

    def snapshot(self, camera: str, out: str | Path) -> Path | None:
        d = self._run("camera", "snapshot", camera, "--out", str(out), quiet=True)
        return Path(out) if d.get("_exit", 0) == 0 else None

    def preview_pose(self, pos_mm, approach, yaw_deg) -> dict:
        """Read-only IK preview (`hebbian-rua preview-pose`). Runs even in dry_run. Returns the CLI JSON."""
        return self._run("preview-pose", self.rig.arm, "--position-mm", ",".join(f"{v:.1f}" for v in pos_mm),
                         "--approach", fmt_approach(approach),
                         "--jaw-yaw-degrees", f"{yaw_deg:g}")

    # -- motion
    def _rev(self) -> list[str]:
        return ["--expected-revision", self.rig.expected_revision] if self.rig.expected_revision else []

    def move_pose(self, pos_mm, approach, yaw_deg, speed_dps) -> list[float]:
        # The safety box is stage-specific (place goes lower than grasp), so the caller (motion.py) checks it.
        d = self._run("move-pose", self.rig.arm, "--position-mm", ",".join(f"{v:.1f}" for v in pos_mm),
                      "--approach", fmt_approach(approach),
                      "--jaw-yaw-degrees", f"{yaw_deg:g}", "--speed-degrees-per-second", f"{speed_dps:g}", *self._rev())
        if d.get("_dry"):
            self._dry_pose = list(pos_mm)
            return list(pos_mm)
        c = d.get("completion", {}) or {}
        got = (d.get("achieved") or {}).get("position_mm")
        extra = {k: c.get(k) for k in ("was_limited", "stopped_short") if c.get(k)}
        log(f"  -> {c.get('outcome')} measured {got} {extra if extra else ''}", self.sink)
        if c.get("outcome") != "completed" or got is None:
            raise Abort(f"move-pose not completed: {d.get('error') or c}")
        if c.get("stopped_short"):
            raise Abort(f"unexpected stopped_short during move: {c}")
        time.sleep(0.3)
        return list(got)

    def move_joints(self, joints_deg, speed_dps: float = 10.0) -> dict:
        d = self._run("move-joints", self.rig.arm, ",".join(f"{v:.2f}" for v in joints_deg),
                      "--speed-degrees-per-second", f"{speed_dps:g}", *self._rev())
        if d.get("_dry"):
            return {"outcome": "dry_run"}
        c = d.get("completion", {}) or {}
        log(f"  -> {c.get('outcome')}", self.sink)
        if c.get("outcome") != "completed":
            raise Abort(f"move-joints not completed: {d.get('error') or c}")
        return c

    def gripper(self, opening: float) -> dict:
        d = self._run("gripper", self.rig.arm, f"{opening:g}", *self._rev())
        if d.get("_dry"):
            self._dry_grip = opening
            return {"kind": "dry_run", "opening": opening}
        c = d.get("completion", {}) or {}
        g = c.get("gripper", {}) or {}
        log(f"  -> {c.get('outcome')} gripper {g}", self.sink)
        if c.get("outcome") not in ("completed", None) and not g:
            raise Abort(f"gripper command failed: {d.get('error') or c}")
        return g

    # -- health
    def check_health(self, tag: str) -> dict:
        r = self.raw_state()
        eff = r.get("measured_joint_efforts") or []
        if r.get("fault") or r.get("interlocks") or r.get("mode") != "holding":
            raise Abort(f"{tag}: fault/interlock/mode {r.get('fault')} {r.get('interlocks')} {r.get('mode')}")
        if eff and max(abs(e) for e in eff) > self.rig.effort_warn:
            log(f"  WARNING {tag}: efforts {eff}", self.sink)
        return r
