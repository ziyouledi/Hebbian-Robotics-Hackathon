"""Move to MEASURED tool positions despite sag + backlash (extracted from scripts/grasp_handle_ov.py `Reacher`).

Facts (plans/grasp_green_cup.md): encoder-measured tool XYZ is accurate to ~1 mm; commanded poses sag 4-10 mm in z
(more when extended/rolled, more after a downward move) and up to 8 mm in x at the reach edge. So:
  * command = target + feed-forward (ff = commanded - measured, learned per move, clamped);
  * the first try adds a small `lead` in z so the move FINISHES DOWNWARD (backlash side we learn ff_z on);
  * ff_z is only learned from descending moves;
  * the approach is always radial at the commanded point (the tool lies in the shoulder-pan plane);
  * near the object (go_flat): settle z at the standoff, then hold the COMMANDED z constant, correct XY only,
    and raise z only upward. No z-decreasing command near the object (live runs 7-8 succeeded this way).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

from hackathon.real.rig import Abort, ArmBackend, Rig, SafetyBox, fmt, log

FF_XY_CLAMP = (-8.0, 8.0)
FF_Z_CLAMP = (2.0, 14.0)


@dataclass
class Reacher:
    arm: ArmBackend
    rig: Rig
    yaw: float = 92.0
    ff: list[float] = field(default_factory=lambda: [0.0, 0.0, 8.0])
    box: SafetyBox | None = None                # None -> rig.limits
    sink: Callable[[str], None] | None = None
    last_cmd_z: float | None = None

    def command(self, cmd: Sequence[float], speed: float = 10.0, yaw: float | None = None,
                box: SafetyBox | None = None) -> list[float]:
        """One raw move-pose (safety box checked), radial approach. Returns the MEASURED position."""
        (box or self.box or self.rig.limits).check(cmd)
        ux, uy = self.rig.radial(cmd)
        return self.arm.move_pose(list(cmd), (ux, uy, 0.0), self.yaw if yaw is None else yaw, speed)

    def _move(self, cmd, speed, yaw, box):
        got = self.command(cmd, speed, yaw, box)
        if not self.arm.dry_run:   # dry run "achieves" the command exactly: learning ff from that would zero it
            desc = self.last_cmd_z is not None and cmd[2] < self.last_cmd_z - 0.5
            self.ff[0] = max(FF_XY_CLAMP[0], min(FF_XY_CLAMP[1], cmd[0] - got[0]))
            self.ff[1] = max(FF_XY_CLAMP[0], min(FF_XY_CLAMP[1], cmd[1] - got[1]))
            if desc:
                self.ff[2] = max(FF_Z_CLAMP[0], min(FF_Z_CLAMP[1], cmd[2] - got[2]))
        self.last_cmd_z = cmd[2]
        return got

    def go(self, target: Sequence[float], speed: float = 10.0, tol_xy: float = 1.5,
           tol_z: tuple[float, float] = (-0.6, 1.5), tries: int = 3, z_floor: float | None = None,
           yaw: float | None = None, lead: float = 3.0, box: SafetyBox | None = None) -> list[float]:
        """Iterate until the MEASURED pose is within tol of target. tol_z bounds (measured - target).

        Raises Abort if the measured z drops below z_floor. Returns the last measured pose (may be out of tol after
        `tries`; the caller's gates decide).
        """
        got: list[float] = []
        for i in range(tries):
            ld = lead if i == 0 else 0.0
            cmd = [target[0] + self.ff[0], target[1] + self.ff[1], target[2] + self.ff[2] + ld]
            got = self._move(cmd, speed, yaw, box)
            err = [t - g for t, g in zip(target, got)]
            log(f"     target {fmt(target)} err {fmt(err)} ff->{fmt(self.ff)}", self.sink)
            if z_floor is not None and got[2] < z_floor:
                raise Abort(f"measured z {got[2]:.1f} below floor {z_floor}")
            if self.arm.dry_run:
                break
            if math.hypot(err[0], err[1]) < tol_xy and tol_z[0] <= -err[2] <= tol_z[1]:
                break
        return got

    def go_flat(self, xy: Sequence[float], zcmd: float, z_floor: float, speed: float = 8.0, tries: int = 3,
                tol_xy: float = 1.5, box: SafetyBox | None = None) -> tuple[list[float], float]:
        """Near the object: commanded z is CONSTANT (sag settled at the standoff); only XY is corrected.

        If the measured z is below z_floor the commanded z is raised (UPWARD only). Never issues a z-decreasing
        command, so there is no press-down onto the object. Returns (measured, possibly raised zcmd).
        """
        got: list[float] = []
        for _ in range(tries):
            cmd = [xy[0] + self.ff[0], xy[1] + self.ff[1], zcmd]
            got = self.command(cmd, speed, box=box)
            self.last_cmd_z = zcmd
            if self.arm.dry_run:
                break
            self.ff[0] = max(FF_XY_CLAMP[0], min(FF_XY_CLAMP[1], cmd[0] - got[0]))
            self.ff[1] = max(FF_XY_CLAMP[0], min(FF_XY_CLAMP[1], cmd[1] - got[1]))
            log(f"     flat xy {fmt(xy)} zcmd {zcmd:.1f} measured {fmt(got)}", self.sink)
            if got[2] < z_floor:
                zcmd += min(4.0, z_floor - got[2] + 0.5)
                log(f"     z below floor -> raise zcmd to {zcmd:.1f}", self.sink)
                continue
            if math.hypot(xy[0] - got[0], xy[1] - got[1]) < tol_xy:
                break
        return got, zcmd


def reach_measured(reacher: Reacher, target_mm: Sequence[float], yaw: float | None = None, **kw) -> list[float]:
    """Functional entry point: move so the encoder-measured tool position hits target_mm (x, y, z in mm)."""
    return reacher.go(target_mm, yaw=yaw, **kw)
