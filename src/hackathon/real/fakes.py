"""Offline fakes for skills/tasks (run_task.py --offline and tests): no hardware, no subprocess, no network."""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from hackathon.real.overview import OverviewGeometry
from hackathon.real.rig import Rig


class FakeArm:
    """ArmBackend + preview_pose. dry_run=True: 'achieves' commanded poses minus `sag`. Records calls."""

    def __init__(self, start=(300.0, 20.0, 120.0), opening=0.5, dry_run=True, sag=(0.0, 0.0, 0.0),
                 unreachable: Callable[[Sequence[float]], bool] | None = None):
        self.dry_run, self.sag, self.unreachable = dry_run, tuple(sag), unreachable
        self.pose, self.opening = list(start), opening
        self.calls: list[tuple] = []
        self.held_opening = 0.032

    def state(self) -> dict:
        self.calls.append(("state",))
        return {"mode": "holding", "interlocks": [], "gripper_opening": self.opening,
                "tool": {"position_mm": list(self.pose), "orientation": {"jaw_yaw_degrees": 92.0}}}

    def raw_state(self) -> dict:
        self.calls.append(("raw_state",))
        return {"mode": "holding", "fault": None, "interlocks": [], "measured_joint_efforts": [1.0] * 6}

    def move_pose(self, pos_mm, approach, yaw_deg, speed_dps):
        self.calls.append(("move_pose", list(pos_mm), tuple(approach), yaw_deg, speed_dps))
        self.pose = [c - s for c, s in zip(pos_mm, self.sag)]
        return list(self.pose)

    def move_joints(self, joints_deg, speed_dps=10.0):
        self.calls.append(("move_joints", list(joints_deg)))
        return {"outcome": "dry_run"}

    def gripper(self, opening):
        self.calls.append(("gripper", opening))
        if opening <= 0.0:   # pretend the jaws stopped on the object
            self.opening = self.held_opening
            return {"kind": "stopped_short", "opening": self.opening}
        self.opening = opening
        return {"kind": "reached", "opening": opening}

    def snapshot(self, camera, out):
        self.calls.append(("snapshot", camera, str(out)))
        return None

    def check_health(self, tag):
        self.calls.append(("check_health", tag))
        return self.raw_state()

    def preview_pose(self, pos_mm, approach, yaw_deg):
        self.calls.append(("preview_pose", list(pos_mm)))
        bad = bool(self.unreachable and self.unreachable(pos_mm))
        return {"outcome": {"pose": {"position_error_mm": 25.0 if bad else 0.0}}}


class FakeScene:
    """Synthetic overview frames: grey table, green handle strip at `feature_px`, black cup body `body_mm` beyond the
    strip along `handle_dir_deg` from radial (0 = handle points at the arm), orange marker at the arm's tool px."""

    def __init__(self, rig: Rig, geo: OverviewGeometry, feature_px=None, arm: FakeArm | None = None,
                 handle_off_radial_deg: float = 0.0, body_mm: float = 40.0, parallax_h: float = 15.0,
                 size=(720, 1280)):
        self.rig, self.geo, self.arm, self.size = rig, geo, arm, size
        self.feature_px = list(feature_px) if feature_px is not None else None
        self.body_px = None
        if self.feature_px is not None:
            z = geo.z_ref - parallax_h
            fxy = geo.xy(self.feature_px, z=z)
            ux, uy = rig.radial(fxy)
            a = math.radians(handle_off_radial_deg)
            dx, dy = ux * math.cos(a) - uy * math.sin(a), ux * math.sin(a) + uy * math.cos(a)
            self.body_px = geo.px([fxy[0] + body_mm * dx, fxy[1] + body_mm * dy], z)

    def frame(self) -> np.ndarray:
        import cv2

        im = np.full((*self.size, 3), 150, np.uint8)
        if self.body_px is not None:
            cv2.circle(im, (int(self.body_px[0]), int(self.body_px[1])), 30, (25, 25, 25), -1)
        if self.feature_px is not None:
            cv2.circle(im, (int(round(self.feature_px[0])), int(round(self.feature_px[1]))), 9, (0, 200, 0), -1)
        if self.arm is not None:
            mu, mv = self.geo.px(self.arm.pose[:2], self.arm.pose[2])
            if 0 <= mu < self.size[1] and 0 <= mv < self.size[0]:
                cv2.circle(im, (int(round(mu)), int(round(mv))), 6, (0, 128, 255), -1)
        return im

    def frames(self, n=3, settle=1.0, timeout=6.0):
        return [self.frame() for _ in range(n)]

    def close(self):
        pass


def fake_point_fn(points: dict[str, list[float]]) -> Callable[[Any, Sequence[str]], dict]:
    """Pointing stub: always returns these pixel points."""
    return lambda im, labels: {k: v for k, v in points.items() if k in labels}
