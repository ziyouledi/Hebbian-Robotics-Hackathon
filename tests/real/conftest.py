"""Fakes for the real-arm library tests: no hardware, no subprocess, no network.

The rig is built from literal values (configs/rig.json may be edited live by another session); only the
homography file is read from motions/ovcal.
"""
from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np
import pytest

from hackathon.real.overview import OverviewGeometry
from hackathon.real.rig import ROOT, Rig

HOMOGRAPHY = ROOT / "motions/ovcal/homography_z105_yaw92_orange.json"
# Reference run of scripts/grasp_handle_ov.py (iter/7, SUCCESS): green strip pixel
STRIP_PX = [575.3224472922695, 477.69913330581926]

RIG_DICT: dict[str, Any] = {
    "_doc": "test rig",
    "room": "test-room",
    "overview_participant": "overview-test",
    "homography": str(HOMOGRAPHY),
    "homography_z_ref": 101.0,
    "overview_roi": [450, 950, 300, 660],
    "parallax_kz_px_per_mm": [-0.3, -0.8],
    "pan_axis_mm": [38.8, 0.0],
    "limits_mm": {"x": [240.0, 388.0], "y": [-40.0, 90.0], "z": [88.0, 160.0]},
    "effort_warn": 20.0,
    "some_future_key": 1,
}


@pytest.fixture
def rig() -> Rig:
    return Rig.from_dict(dict(RIG_DICT))


@pytest.fixture
def geo(rig) -> OverviewGeometry:
    return OverviewGeometry.from_rig(rig)


class FakeArm:
    """ArmBackend fake (dry_run=True by default). Records every call; 'achieves' commanded poses exactly."""

    def __init__(self, start=(300.0, 20.0, 120.0), opening=0.5, dry_run=True, sag=(0.0, 0.0, 0.0)):
        self.dry_run = dry_run
        self.sag = sag            # measured = commanded - sag (only meaningful with dry_run=False)
        self.pose = list(start)
        self.opening = opening
        self.calls: list[tuple] = []

    @property
    def motion_calls(self) -> list[tuple]:
        return [c for c in self.calls if c[0] in ("move_pose", "move_joints", "gripper")]

    def state(self) -> dict:
        self.calls.append(("state",))
        return {"tool": {"position_mm": list(self.pose), "orientation": {"jaw_yaw_degrees": 92.0}},
                "gripper_opening": self.opening}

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
        self.opening = opening
        return {"kind": "dry_run", "opening": opening}

    def snapshot(self, camera, out):
        self.calls.append(("snapshot", camera, str(out)))
        return None

    def check_health(self, tag):
        self.calls.append(("check_health", tag))
        return self.raw_state()


GREEN_BGR = (0, 200, 0)       # hue 60: inside target_hsv [40..86]
ORANGE_BGR = (0, 128, 255)    # hue ~15: inside marker_hsv [5..30]


class FakeOverview:
    """FrameSource fake: synthetic 1280x720 BGR frames with a green feature blob and the orange marker drawn at the
    marker pixel predicted by the geometry for the arm's current pose."""

    def __init__(self, geo: OverviewGeometry, feature_px, arm: FakeArm | None = None, size=(720, 1280)):
        self.geo, self.feature_px, self.arm, self.size = geo, list(feature_px), arm, size
        self.closed = False
        self.n_frames = 0

    def frame(self) -> np.ndarray:
        im = np.full((*self.size, 3), 40, np.uint8)
        u, v = self.feature_px
        cv2.circle(im, (int(round(u)), int(round(v))), 9, GREEN_BGR, -1)
        if self.arm is not None:
            mu, mv = self.geo.px(self.arm.pose[:2], self.arm.pose[2])
            if 0 <= mu < self.size[1] and 0 <= mv < self.size[0]:
                cv2.circle(im, (int(round(mu)), int(round(mv))), 6, ORANGE_BGR, -1)
        return im

    def frames(self, n=3, settle=1.0, timeout=6.0):
        self.n_frames += n
        return [self.frame() for _ in range(n)]

    def close(self):
        self.closed = True


@pytest.fixture
def no_sleep(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda s: None)
