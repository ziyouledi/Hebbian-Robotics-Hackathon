"""Reacher on a fake NON-dry arm with sag: go_flat never lowers commanded z; ff learning rules."""
from __future__ import annotations

import pytest

from conftest import FakeArm
from hackathon.real.grasp import GraspProfile
from hackathon.real.motion import Reacher
from hackathon.real.rig import Abort


def _cmds(arm):
    return [c[1] for c in arm.calls if c[0] == "move_pose"]


def test_go_flat_raises_z_only_and_learns_xy_only(rig):
    arm = FakeArm(dry_run=False, sag=(0.5, -0.4, 9.0))     # measured z 9 mm below commanded
    R = Reacher(arm, rig, ff=[0.0, 0.0, 6.0])
    got, zc = R.go_flat([330.0, 30.0], 109.0, z_floor=101.0, tries=3, tol_xy=1.0)
    zs = [c[2] for c in _cmds(arm)]
    assert zs[0] == 109.0 and zc > 109.0
    assert all(b >= a for a, b in zip(zs, zs[1:]))         # never a z-decreasing command
    assert R.ff[2] == 6.0                                  # z ff untouched
    assert R.ff[:2] == pytest.approx([0.5, -0.4])          # xy ff learned
    assert got[2] >= 101.0 - 1e-9 or len(zs) == 3


def test_go_flat_holds_z_when_above_floor(rig):
    arm = FakeArm(dry_run=False, sag=(0.0, 0.0, 2.0))
    R = Reacher(arm, rig)
    got, zc = R.go_flat([330.0, 30.0], 111.0, z_floor=101.0)
    assert zc == 111.0 and {c[2] for c in _cmds(arm)} == {111.0}


def test_go_learns_ff_z_only_on_descent(rig):
    arm = FakeArm(dry_run=False, sag=(0.0, 0.0, 6.0))
    R = Reacher(arm, rig, ff=[0.0, 0.0, 8.0])
    R.go([300.0, 20.0, 120.0], tries=1)        # first move: no previous z, not "descending"
    assert R.ff[2] == 8.0
    R.go([300.0, 20.0, 110.0], tries=1)        # descending: ff_z = cmd - measured = 6
    assert R.ff[2] == pytest.approx(6.0)
    R.go([300.0, 20.0, 125.0], tries=1, lead=0.0)   # ascending: unchanged
    assert R.ff[2] == pytest.approx(6.0)


def test_go_first_try_finishes_downward_with_lead(rig):
    arm = FakeArm(dry_run=False, sag=(0.0, 0.0, 8.0))
    R = Reacher(arm, rig, ff=[0.0, 0.0, 8.0])
    R.go([300.0, 20.0, 110.0], tries=1, lead=3.0)
    assert _cmds(arm)[0][2] == pytest.approx(121.0)


def test_go_z_floor_and_box(rig):
    arm = FakeArm(dry_run=False, sag=(0.0, 0.0, 12.0))
    R = Reacher(arm, rig, ff=[0.0, 0.0, 2.0])
    with pytest.raises(Abort, match="below floor"):
        R.go([300.0, 20.0, 100.0], z_floor=97.0, tries=1, lead=0.0)
    with pytest.raises(Abort, match="outside safety box"):
        R.command([400.0, 20.0, 110.0])
    assert len(_cmds(arm)) == 1


def test_dry_run_does_not_learn_ff(rig):
    arm = FakeArm(dry_run=True)
    R = Reacher(arm, rig, ff=[1.0, -1.0, 8.0])
    R.go([300.0, 20.0, 120.0])
    R.go([300.0, 20.0, 110.0])
    assert R.ff == [1.0, -1.0, 8.0]


def test_profile_defaults():
    p = GraspProfile()
    assert p.marker_gate_mm == 8.0 and p.target_x_max == 384.0 and p.expected_xy is None
