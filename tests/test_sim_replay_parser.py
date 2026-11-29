"""Log parser for scripts/sim_replay_real.py (no MuJoCo needed)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "sim_replay_real", Path(__file__).resolve().parent.parent / "scripts" / "sim_replay_real.py"
)
srr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(srr)

LOG = """\
17:37:16 start [201.6, 2.3, 215.7]; bag_grasp [328.3, 141.8, 49.6] opening(taught) 0.0798
17:37:17 $ hebbian-rua preview-pose arm --position-mm 328.3,141.8,49.6 --approach 0.3894,0.1907,-0.9012 --jaw-yaw-degrees 129.52
17:37:17   preview axis0 [328.3, 141.8, 49.6]: err 0.5 mm 0.0 deg joints [-26.0, 32.2, -31.4, 63.6, -76.2] -> OK
17:37:18 $ hebbian-rua gripper arm 0.6 --expected-revision arm=0
17:37:18   -> gripper 0.6: completed {'kind': 'reached', 'measured_angle_degrees': 61.4}
17:37:18 $ hebbian-rua move-pose arm --position-mm 299.1,127.5,135.0 --approach 0.5773,0.2827,-0.7660 --jaw-yaw-degrees 129.52 --speed-degrees-per-second 20 --expected-revision arm=0
17:37:23   -> in0 completed measured [294.7, 124.4, 125.1]
17:37:33 $ hebbian-rua move-pose arm --position-mm 328.3,141.8,52.3 --approach 0.3894,0.1907,-0.9012 --jaw-yaw-degrees 129.52 --speed-degrees-per-second 4 --expected-revision arm=0
17:37:37   -> down0 completed measured [325.4, 139.8, 47.5]
17:37:37 $ hebbian-rua gripper arm 0 --expected-revision arm=0
17:37:40   -> gripper 0.0: completed {'kind': 'stopped_short', 'measured_angle_degrees': -1.5, 'target_angle_degrees': -12.1}
17:40:37 $ hebbian-rua move-pose arm --position-mm 319.6,-138.6,220.8 --approach 0.8793,-0.4341,-0.1961 --jaw-yaw-degrees 111.90 --speed-degrees-per-second 12 --expected-revision arm=0
17:40:55 $ hebbian-rua state
17:40:56 $ hebbian-rua move-joints arm --joints-degrees -1.10,-85.10,67.20,16.20,29.50 --speed-degrees-per-second 12 --expected-revision arm=0
17:40:59   -> roll +30 joints completed
"""


def test_parse_log_commands_results_and_previews():
    p = srr.parse_log(LOG)
    assert p["start_mm"] == [201.6, 2.3, 215.7]
    assert len(p["previews"]) == 1
    pv = p["previews"][0]
    assert pv["target_mm"] == [328.3, 141.8, 49.6] and pv["joints_deg"][1] == 32.2 and pv["yaw_deg"] == 129.52

    c = p["commands"]
    assert [x["kind"] for x in c] == ["gripper", "move-pose", "move-pose", "gripper", "move-pose", "move-joints"]
    assert c[0]["value"] == 0.6 and c[0]["gripper_kind"] == "reached"
    assert c[1]["label"] == "in0" and c[1]["speed_dps"] == 20.0
    assert c[1]["target_mm"] == [299.1, 127.5, 135.0] and c[1]["real_mm"] == [294.7, 124.4, 125.1]
    assert c[1]["t_res"] - c[1]["t_cmd"] == 5
    assert c[3]["gripper_kind"] == "stopped_short" and c[3]["status"] == "completed"
    assert c[4]["status"] == "no_result" and c[4]["real_mm"] is None  # move with no result line
    assert c[5]["joints_deg"] == [-1.1, -85.1, 67.2, 16.2, 29.5] and c[5]["real_mm"] is None
    assert [x["idx"] for x in c] == list(range(6))


def test_assign_phases():
    c = srr.parse_log(LOG)["commands"]
    srr.assign_phases(c)
    assert [x["phase"] for x in c] == ["transfer", "transfer", "grasp", "grasp", "carry", "pour"]
