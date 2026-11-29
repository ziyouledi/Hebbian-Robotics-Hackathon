"""A failed arm/gripper motion must end the skill there: no later command, is_error, step named.

The fake lease answers every command from a script, so a test can make one command end
`tripped` / `stopped` / `rejected` and then look at what the skill sent afterwards. The pour tilt,
which the skill itself ends with stop(), must keep counting as a normal pour.

What the fake does not model: the arm is always `holding` (no arm_busy right after a stop), no
result is ever `was_limited`, and what the station accepts after a trip is scripted per test.
The sim scripts cover the real station; these tests cover the skill's own control flow.
"""

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import pytest

from hebbian_rua import RobotToolCall
from hebbian_rua.client.contract.station_api import ArmMode
from hebbian_rua.client.station_types import ResultOutcome

import hackathon.skills as skills
from hackathon.skills import HackathonRobotTools

SELF_COLLISION = "Self-collision between shoulder_link and lower_arm_link"
COARSE, TRICKLE = 0.14, 0.04  # tilt speeds from the layout below; no other move uses them


def result(outcome: ResultOutcome, detail: str = "ok") -> SimpleNamespace:
    return SimpleNamespace(outcome=outcome, detail=detail, completed=outcome is ResultOutcome.COMPLETED)


class FakeRig:
    """Stands in for station + lease + one arm.

    `fail` decides how a non-tilt command ends: {index: outcome}, or a function
    (rig, command) -> outcome | None. `tilt` is "until_stopped" (the real pour: runs until the
    skill calls stop()) or the outcome a tilt ends with by itself.
    """

    def __init__(self, fail=None, *, tilt: str = "until_stopped"):
        self.fail = fail or {}
        self.tilt = tilt
        self.sent: list[tuple] = []  # (kind, opening | speed) of every motion command, in order
        self.targets: list[list[float] | None] = []  # joint target of each, None for the gripper
        self.stops = 0
        self.tilt_running = False
        self._stop = asyncio.Event()
        self.tilt_outcomes: list[ResultOutcome] = []

    def arm(self, _name):  # both lease.arm(name) and station.arm(name)
        return self

    def _answer(self, command: tuple, joints=None) -> SimpleNamespace:
        index = len(self.sent)
        outcome = self.fail(self, command) if callable(self.fail) else self.fail.get(index)
        self.sent.append(command)
        self.targets.append(joints)
        if outcome is None or outcome is ResultOutcome.COMPLETED:
            return result(ResultOutcome.COMPLETED)
        return result(outcome, SELF_COLLISION)

    async def set_gripper(self, opening, **_kw):
        return self._answer(("gripper", opening))

    async def move_to_joints(self, joints, *, max_joint_speed=None, **_kw):
        if max_joint_speed not in (COARSE, TRICKLE):
            return self._answer(("move", max_joint_speed), list(joints))
        self.sent.append(("tilt", max_joint_speed))
        self.targets.append(list(joints))
        if self.tilt != "until_stopped":
            self.tilt_outcomes.append(ResultOutcome(self.tilt))
            return result(ResultOutcome(self.tilt), SELF_COLLISION)
        self._stop.clear()
        self.tilt_running = True
        await self._stop.wait()
        self.tilt_running = False
        self.tilt_outcomes.append(ResultOutcome.STOPPED)
        return result(ResultOutcome.STOPPED, "Stopped")

    async def stop(self):
        self.stops += 1
        self._stop.set()

    async def state(self):
        return SimpleNamespace(mode=ArmMode.holding, measured_joints=[0.0, 0.0, 0.0, 0.0, 0.3])

    def after_first_tilt(self) -> list[tuple]:
        return self.sent[self.sent.index(("tilt", COARSE)) + 1 :]


@pytest.fixture
def layout(tmp_path):
    spec = {"x_mm": 300.0, "y_mm": -50.0, "z_mm": 100.0}
    path = tmp_path / "layout.json"
    path.write_text(
        json.dumps(
            {
                "pour_control": {"coarse_speed_rad_s": COARSE, "trickle_speed_rad_s": TRICKLE},
                "waypoints_mm": {"pitcher_handle_grasp": spec, "pour_ready_pose": spec},
            }
        )
    )
    return path


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(skills.asyncio, "sleep", lambda _seconds: real_sleep(0))


def make_tools(
    rig: FakeRig, layout, *, reading_provider=None, wrist_frame_provider=None
) -> tuple[HackathonRobotTools, list[int]]:
    # RobotTools.__init__ needs a native lease; the custom skills only read these attributes.
    tools = HackathonRobotTools.__new__(HackathonRobotTools)
    tools.station, tools.lease, tools.arm = rig, rig, "arm"
    tools.liquid_monitor, tools.layout_path = None, layout
    tools._reading_provider, tools._wrist_frame_provider = reading_provider, wrist_frame_provider
    planned_after: list[int] = []  # how many commands had been sent when each pose was planned

    async def plan(spec, *, z_offset_mm=0.0):  # "joints" that say which pose they were planned for
        planned_after.append(len(rig.sent))
        return [round(spec["x_mm"], 1), round(spec["y_mm"], 1), spec["z_mm"] + z_offset_mm, spec.get("jaw_yaw_deg", -90.0), -0.5]

    tools._resolve_pose_joints = plan  # type: ignore[method-assign]
    return tools, planned_after


def run(tools: HackathonRobotTools, name: str, **arguments):
    return asyncio.run(tools.execute([RobotToolCall(call_id="t", name=name, arguments=arguments)]))[0]


# ------------------------------------------------------------------------------- steep --

# (command, height of the pose it goes to in mm) for coffee, 2 dips, no wrist camera
STEEP = [
    (("gripper", 1.0), None),  # 0 open
    (("move", 1.3), "search"),  # 1 fixed search pose
    (("move", 1.3), 157.0),  # 2 high above the bag
    (("move", 1.0), 102.0),  # 3 approach
    (("move", 0.75), 102.0),  # 4 beside
    (("move", 0.55), 102.0),  # 5 onto the tab
    (("gripper", 0.0), None),  # 6 close
    (("move", 1.0), 157.0),  # 7 lift
    (("move", 1.1), 159.0),  # 8 above the cup
    (("move", 0.7), 94.0),  # 9 dip 1 down
    (("move", 0.8), 159.0),  # 10 dip 1 up
    (("move", 0.7), 94.0),  # 11 dip 2 down
    (("move", 0.8), 159.0),  # 12 dip 2 up
    (("move", 1.1), 115.0),  # 13 discard dish
    (("gripper", 1.0), None),  # 14 drop
    (("move", 1.3), "home"),  # 15 home
]
FIXED = {"search": [0.0, -0.55, 0.75, 0.0, -1.52], "home": [0.0, -0.55, 0.75, 0.0, 0.048]}


def test_steep_success_sends_the_same_waypoints_in_the_same_order(layout):
    rig = FakeRig()
    tools, _ = make_tools(rig, layout)
    out = run(tools, "steep_tea_bag", beverage="coffee", dips=2)
    assert not out.is_error and not out.interrupted
    assert out.text == "steep_tea_bag beverage=coffee dips=2 outcome=completed"
    assert rig.sent == [command for command, _ in STEEP]
    for target, (_, where) in zip(rig.targets, STEEP):
        if where in FIXED:
            assert target == FIXED[where]
        elif where is not None:
            assert target[2] == where
    assert rig.targets[5][:2] == [270.0, -185.0]  # the grasp is at the coffee slot itself
    assert len({tuple(rig.targets[i]) for i in (3, 4, 5)}) == 3  # approach, beside, tab are three poses


def test_stopped_short_still_counts_as_arrived(layout):
    rig = FakeRig({i: ResultOutcome.STOPPED_SHORT for i in (3, 5, 9)})
    tools, _ = make_tools(rig, layout)
    out = run(tools, "steep_tea_bag", beverage="coffee", dips=2)
    assert not out.is_error and len(rig.sent) == len(STEEP)


@pytest.mark.parametrize("outcome", [ResultOutcome.TRIPPED, ResultOutcome.STOPPED, ResultOutcome.REJECTED])
@pytest.mark.parametrize("failing", range(len(STEEP) - 1))  # the last move is reported by the skill itself
def test_steep_sends_nothing_after_a_failed_command(layout, failing, outcome):
    rig = FakeRig({failing: outcome})
    tools, planned_after = make_tools(rig, layout)
    out = run(tools, "steep_tea_bag", beverage="coffee", dips=2)  # returns, does not raise
    assert out.is_error and out.interrupted  # interrupted: the Gemini loop stops instead of retrying
    assert len(rig.sent) == failing + 1  # the failed command is the last one sent
    assert all(sent <= failing for sent in planned_after)  # and no later pose was planned
    assert outcome.value in out.text and SELF_COLLISION in out.text
    assert out.data["outcome"] == outcome.value and out.data["failed_step"] in out.text


def test_steep_error_names_the_step_that_failed(layout):
    rig = FakeRig({9: ResultOutcome.TRIPPED})  # first descent into the cup, bag in the gripper
    tools, _ = make_tools(rig, layout)
    out = run(tools, "steep_tea_bag", beverage="coffee", dips=2)
    assert out.data["failed_step"] == "dip 1/2: lower coffee bag into the cup"
    assert rig.sent[-1] == ("move", 0.7) and ("gripper", 1.0) not in rig.sent[7:]  # bag is not dropped


def test_tripped_wrist_camera_scan_stops_before_looking_or_planning(layout):
    """The real incident: the servo's scan move tripped and the skill kept planning poses."""
    frames = []
    rig = FakeRig({2: ResultOutcome.TRIPPED})  # open gripper, search pose, then the first scan
    tools, planned_after = make_tools(rig, layout, wrist_frame_provider=lambda: frames.append(1))
    out = run(tools, "steep_tea_bag", beverage="coffee", dips=2)
    assert out.is_error and out.data["failed_step"] == "wrist-camera scan 1/2 for the orange sticker"
    assert len(rig.sent) == 3 and not frames and planned_after == [2]


def test_pose_planning_failure_is_reported_instead_of_raised(layout):
    rig = FakeRig()
    tools, _ = make_tools(rig, layout)

    async def refuse(_spec, *, z_offset_mm=0.0):
        raise RuntimeError("Pose unreachable/refused")

    tools._resolve_pose_joints = refuse  # type: ignore[method-assign]
    out = run(tools, "steep_tea_bag", beverage="tea", dips=1)
    assert out.is_error and "Pose unreachable/refused" in out.text and len(rig.sent) == 2


# -------------------------------------------------------------------------------- pour --


class RisingFill:
    """Side-camera stand-in: the cup fills by 1% per reading while the scoop is tilting."""

    def __init__(self, rig: FakeRig):
        self.rig, self.fill = rig, 0.35

    def __call__(self):
        if self.rig.tilt_running:
            self.fill += 0.01
        return SimpleNamespace(filtered_ratio=self.fill, valid=True, consecutive_invalid=0, cup_sticker_cx=None)


PICK = [("gripper", 1.0), ("move", 1.3), ("move", 1.3), ("move", 1.0), ("move", 0.8), ("move", 1.2), ("move", 0.6), ("gripper", 0.0), ("move", 0.9)]
UPRIGHT = ("move", 2.0)  # upright_speed_rad_s default; only the recovery uses it
BACK_OFF = ("move", 1.2)  # after the first tilt, only the trickle back-off uses 1.2
RETURN = [("move", 1.1), ("move", 0.65), ("gripper", 1.0), ("move", 0.65), ("move", 0.9)]


def pour(rig: FakeRig, layout, **arguments):
    tools, planned_after = make_tools(rig, layout, reading_provider=RisingFill(rig))
    return run(tools, "pour_milk_until", target_fill_ratio=0.70, **arguments), planned_after


def test_pour_tilts_the_skill_stops_itself_are_not_failures(layout):
    rig = FakeRig()
    out, _ = pour(rig, layout)
    assert not out.is_error and not out.interrupted, out.text
    assert out.data["stop_reason"] == "target_reached" and out.data["used_trickle_stage"]
    assert rig.tilt_outcomes == [ResultOutcome.STOPPED, ResultOutcome.STOPPED] and rig.stops == 2
    assert rig.sent == [*PICK, ("move", 1.2), ("tilt", COARSE), BACK_OFF, ("tilt", TRICKLE), UPRIGHT, *RETURN]
    assert "aborted" not in out.text


def test_pour_tilt_that_trips_and_leaves_the_arm_refusing_everything(layout):
    after_pick = len(PICK) + 1
    rig = FakeRig(lambda rig, _command: ResultOutcome.REJECTED if len(rig.sent) > after_pick else None, tilt="tripped")
    out, _ = pour(rig, layout)
    assert out.is_error and out.interrupted and "tilt tripped" in out.text and SELF_COLLISION in out.text
    assert "max_tilt_reached" not in out.text and "scoop NOT returned" in out.text
    assert rig.after_first_tilt() == [UPRIGHT] * 5  # the existing upright retries, then nothing
    assert out.data["upright_recovered"] is False


@pytest.mark.parametrize("ended", ["stopped", "tripped", "timed_out", "faulted"])
def test_pour_tilt_cut_short_is_uprighted_and_then_nothing_more_is_sent(layout, ended):
    """`stopped` here is someone else's stop (e.g. the HUD emergency stop): the skill never called
    stop(). Uprighting the scoop so it stops pouring is the one motion still sent."""
    rig = FakeRig(tilt=ended)
    out, _ = pour(rig, layout)
    assert out.is_error and out.interrupted and f"tilt {ended}" in out.text
    assert out.data["upright_recovered"] is True and rig.stops == 0
    assert rig.after_first_tilt() == [UPRIGHT]  # no trickle tilt, no return to the slot, gripper stays closed
    assert "scoop NOT returned to its slot (still in the gripper)" in out.text


def test_pour_tilt_that_was_refused_is_an_error_but_the_scoop_goes_back(layout):
    rig = FakeRig(tilt="rejected")  # the arm never moved, so the return path still starts where planned
    out, _ = pour(rig, layout)
    assert out.is_error and not out.interrupted and out.data["stop_reason"].startswith("tilt_rejected(")
    assert rig.after_first_tilt() == [UPRIGHT, *RETURN] and "aborted" not in out.text


def test_pour_back_off_that_was_refused_goes_on_to_trickle_as_before(layout):
    rig = FakeRig(lambda rig, command: ResultOutcome.REJECTED if command == BACK_OFF and ("tilt", COARSE) in rig.sent else None)
    out, _ = pour(rig, layout)
    assert not out.is_error and out.data["stop_reason"] == "target_reached"
    assert rig.after_first_tilt() == [BACK_OFF, ("tilt", TRICKLE), UPRIGHT, *RETURN]


@pytest.mark.parametrize("ended", [ResultOutcome.TRIPPED, ResultOutcome.STOPPED])
def test_pour_back_off_cut_short_never_starts_the_trickle_tilt(layout, ended):
    rig = FakeRig(lambda rig, command: ended if command == BACK_OFF and ("tilt", COARSE) in rig.sent else None)
    out, _ = pour(rig, layout)
    assert out.is_error and out.interrupted and f"back-off {ended.value}" in out.text
    assert rig.after_first_tilt() == [BACK_OFF, UPRIGHT]


def test_pour_already_holding_failure_does_not_talk_about_the_slot(layout):
    rig = FakeRig(tilt="tripped")
    out, _ = pour(rig, layout, already_holding_pitcher=True)
    assert out.is_error and "no further motion sent" in out.text and "slot" not in out.text
    assert rig.sent == [("move", 1.2), ("tilt", COARSE), UPRIGHT]


def test_pour_pick_failure_never_starts_the_tilt(layout):
    rig = FakeRig({4: ResultOutcome.TRIPPED})
    out, planned_after = pour(rig, layout)
    assert out.is_error and out.interrupted and out.data == {
        "failed_step": "straddle scoop handle",
        "outcome": "tripped",
        "detail": SELF_COLLISION,
    }
    assert rig.sent == PICK[:5] and all(sent <= 4 for sent in planned_after)


def test_pour_return_failure_stops_before_releasing_the_scoop(layout):
    rig = FakeRig(lambda _rig, command: ResultOutcome.TRIPPED if command == RETURN[0] else None)
    out, _ = pour(rig, layout)
    assert out.is_error and out.data["failed_step"] == "carry scoop back above its slot"
    assert rig.sent[-1] == RETURN[0] and rig.sent.count(("gripper", 1.0)) == 1  # only the opening before the pick


# -------------------------------------------------------------------------- pick/place --


@pytest.mark.parametrize("state,is_error", [("completed", False), ("stopped", True)])
def test_pick_at_reports_a_stopped_sequence_as_an_error(layout, state, is_error):
    rig = FakeRig()

    async def run_action_sequence(_steps):
        phase = SimpleNamespace(state=state)
        return SimpleNamespace(phase=phase, model_dump=lambda mode: {"phase": state})

    rig.run_action_sequence = run_action_sequence  # type: ignore[attr-defined]
    tools, _ = make_tools(rig, layout)
    out = run(tools, "pick_at", x_mm=250.0, y_mm=0.0, z_mm=40.0)
    assert out.is_error is is_error


# --------------------------------------------------------------------------------- HUD --


def test_emergency_stop_halts_the_running_order_before_its_next_step_and_pauses_the_queue():
    import asyncio

    import hackathon.hud_server as hud
    from hackathon.orders import OrderQueue

    app = hud.BaristaHUDApp(SimpleNamespace(latest=None), station_url=None, model="m", default_direct=True)
    app.orders = OrderQueue(lambda order: "ok")
    ran = []

    class FakeTools:
        def __init__(self, *a, **k):
            pass

        async def execute(self, calls):
            ran.append(calls[0].name)
            app.halted = True  # operator hits STOP while the first step runs
            return [SimpleNamespace(text=f"{calls[0].name} ran", is_error=False)]

    class FakeArm:
        async def state(self):
            return SimpleNamespace(mode=hud.ArmMode.holding)

    class FakeLease:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *a):
            return False

    class FakeStation:
        def __init__(self, *_a):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def connect(self):
            pass

        async def resolve_arm_name(self, _):
            return "arm"

        def arm(self, _):
            return FakeArm()

        def holding_lease(self, *a, **k):
            return FakeLease()

    hud.StationClient, orig_sc = FakeStation, hud.StationClient
    hud.HackathonRobotTools, orig_t = FakeTools, hud.HackathonRobotTools
    try:
        steps = [{"tool": "steep_tea_bag", "args": {}}, {"tool": "pour_milk_until", "args": {"target_fill_ratio": 0.7}}]
        text, err = asyncio.run(app._run_steps(steps, label="o"))
    finally:
        hud.StationClient, hud.HackathonRobotTools = orig_sc, orig_t
    assert err and ran == ["steep_tea_bag"] and "emergency stop" in text  # milk never poured

    app.emergency_stop_local()
    assert app.halted and app.orders.snapshot()["paused"] == "emergency stop"
    assert app.trigger_order("make tea", None) is False  # HUD commands refused while halted
    app.resume()
    assert not app.halted and app.orders.snapshot()["paused"] is None
