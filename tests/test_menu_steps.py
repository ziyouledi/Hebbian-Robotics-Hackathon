import asyncio
from types import SimpleNamespace

from hackathon.menu import load_menu
from hackathon.skills import PourMilkUntilArgs, SteepTeaBagArgs

MENU = load_menu()
ARGS = {"steep_tea_bag": SteepTeaBagArgs, "pour_milk_until": PourMilkUntilArgs}


def test_every_menu_step_is_a_valid_robot_tool_call():
    for item in MENU.items:
        assert item.steps, item.id
        for step in item.steps:
            ARGS[step["tool"]].model_validate(step["args"])  # raises on a typo or out-of-range ratio


def test_every_drink_starts_with_water_and_steeps_its_own_bag_first():
    for item in MENU.items:
        first = item.steps[0]
        assert item.cup == "water" and first["tool"] == "steep_tea_bag", item.id
        assert first["args"].get("beverage", "tea") == item.base, item.id
        milk = [s for s in item.steps if s["tool"] == "pour_milk_until"]
        assert bool(milk) == (" C" in item.name), item.name  # O = no milk, C = milk


def test_hud_runs_steps_in_order_and_stops_at_first_failure(monkeypatch):
    import hackathon.hud_server as hud

    ran = []

    class FakeTools:
        def __init__(self, *a, **k):
            pass

        async def execute(self, calls):
            call = calls[0]
            ran.append(call.name)
            failed = call.arguments.get("beverage") == "coffee"
            return [SimpleNamespace(text=f"{call.name} ran", is_error=failed)]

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

    monkeypatch.setattr(hud, "StationClient", FakeStation)
    monkeypatch.setattr(hud, "HackathonRobotTools", FakeTools)
    app = hud.BaristaHUDApp.__new__(hud.BaristaHUDApp)
    import threading

    app.station_url, app.monitor, app.layout_path = None, SimpleNamespace(latest=None), None
    app._lock = threading.Lock()
    app.halted = False

    text, err = asyncio.run(app._run_steps(list(MENU.get("teh_c").steps), label="t"))
    assert not err and ran == ["steep_tea_bag", "pour_milk_until"]
    ran.clear()
    text, err = asyncio.run(app._run_steps(list(MENU.get("kopi_c").steps), label="k"))
    assert err and ran == ["steep_tea_bag"] and "step 1/2" in text  # milk is not poured after the coffee steep failed
