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


def test_tea_starts_with_water_and_steeps_coffee_starts_empty_and_pours_coffee_first():
    for item in MENU.items:
        first = item.steps[0]
        if item.base == "tea":
            assert item.cup == "water" and first["tool"] == "steep_tea_bag"
        else:
            assert item.cup == "empty" and first["args"].get("pitcher") == "coffee"
        milk = [s for s in item.steps if s["tool"] == "pour_milk_until" and s["args"].get("pitcher", "milk") == "milk"]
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
            failed = call.arguments.get("pitcher") == "coffee"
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

        async def resolve_arm_name(self, _):
            return "arm"

        def arm(self, _):
            return FakeArm()

        def holding_lease(self, *a, **k):
            return FakeLease()

    monkeypatch.setattr(hud, "StationClient", FakeStation)
    monkeypatch.setattr(hud, "HackathonRobotTools", FakeTools)
    app = hud.BaristaHUDApp.__new__(hud.BaristaHUDApp)
    app.station_url, app.monitor, app.layout_path = None, None, None

    text, err = asyncio.run(app._run_steps(list(MENU.get("teh_c").steps), label="t"))
    assert not err and ran == ["steep_tea_bag", "pour_milk_until"]
    ran.clear()
    text, err = asyncio.run(app._run_steps(list(MENU.get("kopi_c").steps), label="k"))
    assert err and ran == ["pour_milk_until"] and "step 1/2" in text  # milk is not poured after the coffee pour failed
