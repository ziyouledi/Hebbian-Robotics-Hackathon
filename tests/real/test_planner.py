"""Gemini planner: parse/validate with fake Gemini replies (no network)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from hackathon.real.planner import PlanError, build_prompt, load_catalogue, parse_plan, plan, set_args


@pytest.fixture(scope="module")
def cat():
    return load_catalogue()


def test_catalogue_has_tasks(cat):
    assert {"bag_into_cup", "pour_black_cup", "cup_to_macbook"} <= set(cat)
    assert "pour_z" in cat["pour_black_cup"].params


def test_coffee_plan_ok(cat):
    txt = json.dumps({"plan": [{"task": "bag_into_cup", "args": {}, "reason": "bag first"},
                               {"task": "pour_black_cup", "args": {"pour_z": 150}, "reason": "hot water"}],
                      "summary": "One kopi coming up!"})
    p = parse_plan("```json\n" + txt + "\n```", cat)
    assert [s.task for s in p.steps] == ["bag_into_cup", "pour_black_cup"]
    assert p.summary == "One kopi coming up!"
    assert set_args(p.steps[1]) == ["pour_z=150"]


def test_unknown_task_rejected(cat):
    with pytest.raises(PlanError, match="unknown task"):
        parse_plan(json.dumps({"plan": [{"task": "brew_espresso"}], "summary": "x"}), cat)


def test_unknown_arg_rejected(cat):
    with pytest.raises(PlanError, match="unknown args"):
        parse_plan(json.dumps({"plan": [{"task": "bag_into_cup", "args": {"speed": 9}}]}), cat)


def test_bad_shapes_rejected(cat):
    for bad in ["not json", json.dumps({"plan": "bag_into_cup"}), json.dumps({"plan": [{"args": {}}]}),
                json.dumps({"plan": [{"task": "bag_into_cup", "args": [1]}]}),
                json.dumps({"plan": [{"task": "bag_into_cup"}] * 7})]:
        with pytest.raises(PlanError):
            parse_plan(bad, cat)


def test_empty_plan_allowed(cat):
    p = parse_plan(json.dumps({"plan": [], "summary": "Sorry, cannot do that lah."}), cat)
    assert p.steps == [] and "Sorry" in p.summary


def test_prompt_contains_catalogue_and_recipe(cat):
    s = build_prompt("make me a coffee", cat, with_frame=False)
    for name in cat:
        assert f'"{name}"' in s
    assert "hot water" in s and "make me a coffee" in s


def test_plan_with_fake_client(cat):
    calls = {}

    class Models:
        def generate_content(self, model, contents, config):
            calls["model"], calls["n"] = model, len(contents)
            return SimpleNamespace(text=json.dumps({"plan": [{"task": "pour_black_cup", "reason": "pour"}],
                                                    "summary": "Pouring!"}))

    p = plan("pour the black cup into the clear cup", cat, None, model="fake-model",
             client=SimpleNamespace(models=Models()))
    assert [s.task for s in p.steps] == ["pour_black_cup"] and calls == {"model": "fake-model", "n": 1}
    assert p.model == "fake-model" and not p.used_frame


def test_plan_fake_client_unknown_task(cat):
    class Models:
        def generate_content(self, **kw):
            return SimpleNamespace(text='{"plan": [{"task": "make_latte"}], "summary": ""}')

    with pytest.raises(PlanError):
        plan("latte", cat, None, model="m", client=SimpleNamespace(models=Models()))


def _order(name="Kopi C", heard=None):
    from hackathon.menu import MenuItem
    from hackathon.orders import Order

    item = MenuItem(id="kopi_c", name=name, description="Coffee with milk", target_fill_ratio=0.7,
                    aliases=(), base="coffee", milk="normal", steps=({"tool": "steep_tea_bag", "args": {}},))
    return Order(id=7, item=item, source="voice", heard=heard)


def _fake_planner(tasks):
    from hackathon.real.planner import Plan, PlanStep

    def f(instr, cat, frame, model=None):
        f.instr = instr
        return Plan([PlanStep(t) for t in tasks], "Kopi coming!", model="fake")
    return f


def test_order_executor_runs_tasks_in_order():
    from hackathon.real.planner import make_order_executor

    cmds = []
    fp = _fake_planner(["bag_into_cup", "pour_black_cup"])
    ex = make_order_executor("offline", planner=fp, runner=lambda c: cmds.append(c) or 0, log=lambda m: None)
    out = ex(_order(heard="one kopi c"))
    assert [c[2] for c in cmds] == ["bag_into_cup", "pour_black_cup"] and all("--offline" in c for c in cmds)
    assert "Kopi C" in fp.instr and "one kopi c" in fp.instr and "[offline]" in out


def test_order_executor_stops_on_failure():
    from hackathon.real.planner import make_order_executor

    cmds = []
    ex = make_order_executor("dry-run", planner=_fake_planner(["bag_into_cup", "pour_black_cup"]),
                             runner=lambda c: cmds.append(c) or 2, log=lambda m: None)
    with pytest.raises(RuntimeError, match="bag_into_cup FAILED"):
        ex(_order())
    assert len(cmds) == 1 and "--dry-run" in cmds[0]


def test_order_executor_empty_plan_no_arm():
    from hackathon.real.planner import make_order_executor

    ex = make_order_executor("live", planner=_fake_planner([]), runner=lambda c: pytest.fail("ran"), log=lambda m: None)
    assert "no arm tasks" in ex(_order("Teh O"))


def test_prompt_has_only_kopi_rule(cat):
    s = build_prompt("make me a teh c", cat, with_frame=False)
    assert "EMPTY plan" in s and "only kopi today" in s
