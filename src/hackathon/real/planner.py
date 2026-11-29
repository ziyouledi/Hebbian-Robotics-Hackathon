"""Gemini as the brain: natural-language instruction (+ one overview frame) -> ordered plan of catalogue tasks.

    from hackathon.real.planner import load_catalogue, plan
    cat = load_catalogue()                       # tasks/*.json -> {name: TaskInfo}
    p = plan("make me a coffee", cat, frame_bgr) # Plan(steps=[PlanStep(task, args, reason)], summary, ...)

The plan is validated against the catalogue: an unknown task, or an arg that is not one of the task's params,
raises PlanError (nothing is executed). Execution is done by scripts/gemini_plan.py via scripts/run_task.py.
Model: $GEMINI_PLAN_MODEL, else gemini-3.8-flash; thinking off; JSON output. Key from $GEMINI_API_KEY.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from hackathon.real.rig import ROOT

DEFAULT_MODEL = "gemini-3.8-flash"
MAX_STEPS = 6

# Preconditions / effects per task (human-written; tasks/*.json have no such field). Unknown tasks get a generic one.
TASK_NOTES: dict[str, dict[str, str]] = {
    "bag_into_cup": {"pre": "coffee drip bag hangs on the white rack; clear cup on the pink plate; gripper empty",
                     "effect": "coffee bag is in the clear cup; arm back at the ready pose"},
    "pour_black_cup": {"pre": "black cup (with hot water) stands with its green-strip handle visible; clear cup "
                              "on the pink plate; gripper empty",
                       "effect": "black cup contents poured into the clear cup; black cup put back where it was"},
    "cup_to_macbook": {"pre": "black cup stands with its green-strip handle visible; MacBook box top is free; "
                              "gripper empty",
                       "effect": "black cup sits on top of the MacBook box"},
}

SCENE_OBJECTS: dict[str, str] = {
    "clear_cup": "clear transparent plastic cup standing on the pink plate (the 'coffee cup' the customer gets)",
    "black_cup": "black cup with a green strip on its handle; holds the hot water (the 'kettle')",
    "coffee_bag": "coffee drip bag hanging on the white rack",
    "white_rack": "white rack holding the coffee bag",
    "pink_plate": "pink plate under the clear cup",
    "macbook_box": "white MacBook box (a raised platform)",
}

RECIPE = """Coffee recipe ("make me a coffee", "one kopi", "coffee please", ...):
  1. bag_into_cup   - put the coffee drip bag into the clear cup
  2. pour_black_cup - pour the black cup into the clear cup = adding hot water over the bag; the task itself
                      returns the black cup to where it was
Partial requests map to single tasks: "put the coffee bag in the cup" -> [bag_into_cup];
"pour the black cup into the clear cup" / "add hot water" -> [pour_black_cup];
"put the black cup on the MacBook" -> [cup_to_macbook]. Never repeat a task unless explicitly asked.
There is NO milk, tea bag or sugar task. Any coffee/kopi drink (Kopi O, Kopi C, ...) -> the coffee recipe, and say
in the summary that milk/sugar is not added. Any unsupported drink (teh / tea, milo, juice, ...) -> an EMPTY plan
with a polite summary like "Sorry ah, only kopi today!". If the request cannot be done with these tasks (or is unsafe / not a robot request), return an empty plan and say
why in the summary."""


class PlanError(ValueError):
    pass


@dataclass(frozen=True)
class TaskInfo:
    name: str
    description: str
    params: dict[str, Any]
    steps: list[str]
    pre: str = ""
    effect: str = ""


@dataclass
class PlanStep:
    task: str
    args: dict[str, Any] = field(default_factory=dict)
    reason: str = ""


@dataclass
class Plan:
    steps: list[PlanStep]
    summary: str
    model: str = ""
    latency_s: float = 0.0
    raw: str = ""
    used_frame: bool = False


def load_catalogue(tasks_dir: str | Path | None = None) -> dict[str, TaskInfo]:
    d = Path(tasks_dir) if tasks_dir else ROOT / "tasks"
    cat: dict[str, TaskInfo] = {}
    for p in sorted(d.glob("*.json")):
        t = json.loads(p.read_text())
        name = t.get("name", p.stem)
        n = TASK_NOTES.get(name, {})
        cat[name] = TaskInfo(name, t.get("description", ""), dict(t.get("params", {})),
                             [s["skill"] for s in t.get("steps", [])],
                             n.get("pre", "objects in their usual places; gripper empty"), n.get("effect", ""))
    return cat


def build_prompt(instruction: str, catalogue: Mapping[str, TaskInfo], *, with_frame: bool) -> str:
    tasks = "\n".join(
        f'- "{t.name}": {t.description}\n    preconditions: {t.pre}\n    effect: {t.effect}\n'
        f'    tunable args (optional, leave empty unless asked): {json.dumps(list(t.params))}'
        for t in catalogue.values())
    objs = "\n".join(f"- {k}: {v}" for k, v in SCENE_OBJECTS.items())
    cam = ("The attached image is the overhead camera view of the table right now; use it to check the "
           "preconditions (mention anything missing in the summary).\n" if with_frame else "")
    return f"""You are the planning brain of an SO-101 robot-arm barista at a hackathon demo stall in Singapore.
Turn the customer's request into an ordered list of robot tasks from this catalogue (use ONLY these names):
{tasks}

Scene objects:
{objs}

{RECIPE}
{cam}
Customer request: {json.dumps(instruction)}

Answer ONLY with JSON:
{{"plan": [{{"task": "<catalogue name>", "args": {{}}, "reason": "<short why>"}}, ...],
  "summary": "<one or two friendly spoken sentences for the customer, light Singlish ok>"}}"""


def _extract_json(text: str) -> Any:
    t = re.sub(r"```(?:json)?", "", text or "").strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            raise PlanError(f"no JSON in Gemini reply: {t[:200]!r}")
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError as e:
            raise PlanError(f"bad JSON in Gemini reply: {e}") from e


def parse_plan(text: str, catalogue: Mapping[str, TaskInfo], *, max_steps: int = MAX_STEPS) -> Plan:
    """Gemini text -> validated Plan. Raises PlanError on unknown task / arg, bad shape, or too many steps."""
    d = _extract_json(text)
    if isinstance(d, list):
        d = {"plan": d}
    if not isinstance(d, dict) or not isinstance(d.get("plan", []), list):
        raise PlanError("reply must be an object with a 'plan' list")
    steps: list[PlanStep] = []
    for i, s in enumerate(d.get("plan", [])):
        if isinstance(s, str):
            s = {"task": s}
        if not isinstance(s, dict) or not isinstance(s.get("task"), str):
            raise PlanError(f"step {i}: needs a 'task' string")
        name = s["task"].strip()
        if name not in catalogue:
            raise PlanError(f"step {i}: unknown task {name!r} (catalogue: {sorted(catalogue)})")
        args = s.get("args") or {}
        if not isinstance(args, dict):
            raise PlanError(f"step {i} ({name}): args must be an object")
        bad = sorted(set(args) - set(catalogue[name].params))
        if bad:
            raise PlanError(f"step {i} ({name}): unknown args {bad} (task params: {sorted(catalogue[name].params)})")
        steps.append(PlanStep(name, dict(args), str(s.get("reason", ""))))
    if len(steps) > max_steps:
        raise PlanError(f"plan has {len(steps)} steps (max {max_steps})")
    return Plan(steps, str(d.get("summary", "")).strip(), raw=text)


def set_args(step: PlanStep) -> list[str]:
    """PlanStep.args -> run_task.py --set KEY=VAL (JSON values)."""
    return [f"{k}={json.dumps(v)}" for k, v in step.args.items()]


_CLIENT: Any = None


def _client() -> Any:
    global _CLIENT
    if _CLIENT is None:
        from google import genai
        _CLIENT = genai.Client(api_key=os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    return _CLIENT


def plan(instruction: str, catalogue: Mapping[str, TaskInfo], frame: Any = None, *, model: str | None = None,
         client: Any = None, timeout_s: float = 30.0) -> Plan:
    """One Gemini call (thinking off, JSON mode) -> validated Plan. Raises PlanError / API errors."""
    from google.genai import types

    model = model or os.environ.get("GEMINI_PLAN_MODEL") or DEFAULT_MODEL
    contents: list[Any] = []
    if frame is not None:
        from hackathon.real.gemini_scene import prepare_image
        jpg, _ = prepare_image(frame, None, 640)
        contents.append(types.Part.from_bytes(data=jpg, mime_type="image/jpeg"))
    contents.append(build_prompt(instruction, catalogue, with_frame=frame is not None))
    cfg = types.GenerateContentConfig(
        temperature=0.2, response_mime_type="application/json",
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        http_options=types.HttpOptions(timeout=int(max(10.0, timeout_s) * 1000)))
    t0 = time.time()
    r = (client or _client()).models.generate_content(model=model, contents=contents, config=cfg)
    p = parse_plan(r.text or "", catalogue)
    p.model, p.latency_s, p.used_frame = model, round(time.time() - t0, 2), frame is not None
    return p


def format_plan(p: Plan, instruction: str) -> str:
    w = 70
    lines = ["=" * w, f'  GEMINI PLAN  "{instruction}"',
             f"  model {p.model or '?'}  |  {p.latency_s:.2f} s  |  vision {'on' if p.used_frame else 'off'}", "-" * w]
    if not p.steps:
        lines.append("  (no robot tasks)")
    for i, s in enumerate(p.steps, 1):
        a = f"  {json.dumps(s.args)}" if s.args else ""
        lines.append(f"  {i}. {s.task}{a}")
        if s.reason:
            lines.append(f"       why: {s.reason}")
    lines += ["-" * w, f"  SAYS: {p.summary}", "=" * w]
    return "\n".join(lines)



MODE_FLAG = {"offline": ["--offline"], "dry-run": ["--dry-run"], "live": []}


def execute_plan(p: Plan, mode: str, run: str, *, log: Callable[[str], None] = print,
                 runner: Callable[[list[str]], int] | None = None) -> list[dict]:
    """Run each step as `scripts/run_task.py <task> <mode flag> --set ...` (same interpreter). Stops on the first
    non-zero exit (2 = task ABORT). Returns [{"task", "rc", "s"}]."""
    if mode not in MODE_FLAG:
        raise ValueError(f"mode must be one of {sorted(MODE_FLAG)}")
    runner = runner or (lambda cmd: subprocess.call(cmd, cwd=ROOT))
    results: list[dict] = []
    for i, s in enumerate(p.steps, 1):
        cmd = [sys.executable, str(ROOT / "scripts/run_task.py"), s.task, *MODE_FLAG[mode], "--run", f"plan{run}_{i}"]
        for kv in set_args(s):
            cmd += ["--set", kv]
        log(f">>> [{i}/{len(p.steps)}] {' '.join(cmd[1:])}")
        t0 = time.time()
        rc = runner(cmd)
        results.append({"task": s.task, "rc": rc, "s": round(time.time() - t0, 1)})
        if rc != 0:
            log(f"!!! task {s.task} failed (rc={rc}); stopping the plan here")
            break
    return results


def order_instruction(order: Any) -> str:
    """hackathon.orders.Order -> the instruction Gemini plans from (menu item + what the customer said)."""
    it = order.item
    s = f"make me a {it.name} ({it.description}; base {it.base}, milk {it.milk})"
    return s + (f'. The customer said: "{order.heard}"' if getattr(order, "heard", None) else "")


def make_order_executor(mode: str, *, frame_fn: Callable[[], Any] | None = None, model: str | None = None,
                        planner: Callable[..., Plan] | None = None,
                        runner: Callable[[list[str]], int] | None = None,
                        log: Callable[[str], None] = lambda m: print(m, flush=True)) -> Callable[[Any], str]:
    """OrderQueue executor: order -> Gemini plan -> run_task.py per task in `mode`. Raises on a rejected plan or
    a failed task (OrderQueue then marks the order failed and pauses). Returns a one-line result for the phone."""
    if mode not in MODE_FLAG:
        raise ValueError(f"mode must be one of {sorted(MODE_FLAG)}")
    cat = load_catalogue()
    planner = planner or plan

    def execute(order: Any) -> str:
        instr = order_instruction(order)
        p = planner(instr, cat, frame_fn() if frame_fn else None, model=model)
        log(format_plan(p, instr))
        if not p.steps:
            return f"Gemini: {p.summary} (no arm tasks)"
        res = execute_plan(p, mode, f"order{order.id}_{time.strftime('%H%M%S')}", log=log, runner=runner)
        tag = "" if mode == "live" else f" [{mode}]"
        done = " -> ".join(f"{r['task']}{'' if r['rc'] == 0 else ' FAILED'}" for r in res)
        if any(r["rc"] != 0 for r in res):
            raise RuntimeError(f"{done}{tag}")
        return f"{p.summary} ({done}{tag})"

    return execute
