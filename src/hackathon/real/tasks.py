"""Declarative task runner: tasks/<name>.json (or .yaml if PyYAML is installed) = params + a list of skill steps.

    {"name": "...", "params": {"expect_xy": [350, 40]},
     "steps": [{"id": "grasp", "skill": "grasp", "args": {"obj": "cup_handle", "expect_xy": "$param:expect_xy"}}, ...]}

Argument references (resolved when the step runs):
  "$param:KEY"        task params (override with --set KEY=VAL)
  "$locate:OBJ"       XY from live perception (runs locate(OBJ) if not done yet; overrides the config)
  "$grasp_xy"         commanded XY where the held object was grasped (put it back where it was)
  "$dest:NAME"        held object's place.destinations[NAME].tool_xy
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hackathon.real.rig import ROOT, Abort
from hackathon.real.skills import SKILLS, Ctx, SkillAbort, SkillResult, load_object, locate


def load_task(path_or_name: str | Path) -> dict:
    p = Path(path_or_name)
    if not p.exists():
        for ext in (".json", ".yaml", ".yml"):
            q = ROOT / "tasks" / f"{path_or_name}{ext}"
            if q.exists():
                p = q
                break
    text = p.read_text()
    if p.suffix in (".yaml", ".yml"):
        import yaml   # optional dependency

        d = yaml.safe_load(text)
    else:
        d = json.loads(text)
    d.setdefault("name", p.stem)
    ids = [s["id"] for s in d["steps"]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate step ids in {p}")
    for s in d["steps"]:
        if s["skill"] not in SKILLS:
            raise ValueError(f"step {s['id']}: unknown skill {s['skill']!r} (have {sorted(SKILLS)})")
    return d


def parse_set(items: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = [float(x) for x in v.split(",")] if "," in v else v
    return out


def resolve(ctx: Ctx, v: Any) -> Any:
    if isinstance(v, list):
        return [resolve(ctx, x) for x in v]
    if isinstance(v, dict):
        return {k: resolve(ctx, x) for k, x in v.items()}
    if not isinstance(v, str) or not v.startswith("$"):
        return v
    if v.startswith("$param:"):
        k = v.split(":", 1)[1]
        if k not in ctx.params:
            raise SkillAbort("task", f"missing param {k!r}")
        return resolve(ctx, ctx.params[k])
    if v.startswith("$locate:"):
        obj = v.split(":", 1)[1]
        if obj not in ctx.located:
            skill = ctx.skill
            locate(ctx, obj)
            ctx.skill = skill
        return list(ctx.located[obj]["xy"])
    if v == "$grasp_xy":
        if ctx.holding is None:
            raise SkillAbort("task", "$grasp_xy needs a held object")
        return list(ctx.holding.grasp_cmd[:2])
    if v.startswith("$dest:"):
        if ctx.holding is None:
            raise SkillAbort("task", "$dest needs a held object")
        raw, _ = load_object(ctx.holding.obj)
        return list(raw["place"]["destinations"][v.split(":", 1)[1]]["tool_xy"])
    raise SkillAbort("task", f"unknown reference {v!r}")


def run_task(task: dict, ctx: Ctx, *, start: str | None = None, until: str | None = None) -> dict:
    """Run steps [start..until]. Stops at the first SkillAbort (arm left as the skill reported). State is saved
    after every step (ctx.out_dir/state.json) so a later run can resume with --from."""
    ids = [s["id"] for s in task["steps"]]
    i0 = ids.index(start) if start else 0
    i1 = ids.index(until) if until else len(ids) - 1
    report: dict[str, Any] = {"task": task["name"], "dry_run": ctx.dry_run, "steps": [], "result": "INCOMPLETE"}
    ctx.log(f"#### TASK {task['name']} steps {ids[i0]}..{ids[i1]} {'(DRY RUN)' if ctx.dry_run else ''}")
    try:
        for s in task["steps"][i0:i1 + 1]:
            args = resolve(ctx, s.get("args", {}))
            ctx.log(f"## step {s['id']}: {s['skill']}({json.dumps(args, default=str)})")
            r: SkillResult = SKILLS[s["skill"]](ctx, **args)
            report["steps"].append({"id": s["id"], **r.to_dict()})
            ctx.save_state()
        report["result"] = "DONE" if i1 == len(ids) - 1 else f"STOPPED_AFTER {ids[i1]}"
    except SkillAbort as e:
        report.update(result="ABORT", abort={"skill": e.skill, "reason": e.reason, "instruction": e.instruction,
                                              "arm_state": e.arm_state})
        ctx.log(f"ABORT in {e.skill}: {e.reason}; arm: {e.arm_state}")
        if e.instruction:
            ctx.log(f">>> HUMAN: {e.instruction}")
    except Abort as e:   # backend/safety-box/overview failure outside a skill's own handling
        held = f"HOLDING {ctx.holding.obj}" if ctx.holding else "not holding"
        report.update(result="ABORT", abort={"skill": ctx.skill, "reason": str(e), "instruction": None,
                                              "arm_state": f"stopped where it was ({held})"})
        ctx.log(f"ABORT in {ctx.skill}: {e}; arm stopped where it was ({held})")
    finally:
        report["commands"] = ctx.commands
        ctx.save_state()
        (ctx.out_dir / "result.json").write_text(json.dumps(report, indent=1, default=str))
    return report
