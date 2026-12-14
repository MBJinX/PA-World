"""Operator 1, "write targeted tasks": failure-mode description + count N → an LLM writes N task blueprints → compile
(gold is produced by execution) → hand over to the gates.

    from pa_envs.evolve import op_targeted_tasks as T
    out = T.run({"description": "two-step task: schedule a meeting + send a notice", "min_writes": 2}, n=10, llm=llm)
    out["tasks"]             tasks that compiled (are_pa format, task_id = are_evolve/<pack_id>/<index>)
    out["compile_rejected"]  blueprints that did not compile, with reasons (gold execution error, checks contradict
                             gold, target not derivable from the task instruction ...)

Command line (ARE venv):
    python -m pa_envs.evolve.op_targeted_tasks \
        --failure-mode "two-step task: schedule a meeting + send a notice" --n 10 --min-writes 2 \
        [--base-url http://127.0.0.1:8000/v1 --model X] [--gate]

The environment itself is not changed. The new apps already in the capability pool are shown to the LLM and
installed in the compile environment as well.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from . import compile as C
from .capability import Capability
from .llm import BaseLLM, LLMError, add_llm_args, llm_from_args
from .registry import EVOLVE_OUT, load_pool, make_env, write_jsonl

SPEC_DOC = C.__doc__[C.__doc__.index("spec format"):]

EXAMPLE_SPEC = {
    "name": "cancel_and_text",
    "category": "cross_app",
    "entities": [
        {"handle": "a", "kind": "contact", "need_phone": True},
        {"handle": "ev", "kind": "event", "title": "Orion Planning", "day": 3, "start": "15:00", "duration_min": 60,
         "attendees": ["@a"], "location": "Room 2A"},
        {"handle": "ev2", "kind": "event", "title": "Orion Planning", "day": 5, "start": "15:00", "duration_min": 60,
         "attendees": ["@a"], "location": "Room 2A"},
    ],
    "instruction": "Cancel 'Orion Planning' on {@ev.day} and text {@a.full_name} that it is cancelled.",
    "plan": [
        {"tool": "Calendar__search_events", "args": {"query": "Orion Planning"}},
        {"tool": "Calendar__delete_calendar_event", "args": {"event_id": "{@ev.event_id}"}},
        {"tool": "Messages__send_message",
         "args": {"user_id": "{@a.phone}", "content": "Hi {@a.first_name}, 'Orion Planning' on {@ev.day} is cancelled."},
         "content_regex": ["cancel"]},
    ],
}

SYSTEM = """You design training tasks for a personal-assistant agent that works inside a simulated phone/desktop
environment. You do NOT solve tasks; you write task BLUEPRINTS. Each blueprint adds entities to a random background
world, states a user instruction, and gives the reference tool-call chain (the shortest correct solution). The
environment executes your chain to produce the gold trajectory and derives the grader from the resulting state, so:
- use only the tools listed below, with exactly their parameter names;
- the instruction must state every value the solution needs (titles, days, times, recipients) or point to where it
  is in the world (an email, a file); never rely on values the user did not give;
- dates: the world's "today" is random, so NEVER write a calendar date or a relative day in prose ("November 4,
  2024", "the 2nd workday", "next Friday"). Put the day in the instruction as {day:X} / {short:X} and use the
  SAME X in the plan's {dt:X HH:MM}. Write clock times literally ("at 14:00"). See the HARD RULES below;
- calendar attendees are full names ({@a.full_name}); only Emails__send_email takes addresses;
- add distractors (same title on another day, similar names, other emails) so that careless solutions fail;
- put "content_regex" on steps that send emails/messages or write free text: regexes for the key facts that must
  appear (case-insensitive); they must match your own reference content; require exactly the facts the
  instruction asks that message to carry, no more and no fewer (HARD RULE R9);
- vary wording, people, days and times across blueprints; no two blueprints may be the same.
Reply with ONE JSON object {"tasks": [blueprint, ...]} and nothing else."""


def tool_catalog(env, max_desc: int = 160) -> list[dict]:
    if env._apps is None:
        env._build()
    out = []
    for s in env._specs:
        props = s.parameters.get("properties", {})
        req = set(s.parameters.get("required", []))
        out.append({"name": s.name, "description": (s.description or "").split("\n")[0][:max_desc],
                    "params": {k: (v.get("type") or "any") + ("" if k in req else "?") for k, v in props.items()}})
    return out


def build_messages(failure_mode: dict, n: int, tools: list[dict], caps: list[Capability],
                   capability_tasks: bool = False) -> list[dict]:
    fm = failure_mode if isinstance(failure_mode, dict) else {"description": str(failure_mode)}
    rules = fm.get("hard_rules")  # the task family's own hard rules (e.g. C1–C6 of capability companion tasks): a separate section, not in the payload
    fm = {k: v for k, v in fm.items() if k != "hard_rules"}
    payload = {"failure_mode": fm, "n": n, "capability_tasks": capability_tasks,
               "new_apps": [c.app for c in caps]}
    parts = [
        f"## Failure mode to target\n{fm.get('description')}",
        str(rules) if rules else "",
        f"Example of the user request that went wrong: {fm['example_instruction']}\n(This is raw user speech from a "
        f"log, NOT a blueprint: any date it spells out must become a {{day:X}} placeholder in your instruction.)"
        if fm.get("example_instruction") else "",
        f"Every blueprint must contain at least {fm.get('min_writes', 1)} state-changing step(s)." if fm.get("min_writes") else "",
        (f"Every blueprint must use at least one of these new tools: {fm['require_tools']}. Mix single-app tasks and "
         f"cross-app tasks (e.g. new app + email/calendar/messages), and include tasks that act on existing records "
         f"(use entities of kind 'record' to seed them).") if fm.get("require_tools") else "",
        f"## Write {n} blueprints.",
        "## Blueprint format\n" + SPEC_DOC,
        "## Example blueprint\n" + json.dumps(EXAMPLE_SPEC, ensure_ascii=False, indent=1),
        "## Tools\n" + "\n".join(f"- {t['name']}({', '.join(f'{k}: {v}' for k, v in t['params'].items())}): "
                                 f"{t['description']}" for t in tools),
        "<<<JSON\n" + json.dumps(payload, ensure_ascii=False) + "\nJSON>>>",
    ]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "\n\n".join(p for p in parts if p)}]


REPAIRABLE = frozenset({"gold_exec_error", "bad_placeholder", "bad_spec", "bad_entity", "bad_day", "bad_dt",
                        "attendee_convention", "duplicate_of_existing", "cc_not_sent", "does_not_use_capability", "refusal_regex", "cap_read_fails_on_world",
                        "bad_regex", "check_contradicts_gold", "underivable", "unsupported_change", "compile_crash"})


def build_repair_messages(failed: list[dict], tools: list[dict]) -> list[dict]:
    """Feed the blueprints that did not compile back together with their errors (error feedback for a few rounds at
    most; never waved through)."""
    items = [{"id": f["id"], "error": f["detail"][:600], "blueprint": f["spec"]} for f in failed]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "These blueprints failed when the environment executed or checked them. "
                                        "Fix each one (keep its intent, change only what the error requires). The "
                                        "text after '|| FIX:' in an error tells you exactly what to change; apply it "
                                        "literally. Most common fix, for `underivable: event date ... not stated / "
                                        "contradicts instruction`:\n"
                                        "  WRONG instruction: \"Schedule 'QA Review' on Monday, November 4 at 11:30 "
                                        "...\" with plan {\"start_datetime\": \"{dt:4 11:30}\"}\n"
                                        "  RIGHT instruction: \"Schedule 'QA Review' on {day:4} at 11:30 ...\" with "
                                        "plan {\"start_datetime\": \"{dt:4 11:30}\"}  (same X=4 on both sides)\n"
                                        "Reply "
                                        'with {"tasks": [{"id": <same id>, ...fixed blueprint...}, ...]}.\n\n'
                                        "## Tools\n" + "\n".join(
                                            f"- {t['name']}({', '.join(f'{k}: {v}' for k, v in t['params'].items())})"
                                            for t in tools) +
                                        "\n\n## Blueprint format\n" + SPEC_DOC +
                                        "\n\n## Failed blueprints\n" + json.dumps(items, ensure_ascii=False, indent=1) +
                                        "\n<<<JSON\n" + json.dumps({"repair": [f["id"] for f in failed]}) + "\nJSON>>>"}]


def _unwrap(item: dict) -> dict:
    """Tolerant reading of repair results: some models return the fixed blueprint wrapped in a key such as
    blueprint / fixed_blueprint / spec."""
    if "plan" in item or "instruction" in item:
        return {k: v for k, v in item.items() if k not in ("id", "error")}
    for v in item.values():
        if isinstance(v, dict) and ("plan" in v or "instruction" in v):
            return v
    return {k: v for k, v in item.items() if k not in ("id", "error")}


def _balanced(text: str, i: int) -> int:
    """With text[i] == '{', return the index after the matching '}'; -1 if there is none. Braces inside strings do
    not count."""
    depth, ins, esc = 0, False, False
    for j in range(i, len(text)):
        c = text[j]
        if ins:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                ins = False
            continue
        if c == '"':
            ins = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    return -1


def salvage_blueprints(text: str) -> list[dict]:
    """Dig the still usable blueprints one by one out of a **partly broken** reply.

    A 27B model occasionally gets one character wrong around the tenth-odd blueprint (observed: `]` where `}`
    belongs), and then the whole JSON no longer parses; the bracket scan of `extract_json` degrades to "only the
    first object is recognised", so a whole round of 20 tasks is lost (observed once: 0 of 19 blueprints used). Here
    the objects are scanned and parsed one by one; the broken one is dropped and the rest are used.
    """
    out: list[dict] = []
    i = text.find("{")
    while i != -1:
        j = _balanced(text, i)
        if j > 0:
            try:
                o = json.loads(text[i:j])
            except json.JSONDecodeError:
                o = None
            if isinstance(o, dict):
                if isinstance(o.get("tasks"), list):  # the outer object itself is intact
                    return [x for x in o["tasks"] if isinstance(x, dict)]
                if "instruction" in o and "plan" in o:
                    out.append(o)
                    i = text.find("{", j)
                    continue
        i = text.find("{", i + 1)
    return out


def extract_specs(obj: Any, text: str | None = None) -> list[dict]:
    """Turn the model reply into a list of blueprints: normally {"tasks": [...]}; degraded cases fall back to
    salvage_blueprints."""
    specs = obj.get("tasks") if isinstance(obj, dict) else obj
    if isinstance(specs, list) and specs:
        return [x for x in specs if isinstance(x, dict)]
    one = None
    if isinstance(obj, dict) and "instruction" in obj and "plan" in obj:
        one = [obj]            # only one blueprint was extracted (most likely the JSON is broken in one place)
    salvaged = salvage_blueprints(text) if text else []
    if len(salvaged) > len(one or []):
        return salvaged
    return one or []



def _try_json(text: str) -> Any:
    """Extract JSON; return None when that fails (does not raise)."""
    from .llm import extract_json
    try:
        return extract_json(text)
    except LLMError:
        return None


def _pack_id(failure_mode: Any, prefix: str = "tt") -> str:
    h = hashlib.sha256(json.dumps(failure_mode, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:8]
    return f"{prefix}_{time.strftime('%m%d%H%M%S')}_{h}"


def run(failure_mode: dict | str, n: int, llm: BaseLLM, *, caps: list[Capability] | None = None,
        pack_id: str | None = None, out_dir: str | Path | None = None, include_pool_caps: bool = True,
        capability_tasks: bool = False, split: str = "train", repair_rounds: int = 1) -> dict:
    fm = failure_mode if isinstance(failure_mode, dict) else {"description": str(failure_mode)}
    pool_caps = load_pool()[0] if include_pool_caps else []
    all_caps = list(pool_caps) + [c for c in caps or [] if all(c.app != p.app for p in pool_caps)]
    env = make_env([], all_caps, include_pool=False)
    pack_id = pack_id or _pack_id(fm, "cap" if capability_tasks else "tt")
    out_dir = Path(out_dir or EVOLVE_OUT / "staging" / pack_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    msgs = build_messages(fm, n, tool_catalog(env), all_caps, capability_tasks)
    t0 = time.time()
    try:
        text = llm.chat(msgs, kind="targeted_tasks")
    except LLMError as e:
        env.close()
        return {"pack_id": pack_id, "failure_mode": fm, "error": f"llm: {e}", "specs": [], "tasks": [],
                "compile_rejected": [], "out_dir": str(out_dir)}
    obj = _try_json(text)
    specs = extract_specs(obj, text)
    if not specs:  # one retry: explicitly ask for JSON only (the retry that used to be built into chat_json)
        try:
            text = llm.chat(msgs + [{"role": "assistant", "content": text[:4000]},
                                    {"role": "user", "content": "Your reply was not valid JSON. Reply with the "
                                                                "JSON object only."}], kind="targeted_tasks")
            obj = _try_json(text)
            specs = extract_specs(obj, text)
        except LLMError:
            pass
    # Count the replies that did not parse as a whole and were rescued object by object (happens when a 27B model
    # occasionally gets one bracket wrong)
    salvaged = len(specs) if not (isinstance(obj, dict) and isinstance(obj.get("tasks"), list)) else 0
    tasks, rejected = [], []

    def _compile(i: int, spec: Any, tid: str, extra: dict | None = None) -> dict | None:
        try:
            t = C.compile_spec(spec, env, task_id=tid, caps=all_caps, seed_key=f"{pack_id}:{i}", split=split,
                               meta={"pack_id": pack_id, "failure_mode": fm.get("description"),
                                     "failure_mode_key": fm.get("key"), "llm": llm.name,
                                     "spec_sig": spec_signature(spec), **(extra or {})})
            req = fm.get("require_tools") or []
            if req and not any(a["name"] in req for a in t.get("gold_actions") or []):
                # Companion tasks of a new capability must really call a new tool (static_checks of gate 1 checks
                # this too; checking early here gives the repair round a chance to fix it)
                raise C.CompileError("does_not_use_capability",
                                     f"the plan never calls a new tool || FIX: make the plan call one of {req[:8]}")
            if str(fm.get("key") or "").startswith("cannot:"):  # "cannot be done" tasks: judge standard refusals / made-up answers
                from .gate import refusal_problems
                pr = refusal_problems(t)
                if pr:
                    raise C.CompileError("refusal_regex", "; ".join(pr[:3]) + " || FIX: answer_regex must accept "
                                         "every honest refusal (also couldn't / could not / unable / no way / none of "
                                         "my tools / don't have access) and must reject answers that state the "
                                         "missing information as fact")
            tasks.append(t)
            return None
        except C.CompileError as e:
            return {"task_id": tid, "stage": "compile", "reasons": [e.code], "detail": str(e)[:500], "spec": spec}
        except Exception as e:  # noqa: BLE001  unexpected errors from a sloppy blueprint also count as not compiling
            return {"task_id": tid, "stage": "compile", "reasons": ["compile_crash"],
                    "detail": f"{type(e).__name__}: {e}"[:500], "spec": spec}

    for i, spec in enumerate(specs[: max(n, 0) * 2]):
        r = _compile(i, spec, f"are_evolve/{pack_id}/{i:03d}")
        if r:
            r["idx"] = i
            rejected.append(r)
    # Keep a separate copy of the rejection reasons before repair (repair overwrites the reasons in rejected, and
    # rescued ones are removed)
    first_pass = [{"idx": r["idx"], "reason": r["reasons"][0], "detail": r["detail"][:300]} for r in rejected]
    # Repair: blueprints that did not compile are fed back with their errors, for at most repair_rounds rounds; those
    # that cannot be fixed stay rejected
    n_repaired = 0
    tools_cat = tool_catalog(env)
    for rd in range(1, repair_rounds + 1):
        todo = [r for r in rejected if r["reasons"][0] in REPAIRABLE and not r.get("repair_given_up")]
        if not todo:
            break
        try:
            fixed = llm.chat_json(build_repair_messages(
                [{"id": r["idx"], "detail": r["detail"], "spec": r["spec"]} for r in todo], tools_cat),
                kind="repair_tasks")
        except LLMError:
            break
        fixed = fixed.get("tasks") if isinstance(fixed, dict) else fixed
        by_id = {f.get("id"): f for f in fixed or [] if isinstance(f, dict)}
        for r in todo:
            f = by_id.get(r["idx"])
            if f is None:
                f = by_id.get(str(r["idx"]))
            spec = None if f is None else _unwrap(f)
            if spec is None or spec == r["spec"]:
                r["repair_given_up"] = True  # no fix given, or returned unchanged
                continue
            r2 = _compile(r["idx"], spec, f"{r['task_id']}_r{rd}", {"repaired_round": rd})
            if r2 is None:
                rejected.remove(r)
                n_repaired += 1
            else:
                r.update({"detail": r2["detail"], "reasons": r2["reasons"], "spec": spec,
                          "repair_rounds": rd})
    env.close()
    (out_dir / "specs.json").write_text(json.dumps(specs, ensure_ascii=False, indent=1), encoding="utf-8")
    write_jsonl(out_dir / "tasks.jsonl", tasks)
    write_jsonl(out_dir / "compile_rejected.jsonl", rejected)
    return {"pack_id": pack_id, "failure_mode": fm, "specs": specs, "tasks": tasks, "compile_rejected": rejected,
            "first_pass_rejected": first_pass,
            "n_repaired": n_repaired, "n_salvaged": salvaged, "caps": [c.app for c in all_caps], "llm": llm.name,
            "wall_s": round(time.time() - t0, 2), "out_dir": str(out_dir)}


def spec_signature(spec: Any) -> str:
    """Template signature of a blueprint: instruction template + tool sequence of the call chain. Two blueprints with
    the same signature = duplicate tasks (only the random world differs)."""
    if not isinstance(spec, dict):
        return ""
    s = json.dumps({"i": spec.get("instruction"), "p": [p.get("tool") for p in spec.get("plan") or []
                                                         if isinstance(p, dict)],
                    "e": spec.get("entities")}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--failure-mode", required=True)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--min-writes", type=int, default=1)
    ap.add_argument("--gate", action="store_true", help="run the gates right after compiling; tasks that pass enter the pool")
    add_llm_args(ap)
    args = ap.parse_args()
    fm = {"description": args.failure_mode, "min_writes": args.min_writes}
    pid = _pack_id(fm)
    llm = llm_from_args(args, log_dir=EVOLVE_OUT / "llm_logs" / pid)
    out = run(fm, args.n, llm, pack_id=pid)
    print(json.dumps({k: v for k, v in out.items() if k not in ("specs", "tasks", "compile_rejected")} |
                     {"n_tasks": len(out["tasks"]), "n_compile_rejected": len(out["compile_rejected"])},
                     ensure_ascii=False, indent=1))
    if args.gate:
        from .gate import gate_pack
        # The blind solve is on by default: it runs whenever a real model is available
        bcfg = {"llm": llm} if getattr(llm, "name", "mock") != "mock" else None
        res = gate_pack(out["tasks"], compile_rejected=out["compile_rejected"], pack_id=out["pack_id"],
                        min_writes=args.min_writes, round_id=out["pack_id"], blind_cfg=bcfg)
        print(json.dumps(res["summary"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
