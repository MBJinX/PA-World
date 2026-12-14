"""Operator 2, "add a capability": description of a missing capability (e.g. "Reminders") → an LLM writes a new app
(pure Python functions) → static review, schema generation from the AST, loading, smoke test → operator 1 writes
≥10 companion tasks (with verifier) → gate.gate_capability gates them → admission to the pool.

    from pa_envs.evolve import op_add_capability as AC
    out = AC.run("Reminders: the user must be able to set, list, delete and change reminders", llm=llm)
    out["capability"]   Capability or None (None when review / loading / the smoke test fails; the reasons are in
                        out["problems"])
    out["tasks"]        companion tasks (those that compiled); out["compile_rejected"] holds those that did not

Why the app is added in our own scenario layer and not as an ARE app: the ARE base can take new apps (an App subclass
+ @app_tool; methods with an _is_app_tool attribute that are attached to an instance dynamically are collected by
get_tools as well; upstream also ships ReminderApp, ShoppingApp, CabApp and other apps that are not wired into our
adapter), but that route requires the generated code to import ARE directly and to hook into its event registration
and time management, which makes static review and snapshot-based judging hard. v0 adds at the are_evolve environment
layer: a capability is a set of pure functions that use only the standard library, its state is JSON, and it goes
into the snapshot, the footprint, envgate and the original are_pa judging under exactly the same protocol; tool
names follow ARE ("<App>__<method>"), so the agent sees no difference.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from .capability import SAFE_BUILTINS, Capability, CapabilityError, audit_source, build_capability
from .compile import CompileError, build_world
from .llm import BaseLLM, LLMError, add_llm_args, llm_from_args
from .registry import EVOLVE_OUT, load_pool, make_env
from . import op_targeted_tasks as T

SYSTEM = """You extend a simulated personal-assistant environment with a NEW APP, written as a small pure-Python
module. The environment already has Calendar, Contacts, Emails, Messages and Files. Your module must follow this
contract exactly (it is statically audited; violations are rejected):

APP = "<CamelCaseName>"              # tool names become "<APP>__<function>"
COLLECTIONS = ["<snake_case>", ...]  # state collections; each is a dict {object_id: record_dict}
WRITE_TOOLS = ["<function>", ...]    # functions that change state
VOLATILE_FIELDS = [...]              # fields filled from ctx.now() automatically (excluded from grading)
FREE_TEXT_FIELDS = [...]             # ONLY long prose fields, chosen from: description, note, notes, content,
                                     # body, text, message, comment, details. They are graded by keyword only, so
                                     # an identifying field (title, name, subject, status, due, ...) must NEVER be
                                     # listed here -- the grader would then ignore it and the task is rejected.

def seed(ctx, world): ...            # fill ctx.state[<collection>] with 2-5 realistic background records,
                                     # using ONLY ctx.rng for randomness and ctx.new_id() for ids;
                                     # world is the background world dict (world["now"], world["user"], ...)
def <tool>(ctx, arg: type, ...) -> ...:   # one function per tool, Google-style docstring with an Args: section

Rules: stdlib only and only `import datetime, re, json, math`; never use random, time, uuid, os, eval/exec/open,
getattr, globals, *args/**kwargs, bare `except:` or `except Exception`; raise ValueError/KeyError for bad input
(unknown ids, empty titles, bad datetimes) instead of silently accepting it; every parameter has a type annotation
(str, int, float, bool, list[str], dict, X | None); datetimes are 'YYYY-MM-DD HH:MM:SS' UTC strings.
The module runs in a sandbox whose ONLY builtins are: {builtins}. Anything else (hash, print, hasattr, ...) raises
NameError at run time. Derive deterministic codes from ctx.new_id() or the arguments, never from hash().

Scope: the app may read and write ONLY its own COLLECTIONS. ctx.world is a read-only view (contacts, user, now);
there is no API to write the calendar, emails, messages or files from inside the module. If the request mentions
syncing with another app ("booking adds a calendar event", "send a receipt by email"), do NOT implement it: the
assistant does that itself with the other app's tools, and companion tasks will ask for it explicitly. Never call
ctx methods that are not listed below.

The ctx object (this is the single most common source of rejections -- read it twice):
  ctx.state[<collection>]  -> dict {object_id: record_dict}; this is the app's state, write into it
  ctx.new_id()             -> str, a fresh deterministic object id
  ctx.now()                -> **str** 'YYYY-MM-DD HH:MM:SS' (the simulated current time). It is NOT a number:
                              `ctx.now() + 3600` raises TypeError. To do time arithmetic:
                                  ts = ctx.parse_dt(ctx.now()); later = ctx.fmt_dt(ts + 24 * 3600)
  ctx.parse_dt(s)          -> float timestamp (raises ValueError on a bad string)
  ctx.fmt_dt(ts)           -> str 'YYYY-MM-DD HH:MM:SS'
  ctx.rng                  -> random.Random, available ONLY inside seed(); the only allowed randomness
  ctx.world                -> read-only dict view of the background world (do not write to it)
Return JSON-serialisable values; include list/search tools so the agent can find ids.

Reply with ONE JSON object: {"app": ..., "summary": ..., "module_source": "<the whole module as a string>",
"smoke_calls": [{"tool": "<APP>__<fn>", "args": {...}}, ...]} where smoke_calls exercise every write tool once
on a fresh world (args may use placeholders like {dt:2 09:00}; {$k.field} refers to field of the JSON output
of smoke call k, e.g. create a record first and then update/delete it via {$0.<id_field>})."""
SYSTEM = SYSTEM.replace("{builtins}", ", ".join(sorted(SAFE_BUILTINS)))


def build_messages(desc: str, existing_tools: list[str]) -> list[dict]:
    payload = {"capability": desc}
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Missing capability reported by the failure attribution: {desc}\n\n"
                                        f"Existing tool names (do not reuse their app names): "
                                        f"{sorted({t.split('__')[0] for t in existing_tools})}\n\n"
                                        f"<<<JSON\n{json.dumps(payload, ensure_ascii=False)}\nJSON>>>"}]


def smoke(cap: Capability, calls: list[dict]) -> dict:
    """Smoke test: runs the calls given by the model on a fresh world; write tools must change the state and read
    tools must not; every tool must raise an error when it is given a parameter that does not exist."""
    probs, log = [], []
    try:
        world, b = build_world({"entities": []}, [cap], f"smoke:{cap.app}")
    except CompileError as e:
        return {"ok": False, "problems": [f"seed:{e}"], "log": []}
    task = {"task_id": f"are_evolve/smoke/{cap.app}", "family": "smoke", "category": "smoke", "split": "smoke",
            "instruction": "smoke", "system_prompt": "", "world": world, "gold_actions": [], "gold_answer": None,
            "expect": [{}], "meta": {"restraint": False, "gold_empty": True, "noop_passes": False,
                                     "answer_scored": False, "family": "smoke", "category": "smoke"}}
    try:
        env = make_env([task], [cap], include_pool=False)
    except ValueError as e:
        return {"ok": False, "problems": [f"conflict:{e}"], "log": []}
    env.reset(task["task_id"])
    writes = {f"{cap.app}__{w}" for w in cap.write_tools}
    called_writes = set()
    outputs: list[str] = []
    for c in calls or []:
        name = c.get("tool")
        try:
            args = b.render(c.get("args") or {}, outputs)
        except CompileError as e:
            probs.append(f"smoke_args:{name}:{e.code}")
            continue
        s0 = env._snapshot()
        r = env.call_tool(name, args)
        s1 = env._snapshot()
        outputs.append(r.output)
        log.append({"tool": name, "error": r.error, "output": r.output[:200]})
        if r.error:
            probs.append(f"smoke_error:{name}:{r.output[:120]}")
        elif name in writes and s0 == s1:
            probs.append(f"write_tool_no_effect:{name}")
        elif name not in writes and s0 != s1:
            probs.append(f"read_tool_changed_state:{name}")
        if name in writes and not r.error:
            called_writes.add(name)
    for w in sorted(writes - called_writes):
        probs.append(f"write_tool_not_smoked:{w}")
    # Read tools must also run once on a "world with seed data": the model often uses different field names in seed()
    # and in the read tools (observed: list_reminders raised KeyError: 'due', the smoke test did not cover it, and
    # three companion tasks died at gold execution for nothing)
    for t in cap.tools:
        if t["name"] in writes or t["parameters"].get("required"):
            continue
        r = env.call_tool(t["name"], {})
        if r.error:
            probs.append(f"read_tool_fails_on_seed:{t['name']}:{r.output[:120]}")
    for t in cap.tools:  # an unknown parameter must raise an error (arguments must not be swallowed silently)
        r = env.call_tool(t["name"], {"__bogus_param__": 1})
        if not r.error:
            probs.append(f"accepts_unknown_param:{t['name']}")
    env.verify(None)
    env.close()
    return {"ok": not probs, "problems": probs, "log": log}


def _repair_guidance(problems: list[str]) -> str:
    """Gives a concrete fix for each kind of problem. A vague "catch specific exceptions" misleads the model
    (observed: a TypeError without a location was fed back for two rounds and the model returned the same code
    unchanged both times)."""
    j = " ".join(problems)
    g = []
    if "|| FIX:" in j:
        g.append("Each error after '|| FIX:' already says what to change -- apply it literally.")
    if "broad_except" in j:
        g.append("Replace `except Exception` / bare `except:` with the specific exception you expect "
                 "(ValueError, KeyError, TypeError); never swallow an error.")
    if "capability_seed_error" in j or "seed:" in j:
        g.append("The failure is inside seed(). Re-read the ctx contract: ctx.now() is a STRING; use "
                 "`ts = ctx.parse_dt(ctx.now())` before any arithmetic and `ctx.fmt_dt(ts)` to write it back. "
                 "Keep seed() deterministic: only ctx.rng and ctx.new_id().")
    if "banned_name" in j or "banned_import" in j:
        g.append("Remove the banned module/name; time comes from ctx.now(), randomness from ctx.rng.")
    if "var_args" in j:
        g.append("Spell every parameter out; *args/**kwargs are forbidden so unknown arguments raise.")
    if "accepts_unknown_param" in j:
        g.append("A tool must reject arguments it does not declare.")
    if "write_tool_no_effect" in j or "write_tool_not_smoked" in j:
        g.append("Fix smoke_calls so every write tool is exercised once on a fresh world and really changes "
                 "ctx.state (create first, then update/delete the created id via {$k.<id field>}).")
    if "bad_annotation" in j or "no_docstring" in j:
        g.append("Every parameter needs a simple type annotation and a Google-style `Args:` entry.")
    if "free_text_not_allowed" in j:
        g.append("FREE_TEXT_FIELDS may only list long prose fields (note/description/content/...); identifying "
                 "fields such as title or status must stay out of it so the grader checks them.")
    if "read_tool_fails_on_seed" in j:
        g.append("A read tool crashed on the records seed() created: use the SAME field names in seed() and in "
                 "every tool, and never assume an optional field exists (use rec.get(...)).")
    return ("\n" + "\n".join(f"* {x}" for x in g)) if g else ""


def build_repair_messages(desc: str, existing: list[str], source: str, problems: list[str]) -> list[dict]:
    """Review, loading or the smoke test failed: feeds the list of problems back together with the source so that
    the model fixes it (errors are fed back for at most a few rounds; nothing is let through)."""
    msgs = build_messages(desc, existing)
    msgs.append({"role": "assistant", "content": json.dumps({"module_source": source}, ensure_ascii=False)})
    msgs.append({"role": "user", "content": "The module was rejected for these problems:\n- "
                 + "\n- ".join(problems[:20]) + "\n\nHow to fix:" + _repair_guidance(problems)
                 + "\nFix every problem and reply with the same JSON object format, containing the WHOLE fixed "
                   "module (not a diff). Do not return the module unchanged."})
    return msgs


def companion_rules(cap: Capability) -> str:
    """Hard rules for companion tasks (the three reasons why, in two reruns of a "travel" capability, all companion
    tasks failed: the new tools were never really called, 11+5 tasks; the thing to be created was first put into the
    world as an entity, 6 tasks; wrong time placeholders, 8 tasks), plus what the records of the new app look like
    (task generation is a fresh call, so the model cannot see the seed() it wrote and often guesses the field names
    wrong). There is no upper limit on task length: multi-step tasks such as "look up → choose → act → notify" are
    allowed."""
    try:
        w, _ = build_world({"entities": []}, [cap], f"companion-sample:{cap.app}")
        sample = {c: (w.get("ext") or {}).get(c, [])[:1] for c in cap.collections}
    except Exception:  # noqa: BLE001  no sample when it cannot be built; task generation is not affected
        sample = {}
    return (
        f"\nHARD RULES for {cap.app} tasks:"
        f"\n C1. Every plan MUST call at least one {cap.app}__ tool, and the instruction must be something that "
        f"needs {cap.app} (a blueprint whose plan never calls a {cap.app}__ tool is rejected as "
        f"does_not_use_capability)."
        f"\n C2. Never seed, as an entity, the record the plan is supposed to create (the world would already "
        f"contain it: duplicate_of_existing). Seed only records the user wants to look up, change or delete, as "
        f"{{\"handle\": \"r\", \"kind\": \"record\", \"coll\": \"<collection>\", \"fields\": {{...}}}}, "
        f"and pass {{@r.id}} (or {{@r.<field>}}) in the plan."
        f"\n C3. Datetime arguments are exactly \"{{dt:X HH:MM}}\" (X = business-day number, weekday mon..sun or "
        f"tomorrow; HH:MM 24h), and the instruction names the same day with {{day:X}}. Never write a literal date."
        f"\n C4. Every value the plan writes into a {cap.app} record (names, quantities, amounts, dates) must be "
        f"stated in the instruction or readable from the world."
        f"\n C5. Ids come from {{@r.id}} of a seeded record or {{$k.<id field>}} of a step that returns ONE object; "
        f"never from a list/search output."
        f"\n C7. Every person named in the instruction or passed to a {cap.app} tool must be a blueprint entity of "
        f"kind 'contact' and referenced as {{@h.full_name}} / {{@h.email}} / {{@h.phone}} -- a name that is not in the "
        f"world makes the tool fail. The app can only look up people who exist in Contacts."
        f"\n C6. Tasks may be long (look up -> choose -> act -> notify someone); do not keep them artificially short."
        f"\nCollections of {cap.app} and one example record each (use these exact field names in 'record' "
        f"entities): {json.dumps(sample, ensure_ascii=False, default=str)[:1500]}")


def _try_build(src: str, meta: dict) -> tuple[Capability | None, dict | None, list[str], dict]:
    audit = audit_source(src)
    try:
        cap = build_capability(src, meta)
    except CapabilityError as e:
        return None, None, [str(e)] if not audit["problems"] else audit["problems"], audit
    return cap, None, [], audit


def run(desc: str, llm: BaseLLM, *, n_tasks: int = 14, pack_id: str | None = None,
        out_dir: str | Path | None = None, repair_rounds: int = 2, task_repair_rounds: int = 2,
        extra_rules: str = "") -> dict:
    t0 = time.time()
    pack_id = pack_id or f"cap_{time.strftime('%m%d%H%M%S')}_{re.sub(r'[^A-Za-z0-9]+', '', desc)[:12] or 'x'}"
    out_dir = Path(out_dir or EVOLVE_OUT / "staging" / pack_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_caps, _ = load_pool()
    base_env = make_env([], pool_caps, include_pool=False)
    existing = [t["name"] for t in T.tool_catalog(base_env)]
    base_env.close()
    res = {"pack_id": pack_id, "desc": desc, "capability": None, "problems": [], "tasks": [], "compile_rejected": [],
           "smoke": None, "out_dir": str(out_dir), "llm": llm.name}
    try:
        obj = llm.chat_json(build_messages(desc, existing), kind="add_capability")
    except LLMError as e:
        res["problems"] = [f"llm:{e}"]
        return res
    history = []
    cap, sm = None, None
    seen_src: list[str] = []
    for rd in range(repair_rounds + 1):
        src = obj.get("module_source") if isinstance(obj, dict) else None
        if not isinstance(src, str) or not src.strip():
            res["problems"] = ["no_module_source"]
            return res
        unchanged = bool(seen_src) and src.strip() == seen_src[-1].strip()
        seen_src.append(src)
        (out_dir / (f"module_r{rd}.py" if rd else "module.py")).write_text(src, encoding="utf-8")
        cap, _, probs, audit = _try_build(src, {"desc": desc, "llm": llm.name, "summary": obj.get("summary"),
                                                "pack_id": pack_id, "repair_rounds": rd})
        (out_dir / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=1), encoding="utf-8")
        if audit["app"] in {c.app for c in pool_caps}:
            res["problems"] = [f"already_in_pool:{audit['app']}"]
            return res
        if cap is not None:
            sm = smoke(cap, obj.get("smoke_calls") or [])
            probs = [] if sm["ok"] else sm["problems"]
        history.append({"round": rd, "problems": probs, "returned_unchanged": unchanged})
        if not probs:
            break
        if rd == repair_rounds:
            res["problems"] = probs
            res["repair_history"] = history
            res["capability"] = None
            return res
        extra = probs + (["(your previous reply was byte-identical to the rejected module; you must actually "
                          "change the code)"] if unchanged else [])
        try:
            obj = llm.chat_json(build_repair_messages(desc, existing, src, extra), kind="repair_capability")
        except LLMError as e:
            res["problems"] = probs + [f"repair_llm:{e}"]
            res["repair_history"] = history
            return res
    res["repair_history"] = history
    res["smoke"] = sm
    (out_dir / "smoke.json").write_text(json.dumps(sm, ensure_ascii=False, indent=1), encoding="utf-8")
    res["capability"] = cap
    # A new app also yields its checks (op_extend_judge.on_capability_added stages a JudgeExt and the companion tasks
    # derive their xchecks from it; gate_capability verifies it with the same three tests). Hooks are registered in
    # registry.HOOKS; an error is only recorded in res and does not interrupt "add a capability".
    from .registry import run_hooks
    res["hooks"] = run_hooks("capability_added", cap=cap, res=res, llm=llm)
    fm = {"key": f"missing:{cap.app}", "kind": "capability_tasks",
          "description": (f"Tasks that need the new {cap.app} app ({obj.get('summary') or desc}). Cover every write "
                          f"tool; mix single-app tasks with cross-app tasks ({cap.app} + email / calendar / messages); "
                          f"include tasks that change or delete existing {cap.app} records with similar-looking "
                          f"distractor records."),
          "hard_rules": companion_rules(cap) + (f"\n\n{extra_rules}" if extra_rules else ""),
          "min_writes": 1, "require_tools": cap.tool_names}
    tt = T.run(fm, n_tasks, llm, caps=[cap], pack_id=pack_id, out_dir=out_dir, capability_tasks=True,
               repair_rounds=task_repair_rounds)
    res["tasks"], res["compile_rejected"] = tt["tasks"], tt["compile_rejected"]
    if tt.get("error"):
        res["problems"].append(tt["error"])
    res["wall_s"] = round(time.time() - t0, 2)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capability", required=True, help="description of the missing capability, e.g. 'Reminders: set/list/delete reminders'")
    ap.add_argument("--n-tasks", type=int, default=14)
    ap.add_argument("--min-tasks", type=int, default=10)
    ap.add_argument("--gate", action="store_true")
    add_llm_args(ap)
    args = ap.parse_args()
    pid = f"cap_{time.strftime('%m%d%H%M%S')}"
    llm = llm_from_args(args, log_dir=EVOLVE_OUT / "llm_logs" / pid)
    out = run(args.capability, llm, n_tasks=args.n_tasks, pack_id=pid)
    cap = out["capability"]
    print(json.dumps({"pack_id": out["pack_id"], "capability": cap.app if cap else None, "problems": out["problems"],
                      "tools": cap.tool_names if cap else [], "n_tasks": len(out["tasks"]),
                      "n_compile_rejected": len(out["compile_rejected"])}, ensure_ascii=False, indent=1))
    if args.gate and cap and not out["problems"]:
        from .gate import gate_capability
        bcfg = {"llm": llm} if getattr(llm, "name", "mock") != "mock" else None   # the blind solve is on by default
        r = gate_capability(cap, out["tasks"], smoke=out["smoke"], compile_rejected=out["compile_rejected"],
                            pack_id=out["pack_id"], round_id=out["pack_id"], min_tasks=args.min_tasks, blind_cfg=bcfg)
        print(json.dumps(r["summary"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
