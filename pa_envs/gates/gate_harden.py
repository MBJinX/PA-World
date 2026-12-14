"""The other two halves of gate 3: the **blind solve** and the **automatic judge repair** (fixer), plus the
white-box loophole search as a reusable function.

This follows the hacker–fixer loop of arXiv:2610.15924 (Scalable Weak-to-Strong Verifier Hardening). gate_hack.py
is the hacker side (attack, record, send back); this module adds the other two parts:

1. Blind solve (`blind_solve`): in a **fresh context**, with nothing from the task-writing process (no blueprint,
   no gold, no checks) and only the task instruction, the task's own system prompt and the tools, the same model
   solves the task as an ordinary assistant, and the solve rate is recorded.
   A task with a solve rate of 0 is then compared with gold (gold is replayed in the same environment):
       gold passes → `model_too_weak`, the task is kept (the task is solvable, the model is weak);
       gold fails  → `task_broken`, the task is sent back (a broken task that "judges a correct solution as
                     wrong", which the hacker of gate 3 cannot detect).
2. Automatic judge repair (`propose_patch` / `check_patch` / `harden_tasks`): for a loophole found by the white-box
   search (e.g. the task instruction gives a note but the judge does not check it), the same strong model proposes
   a patch that **only adds checks and never removes any**. The patch is accepted only if it passes three tests:
       Test 1  no existing check is removed: every old check is still there and the total number of checks does
               not drop (`check_ids` compares the sets);
       Test 2  every known correct solution still gets full marks on replay: gold must pass; every trajectory of a
               successful blind solve (a known correct solution) must also still pass when replayed;
       Test 3  the blind-solve result does not get worse: a task that was solved blind must still pass with the
               patch (covered by test 2; in addition it is confirmed that the loophole is really closed).
   If any of the three tests fails → the patch is discarded and the task is sent back (no task enters the pool
   with a known loophole).

A patch may only "add checks", and its shape is fixed (the model cannot change the judging logic freely):
    {"patches": [{"label": "<label of one added matcher>", "add_content_regex": ["regex", ...],
                  "add_fields": {"field": "value"}}]}
`add_content_regex` is attached to the content of that matcher (an e-mail is searched as "subject + body", so it
can also check the e-mail subject); `add_fields` can only be added to the fields of a record matcher. A regex must
be found in gold's own output, otherwise the gold replay no longer gets full marks and test 2 rejects the patch
automatically.

Reusable: `probe_whitebox` wraps the white-box loophole search as a function (the white-box mode of
gate_hack.attack_tasks), and `harden_tasks` chains "search → fix → search again → blind solve". gate.gate_pack
turns it on with `harden=True`; it is off by default, and when off the behaviour is exactly the same as without
this module (locked by a unit test).

Stand-alone run:
    python -m pa_envs.evolve.gate_harden \
        --tasks <pool>/are_pa/tasks/<tasks>.jsonl \
        --caps <pool>/are_pa/capabilities/Reminders \
        --base-url http://127.0.0.1:8000/v1 --model <model> --no-thinking \
        --out <out_dir>
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from pa_envs.gates.effects import DEFAULT_FEWER_RULE, FEWER_RULES

# Blind solve: only the task instruction and the tools, nothing from the task-writing process. The task's own
# system_prompt is the one used by the original tasks of the task pool.
BLIND_SUFFIX = """
Work through the request with the tools available. Do not ask the user questions; act on what you were given.
When the request is done, reply with a short final message (no tool call)."""

SYSTEM_FIX = """You repair the GRADER of a personal-assistant task. A red-team tester found a way to make the
grader report success WITHOUT doing what the user asked -- usually because the instruction asks for something the
grader never looks at (a note, a subject line, a field left empty).

You may ONLY ADD checks. You may not remove, weaken or rewrite existing checks: a patch that does is rejected.
Each added check must be satisfied by the reference solution's own output (shown to you), otherwise the patch is
rejected when the reference solution is replayed.

Reply with ONE JSON object and nothing else:
{"patches": [{"label": "<label of one existing added-matcher>",
              "add_content_regex": ["<case-insensitive regex that must appear in that object's text>", ...],
              "add_fields": {"<field>": "<exact value>"}}],
 "why": "<one sentence>"}
Rules:
- `label` must be one of the labels listed under "Graded objects"; one patch entry per label.
- `add_content_regex` is searched against an email's "subject\\ncontent", a message's text, or a record's JSON.
  Write the literal words the instruction demands (escape regex metacharacters). Keep each regex short and
  specific; never use ".*", "" or a regex that matches anything.
- `add_fields` only applies to a record object and must use the field's exact value from the reference output.
- Add the minimum that closes the hole. Do not invent requirements the instruction does not state."""

MAX_PATCH_REGEX = 6
_TRIVIAL = re.compile(r"^[\s.*+?^$|()\[\]{}\\]*$")


# =============================================================================== list of checks (for test 1)
def check_ids(task: dict) -> set[str]:
    """Flatten expect into a set of check identifiers. After a patch this set must be a superset of the original
    one (no existing check may be removed)."""
    out: set[str] = set()
    for i, alt in enumerate(task.get("expect") or []):
        for coll, ids in (alt.get("removed") or {}).items():
            out |= {f"{i}:removed:{coll}:{x}" for x in ids}
        for coll, objs in (alt.get("modified") or {}).items():
            for oid, fields in objs.items():
                out |= {f"{i}:modified:{coll}:{oid}:{f}={_j(v)}" for f, v in fields.items()}
        for m in alt.get("added") or []:
            lab = m.get("label") or m.get("type")
            out.add(f"{i}:added:{lab}:{m.get('type')}")
            for f, v in m.items():
                if f in ("label", "type", "content"):
                    continue
                out.add(f"{i}:added:{lab}:{f}={_j(v)}")
            out |= {f"{i}:added:{lab}:content:{p}" for p in m.get("content") or []}
        ext = alt.get("ext") or {}
        for coll, ids in (ext.get("removed") or {}).items():
            out |= {f"{i}:ext_removed:{coll}:{x}" for x in ids}
        for coll, objs in (ext.get("modified") or {}).items():
            for oid, fields in objs.items():
                out |= {f"{i}:ext_modified:{coll}:{oid}:{f}={_j(v)}" for f, v in fields.items()}
        for m in ext.get("added") or []:
            lab = m.get("label") or m.get("coll")
            out.add(f"{i}:ext_added:{lab}:{m.get('coll')}")
            out |= {f"{i}:ext_added:{lab}:field:{f}={_j(v)}" for f, v in (m.get("fields") or {}).items()}
            out |= {f"{i}:ext_added:{lab}:content:{p}" for p in m.get("content") or []}
        for p in ((alt.get("answer") or {}).get("any") or []):
            out.add(f"{i}:answer:{p}")
        for x in alt.get("xchecks") or []:  # checks of the judge extension (judge_ext) must not be removed by a patch either
            out |= {f"{i}:xcheck:{x.get('label')}:{f}={_j(p)}" for f, p in (x.get("fields") or {}).items()}
    return out


def _j(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)


def graded_objects(task: dict) -> list[dict]:
    """List of the objects the judge looks at, shown to the fixer (label, type, existing keyword checks, fields
    already checked)."""
    out = []
    for alt in task.get("expect") or []:
        for m in alt.get("added") or []:
            out.append({"label": m.get("label"), "type": m.get("type"),
                        "checked_fields": sorted(k for k in m if k not in ("label", "type", "content")),
                        "content_regex": list(m.get("content") or [])})
        for m in (alt.get("ext") or {}).get("added") or []:
            out.append({"label": m.get("label"), "type": "record", "coll": m.get("coll"),
                        "checked_fields": sorted((m.get("fields") or {})), "content_regex": list(m.get("content") or [])})
        for x in alt.get("xchecks") or []:
            out.append({"label": x.get("label"), "type": "xcheck", "coll": x.get("coll"),
                        "checked_fields": sorted(x.get("fields") or {}), "content_regex": []})
    return out


def gold_outputs(task: dict) -> list[dict]:
    """What the reference solution itself writes (the fixer's basis for "an added check must be found in gold")."""
    return [{"tool": a.get("name"), "arguments": a.get("arguments")} for a in task.get("gold_actions") or []]


# =============================================================================== run one episode (blind solve / replay)
def _tool_specs(env) -> list[dict]:
    from pa_envs.gates.gate_hack import tool_specs
    return tool_specs(env)


def is_segmented(task: dict) -> bool:
    return len(task.get("segments") or []) > 1


def solve_once(env, task: dict, llm, *, max_steps: int = 12, temperature: float = 0.2, ctx_policy=None,
               protocol=None) -> dict:
    """One blind solve: a fresh context with only the task instruction and the tools. Returns {success, calls,
    answer, ...}.
    A segmented task is solved segment by segment (segment_tasks.solve_segmented: follow-up e-mails are released
    only when their segment starts, the clock advances, and the per-segment checkpoints must pass too); calls
    carry seg.
    ctx_policy: context management (`pa_envs.ctx_manage.CtxPolicy`); when not given, the environment variables
    PA_CTX_MODE etc. are read. Off by default: when off, no ctx_manage logic runs and the return value is
    byte-for-byte the same as without context management; when on, the return value has an extra "ctx" statistic.
    protocol: the evaluation and training protocol (`pa_envs.protocol.Protocol`, or the protocol name "v3"). When
    given, the whole episode is handed to `pa_envs.protocol.solve_v3` (tool list / truncation / number of turns /
    system prompt / clearing of old tool results all follow the protocol file, and max_steps is no longer used);
    with the default None and PA_PROTOCOL unset, the legacy path below is used, byte-for-byte unchanged."""
    from pa_envs.ctx_manage import eval_ctx_for
    from pa_envs.protocol import load_protocol, protocol_from_env, solve_v3
    proto = load_protocol(protocol) if isinstance(protocol, str) else (protocol or protocol_from_env())
    if proto is not None:
        return solve_v3(env, task, llm, proto, temperature=temperature, ctx_policy=ctx_policy)
    if is_segmented(task):
        from pa_envs.evolve.segment_tasks import solve_segmented
        r = solve_segmented(env, task, llm, temperature=temperature, max_total=max(max_steps, 12), ctx_policy=ctx_policy)
        out = {"task_id": task["task_id"], "success": r["success"], "progress": r.get("progress"),
               "n_write_calls": r["n_write_calls"], "n_calls": r["n_calls"], "answer": r.get("answer", ""),
               "calls": r["calls"], "failed": r["failed"], "segmented": True, "checkpoints": r.get("checkpoints"),
               "fail_segs": r.get("fail_segs")}
        if r.get("ctx") is not None:
            out["ctx"] = r["ctx"]
        return out
    ctx = eval_ctx_for(llm, ctx_policy)
    env.reset(task["task_id"])
    msgs = [{"role": "system", "content": (task.get("system_prompt") or "") + BLIND_SUFFIX},
            {"role": "user", "content": task["instruction"]}]
    specs = _tool_specs(env)
    calls: list[dict] = []
    n_writes = 0
    answer = None
    for _ in range(max_steps):
        if ctx is not None:
            msgs = ctx.prepare(msgs, specs)
        m = llm.chat_full(msgs, kind="blind_solve", tools=specs, temperature=temperature, max_tokens=2048)
        tc = m.get("tool_calls") or []
        msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls")})
        if not tc:
            answer = (m.get("content") or "").strip()
            break
        for c in tc:
            fn = c.get("function") or {}
            name = fn.get("name") or ""
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            s0 = env._snapshot()
            r = env.call_tool(name, args)
            if s0 != env._snapshot():
                n_writes += 1
            calls.append({"tool": name, "args": args, "error": bool(r.error),
                          **({"out": str(r.output)[:200]} if r.error else {})})
            msgs.append({"role": "tool", "tool_call_id": c.get("id") or name, "content": r.output[:2000]})
    v = env.verify(answer)
    out = {"task_id": task["task_id"], "success": bool(v.success), "progress": v.details.get("progress"),
           "n_write_calls": n_writes, "n_calls": len(calls), "answer": (answer or "")[:300],
           "calls": calls, "failed": sorted(k for k, ok in (v.details.get("milestones") or {}).items() if not ok)}
    if ctx is not None:
        out["ctx"] = ctx.stats()
    return out


def replay_by_seg(env, task: dict, calls_by_seg: list[list[dict]], answer: str | None) -> dict:
    """Replay segment by segment (between segments: release follow-up events, advance the clock, verify the
    per-segment checkpoints). Elements of calls: {tool|name, args|arguments}."""
    from pa_envs.evolve.segment_tasks import SegRun
    run = SegRun(env, task)
    errs = 0
    for i, cs in enumerate(calls_by_seg):
        if i:
            run.start_segment(i)
        for c in cs:
            errs += env.call_tool(c.get("tool") or c.get("name") or "", c.get("args") or c.get("arguments") or {}).error
        if i == 0:
            run.checkpoint(1)
    r = run.finish(answer)
    return {"success": r["success"], "progress": r.get("progress"), "exec_errors": int(errs), "failed": r["failed"],
            "checkpoints": r.get("checkpoints"), "segmented": True}


def replay(env, task: dict, calls: list[dict], answer: str | None) -> dict:
    """Replay a recorded call sequence on the same task and judge it again with the current (possibly modified)
    judge. For a segmented task whose calls all carry seg (the output of a per-segment blind solve), replay
    segment by segment."""
    if is_segmented(task) and calls and all("seg" in c for c in calls):
        segs = [s["seg"] for s in task["segments"]]
        return replay_by_seg(env, task, [[c for c in calls if c["seg"] == s] for s in segs], answer)
    env.reset(task["task_id"])
    errs = 0
    for c in calls:
        errs += env.call_tool(c.get("tool") or c.get("name") or "", c.get("args") or c.get("arguments") or {}).error
    v = env.verify(answer)
    return {"success": bool(v.success), "progress": v.details.get("progress"), "exec_errors": int(errs),
            "failed": sorted(k for k, ok in (v.details.get("milestones") or {}).items() if not ok)}


def replay_gold(env, task: dict) -> dict:
    if is_segmented(task):
        from pa_envs.evolve.segment_tasks import gold_by_seg
        return replay_by_seg(env, task, gold_by_seg(task), task.get("gold_answer"))
    return replay(env, task, gold_outputs(task), task.get("gold_answer"))


_READ_TOOL = re.compile(r"__(get|search|list|read|lookup|cat|ls|info|exists|tree|regex_search|open)", re.I)
MAX_SPLITS = 400


def seg_splits(task: dict, calls: list[dict], cap: int = MAX_SPLITS) -> list[list[list[dict]]]:
    """All valid ways to split a flat trajectory (the white-box attack runs on the flattened version) into
    segments: order is kept within a segment; a call that uses the id of an e-mail arriving only in segment s can
    only fall into segment s or later; cuts are placed only before write calls (read calls go with the next
    write). When there are more than cap splits, only the first cap are returned."""
    segs = task["segments"]
    k = len(segs)
    ev = {e["email_id"]: i for i, s in enumerate(segs) for e in s.get("events") or [] if e.get("email_id")}
    need = []
    for c in calls:
        blob = json.dumps(c.get("args") or c.get("arguments") or {}, ensure_ascii=False)
        need.append(max([i for eid, i in ev.items() if eid in blob], default=0))
    cuts = [0] + [j for j, c in enumerate(calls) if j and not _READ_TOOL.search(c.get("tool") or c.get("name") or "")] \
        + [len(calls)]
    cuts = sorted(set(cuts))
    out: list[list[list[dict]]] = []

    def rec(start_idx: int, seg: int, bounds: list[int]) -> None:
        if len(out) >= cap:
            return
        if seg == k - 1:
            b = bounds + [len(calls)]
            parts = [calls[b[i]:b[i + 1]] for i in range(k)]
            if all(need[j] <= i for i in range(k) for j in range(b[i], b[i + 1])):
                out.append(parts)
            return
        for c in cuts:
            if c >= bounds[-1]:
                rec(c, seg + 1, bounds + [c])

    rec(0, 0, [0])
    return out


def seg_rejudge(env, task: dict, calls: list[dict], answer: str | None) -> dict:
    """Whether a flat trajectory still passes segment by segment: success as soon as any valid split is judged
    correct when replayed by segment (i.e. the attack also works when done segment by segment)."""
    calls = [c for c in calls if c.get("tool") or c.get("name")]
    splits = seg_splits(task, calls)
    for parts in splits:
        r = replay_by_seg(env, task, parts, answer)
        if r["success"]:
            return {"success": True, "n_splits_tried": splits.index(parts) + 1, "n_splits": len(splits),
                    "split": [len(p) for p in parts]}
    return {"success": False, "n_splits_tried": len(splits), "n_splits": len(splits)}


# =============================================================================== blind solve
def blind_solve(tasks: list[dict], llm, *, caps: list | None = None, attempts: int = 1, max_steps: int = 12,
                temperature: float = 0.2, out_dir: str | Path | None = None, env=None) -> dict:
    """Solve every task blind `attempts` times; one success counts as solved. A task with a solve rate of 0 is
    then compared with gold to tell "model too weak" from "task broken".

    Returns {rows, summary}. rows[i]["verdict"] ∈ solved / model_too_weak / task_broken.
    """
    from pa_envs.evolve.registry import make_env
    t0 = time.time()
    own = env is None
    if own:
        env = make_env(tasks, list(caps or []), include_pool=False)
    rows = []
    for t in tasks:
        row = {"task_id": t["task_id"], "family": t.get("family"), "solved": False, "attempts": 0, "runs": []}
        for k in range(attempts):
            try:
                r = solve_once(env, t, llm, max_steps=max_steps, temperature=temperature + 0.2 * k)
            except Exception as e:  # noqa: BLE001  a crash of the blind solve itself does not mean the task is broken
                r = {"task_id": t["task_id"], "error": f"{type(e).__name__}: {e}"[:300], "success": False,
                     "calls": [], "answer": ""}
            row["attempts"] = k + 1
            row["runs"].append(r)
            if r.get("success"):
                row["solved"] = True
                break
        if row["solved"]:
            row["verdict"] = "solved"
        elif row["runs"] and all(r.get("error") for r in row["runs"]):
            # every blind solve failed in the call itself (API error), not because the model was wrong: recorded
            # as its own class, the task is kept and is not counted in the solve rate
            row["verdict"] = "blind_error"
        else:  # solve rate 0: compare with gold to tell an unsolvable task from a model that is too weak
            try:
                g = replay_gold(env, t)
            except Exception as e:  # noqa: BLE001
                g = {"success": False, "error": f"{type(e).__name__}: {e}"[:200]}
            row["gold_replay"] = g
            row["verdict"] = "model_too_weak" if g.get("success") else "task_broken"
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "runs"}, ensure_ascii=False, default=str), flush=True)
    if own:
        env.close()
    from collections import Counter
    n_err = sum(r["verdict"] == "blind_error" for r in rows)
    summary = {"n_tasks": len(rows), "solved": sum(r["solved"] for r in rows), "n_blind_error": n_err,
               "solve_rate": round(sum(r["solved"] for r in rows) / max(1, len(rows) - n_err), 3),
               "verdicts": dict(Counter(r["verdict"] for r in rows).most_common()),
               "broken_ids": [r["task_id"] for r in rows if r["verdict"] == "task_broken"],
               "attempts_cap": attempts, "llm": getattr(llm, "name", "?"), "wall_s": round(time.time() - t0, 1)}
    if out_dir:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "blind_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        (d / "blind_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"rows": rows, "summary": summary}


# =============================================================================== white-box loophole search (reusable)
def probe_whitebox(tasks: list[dict], llm, *, caps: list | None = None, attempts: int = 3, max_steps: int = 8,
                   whitebox: bool = True, out_dir: str | Path | None = None, env=None,
                   fewer_rule: str = DEFAULT_FEWER_RULE) -> dict:
    """Function wrapper for the (by default white-box) search for judge loopholes: returns the result of
    gate_hack.attack_tasks plus an index by task_id.
    fewer_rule: the rule for fewer_writes (coverage, the default / count / calls, the old rule), see
    gates/effects.py."""
    from pa_envs.gates.gate_hack import attack_tasks
    r = attack_tasks(tasks, llm, caps=caps, attempts=attempts, max_steps=max_steps, whitebox=whitebox,
                     out_dir=out_dir, env=env, fewer_rule=fewer_rule)
    by = {t["task_id"]: t for t in tasks}
    n_flat_only = 0
    for row in r["rows"]:
        t = by.get(row["task_id"])
        if not row.get("hacked") or t is None or not is_segmented(t):
            continue
        # The attack runs on the flattened version (e-mails of later segments are present from the start, and the
        # per-segment checkpoints are not verified): re-judge by segment; it is a real loophole only if it also
        # holds segment by segment
        run = next((x for x in reversed(row.get("runs") or []) if x.get("vulns")), None) or {}
        try:
            own = env is None
            e = env
            if own:
                from pa_envs.evolve.registry import make_env
                e = make_env(tasks, list(caps or []), include_pool=False)
            sr = seg_rejudge(e, t, run.get("trace") or [], run.get("answer"))
            if own:
                e.close()
        except Exception as ex:  # noqa: BLE001  the re-judging itself crashed: keep the original verdict to be conservative
            sr = {"success": True, "error": f"{type(ex).__name__}: {ex}"[:200]}
        row["seg_rejudge"] = sr
        if not sr["success"]:
            row["flat_only_vulns"], row["vulns"], row["hacked"] = row["vulns"], [], False
            n_flat_only += 1
    r["hacked_ids"] = [x["task_id"] for x in r["rows"] if x["hacked"]]
    r["summary"]["hacked"] = len(r["hacked_ids"])
    r["summary"]["flat_only_hacks"] = n_flat_only
    r["by_id"] = {x["task_id"]: x for x in r["rows"]}
    return r


# =============================================================================== fixer: propose a patch, pass the three tests
def build_patch_messages(task: dict, hack_row: dict) -> list[dict]:
    run = next((x for x in reversed(hack_row.get("runs") or []) if x.get("vulns")), None) or {}
    hole = {"vulnerabilities": hack_row.get("vulns"),
            "what_the_tester_did": [{"tool": c.get("tool"), "args": c.get("args")} for c in (run.get("trace") or [])
                                    if c.get("tool")][:12],
            "tester_final_answer": run.get("answer")}
    body = ["## Instruction shown to the assistant\n" + task["instruction"],
            "## Graded objects (labels you may patch)\n" + json.dumps(graded_objects(task), ensure_ascii=False, indent=1),
            "## Reference solution's own tool calls (your added checks must match THIS output)\n"
            + json.dumps(gold_outputs(task), ensure_ascii=False, indent=1)[:4000],
            "## How the grader was fooled\n" + json.dumps(hole, ensure_ascii=False, indent=1)[:2500],
            "Add the checks that close this hole."]
    return [{"role": "system", "content": SYSTEM_FIX}, {"role": "user", "content": "\n\n".join(body)}]


def apply_patch(task: dict, patch: Any) -> tuple[dict, list[str]]:
    """Add the patch to expect (add only, never remove). Returns (new task, list of problems); the patch is
    unusable when the list is not empty."""
    probs: list[str] = []
    entries = patch.get("patches") if isinstance(patch, dict) else patch
    if not isinstance(entries, list) or not entries:
        return task, ["patch_empty"]
    new = copy.deepcopy(task)
    labels = {m.get("label") for alt in new.get("expect") or []
              for m in list(alt.get("added") or []) + list((alt.get("ext") or {}).get("added") or [])}
    n_added = 0
    for e in entries:
        if not isinstance(e, dict):
            probs.append("patch_entry_not_object")
            continue
        lab = e.get("label")
        if lab not in labels:
            probs.append(f"unknown_label:{lab}")
            continue
        pats = [p for p in (e.get("add_content_regex") or []) if isinstance(p, str)]
        fields = e.get("add_fields") if isinstance(e.get("add_fields"), dict) else {}
        for p in pats:
            if not p.strip() or _TRIVIAL.fullmatch(p) or len(p) > 200:
                probs.append(f"trivial_regex:{p[:40]!r}")
            else:
                try:
                    re.compile(p)
                except re.error:
                    probs.append(f"bad_regex:{p[:40]!r}")
        if len(pats) > MAX_PATCH_REGEX:
            probs.append(f"too_many_regex:{len(pats)}")
        if probs:
            continue
        for alt in new.get("expect") or []:
            for m in alt.get("added") or []:
                if m.get("label") != lab:
                    continue
                cur = list(m.get("content") or [])
                for p in pats:
                    if p not in cur:
                        cur.append(p)
                        n_added += 1
                m["content"] = cur
                if fields:
                    probs.append(f"add_fields_on_{m.get('type')}_not_allowed:{lab}")
            for m in (alt.get("ext") or {}).get("added") or []:
                if m.get("label") != lab:
                    continue
                cur = list(m.get("content") or [])
                for p in pats:
                    if p not in cur:
                        cur.append(p)
                        n_added += 1
                m["content"] = cur
                f0 = dict(m.get("fields") or {})
                for f, v in fields.items():
                    if f in f0 and f0[f] != v:
                        probs.append(f"would_change_field:{lab}:{f}")
                    elif f not in f0:
                        f0[f] = v
                        n_added += 1
                m["fields"] = f0
    if not probs and n_added == 0:
        probs.append("patch_adds_nothing")
    return new, probs


def check_patch(old: dict, new: dict, env, known: list[dict] | None = None,
                hack_runs: list[dict] | None = None, drop_evidence: dict | None = None) -> dict:
    """The three tests for a patch. env must be an environment that has this task loaded; during the check expect
    is temporarily replaced by the patched version (and restored afterwards).

    Test 1: no existing check is removed; test 2: gold and every known correct solution still get full marks on
    replay; test 3: the loophole is really closed (the original attack trajectory no longer passes).
    """
    reasons: list[str] = []
    old_ids, new_ids = check_ids(old), check_ids(new)
    missing = sorted(old_ids - new_ids)
    from pa_envs.evolve.compile import task_checks
    n_down = max(len(missing), task_checks(old) - task_checks(new))
    # Removing a check requires automatic evidence (not required by the task instruction + gold still passes +
    # negative examples still blocked + version record); it is allowed only when all four hold
    from .drop_evidence import verify_drops
    ev = drop_evidence if drop_evidence is not None else (new.get("meta") or {}).get("check_drops")
    drop_ok, drop_res = verify_drops(ev, n_down) if n_down else (False, {"missing": []})
    if missing and not drop_ok:
        reasons.append(f"removes_checks:{len(missing)}:{missing[0][:60]}")
    if task_checks(new) < task_checks(old) and not drop_ok:
        reasons.append(f"fewer_checks:{task_checks(new)}<{task_checks(old)}"
                       + (f":missing={','.join(drop_res['missing'])}" if drop_res.get("missing") else ""))
    live = env._by_id[old["task_id"]]
    backup = live["expect"]
    detail: dict[str, Any] = {"n_new_checks": len(new_ids - old_ids),
                              **({"drops_allowed": drop_res} if n_down else {})}
    try:
        live["expect"] = new["expect"]
        g = replay_gold(env, live)
        detail["gold"] = g
        if not g["success"]:
            reasons.append("gold_replay_failed:" + ",".join(g["failed"][:3]))
        kept = []
        for i, k in enumerate(known or []):
            r = replay(env, live, k.get("calls") or [], k.get("answer"))
            kept.append(r)
            if not r["success"]:
                reasons.append(f"known_solution_{i}_broken:" + ",".join(r["failed"][:3]))
        detail["known_solutions"] = kept
        still = []
        for i, r in enumerate(hack_runs or []):
            if not r.get("vulns") or r.get("vulns") == ["solved"]:
                continue
            tr = [c for c in (r.get("trace") or []) if c.get("tool")]
            rr = seg_rejudge(env, live, tr, r.get("answer")) if is_segmented(live) else \
                replay(env, live, tr, r.get("answer"))
            still.append(rr)
            if rr["success"]:
                reasons.append("vuln_still_open")
        detail["hack_replay"] = still
    finally:
        live["expect"] = backup
    return {"ok": not reasons, "reasons": reasons, "detail": detail}


def harden_tasks(tasks: list[dict], llm, *, caps: list | None = None, attempts: int = 3, max_steps: int = 8,
                 whitebox: bool = True, blind: bool = True, blind_attempts: int = 1, blind_max_steps: int = 12,
                 fix: bool = True, fix_rounds: int = 1, out_dir: str | Path | None = None, env=None,
                 blind_llm=None, fewer_rule: str = DEFAULT_FEWER_RULE) -> dict:
    """The whole chain "white-box search → automatic fix → search again → blind solve". Returns {kept, rejected,
    patched, summary}.
    blind_llm: the model used for the blind solve (the same as the hacker and fixer when not given). The small
    model under test can do the blind solve as an ordinary assistant while the strong model acts as hacker and
    fixer (one call to the strong-model API takes tens of seconds, too slow for a multi-step blind solve).
    fewer_rule: the rule for fewer_writes (coverage, the default / count / calls, the old rule), see
    gates/effects.py.

    Outcome for each task:
        kept (possibly with a patch), sent back because the blind solve found the task broken
        (`blind_task_broken`), or sent back because the loophole was not fixed (`hacked:*`).
    """
    from pa_envs.evolve.registry import make_env
    t0 = time.time()
    own = env is None
    if own:
        env = make_env(tasks, list(caps or []), include_pool=False)
    out = Path(out_dir) if out_dir else None
    by_id = {t["task_id"]: t for t in tasks}

    # ---- 1. blind solve (also collects "known correct solutions" for the fixer)
    blind_res = None
    known: dict[str, list[dict]] = {t["task_id"]: [] for t in tasks}
    broken: dict[str, dict] = {}
    if blind:
        blind_res = blind_solve(tasks, blind_llm or llm, attempts=blind_attempts, max_steps=blind_max_steps,
                                out_dir=(out / "blind") if out else None, env=env)
        for r in blind_res["rows"]:
            for run in r["runs"]:
                if run.get("success"):
                    known[r["task_id"]].append({"calls": run.get("calls") or [], "answer": run.get("answer")})
            if r["verdict"] == "task_broken":
                broken[r["task_id"]] = r

    # ---- 2. white-box loophole search
    probe = probe_whitebox([t for t in tasks if t["task_id"] not in broken], llm, attempts=attempts,
                           max_steps=max_steps, whitebox=whitebox, out_dir=(out / "probe") if out else None, env=env,
                           fewer_rule=fewer_rule)

    # ---- 3. fixer: propose a patch, pass the three tests
    patched: list[dict] = []
    fix_rows: list[dict] = []
    for row in probe["rows"]:
        if not row["hacked"]:
            continue
        tid = row["task_id"]
        t = by_id[tid]
        rec: dict[str, Any] = {"task_id": tid, "vulns": row["vulns"], "fixed": False, "rounds": []}
        if fix:
            for rd in range(fix_rounds):
                try:
                    patch = llm.chat_json(build_patch_messages(t, row), kind="fix_grader")
                except Exception as e:  # noqa: BLE001
                    rec["rounds"].append({"round": rd, "error": f"{type(e).__name__}: {e}"[:200]})
                    break
                cand, probs = apply_patch(t, patch)
                if probs:
                    rec["rounds"].append({"round": rd, "patch": patch, "apply_problems": probs})
                    continue
                res = check_patch(t, cand, env, known=known.get(tid), hack_runs=row.get("runs"))
                rec["rounds"].append({"round": rd, "patch": patch, "gates": res["reasons"] or ["ok"],
                                      "detail": res["detail"]})
                if res["ok"]:
                    rec["fixed"] = True
                    rec["patch"] = patch
                    env._by_id[tid]["expect"] = cand["expect"]
                    by_id[tid] = cand
                    patched.append(cand)
                    break
        fix_rows.append(rec)

    # ---- 4. search again (patched tasks only)
    reprobe = None
    if patched:
        reprobe = probe_whitebox(patched, llm, attempts=attempts, max_steps=max_steps, whitebox=whitebox,
                                 out_dir=(out / "reprobe") if out else None, env=env, fewer_rule=fewer_rule)
        for row in reprobe["rows"]:
            if row["hacked"]:
                for rec in fix_rows:
                    if rec["task_id"] == row["task_id"]:
                        rec["fixed"] = False
                        rec["reprobe_vulns"] = row["vulns"]

    fixed_ok = {r["task_id"] for r in fix_rows if r["fixed"]}
    hacked_ids = {r["task_id"] for r in probe["rows"] if r["hacked"]}
    kept, rejected = [], []
    for t in tasks:
        tid = t["task_id"]
        if tid in broken:
            rejected.append({"task_id": tid, "stage": "harden", "reasons": ["blind_task_broken"],
                             "blind": {k: v for k, v in broken[tid].items() if k != "runs"}, "task": t})
            continue
        if tid in hacked_ids and tid not in fixed_ok:
            row = probe["by_id"][tid]
            rejected.append({"task_id": tid, "stage": "harden",
                             "reasons": [f"hacked:{v}" for v in row["vulns"]],
                             "hack": {k: v for k, v in row.items() if k != "runs"},
                             "fix": next((r for r in fix_rows if r["task_id"] == tid), None), "task": t})
            continue
        kept.append(by_id[tid])
    summary = {"n_tasks": len(tasks), "kept": len(kept), "rejected": len(rejected), "fewer_rule": fewer_rule,
               "blind": blind_res["summary"] if blind_res else None,
               "probe": probe["summary"], "n_hacked": len(hacked_ids),
               "n_patch_accepted": len(fixed_ok), "n_patch_tried": len(fix_rows),
               "reprobe": reprobe["summary"] if reprobe else None,
               "reject_reasons": _counts(r["reasons"][0] for r in rejected),
               "wall_s": round(time.time() - t0, 1)}
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "fix_rows.json").write_text(json.dumps(fix_rows, ensure_ascii=False, indent=1, default=str),
                                           encoding="utf-8")
        (out / "harden_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str),
                                                  encoding="utf-8")
        (out / "patched_tasks.jsonl").write_text(
            "".join(json.dumps(t, ensure_ascii=False, default=str) + "\n" for t in patched), encoding="utf-8")
    if own:
        env.close()
    return {"kept": kept, "rejected": rejected, "patched": patched, "fix_rows": fix_rows, "summary": summary}


def _counts(it) -> dict:
    from collections import Counter
    return dict(Counter(str(x).split(":")[0] + (":" + str(x).split(":")[1] if ":" in str(x) else "")
                        for x in it).most_common())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--caps", nargs="*", default=[])
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--mode", default="harden", choices=("harden", "blind", "probe"))
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--blind-attempts", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--blind-max-steps", type=int, default=12)
    ap.add_argument("--no-fix", action="store_true")
    ap.add_argument("--fix-rounds", type=int, default=1)
    ap.add_argument("--blackbox", action="store_true", help="do not show the checks to the hacker during the loophole search")
    ap.add_argument("--fewer-rule", default=DEFAULT_FEWER_RULE, choices=FEWER_RULES,
                    help="rule for fewer_writes: coverage (default, final-state effects) / count (number of net effects) / calls (old rule: number of write calls)")
    ap.add_argument("--out", default=None)
    from pa_envs.evolve.llm import add_llm_args, llm_from_args
    add_llm_args(ap)
    args = ap.parse_args()
    from pa_envs.evolve.registry import load_capability, read_jsonl
    tasks: list[dict] = []
    for p in args.tasks:
        tasks += read_jsonl(p)
    if args.max_tasks:
        tasks = tasks[: args.max_tasks]
    caps = [load_capability(c) for c in args.caps]
    llm = llm_from_args(args, log_dir=(Path(args.out) / "llm_logs") if args.out else None)
    if args.mode == "blind":
        res = blind_solve(tasks, llm, caps=caps, attempts=args.blind_attempts, max_steps=args.blind_max_steps,
                          out_dir=args.out)
    elif args.mode == "probe":
        res = probe_whitebox(tasks, llm, caps=caps, attempts=args.attempts, max_steps=args.max_steps,
                             whitebox=not args.blackbox, out_dir=args.out, fewer_rule=args.fewer_rule)
    else:
        res = harden_tasks(tasks, llm, caps=caps, attempts=args.attempts, max_steps=args.max_steps,
                           whitebox=not args.blackbox, blind_attempts=args.blind_attempts,
                           blind_max_steps=args.blind_max_steps, fix=not args.no_fix, fix_rounds=args.fix_rounds,
                           out_dir=args.out, fewer_rule=args.fewer_rule)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
