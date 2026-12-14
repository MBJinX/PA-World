"""Judging rule: **key intermediate environment states must be checked, but an order of actions that is not required
is not enforced**.

In detail: not only the final result counts, key intermediate environment states are checked too; but an order that
is not required is not enforced. Payment example: both payments must be made and any order passes; intermediate
values that depend on the order (the balance after each payment) are not checked, the final balance and each of the
two transactions are.

This module implements detection, repair and the gate for "any order passes":

1. `permuted_actions(steps)`: put the write steps that are **independent of each other** into another order
   (reversed). As soon as a later step uses something an earlier step created (an id or text of its output), the
   order is required by the task itself (add to cart before checkout); then None is returned and nothing is done.
2. `order_report(env, task, steps)`: rerun with the permuted actions; the run must be judged correct. If it is not,
   find the **order-dependent intermediate values** (fields the app computes and the assistant does not fill in as
   arguments, such as the `balance_after` recorded on each transaction), remove these fields from the checks
   (greedily, down to a minimal set), and confirm that both the permuted and the original order are judged correct.
   If that is not possible, the order of this task is truly required; the task is kept as it is and marked
   `order_sensitive`.
3. `gate_order_free(env, task)`: checked once more at the gate (tasks that were not compiled locally, or that come
   from a source other than the compiler, are checked too).

Why "remove the intermediate values" and not "do not check": the amount and the payee of each transaction are still
checked one by one (matched as a set, not by index), and the final account balance is checked by `modified` (which
reads the final state), so nothing about the money is relaxed; only snapshot values that vary with the order, such
as "the balance after this payment", are removed. Measured: 1 of 20 payment tasks (two transfers) and 3 of 20
shopping tasks (add to cart + checkout) are judged wrong after permutation; the payment task is a pure misjudgment,
the three shopping tasks have a truly required order.

Three further rules (without them "any order passes" holds for part of the tasks only): added records are claimed
per collection by maximum matching (capability.match_all); only ids newly generated in this episode are dropped and
nested volatile fields are not compared (capability.canon / is_minted); an order that the task instruction states
explicitly is not relaxed (stated_order). Before these rules, among 75 tasks accepted into the pool, 1 was judged
wrong when two bills were paid in the other order, 1 when two returns were permuted, and 3 "return + send a message"
tasks as soon as one extra read was made; all of them had been recorded as "order truly required" (order_sensitive)
and let through the gate.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

_LABEL_K = re.compile(r"^s(\d+)_")
_IDISH = re.compile(r"[A-Za-z0-9_\-:.@]{8,64}")   # id-like strings (no whitespace)


def _ids_added(s0: dict, s1: dict) -> set[str]:
    out: set[str] = set()
    for coll, objs in (s1 or {}).items():
        before = (s0 or {}).get(coll) or {}
        if isinstance(objs, dict):
            out |= {str(k) for k in set(objs) - set(before)}
    return out


def _out_tokens(out: Any) -> list[str]:
    """Fragments of a step's output that "may be used as an id later": a short output that looks like an id as a
    whole, plus id-like string values inside JSON.

    Only id shapes count (alphanumeric strings without whitespace; a `{$k}` placeholder is in practice used to pass
    an id). A value the blueprint writes itself, such as 'Dinner split', is not a dependency: it appears in both
    steps only because the task instruction asks for the same note on both payments.
    """
    s = "" if out is None else str(out)
    toks = []
    if _IDISH.fullmatch(s.strip()):
        toks.append(s.strip())
    try:
        j = json.loads(s)
    except (TypeError, ValueError):
        j = None
    stack = [j]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            stack += list(x.values())
        elif isinstance(x, list):
            stack += list(x)
        elif isinstance(x, str) and _IDISH.fullmatch(x):
            toks.append(x)
    return toks


def _args_text(args: Any) -> str:
    return json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)


def permuted_actions(steps: list[dict], stated_text: str = "") -> list[dict] | None:
    """Reverse the write steps that are independent of each other (read-only steps stay in place). Returns None when
    there is a dependency or fewer than two write steps.

    "Dependency" = the arguments of a later step contain **something an earlier step created**: the id of a new
    object (computed from the snapshots before / after), or an id-like string from the output of an earlier step that
    is neither in the task instruction nor in the world data. A value that is already in the instruction (payee
    address, note text) and appears in both steps is not a dependency: the instruction simply asks for the same
    thing in both.
    """
    writes = [i for i, st in enumerate(steps) if st["s0"] != st["s1"]]
    if len(writes) < 2:
        return None
    low = (stated_text or "").casefold()
    seen: list[str] = []
    for st in steps:
        txt = _args_text(st.get("args"))
        if any(p and p in txt for p in seen):
            return None                      # a later step uses the product of an earlier one: the task requires the order
        seen += sorted(_ids_added(st["s0"], st["s1"]))
        seen += [t for t in _out_tokens(st.get("out")) if t.casefold() not in low and t not in txt]
    order = list(steps)
    for i, st in zip(writes, [steps[i] for i in reversed(writes)]):
        order[i] = st
    return [{"name": st["tool"], "arguments": copy.deepcopy(st["args"])} for st in order]


def stated_text(task: dict) -> str:
    """Task instruction + world data: decides "was this value already in the task, or produced by an earlier step"."""
    return task.get("instruction", "") + "\n" + json.dumps(task.get("world") or {}, ensure_ascii=False, default=str)


# =============================================================================== run once and judge
def replay(env, task: dict, actions: list[dict], answer: str | None = None) -> dict:
    env.reset(task["task_id"])
    errs = 0
    for a in actions or []:
        errs += bool(env.call_tool(a["name"], a.get("arguments") or {}).error)
    final = env._snapshot()
    v = env.verify(task.get("gold_answer") if answer is None else answer)
    ms = v.details.get("milestones") or {}
    return {"success": bool(v.success), "milestones": ms, "errs": errs, "final": final,
            "failed": sorted(k for k, x in ms.items() if not x),
            "collateral": list(v.details.get("collateral") or [])}


def replay_steps(env, task: dict, actions: list[dict]) -> list[dict]:
    """With gold_actions only (no per-step snapshots from compile time), replay once to obtain the snapshots before
    and after every step."""
    env.reset(task["task_id"])
    steps = []
    for k, a in enumerate(actions or []):
        s0 = env._snapshot()
        r = env.call_tool(a["name"], a.get("arguments") or {})
        steps.append({"k": k, "tool": a["name"], "args": a.get("arguments") or {}, "s0": s0,
                      "s1": env._snapshot(), "out": r.output})
    env.verify(None)
    return steps


# =============================================================================== order-dependent intermediate values
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _agent_supplied(v: Any, args: dict | None) -> bool:
    """Whether the assistant fills this value in as a tool argument itself (amount, payee) or the app computes it
    (the balance after this payment, a status).

    Numbers are compared by value: 30 in the arguments and 30.0 in the record are the same number (otherwise the
    amount would be taken as computed by the app).
    """
    if args is None:
        return True
    txt = _args_text(args)
    if str(v).strip().casefold() in txt.casefold():
        return True
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return any(abs(float(x) - float(v)) < 1e-9 for x in _NUM.findall(txt))
    return False


def candidate_fields(task: dict, steps: list[dict]) -> list[tuple[int, str, str, str]]:
    """Fields that may be "order-dependent intermediate values": those fields of added ext records and of extension
    checks that are **computed by the app** (the assistant never passed this value as a tool argument, e.g. the
    balance after each payment). Returns [(index of the alternative, "ext"|"x", check label, field name), ...].

    Fields of "changes to existing records" (modified) are not candidates: removing one would turn that change into
    an "unplanned change". The right fix for such old tasks (compiled before the judge was fixed) is to recompile
    them from the blueprint: the new compiler neither writes auto-generated ids into checks nor counts them as
    collateral changes (capability.diff_ext)."""
    by_k = {st["k"]: st for st in steps}
    out = []
    for i, alt in enumerate(task.get("expect") or []):
        for m in ((alt.get("ext") or {}).get("added") or []):
            k = _LABEL_K.match(str(m.get("label") or ""))
            args = (by_k.get(int(k.group(1))) or {}).get("args") if k else None
            for f, v in (m.get("fields") or {}).items():
                if not _agent_supplied(v, args):
                    out.append((i, "ext", m.get("label"), f))
        for x in alt.get("xchecks") or []:
            k = _LABEL_K.match(str(x.get("label") or ""))
            args = (by_k.get(int(k.group(1))) or {}).get("args") if k else None
            for f, p in (x.get("fields") or {}).items():
                if not _agent_supplied((p or {}).get("value"), args):
                    out.append((i, "x", x.get("label"), f))
    return out


def drop_fields(task: dict, drop: list[tuple[int, str, str, str]]) -> dict:
    """Return expect without these fields (the argument is not modified)."""
    exp = copy.deepcopy(task.get("expect") or [])
    for i, kind, label, f in drop:
        if i >= len(exp):
            continue
        if kind == "ext":
            for m in ((exp[i].get("ext") or {}).get("added") or []):
                if m.get("label") == label:
                    (m.get("fields") or {}).pop(f, None)
        else:
            for x in exp[i].get("xchecks") or []:
                if x.get("label") == label:
                    (x.get("fields") or {}).pop(f, None)
    return exp


# The task instruction states the order explicitly ("pay Emma first, then Jamal"): that order is a user requirement,
# and the order-dependent intermediate values are the only evidence of the order, so they must not be removed
# (otherwise "A first, then B" tasks are relaxed to any order as well). Only the text between the argument values
# that are unique to each of the two steps and appear verbatim in the instruction (payee names etc.) is searched for
# a word that expresses an order; when the positions cannot be found it does not count (better relaxed than
# misjudged as ordered).
_ORDER_CUE = re.compile(r"\b(?:then|after(?:wards)?|before|first|next|later|once|followed\s+by)\b"
                        r"|先|再|然后|之后|以后|之前|接着|随后", re.I)


def _str_vals(x: Any) -> list[str]:
    if isinstance(x, dict):
        return [v for y in x.values() for v in _str_vals(y)]
    if isinstance(x, list):
        return [v for y in x for v in _str_vals(y)]
    return [x.strip()] if isinstance(x, str) and len(x.strip()) >= 3 else []


def stated_order(instruction: str, steps: list[dict], ks: list[int]) -> bool:
    """Whether the task instruction explicitly states the order of the steps listed in ks."""
    low = (instruction or "").casefold()
    by_k = {st["k"]: st for st in steps}
    vals = {k: set(_str_vals(by_k[k].get("args"))) for k in ks if k in by_k}
    pos = {}
    for k, vs in vals.items():
        own = [v for v in vs if all(v not in o for kk, o in vals.items() if kk != k)]
        hits = [low.find(v.casefold()) for v in own if v.casefold() in low]
        if hits:
            pos[k] = min(hits)
    ordered = sorted(pos.values())
    return any(_ORDER_CUE.search(instruction[a:b]) for a, b in zip(ordered, ordered[1:]))


def _set_expect(env, task: dict, expect: list[dict]) -> None:
    task["expect"] = expect
    if task["task_id"] in getattr(env, "_by_id", {}):
        env._by_id[task["task_id"]]["expect"] = expect


def order_report(env, task: dict, steps: list[dict] | None = None, *, prune: bool = True) -> dict:
    """Detection and repair for "any order passes". Modifies task["expect"] in place (it only removes order-dependent
    intermediate values; it adds nothing and relaxes no other check).

    status: skipped (no order to permute) / free (any order passes already) / pruned (passes once the intermediate
            values are removed) / sensitive (the task truly requires the order; kept as it is) / error (the permuted
            run raised errors)
    """
    steps = replay_steps(env, task, task.get("gold_actions") or []) if steps is None else steps
    acts = permuted_actions(steps, stated_text(task))
    if acts is None:
        return {"status": "skipped", "why": "single_write_or_dependent"}
    r = replay(env, task, acts)
    if r["errs"]:
        return {"status": "error", "why": f"permuted run had {r['errs']} tool errors", "failed": r["failed"][:6]}
    if r["success"]:
        return {"status": "free", "n_writes": sum(1 for st in steps if st["s0"] != st["s1"])}
    cands = candidate_fields(task, steps)
    if not prune or not cands:
        return {"status": "sensitive", "failed": r["failed"][:6], "n_candidates": len(cands)}
    ks = sorted({int(m.group(1)) for c in cands if (m := _LABEL_K.match(str(c[2])))})
    if stated_order(task.get("instruction", ""), steps, ks):
        return {"status": "sensitive", "why": "order_stated_in_instruction", "failed": r["failed"][:6],
                "n_candidates": len(cands)}
    orig = copy.deepcopy(task["expect"])
    _set_expect(env, task, drop_fields(task, cands))
    if not replay(env, task, acts)["success"]:
        _set_expect(env, task, orig)                       # still fails with everything removed: the order is truly required
        return {"status": "sensitive", "failed": r["failed"][:6], "n_candidates": len(cands)}
    keep: list[tuple[int, str, str, str]] = []
    for c in sorted(cands, key=lambda x: (x[0], str(x[2]), x[3])):   # greedy: add back every field that can be added back
        trial = [x for x in cands if x not in keep + [c]]
        _set_expect(env, task, drop_fields({"expect": orig}, trial))
        if replay(env, task, acts)["success"]:
            keep.append(c)
    dropped = [c for c in cands if c not in keep]
    _set_expect(env, task, drop_fields({"expect": orig}, dropped))
    ok_perm = replay(env, task, acts)["success"]
    ok_gold = replay(env, task, task.get("gold_actions") or [])["success"]
    if not (ok_perm and ok_gold):
        _set_expect(env, task, orig)
        return {"status": "sensitive", "failed": r["failed"][:6], "n_candidates": len(cands)}
    return {"status": "pruned", "dropped": [f"{c[2]}.{c[3]}" for c in dropped],
            "n_writes": sum(1 for st in steps if st["s0"] != st["s1"])}


# =============================================================================== gate
def gate_order_free(env, task: dict) -> list[str]:
    """Gate: with the independent write steps in another order, gold must still be judged correct. Tasks that are
    marked order_sensitive are let through (their order is truly required, e.g. add to cart before checkout).
    Returns the list of problems (empty = passed)."""
    rep = order_report(env, task, prune=False)
    if rep["status"] in ("skipped", "free", "error"):
        return []        # error = the permuted run does not work, so the order was required anyway (dependency not detected statically)
    if (task.get("meta") or {}).get("order_sensitive"):
        return []
    return [f"order_dependent_check:{','.join(rep.get('failed') or [])[:120]}"]
