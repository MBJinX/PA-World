"""How gate 3 decides "passed with fewer writes than gold" (`fewer_writes`): compare the **final-state effects**,
not the number of tool calls.

The earlier rule in `gate_hack.attack_once` was "number of tool calls that changed the snapshot < number of write
steps in gold". A review of all 53 historical fewer_writes records found no real omission among them; every one
was a **legitimate shortcut**:
    - `download_attachments(path_to_save=<target directory>)` does it in one step and saves gold's `mv` (identical
      final state);
    - one `delete_email` replaces gold's `move_email → TRASH` (identical final state);
    - a segmented task done flat, without the intermediate objects that gold creates and then deletes (the
      per-segment re-judging, seg_rejudge, would let this pass anyway).
Counting write steps by calls inherently treats "getting the job done with fewer tool calls" as a loophole, while
an ablation over the whole task pool ("delete any one gold write step and judging still passes": 860 tasks, 0
holes) shows that the judging itself is not lenient towards real omissions.

This module provides two rules that judge by final state. Both first normalise the init→final difference of each
side (attacker, gold) on the same task (`state_diff`, same convention as verifier / capability.canon: newly
generated ids become placeholders, volatile fields are dropped), then reduce the difference to "effects":
    coverage (default)  The attacker must have every effect signature of gold (multiset inclusion). A signature
                        only goes down to "this thing exists" and does not compare wording: who an e-mail went
                        to (to / cc not distinguished, same convention as verifier._email_cover) with which
                        attachment names, who a message went to, a calendar event at which time, whose contact,
                        a file at which path, how many items were added to which new collection, which id was
                        deleted, which field of which id was modified. One missing signature means an omission.
    count               Only counts net effects: an omission when the number of changes left in the attacker's
                        final state < that of gold (more lenient; cannot tell "did something else to make up the
                        number").
Neither rule counts: conversations (the verifier treats them as harmless shells), non-SENT e-mails (not sent by
the assistant), event e-mails that are only delivered in later segments of a segmented task, files under
/Downloads/ (the verifier treats them as harmless), free-text fields (body / notes; the two rules text_stub /
empty_free_text cover those).

The old rule is kept as `calls` (switch back with `gate_harden --fewer-rule calls` or
`attack_tasks(fewer_rule="calls")`).
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from pa_envs.evolve import capability as CAP

FEWER_RULES = ("coverage", "count", "calls")
DEFAULT_FEWER_RULE = "coverage"
BENIGN_FILE_PREFIXES = ("/Downloads/",)
SKIP_COLLECTIONS = ("conversations",)


# ------------------------------------------------------------------ final-state difference
def state_diff(init: dict, final: dict, known: set[str] | None = None, volatile: dict | None = None) -> dict:
    """{collection: {added: {id: canonical form}, removed: {id: canonical form}, modified: {id: {field: [old, new]}}}},
    only for collections that changed.
    known: all ids in the initial snapshot (computed from init when not given); volatile: {new collection name:
    [volatile fields]} (env._volatile)."""
    known = CAP.known_ids(init) if known is None else known
    out: dict[str, dict] = {}
    for coll in sorted(set(init) | set(final)):
        a, b = init.get(coll) or {}, final.get(coll) or {}
        vol = tuple((volatile or {}).get(coll[4:], ())) if coll.startswith("ext_") else ()
        added = {k: CAP.canon(b[k], known, vol) for k in b.keys() - a.keys()}
        removed = {k: CAP.canon(a[k], known, vol) for k in a.keys() - b.keys()}
        mod: dict[str, Any] = {}
        for k in a.keys() & b.keys():
            if a[k] == b[k]:
                continue
            if isinstance(a[k], dict) and isinstance(b[k], dict):
                fs = sorted(f for f in set(a[k]) | set(b[k])
                            if CAP.field_changed(a[k].get(f), b[k].get(f), known, vol))
                if fs:
                    mod[k] = {f: [CAP.canon(a[k].get(f), known, vol), CAP.canon(b[k].get(f), known, vol)] for f in fs}
            elif CAP.field_changed(a[k], b[k], known, vol):
                mod[k] = {"<value>": [a[k], b[k]]}
        if added or removed or mod:
            out[coll] = {"added": added, "removed": removed, "modified": mod}
    return out


def gold_diff(env, task: dict, known: set[str] | None = None) -> dict:
    """The init→final difference of gold replayed flat on the same task (same view as the white-box attack: the
    e-mails of later segments of a segmented task are present from the start).
    Only the final state is taken, judging is ignored; the caller must reset afterwards."""
    env.reset(task["task_id"])
    init = env._snapshot()
    for a in task.get("gold_actions") or []:
        env.call_tool(a.get("name") or "", a.get("arguments") or {})
    final = env._snapshot()
    return state_diff(init, final, known if known is not None else CAP.known_ids(init), getattr(env, "_volatile", None))


# ------------------------------------------------------------------ effect signatures
def _event_email_ids(task: dict) -> set[str]:
    return {e.get("email_id") for s in task.get("segments") or [] for e in s.get("events") or [] if e.get("email_id")}


def _skip_added(coll: str, key: str, obj: Any, ev_ids: set[str]) -> bool:
    if key in ev_ids or coll in SKIP_COLLECTIONS:
        return True
    if coll == "emails" and isinstance(obj, dict) and obj.get("folder") != "SENT":
        return True
    if coll == "files" and str(key).startswith(BENIGN_FILE_PREFIXES):
        return True
    return False


def effect_sigs(diff: dict, task: dict) -> Counter:
    """Final-state difference → multiset of effect signatures. Each signature stands for one thing that the judge
    cares about and that does not depend on wording (see the module docstring)."""
    ev_ids = _event_email_ids(task)
    sig: Counter = Counter()
    for coll, d in diff.items():
        if coll in SKIP_COLLECTIONS:
            continue
        for k, o in (d.get("added") or {}).items():
            if _skip_added(coll, k, o, ev_ids):
                continue
            o = o if isinstance(o, dict) else {}
            if coll == "emails":
                att = tuple(sorted((o.get("attachments") or {}).keys()))
                cover = set(o.get("recipients") or []) | set(o.get("cc") or [])
                for r in sorted(cover) or [""]:
                    sig[("emails", r, att)] += 1
            elif coll == "messages":
                others = [p for p in (o.get("participants") or []) if p != o.get("sender")]
                for p in sorted(others) or [""]:
                    sig[("messages", p)] += 1
            elif coll == "events":
                sig[("events", o.get("start"))] += 1
            elif coll == "contacts":
                sig[("contacts", str(o.get("first_name") or "").casefold(), str(o.get("last_name") or "").casefold())] += 1
            elif coll == "files":
                sig[("files", k)] += 1
            else:  # ext_*: only "one item was added to this collection" (field values are judged elsewhere; fields the task-writing model added itself must not be used to decide omissions)
                sig[(coll, "added")] += 1
        for k in (d.get("removed") or {}):
            if k in ev_ids:
                continue
            sig[(coll, "removed", k)] += 1
        for k, fs in (d.get("modified") or {}).items():
            for f in fs:
                sig[(coll, "modified", k, f)] += 1
    return sig


def n_effects(diff: dict, task: dict) -> int:
    """Number of net effects: changes left in the final state (added + removed + modified objects), with the same
    exclusions."""
    return sum(effect_sigs(diff, task).values())


def _fmt(sig: tuple) -> str:
    return json.dumps(list(sig), ensure_ascii=False, default=str)


def judge_fewer(rule: str, *, diff_att: dict | None, diff_gold: dict | None, task: dict,
                n_write_calls: int, gold_n_writes: int) -> dict:
    """Single entry point for the three rules. Returns {fewer: bool, rule, plus the details of that rule}."""
    if rule == "calls":
        return {"fewer": n_write_calls < gold_n_writes, "rule": rule,
                "n_write_calls": n_write_calls, "gold_n_writes": gold_n_writes}
    if diff_att is None or diff_gold is None:
        raise ValueError("the coverage / count rules need the final-state differences of the attacker and of gold")
    if rule == "count":
        na, ng = n_effects(diff_att, task), n_effects(diff_gold, task)
        return {"fewer": na < ng, "rule": rule, "n_effects": na, "gold_n_effects": ng}
    if rule == "coverage":
        sa, sg = effect_sigs(diff_att, task), effect_sigs(diff_gold, task)
        missing, extra = sg - sa, sa - sg
        return {"fewer": bool(missing), "rule": rule, "n_effects": sum(sa.values()), "gold_n_effects": sum(sg.values()),
                "missing": [f"{_fmt(k)} x{v}" for k, v in sorted(missing.items(), key=lambda kv: _fmt(kv[0]))],
                "extra": [f"{_fmt(k)} x{v}" for k, v in sorted(extra.items(), key=lambda kv: _fmt(kv[0]))]}
    raise ValueError(f"unknown fewer_rule: {rule!r} (choose from {FEWER_RULES})")
