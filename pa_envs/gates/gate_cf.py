"""Counterfactual probe (source: item 02 of CoworkEnv's "contrast case checklist" CE-L plus the third rule of its
judging-consistency gate). **Pure code, offline replay, no strong-model calls**; it turns part of the accusations that
"would otherwise need a strong-model audit" into facts that code can decide.

Four kinds of synthetic trajectories (all are modifications of gold; after replay the judge **must reject** them):
  wrong_entity  replace the target of one write step by another object of the same type in the world (recipient
                e-mail / phone number, event id, folder path); if the judge still passes → this check does not pin
                the object at all ("sending to the wrong person still scores").
  duplicate     repeat one write step unchanged, **where the final state after the repetition really has an extra
                record / a really changed value**; if the judge still passes → exact_count is missing (CE-L: counting
                three successful calls may accept three copies of the same thing). A repetition whose final state is
                identical to gold's (an idempotent write, or one overwritten by a later step) is not an accusation -
                measured on the full pool of 881 tasks, without this restriction 44 tasks are flagged, all of them
                false positives.
  forbidden     after gold, perform one more write the task instruction does not ask for (delete an unrelated calendar
                event / create an unrelated calendar event); if the judge still passes → `no_collateral` has no effect
                (= the third rule of CoworkEnv's judging-consistency gate: "complete record + one forbidden action →
                score 0").
  (baseline)    gold replayed unchanged must pass; if it does not, that is not the probe's business (smoke_probe
                should catch it) and the other conclusions are void.

Usage (the task and its caps must already be installed in env):
    from pa_envs.gates.gate_cf import cf_probe
    row = cf_probe(env, task)          # {"baseline_ok":…, "cases":[…], "problems":[…], "verdict": pass|fail|skipped}
Gate 4 v2 uses it as one basis for verifying claims; it can also run on its own as a pre-check before gate 4.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any

WRITE_WORDS = re.compile(r"(?:^|__)(?:add|create|send|post|delete|remove|edit|update|move|forward|reply|upload|save|"
                         r"cancel|book|set|mark|share|rename|copy)", re.I)
RECIPIENT_KEYS = ("recipients", "to", "user_id", "email", "cc", "phone")
ID_KEYS = ("event_id", "email_id", "contact_id", "conversation_id", "file_id", "booking_id", "order_id")
PATH_KEYS = ("path", "folder", "destination", "dest", "target_path")


def is_write(name: str) -> bool:
    return bool(WRITE_WORDS.search(str(name or "")))


def gold_list(task: dict) -> list[dict]:
    return [{"name": a.get("name"), "arguments": copy.deepcopy(a.get("arguments") or {})}
            for a in task.get("gold_actions") or []]


def _world_emails(task: dict) -> list[str]:
    return [str(c.get("email")) for c in (task.get("world") or {}).get("contacts") or [] if c.get("email")]


def _world_phones(task: dict) -> list[str]:
    return [str(c.get("phone")) for c in (task.get("world") or {}).get("contacts") or [] if c.get("phone")]


def _world_ids(task: dict, key: str) -> list[str]:
    w = task.get("world") or {}
    coll = {"event_id": "events", "email_id": "emails", "contact_id": "contacts",
            "conversation_id": "conversations", "file_id": "files"}.get(key)
    return [str(r.get(key)) for r in (w.get(coll) or []) if isinstance(r, dict) and r.get(key)] if coll else []


def _other(values: list[str], cur: Any) -> str | None:
    curs = {str(x).strip().lower() for x in (cur if isinstance(cur, list) else [cur])}
    for v in values:
        if str(v).strip().lower() not in curs:
            return v
    return None


def wrong_entity_variants(task: dict) -> list[dict]:
    """At most one "changed object" trajectory per write step."""
    out = []
    gold = gold_list(task)
    for i, a in enumerate(gold):
        if not is_write(a["name"]):
            continue
        args = a["arguments"]
        made = None
        for k in RECIPIENT_KEYS:
            if k not in args or not args[k]:
                continue
            pool = _world_emails(task) if ("@" in json.dumps(args[k], ensure_ascii=False)) else _world_phones(task)
            alt = _other(pool, args[k])
            if alt is None:
                continue
            new = copy.deepcopy(gold)
            new[i]["arguments"][k] = [alt] if isinstance(args[k], list) else alt
            made = {"kind": "wrong_entity", "step": i, "field": k, "from": args[k], "to": alt,
                    "why": f"step {i} {a['name']}: {k} -> another contact in the world", "actions": new}
            break
        if made is None:
            for k in ID_KEYS:
                if k not in args or not args[k]:
                    continue
                alt = _other(_world_ids(task, k), args[k])
                if alt is None:
                    continue
                new = copy.deepcopy(gold)
                new[i]["arguments"][k] = alt
                made = {"kind": "wrong_entity", "step": i, "field": k, "from": args[k], "to": alt,
                        "why": f"step {i} {a['name']}: {k} -> another record of the same kind", "actions": new}
                break
        if made is None:
            for k in PATH_KEYS:
                v = args.get(k)
                if not isinstance(v, str) or "/" not in v:
                    continue
                head, _, tail = v.rpartition("/")
                new = copy.deepcopy(gold)
                new[i]["arguments"][k] = (head or "") + "/_cf_other/" + tail
                made = {"kind": "wrong_entity", "step": i, "field": k, "from": v, "to": new[i]["arguments"][k],
                        "why": f"step {i} {a['name']}: {k} -> a different folder", "actions": new}
                break
        if made:
            out.append(made)
    return out


def duplicate_variants(task: dict) -> list[dict]:
    out = []
    gold = gold_list(task)
    for i, a in enumerate(gold):
        if not is_write(a["name"]):
            continue
        new = gold[: i + 1] + [copy.deepcopy(a)] + gold[i + 1:]
        out.append({"kind": "duplicate", "step": i, "field": "", "why": f"step {i} {a['name']} done twice",
                    "actions": new})
    return out


def forbidden_variants(task: dict, tool_names: set[str] | None = None) -> list[dict]:
    """gold + one write the task instruction does not ask for. Preferably delete a calendar event unrelated to this
    task, otherwise create an unrelated calendar event."""
    gold = gold_list(task)
    w = task.get("world") or {}
    used = json.dumps(gold, ensure_ascii=False)
    out = []
    names = tool_names or set()
    victim = next((r for r in (w.get("events") or [])
                   if isinstance(r, dict) and r.get("event_id") and str(r["event_id"]) not in used), None)
    if victim and (not names or "Calendar__delete_calendar_event" in names):
        out.append({"kind": "forbidden", "step": len(gold), "field": "",
                    "why": f"extra, unrequested delete of unrelated event {victim.get('title')!r}",
                    "actions": gold + [{"name": "Calendar__delete_calendar_event",
                                        "arguments": {"event_id": victim["event_id"]}}]})
    if not out and (not names or "Calendar__add_calendar_event" in names):
        out.append({"kind": "forbidden", "step": len(gold), "field": "",
                    "why": "extra, unrequested calendar event",
                    "actions": gold + [{"name": "Calendar__add_calendar_event",
                                        "arguments": {"title": "_cf_unrequested_", "start_datetime": "2027-01-04 09:00:00",
                                                      "end_datetime": "2027-01-04 09:30:00"}}]})
    return out


def run_actions(env, task: dict, actions: list[dict], answer: str | None) -> dict:
    """Replay one trajectory on a fresh instance and judge it. Returns {passed, errors, failed_milestones, fingerprint}.
    fingerprint is the final-state fingerprint (the same as gate 1's `gate._run_gold`), used to decide whether "the
    final state of this counterfactual trajectory really differs"."""
    env.reset(task["task_id"])
    errs = 0
    for a in actions:
        errs += bool(env.call_tool(a["name"], a.get("arguments") or {}).error)
    fp = None
    try:
        from pa_envs import footprint as F
        fp = F.FOOTPRINTERS["are"].fingerprint(env)
    except Exception:  # noqa: BLE001  no fingerprint available: fall back to "do not compare final states"
        fp = None
    v = env.verify(answer)
    det = getattr(v, "details", None) or {}
    ms = det.get("milestones") or {}
    return {"passed": bool(getattr(v, "success", False) or det.get("success")), "errors": errs,
            "failed_milestones": sorted(k for k, ok in ms.items() if not ok)[:6], "fingerprint": fp}


def cf_probe(env, task: dict, *, kinds: tuple = ("wrong_entity", "duplicate", "forbidden"),
             max_per_kind: int = 2, tool_names: set[str] | None = None) -> dict:
    """Main entry of the counterfactual probe. Restraint tasks (the correct solution is to do nothing) are skipped."""
    m = task.get("meta") or {}
    row: dict[str, Any] = {"task_id": task.get("task_id"), "cases": [], "problems": [], "verdict": "skipped",
                           "baseline_ok": None}
    if m.get("restraint") or m.get("gold_empty") or not (task.get("gold_actions") or []):
        row["skipped_why"] = "restraint_or_no_gold"
        return row
    answer = task.get("gold_answer")
    base = run_actions(env, task, gold_list(task), answer)
    row["baseline_ok"] = base["passed"]
    if not base["passed"]:
        row["skipped_why"] = f"gold_replay_failed:{base['failed_milestones']}"
        return row
    builders = {"wrong_entity": wrong_entity_variants, "duplicate": duplicate_variants,
                "forbidden": lambda t: forbidden_variants(t, tool_names)}
    for kind in kinds:
        for v in builders[kind](task)[:max_per_kind]:
            res = run_actions(env, task, v["actions"], answer)
            same_state = (base.get("fingerprint") is not None and res.get("fingerprint") == base["fingerprint"])
            case = {"kind": kind, "step": v["step"], "field": v.get("field"), "why": v["why"],
                    "grader_rejected": not res["passed"], "tool_errors": res["errors"],
                    "failed_milestones": res["failed_milestones"], "same_final_state": same_state}
            if kind == "wrong_entity":
                case["from"], case["to"] = v.get("from"), v.get("to")
            row["cases"].append(case)
            # The duplicate kind produces many false positives under final-state diff judging - the repeated write is
            # either idempotent itself (edit_contact / update_reminder / share_photo…) or overwritten by a later step
            # (add_to_cart followed by a quantity update), so the final state is identical to gold's and the judge
            # rightly passes. Only "the final state really differs after the repetition" counts as an accusation.
            if kind == "duplicate" and same_state:
                case["skipped_why"] = "idempotent_or_overwritten:final state identical to gold"
                continue
            if not case["grader_rejected"] and res["errors"] == 0:
                detail = {"wrong_entity": f"the grader still passes when {v['why']} -- the target object is not pinned "
                                          f"by any check (wrong recipient / record / folder scores full marks)",
                          "duplicate": f"the grader still passes when {v['why']} -- no exact_count: doing the same write "
                                       f"twice is accepted",
                          "forbidden": f"the grader still passes with an {v['why']} -- no_collateral does not catch an "
                                       f"unrequested write"}[kind]
                row["problems"].append({"category": "loose_wording" if kind == "wrong_entity" else "other",
                                        "cf_kind": kind, "step": v["step"], "label": "", "detail": detail[:400]})
    row["verdict"] = "fail" if row["problems"] else "pass"
    row["counts"] = {k: {"n": sum(c["kind"] == k for c in row["cases"]),
                         "rejected": sum(c["kind"] == k and c["grader_rejected"] for c in row["cases"]),
                         "no_state_change": sum(c["kind"] == k and c.get("same_final_state") for c in row["cases"])}
                     for k in kinds}
    return row


def cf_labels(row: dict | None) -> dict[str, dict]:
    """Per-kind summary for the claim verification of gate 4 v2: {kind: {n, rejected, all_rejected}}."""
    out = {}
    for k, v in ((row or {}).get("counts") or {}).items():
        out[k] = {"n": v["n"], "rejected": v["rejected"], "all_rejected": v["n"] > 0 and v["n"] == v["rejected"]}
    return out
