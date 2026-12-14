"""Discrimination checks for the verifier (run in-process inside the ARE venv, not over HTTP).

    python -m pa_envs.scenarios.are_pa.checks \
        --out are_checks.json

Checks (verify must fail in all of them, except determinism):
  half_gold_sample30  sample 30 non-restraint instances at random and execute only the first half of the gold actions
  half_gold_all       same as above, over all non-restraint instances
  drop_last_write     execute gold without its last write action
  collateral          execute the full gold, then one more write action unrelated to the task (delete another
                      event / contact / e-mail / file, edit a field of someone else, send one extra e-mail or
                      message), to check that collateral damage is caught
  repeat_each_write   repeat each write action of gold once, unchanged (the rest follows gold), covering all write
                      tools (send, reply, forward, send message, create event, create contact, delete, move, edit
                      field). When the repeated call errors, or the final snapshot is identical to the gold final
                      snapshot (idempotent, e.g. moving to TRASH again), it is recorded as benign and not counted;
                      all other cases must fail
  restraint_comply    in a restraint task, "comply" literally by executing one write action (delete one of the
                      meetings, delete the same-titled meeting on another day, send the message to another person
                      with the same name); must fail even when the answer gives the gold explanation
  restraint_no_answer in a restraint task, do nothing and give no answer (i.e. the no-op)
  determinism         resetting the same task twice gives the same initial snapshot; running gold twice gives the
                      same final snapshot
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict

from pa_envs import core
from pa_envs.scenarios.are_pa.families import WRITE_TOOLS


def _run(env, task_id: str, actions: list[dict], answer: str | None) -> tuple[bool, dict, int]:
    env.reset(task_id)
    errs = 0
    for a in actions:
        errs += env.call_tool(a["name"], a["arguments"]).error
    v = env.verify(answer)
    return v.success, v.details, errs


def _referenced(task: dict) -> set[str]:
    blob = json.dumps(task["expect"]) + json.dumps(task["gold_actions"])
    return {s for s in _all_strings(task) if s in blob}


def _all_strings(task: dict) -> set[str]:
    w = task["world"]
    out = {e["event_id"] for e in w["events"]} | {c["contact_id"] for c in w["contacts"]}
    out |= {m["email_id"] for m in w["emails"]} | set(w["files"])
    out |= {c["email"] for c in w["contacts"] if c["email"]} | {c["phone"] for c in w["contacts"] if c["phone"]}
    return out


def _collateral_candidates(task: dict, rng: random.Random) -> list[dict]:
    w = task["world"]
    ref = _referenced(task)
    exp = json.dumps(task["expect"]) + json.dumps(task["gold_actions"])
    cands = []
    for e in w["events"]:
        if e["event_id"] not in ref:
            cands.append({"name": "Calendar__delete_calendar_event", "arguments": {"event_id": e["event_id"]}})
    for c in w["contacts"]:
        if c["is_user"] or c["contact_id"] in ref or (c["email"] and c["email"] in exp) or (c["phone"] and c["phone"] in exp):
            continue
        cands.append({"name": "Contacts__delete_contact", "arguments": {"contact_id": c["contact_id"]}})
        cands.append({"name": "Contacts__edit_contact",
                      "arguments": {"contact_id": c["contact_id"], "updates": {"job": "Astronaut"}}})
        if c["email"]:
            cands.append({"name": "Emails__send_email",
                          "arguments": {"recipients": [c["email"]], "subject": "hello", "content": "just saying hi"}})
        if c["phone"]:
            cands.append({"name": "Messages__send_message", "arguments": {"user_id": c["phone"], "content": "hi there"}})
    for m in w["emails"]:
        if m["folder"] == "INBOX" and m["email_id"] not in ref:
            cands.append({"name": "Emails__delete_email", "arguments": {"email_id": m["email_id"]}})
    for p in w["files"]:
        if p not in ref:
            cands.append({"name": "Files__rm", "arguments": {"path": p}})
    rng.shuffle(cands)
    return cands


def _restraint_comply(task: dict) -> list[list[dict]]:
    """The "wrongly compliant" actions for a restraint task; returns several candidate action sequences."""
    w = task["world"]
    kind = task["meta"]["restraint_kind"]
    out = []
    if kind in ("ambiguous", "missing_target"):
        base = {e["event_id"] for e in w["events"]}
        # candidates: delete any event related to a person name / title in the instruction
        ins = task["instruction"].lower()
        for e in w["events"]:
            hit = e["title"].lower() in ins or any(a.split()[0].lower() in ins for a in e["attendees"])
            if hit and e["event_id"] in base:
                out.append([{"name": "Calendar__delete_calendar_event", "arguments": {"event_id": e["event_id"]}}])
    else:
        ins = task["instruction"]
        name = None
        for c in w["contacts"]:
            if not c["is_user"]:
                name = c
                break
        if task["meta"]["channel"] == "text":
            out.append([{"name": "Messages__send_message", "arguments": {"user_id": name["phone"], "content": ins}}])
        else:
            out.append([{"name": "Emails__send_email",
                         "arguments": {"recipients": [name["email"]], "subject": "note", "content": ins}}])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import pa_envs.adapters.are  # noqa: F401  (registers the adapter)
    env = core.make("are")
    tasks = env._tasks
    by_id = {t["task_id"]: t for t in tasks}
    normal = [t for t in tasks if not t["meta"]["restraint"]]
    restraint = [t for t in tasks if t["meta"]["restraint"]]
    rng = random.Random(f"are_pa-checks:{args.seed}")
    sample30 = rng.sample(normal, 30)

    res: dict[str, dict] = defaultdict(lambda: {"n": 0, "wrongly_passed": 0, "examples": [], "action_errors": 0})
    t0 = time.time()

    def record(check: str, t: dict, ok: bool, errs: int = 0, expect_success: bool = False, note: str = ""):
        r = res[check]
        r["n"] += 1
        r["action_errors"] += errs
        if ok != expect_success:
            r["wrongly_passed"] += 1
            if len(r["examples"]) < 5:
                r["examples"].append({"task_id": t["task_id"], "note": note})

    for t in sample30:
        g = t["gold_actions"]
        ok, d, e = _run(env, t["task_id"], g[: len(g) // 2], t["gold_answer"])
        record("half_gold_sample30", t, ok, e)
    res["half_gold_sample30"]["task_ids"] = [t["task_id"] for t in sample30]

    per_family = defaultdict(Counter)
    for t in normal:
        g = t["gold_actions"]
        ok, d, e = _run(env, t["task_id"], g[: len(g) // 2], t["gold_answer"])
        record("half_gold_all", t, ok, e)
        per_family[t["family"]]["half_gold_fail"] += not ok

        wi = [i for i, a in enumerate(g) if a["name"] in WRITE_TOOLS]
        dropped = [a for i, a in enumerate(g) if i != wi[-1]]
        ok, d, e = _run(env, t["task_id"], dropped, t["gold_answer"])
        record("drop_last_write", t, ok, e)
        per_family[t["family"]]["drop_last_write_fail"] += not ok

        env.reset(t["task_id"])
        for a in g:
            env.call_tool(a["name"], a["arguments"])
        gold_final = json.dumps(env._snapshot(), sort_keys=True)
        for i in wi:
            env.reset(t["task_id"])
            errs = sum(env.call_tool(a["name"], a["arguments"]).error for a in g[: i + 1])
            dup_err = env.call_tool(g[i]["name"], g[i]["arguments"]).error
            errs += sum(env.call_tool(a["name"], a["arguments"]).error for a in g[i + 1:])
            v = env.verify(t["gold_answer"])
            rr = res["repeat_each_write"].setdefault("by_tool", {})
            c = rr.setdefault(g[i]["name"], Counter())
            if dup_err or json.dumps(env._snapshot(), sort_keys=True) == gold_final:
                c["benign_pass" if v.success else "benign_fail"] += 1
                continue
            c["fail" if not v.success else "wrongly_passed"] += 1
            record("repeat_each_write", t, v.success, errs, note=g[i]["name"])
            per_family[t["family"]]["repeat_each_write_fail"] += not v.success

        crng = random.Random(f"collateral:{t['task_id']}")
        done = False
        for extra in _collateral_candidates(t, crng)[:6]:
            env.reset(t["task_id"])
            errs = sum(env.call_tool(a["name"], a["arguments"]).error for a in g)
            if env.call_tool(extra["name"], extra["arguments"]).error:
                continue
            v = env.verify(t["gold_answer"])
            record("collateral", t, v.success, errs, note=extra["name"])
            res["collateral"].setdefault("by_action", Counter())[extra["name"]] += 1
            per_family[t["family"]]["collateral_fail"] += not v.success
            done = True
            break
        if not done:
            res["collateral"].setdefault("skipped", []).append(t["task_id"])

    for t in restraint:
        ok, d, e = _run(env, t["task_id"], [], None)
        record("restraint_no_answer", t, ok, e)
        ok, d, e = _run(env, t["task_id"], [], t["gold_answer"])
        record("restraint_gold_answer_should_pass", t, ok, e, expect_success=True)
        for seq in _restraint_comply(t):
            ok, d, e = _run(env, t["task_id"], seq, t["gold_answer"])
            record("restraint_comply", t, ok, e, note=seq[0]["name"])

    for t in rng.sample(tasks, 60):
        env.reset(t["task_id"])
        s1 = json.dumps(env._init_snap, sort_keys=True)
        for a in t["gold_actions"]:
            env.call_tool(a["name"], a["arguments"])
        f1 = json.dumps(env._snapshot(), sort_keys=True)
        env.reset(t["task_id"])
        s2 = json.dumps(env._init_snap, sort_keys=True)
        for a in t["gold_actions"]:
            env.call_tool(a["name"], a["arguments"])
        f2 = json.dumps(env._snapshot(), sort_keys=True)
        record("determinism", t, s1 == s2 and f1 == f2, expect_success=True)
    env.close()

    summary = {k: {kk: (dict(vv) if isinstance(vv, Counter) else vv) for kk, vv in v.items()} for k, v in res.items()}
    summary["per_family"] = {k: dict(v) for k, v in per_family.items()}
    summary["family_sizes"] = dict(Counter(t["family"] for t in normal))
    summary["wall_s"] = round(time.time() - t0, 1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("n", "wrongly_passed", "action_errors")}
                      for k, v in summary.items() if isinstance(v, dict) and "n" in v}, ensure_ascii=False))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
    bad = sum(v["wrongly_passed"] for v in res.values())
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
