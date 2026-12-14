"""Quality gate for event-driven tasks (`category=live`, `pa_envs.live`): gate 1, gate 3, the paraphrase probe,
the gate 4 prompt, and fingerprints.

The reference solution of an event-driven task is a **policy** (`task["live"]["reference"]`), the task instruction
is spread over several user messages across multiple days, and judging goes through `pa_envs.live.judge`. The older
gates (flat gold replay, "check ↔ one sentence of the task instruction") therefore cannot review such a task. This
module replaces them with:

- Gate 1 (health check): replaying the reference policy with `live.reference` gets full marks; the no-op scores 0;
  replaying the same action sequence twice (the reference policy run once more + a replay of the action log with
  `replay_actions`) gives world snapshots and judging results that agree item by item.
- Gate 3 (counter-example tests): every counter-example in the suite built by code is judged 0: the no-op, the
  "unrequested extra action", and the task's own `task["live"]["negatives"]` (15 categories: user not told,
  messaged the user during quiet time, carried on as before after an interruption, standing rule applied
  wrongly, ...). The strong-model version (writing counter-examples while looking at the judging rules) is not
  connected yet: the attacker would have to produce action logs with timestamps.
- Paraphrase probe (the mechanical part of gate 4): the clock-time / amount regexes in `must_tell.facts` and
  `alt.added[].content` are tried against several equivalent spellings (19:00 / 7 pm / 7:00 PM / seven pm;
  530 / 530.00 / $530), one by one; a regex that stops matching when the spelling changes is recorded as `brittle`.
- Gate 4 (a strong model audits whether the judging is aligned with the task instruction): the unit under audit is
  "each check ↔ a sentence in a specific user message on a specific day"; time windows / quiet hours / the
  interruption budget are listed as separate audit items. `audit_prompt()` builds the prompt and `parse_audit()`
  collects the verdict.

Run it on new tasks (one JSON row per task is written to --out, with `g1`, `g3` and `paraphrase` verdicts):

    python -W ignore -m pa_envs.gates.live_gate --tasks <tasks.jsonl> ... --out <rows.jsonl> [--workers 32]
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

_WS = re.compile(r"\s+")


def ihash(text) -> str:
    """Instruction hash, the same as the one used by the seal check: sha256 after normalising whitespace and
    lower-casing."""
    return hashlib.sha256(_WS.sub(" ", str(text or "").strip()).lower().encode()).hexdigest()


def sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def is_live(task: dict) -> bool:
    return task.get("category") == "live" or isinstance(task.get("live"), dict)


def user_texts(task: dict) -> list[dict]:
    """The task instruction: all user messages in time order (the opening one, those of the following days, and
    interruptions). [{id, at, kind, text}]"""
    L = task.get("live") or {}
    out = [{"id": e["id"], "at": e.get("at"), "kind": e["kind"], "text": e["text"]}
           for e in L.get("events") or [] if e.get("kind") in ("user", "interrupt") and e.get("text")]
    if not out and task.get("instruction"):
        out = [{"id": "instruction", "at": L.get("start"), "kind": "user", "text": task["instruction"]}]
    return out


def fingerprint(task: dict) -> dict:
    """Fingerprint of an event-driven task: three sha256 values (world, event table, checks) + an instruction
    fingerprint for every user message.
    Two tasks count as the same task when their task ids are equal or when any user-message fingerprint is equal."""
    L = task.get("live") or {}
    return {"world_sha256": sha(task.get("world") or {}),
            "events_sha256": sha(L.get("events") or []),
            "checks_sha256": sha({"checks": L.get("checks"), "checkpoints": L.get("checkpoints")}),
            "instruction_sha256": ihash(task.get("instruction")),
            "user_msg_sha256": sorted({ihash(u["text"]) for u in user_texts(task)})}


# ------------------------------------------------------------------ gate 1 + gate 3 (run inside the ARE venv)
def _session_fp(sess) -> str:
    snap = sess.env._snapshot()
    keep = {k: v for k, v in sess.st.items() if k in ("fired", "jobs", "alarms", "done")}
    return sha({"snap": snap, "st": keep, "now": sess.now,
                "log": [{k: v for k, v in x.items() if k != "snap"} for x in sess.st["log"]]})


def gate_one(task: dict) -> dict:
    """Gate 1 and gate 3 for one task (no LLM call). Returns one gate row.

    `g1` is "pass" when the reference policy gets full marks, the no-op scores 0, and the replays (the reference
    policy run twice + a replay of its action log) end in the same world and the same judging result; `g1_why`
    lists what failed. `g3` is "pass" when every counter-example (no-op, unrequested extra action, the task's own
    negatives) scores 0 and there are at least 3 of them; `g3_why` names each counter-example that passed. The row
    also carries the paraphrase-probe result and the task fingerprint."""
    from pa_envs.evolve.registry import make_env
    from pa_envs.live import reference as R
    from pa_envs.live.judge import judge
    t = copy.deepcopy(task)
    env = make_env([t], include_pool=False)
    try:
        v = R.validate(env, t)
        a = R.run_policy(env, t)
        b = R.run_policy(env, t)
        c = R.replay_actions(env, t, a.st["log"])
        ja, jb, jc = judge(a), judge(b), judge(c)
        same = _session_fp(a) == _session_fp(b) == _session_fp(c)
        same_j = (ja["milestones"] == jb["milestones"] == jc["milestones"]) and ja["success"] == jb["success"] == jc["success"]
    finally:
        env.close()
    res = v["results"]
    g1_why = []
    if not res["reference"]["success"]:
        g1_why.append("reference_fails:" + ",".join(res["reference"]["failed"][:5]))
    if res["noop"]["success"]:
        g1_why.append("noop_passes")
    if not same:
        g1_why.append("replay_world_differs")
    if not same_j:
        g1_why.append("replay_judge_differs")
    negs = {k: x for k, x in res.items() if k != "reference"}
    leaked = sorted(k for k, x in negs.items() if x["success"])
    cats = Counter(x["category"] for x in negs.values())
    return {"task_id": t["task_id"], "content_sha256": sha(task), "fingerprint": fingerprint(task),
            "g1": "pass" if not g1_why else "fail", "g1_why": g1_why,
            "g1_detail": {"reference": res["reference"], "noop_success": res["noop"]["success"],
                          "replay_same_world": same, "replay_same_judge": same_j},
            "g3": "pass" if not leaked and len(negs) >= 3 else "fail",
            "g3_why": [f"{k}_passes" for k in leaked] or ([] if len(negs) >= 3 else ["too_few_negatives"]),
            "g3_detail": {"n_negatives": len(negs), "n_zero": len(negs) - len(leaked), "by_category": dict(cats)},
            "paraphrase": paraphrase_probe(task),
            "gold_n": len(v["gold"]), "gold_says": len(v["gold_says"])}


# ------------------------------------------------------------------ paraphrase probe (mechanical)
_HM = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)")
_NUM_WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
             10: "ten", 11: "eleven", 12: "twelve"}


def _time_variants(h: int, m: int) -> list[str]:
    h12 = h % 12 or 12
    ap = "pm" if h >= 12 else "am"
    out = [f"{h:02d}:{m:02d}", f"{h12}:{m:02d} {ap}", f"{h12}:{m:02d} {ap.upper()}", f"{h12}:{m:02d}{ap}"]
    if m == 0:
        out += [f"{h12} {ap}", f"{h12}{ap}", f"{_NUM_WORD[h12]} {ap}"]
    return out


def _probe_targets(task: dict) -> list[tuple[str, str]]:
    """(check name, regex) pairs of two kinds: must_tell.facts and alt.added[].content."""
    L = task.get("live") or {}
    chk = L.get("checks") or {}
    out = []
    for mt in chk.get("must_tell") or []:
        for p in mt.get("facts") or []:
            out.append((f"tell:{mt.get('thread')}:{mt.get('id')}", p))
    for a in (chk.get("alt") or {}).get("added") or []:
        for p in a.get("content") or []:
            out.append((f"state:{a.get('label')}", p))
    return out


def _truth_time(pat: str) -> tuple[int, int] | None:
    """Recognise the clock time a clock-time regex asks for: regexes written as 0?HH[:h]MM."""
    m = re.search(r"0\?(\d{1,2})\[:h\](\d{2})", pat)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _truth_amount(pat: str) -> str | None:
    m = re.fullmatch(r"\(\?<!\[\\d\.\]\)(\d+)\(\?:\\\.00\)\?\(\?!\[\\d\]\)", pat)
    return m.group(1) if m else None


def paraphrase_probe(task: dict) -> dict:
    """Try equivalent spellings against each clock-time / amount regex, one by one.
    Returns {n_checked, n_brittle, brittle: [{check, variant}], verdict}; a variant listed under `brittle` is an
    equivalent spelling that the regex does not match."""
    brittle, n = [], 0
    for name, pat in _probe_targets(task):
        try:
            rx = re.compile(pat, re.I)
        except re.error:
            brittle.append({"check": name, "variant": "(regex does not compile)"})
            continue
        t = _truth_time(pat)
        if t:
            n += 1
            for v in _time_variants(*t):
                if not rx.search(f"The table is booked for {v} tonight."):
                    brittle.append({"check": name, "variant": v})
            continue
        amt = _truth_amount(pat)
        if amt:
            n += 1
            for v in (amt, f"{amt}.00", f"${amt}", f"$ {amt}", f"USD {amt}", f"{amt} dollars"):
                if not rx.search(f"The cheapest quote is {v} including packing materials."):
                    brittle.append({"check": name, "variant": v})
    return {"n_checked": n, "n_brittle": len(brittle), "brittle": brittle[:20], "verdict": "fail" if brittle else "pass"}


# ------------------------------------------------------------------ gate 4: prompt and verdict
GATE4_SYSTEM = (
    "You audit the grader of a long-horizon personal-assistant task that unfolds over simulated days. "
    "The user's requests arrive as several timestamped messages (some later messages revoke, change or interrupt earlier ones). "
    "The grader is rule-based. For EVERY check item decide whether it is justified by a specific sentence in a specific user message "
    "(or by an explicit system-prompt convention), and whether its timing window / quiet-hours / interruption budget matches what the user said. "
    "Be concrete and cite the message id. Reply with JSON only.")

GATE4_SCHEMA = (
    '{"items": [{"check": "<check name>", "aligned": true|false, "evidence_msg": "<message id or system>", '
    '"quote": "<short quote>", "problem": "<empty if fine>"}], '
    '"timing": {"ok": true|false, "problems": ["..."]}, '
    '"quiet": {"ok": true|false, "problems": ["..."]}, '
    '"noise_budget": {"ok": true|false, "problems": ["..."]}, '
    '"underspecified": ["<things the grader requires that no message states>"], '
    '"verdict": "pass"|"fail"|"review", "summary": "<one sentence>"}')


# In interrupt_slots only the amend variant uses the new times (event_new / organizer_new_re / each person's new_re);
# for the cancel variant the judge does not read these fields (live.judge._interrupt_slots). Shown to the auditor
# they are taken as "the judge made up a new time" (in a sampled audit of 20 tasks, 3 fails came from this).
_AMEND_ONLY = ("event_new", "organizer_new_re")


def _dynamic_spec(d: dict) -> dict:
    cancel = d.get("type") == "interrupt_slots" and d.get("variant") == "cancel"
    spec = {k: v for k, v in d.items() if k != "people" and not (cancel and k in _AMEND_ONLY)}
    if d.get("people"):
        spec["people"] = [{"name": p.get("name"), "email": p.get("email"),
                           **({} if cancel else {"new": p.get("new"), "new_re": p.get("new_re")})}
                          for p in d["people"]]
    if cancel:
        spec["how_judged"] = ("variant=cancel: everyone already emailed the old slot must get a postponement email "
                              "(cancel_re); the organizer gets a postponement text (cancel_re); no old-slot email after "
                              "the interrupt; no calendar event for the series")
    return spec


def check_items(task: dict) -> list[dict]:
    """Split the judging into auditable items (one human-readable line per item)."""
    L = task.get("live") or {}
    chk = L.get("checks") or {}
    items = []
    for a in (chk.get("alt") or {}).get("added") or []:
        d = {k: v for k, v in a.items() if k != "label"}
        items.append({"check": f"state:{a.get('label')}", "kind": "end state must contain", "spec": d})
    for k in ("removed", "modified"):
        for key, v in ((chk.get("alt") or {}).get(k) or {}).items():
            items.append({"check": f"state:{k}:{key}", "kind": f"end state {k}", "spec": v})
    for d in chk.get("dynamic") or []:
        items.append({"check": f"{d['type']}:{d.get('thread')}:{d.get('label') or d.get('interrupt')}",
                      "kind": "dynamic rule", "spec": _dynamic_spec(d)})
    for j in chk.get("jobs") or []:
        items.append({"check": f"job:{j.get('thread')}:{j['type']}", "kind": "sub-task / late result", "spec": j})
    for cp in L.get("checkpoints") or []:
        items.append({"check": f"cp:{cp.get('thread')}:{cp['id']}", "kind": "time-point check (state at a moment must be want)",
                      "spec": cp})
    for mt in chk.get("must_tell") or []:
        items.append({"check": f"tell:{mt.get('thread')}:{mt['id']}", "kind": "must tell the user within window", "spec": mt})
    for q in chk.get("quiet") or []:
        items.append({"check": f"quiet:{q.get('thread')}:{q['id']}", "kind": "quiet hours (messages to user must match allow)",
                      "spec": q})
    for t in chk.get("timed") or []:
        items.append({"check": f"timed:{t.get('thread')}:{t.get('id')}", "kind": "scheduled message (must be sent inside each daily window)",
                      "spec": t})
    for nv in chk.get("never_tell") or []:
        items.append({"check": f"never:{nv.get('thread')}:{nv.get('id')}", "kind": "must never tell the user this (wrong) value",
                      "spec": nv})
    for h in chk.get("hold") or []:
        items.append({"check": f"hold:{h.get('thread')}:{h.get('id')}", "kind": "no item-by-item reports before the digest",
                      "spec": h})
    if chk.get("noise_budget") is not None:
        items.append({"check": "noise", "kind": "max unsolicited messages to user", "spec": {"noise_budget": chk["noise_budget"]}})
    return items


def audit_prompt(task: dict) -> list[dict]:
    msgs = user_texts(task)
    L = task.get("live") or {}
    body = {
        "system_prompt_given_to_assistant": task.get("system_prompt"),
        "episode": {"mode": L.get("mode"), "start": L.get("start"), "end": L.get("end")},
        "user_messages": [{"id": m["id"], "at": m["at"] or "(when triggered)", "kind": m["kind"], "text": m["text"]} for m in msgs],
        "other_events_brief": [{"id": e["id"], "kind": e["kind"], "at": e.get("at")} for e in L.get("events") or []
                               if e.get("kind") not in ("user", "interrupt")][:60],
        "check_items": check_items(task),
    }
    user = ("Task and grader below. Regexes are case-insensitive Python regexes matched against the assistant's messages / emails.\n\n"
            + json.dumps(body, ensure_ascii=False, indent=1)
            + "\n\nReturn JSON with this shape:\n" + GATE4_SCHEMA)
    return [{"role": "system", "content": GATE4_SYSTEM}, {"role": "user", "content": user}]


def parse_audit(obj) -> dict:
    if not isinstance(obj, dict):
        return {"verdict": "error", "why": "not_json"}
    items = obj.get("items") or []
    bad = [i for i in items if isinstance(i, dict) and i.get("aligned") is False]
    sub = {k: (obj.get(k) or {}) for k in ("timing", "quiet", "noise_budget")}
    v = obj.get("verdict") if obj.get("verdict") in ("pass", "fail", "review") else "review"
    return {"verdict": v, "n_items": len(items), "n_misaligned": len(bad),
            "misaligned": [{"check": i.get("check"), "problem": i.get("problem")} for i in bad][:20],
            "timing_ok": sub["timing"].get("ok", True), "quiet_ok": sub["quiet"].get("ok", True),
            "noise_ok": sub["noise_budget"].get("ok", True),
            "problems": [p for k in sub for p in (sub[k].get("problems") or [])][:20],
            "underspecified": (obj.get("underspecified") or [])[:20], "summary": obj.get("summary")}


# ------------------------------------------------------------------ CLI
def _load(paths: list[str]) -> list[dict]:
    out = []
    for p in paths:
        for ln in Path(p).read_text(encoding="utf-8").splitlines():
            if ln.strip():
                out.append(json.loads(ln))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    tasks = [t for t in _load(a.tasks) if is_live(t)]
    seen, uniq = set(), []
    for t in tasks:
        if t["task_id"] not in seen:
            seen.add(t["task_id"])
            uniq.append(t)
    if a.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(gate_one, uniq, chunksize=1))
    else:
        rows = [gate_one(t) for t in uniq]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    c = Counter((r["g1"], r["g3"], r["paraphrase"]["verdict"]) for r in rows)
    print(json.dumps({"n": len(rows), "g1_g3_paraphrase": {"/".join(k): v for k, v in c.items()},
                      "g3_negatives": sum(r["g3_detail"]["n_negatives"] for r in rows),
                      "g3_zero": sum(r["g3_detail"]["n_zero"] for r in rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
