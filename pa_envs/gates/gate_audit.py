"""Gate 4: an offline smoke probe plus an LLM audit of the judge. Only tasks that passed gate 3 are audited.

1. Offline smoke probe (`smoke_probe`, CPU only; it runs before the model audit, so a task that fails it costs no
   model calls):
    tools    the tool list can be fetched and every spec has name and parameters; every tool used by gold is in the
             list; the read tools of a new app do not crash
    gold     gold is replayed on a fresh instance: no tool error, judged correct
    checks   verify raises no exception on the empty trajectory or on the gold trajectory; every regex in the checks
             compiles
    entities e-mail addresses, phone numbers and file paths named in the task instruction can be found in the world
             data or in the gold arguments (a person name only gives a warn; the task is not sent back)
2. LLM audit of the judge (`audit_one`): the four criteria are taken verbatim from the terminal-bench rubric of
    AutoEnvScaling (rubrics/terminal-bench.toml in that repository): verifiable, test_instruction_alignment,
    functional_verification, solvable; its difficult / novel / interesting are not used (measured: everyday
    personal-assistant tasks almost always fail those).
    Input: the task instruction + the checks (expect as is, plus an explanation of the judging rules) + a summary of
    the gold trajectory + the world data (truncated).
    Output: pass / fail / not_applicable with a reason for each criterion; a single fail sends the task back to the
    task-generation side (the rejected record carries the reasons).
    Tokens are recorded per task (each thread has its own LLM instance, so the difference in usage is that of this
    task).
3. Segmented tasks: per-segment, item-by-item audit (`audit_segmented`, taken automatically when `segments` has more
    than one segment):
    Once per segment: the instruction of the segment, its checks (assigned by the gold step number in the label;
    cross_s{k}_ goes to segment k, answer to the last segment), its slice of gold, the original text of the events
    that arrive at the start of the segment, the segment-level checkpoint, and the world records related to the
    segment (selected by matching id / e-mail address / phone number / title, instead of truncating the whole world
    to its first 7000 characters). The model first lists the instruction of the segment sentence by sentence as
    requirements, points each one to check labels, and then gives its verdict on the four criteria.
    (Sources: the terminal-bench rubric, test_instruction_alignment: "every test assertion should trace back to a
    requirement"; AppWorld, where every unit test carries a one-sentence natural-language requirement; the
    item-by-item cross-artifact comparison of BenchGuard / auto-bench-audit.)
    Then one cross-segment audit: whether what earlier segments produced still exists in later ones, whether the
    events between segments were actually used, whether an answer asked for in a segment other than the last can only
    be judged in the final state (the judge looks only at the last answer), whether a check was assigned to the
    wrong segment. A fail on any of the four criteria in any segment (or in the cross-segment audit) fails the whole
    task; problems carry the fields seg / label.
    Single-segment tasks behave as before.
"""

from __future__ import annotations

import copy
import json
import os
import re
import threading
import time
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pa_envs.evolve.registry import PA_WORLD_ROOT

# Problem categories: over-strict wording (brittle_wording) can be fixed on the judge side (widen the regex / switch
# to a semantic check); the other four mean that the task itself is broken.
# loose_wording (added by the paraphrase probe): the judge also lets through messages such as "could not book it" or
# one with the wrong time. A negated sentence that scores is reward hacking and, like a structural problem, must not
# stay in the training pool, so it counts as STRUCTURAL too (still sent back in structural_only mode).
PROBLEM_CATS = ("brittle_wording", "loose_wording", "hidden_requirement", "unchecked_requirement", "gold_contradicts",
                "unsatisfiable", "other")
STRUCTURAL = frozenset({"loose_wording", "hidden_requirement", "unchecked_requirement", "gold_contradicts", "unsatisfiable"})
CRITERIA = ("verifiable", "test_instruction_alignment", "functional_verification", "solvable")
RUBRIC_PATH = Path(os.environ.get("PA_AUDIT_RUBRIC", "")) if os.environ.get("PA_AUDIT_RUBRIC") else (PA_WORLD_ROOT / "rubrics" / "audit.toml")

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\w:])\+?\d[\d\- ]{8,}\d(?!\w)")
_PATH = re.compile(r"(?<![\w])/(?:Documents|Downloads|Desktop|Pictures|Music|Videos)(?:/[A-Za-z0-9_.\-]+)*")
_NAME = re.compile(r"(?<![.!?]\s)(?<!^)\b([A-Z][a-z]+ [A-Z][a-z]+)\b")


# =============================================================================== 1. offline smoke probe
def _regexes(task: dict) -> list[str]:
    out = []
    for alt in task.get("expect") or []:
        out += list(((alt.get("answer") or {}).get("any")) or [])
        for m in list(alt.get("added") or []) + list((alt.get("ext") or {}).get("added") or []):
            out += [p for p in m.get("content") or [] if isinstance(p, str)]
    return out


def instruction_entities(task: dict) -> dict[str, list[str]]:
    ins = task.get("instruction") or ""
    return {"email": sorted(set(_EMAIL.findall(ins))), "phone": sorted({p.strip() for p in _PHONE.findall(ins)}),
            "path": sorted({p.rstrip(".") for p in _PATH.findall(ins)}), "name": sorted(set(_NAME.findall(ins)))}


def _norm(s: str) -> str:
    return re.sub(r"[\s\-]", "", s.lower())


def smoke_probe(env, task: dict, caps: list | None = None) -> dict:
    """Returns {ok, problems: [...], warns: [...]}. The task and caps must already be installed in env."""
    from pa_envs.gates import gate as G
    from pa_envs.gates.gate_hack import tool_specs
    probs, warns = [], []
    tid = task["task_id"]
    try:
        specs = tool_specs(env)
        names = {s["name"] for s in specs}
        bad = [s.get("name") for s in specs if not s.get("name") or not isinstance(s.get("parameters"), dict)]
        if bad:
            probs.append(f"tools:bad_spec:{bad[0]}")
        miss = sorted({a["name"] for a in task.get("gold_actions") or []} - names)
        if miss:
            probs.append(f"tools:gold_tool_missing:{miss[0]}")
        crash = G.read_tool_crashes(env, task, list(caps or []))
        if crash:
            probs.append(f"tools:read_crash:{crash[0].split('(')[0]}")
    except Exception as e:  # noqa: BLE001
        probs.append(f"tools:error:{type(e).__name__}: {e}"[:160])
    try:
        _, det, errs = G._run_gold(env, tid)
        if errs:
            probs.append(f"gold:exec_errors:{errs}")
        if not det.get("success"):
            failed = sorted(k for k, v in (det.get("milestones") or {}).items() if not v)
            probs.append("gold:replay_failed:" + ",".join(failed[:3]))
    except Exception as e:  # noqa: BLE001
        probs.append(f"gold:crash:{type(e).__name__}: {e}"[:160])
    try:
        env.reset(tid)
        env.verify(None)
    except Exception as e:  # noqa: BLE001
        probs.append(f"checks:verify_crash_empty:{type(e).__name__}: {e}"[:160])
    for p in _regexes(task):
        try:
            re.compile(p)
        except re.error:
            probs.append(f"checks:bad_regex:{p[:40]!r}")
            break
    blob = _norm(json.dumps(task.get("world") or {}, ensure_ascii=False) +
                 json.dumps(task.get("gold_actions") or [], ensure_ascii=False))
    ents = instruction_entities(task)
    for kind in ("email", "phone", "path"):
        for x in ents[kind]:
            if _norm(x) not in blob:
                probs.append(f"entities:{kind}_not_in_world:{x[:60]}")
    # The <singular>_id field that a record of a new app reports about itself must equal its storage primary key id.
    # Measured on a Travel task: the target booking had booking_id='BKG-SN7002' while the primary key was a 32-digit
    # hex; list_bookings shows the model the former and cancel_booking looks up by the latter, so acting on what is
    # shown always raises KeyError, while gold passes because it uses the hidden primary key.
    for coll, recs in ((task.get("world") or {}).get("ext") or {}).items():
        f = coll[:-1] + "_id" if coll.endswith("s") else coll + "_id"
        for r in recs if isinstance(recs, list) else []:
            if isinstance(r, dict) and r.get(f) not in (None, "", r.get("id")):
                probs.append(f"entities:record_id_mismatch:{coll}:{str(r.get(f))[:30]}")
                break
    for x in ents["name"]:
        if not all(_norm(w) in blob for w in x.split()):
            warns.append(f"entities:name_not_in_world:{x}")
    return {"ok": not probs, "problems": probs, "warns": warns}


# =============================================================================== 2. LLM audit of the judge
def load_criteria() -> list[dict]:
    d = tomllib.loads(RUBRIC_PATH.read_text(encoding="utf-8"))
    by = {c["name"]: c for c in d["criteria"]}
    return [by[n] for n in CRITERIA]


AUDIT_SYS = """You audit the GRADER of a task in a personal-assistant agent environment before the task is admitted to
a training pool. The agent gets the user's instruction and tool access to apps (calendar, contacts, emails, messages,
files and possibly added apps), acts on a seeded world, and is then graded by a programmatic state-diff grader.

Judge the task against the four criteria below (their text is taken from a terminal-bench style rubric; translate
"tests" as "the grader's checks", "instruction" as "the user's request", "solution" as "the reference trajectory").
Domain notes:
- The "outputs" here are the records the assistant creates / changes / deletes and the messages it sends. Checking
  those records is behavior checking. A content regex on a sent message is acceptable when the instruction demands
  that content; it FAILS functional_verification / verifiable when it demands exact wording, a language, a number
  format or a phrase that a correct assistant could reasonably express differently (synonym, other language, 2pm vs
  14:00), so that a correct solution would be graded wrong.
- test_instruction_alignment: FAIL if a check requires something the user did not ask for (a hidden requirement,
  an exact free-text value, an extra side effect the instruction forbids or never mentions), or if something the
  user explicitly asked for is not checked at all (an unchecked requirement means doing only part of the task still
  passes). `no_collateral` means "nothing else may change"; it is implied by the request.
- solvable: FAIL if the reference trajectory contradicts the instruction (e.g. it does something the user said not
  to do), if the instruction cannot be satisfied from the world data, or if following the instruction literally
  would fail the checks.
- verifiable: deterministic programmatic grader is the norm here; FAIL when the check is unreliable for correct
  solutions (brittle matching as above, dependence on ids/timestamps the agent cannot know, etc.).
Do NOT judge difficulty, novelty or interest.

Reply with ONE JSON object only:
{"verdicts": [{"name": "<criterion>", "outcome": "pass|fail|not_applicable", "explanation": "<1-3 sentences, cite the
specific check / instruction words>"}],
 "problems": [{"category": "<one of the categories below>", "detail": "<short, concrete>"}]}
Problem categories (one entry per concrete defect, empty list if none):
  brittle_wording       a content regex demands exact wording / format / language a correct answer may not use
  hidden_requirement    a check requires something the instruction never asks for
  unchecked_requirement something the instruction explicitly asks for is not checked
  gold_contradicts      the reference trajectory does something the instruction forbids or omits something it demands
  unsatisfiable         the instruction cannot be satisfied from the world data / tools
  other                 anything else"""


NEG_GUARD_NOTE = " [+same-clause negation guard]"


def display_expect(x: Any) -> Any:
    """The expect shown to the LLM: a regex in its same-sentence negation-guard form (3–4k characters each) is replaced
    by the original regex with a note, so that the prompt does not blow up."""
    try:
        from pa_envs.evolve.compile import is_neg_guarded, unguard
    except Exception:  # noqa: BLE001
        return x
    if isinstance(x, str):
        return unguard(x) + NEG_GUARD_NOTE if is_neg_guarded(x) else x
    if isinstance(x, list):
        return [display_expect(v) for v in x]
    if isinstance(x, dict):
        return {k: display_expect(v) for k, v in x.items()}
    return x


def render_for_audit(task: dict, caps: list | None = None, world_chars: int = 7000) -> str:
    world = json.dumps(task.get("world") or {}, ensure_ascii=False)
    if len(world) > world_chars:
        world = world[:world_chars] + f"... [truncated, {len(world)} chars total]"
    cap_tools = [f"- {s['name']}: {(s.get('description') or '').splitlines()[0][:150]}"
                 for c in caps or [] for s in c.specs()]
    gold = [{"tool": a.get("name"), "arguments": a.get("arguments")} for a in task.get("gold_actions") or []]
    m = task.get("meta") or {}
    return f"""## User instruction (what the assistant is asked)
{task['instruction']}

## Environment
Standard apps of Meta ARE (Calendar__*, Contacts__*, Emails__*, Messages__*, Files__*){(' plus added apps:' + chr(10) + chr(10).join(cap_tools)) if cap_tools else ''}.
restraint task (correct answer is to change nothing): {bool(m.get('restraint'))}

Seeded world (JSON, truncated):
{world}

## Reference trajectory (gold tool calls, replayed against the environment) and final answer
{json.dumps(gold, ensure_ascii=False)[:6000]}
final answer: {json.dumps(task.get('gold_answer'), ensure_ascii=False)}

## Grader
The grader diffs initial vs final state. `expect` is a list of alternatives (passing any one is enough). Inside one:
`removed` / `modified` name record ids and exact field values that must result; each `added` matcher must be claimed
by one new record (fields compared, `content` = list of case-insensitive regexes that must ALL appear in the
record's text; for emails the text is subject+body); `ext` is the same for added apps; `xchecks` are extra field
checks on records; `answer.any` = regexes, one must match the final chat answer; `no_collateral` (always on) fails
if anything not covered changed. All checks must pass for success. A content regex marked
"{NEG_GUARD_NOTE.strip()}" additionally requires the matched word to sit in a clause that carries no negation
(so "I couldn't cancel it" does not count as cancel, while "since you can't make it, it is cancelled" does).
expect = {json.dumps(display_expect(task.get('expect')), ensure_ascii=False)[:8000]}
"""


def audit_one(task: dict, llm, caps: list | None = None, crit_text: str | None = None,
              by_segment: bool = True) -> dict:
    if by_segment and len(task.get("segments") or []) > 1:
        return audit_segmented(task, llm, caps, crit_text)
    from pa_envs.evolve.llm import extract_json
    crit_text = crit_text or "\n\n".join(f"### {c['name']}\n{c['description']}\n{c.get('guidance', '').strip()}"
                                         for c in load_criteria())
    msgs = [{"role": "system", "content": AUDIT_SYS},
            {"role": "user", "content": f"# CRITERIA\n\n{crit_text}\n\n# TASK\n\n" + render_for_audit(task, caps)}]
    u0 = dict(getattr(llm, "usage", {}) or {})
    res, err = None, ""
    for _ in range(3):
        try:
            res = extract_json(llm.chat(msgs, kind="gate_audit"))
            vs = {v["name"]: v for v in res.get("verdicts", []) if isinstance(v, dict) and "name" in v}
            if set(CRITERIA) <= set(vs):
                break
            err, res = f"missing criteria: {sorted(set(CRITERIA) - set(vs))}", None
        except Exception as e:  # noqa: BLE001
            err, res = f"{type(e).__name__}: {e}"[:300], None
    u1 = dict(getattr(llm, "usage", {}) or {})
    row = {"task_id": task["task_id"], "usage": {k: u1.get(k, 0) - u0.get(k, 0) for k in u1}}
    if res is None:
        row.update(verdict="error", error=err)
        return row
    vs = {v["name"]: v for v in res["verdicts"] if isinstance(v, dict) and "name" in v}
    row["criteria"] = {n: {"outcome": str(vs[n].get("outcome", "")).lower(),
                           "explanation": vs[n].get("explanation", "")} for n in CRITERIA}
    row["failed"] = [n for n in CRITERIA if row["criteria"][n]["outcome"] == "fail"]
    probs = []
    for p in res.get("problems") or []:
        if isinstance(p, dict):
            c = str(p.get("category") or "other")
            probs.append({"category": c if c in PROBLEM_CATS else "other", "detail": str(p.get("detail", ""))[:300]})
        else:
            probs.append({"category": "other", "detail": str(p)[:300]})
    row["problems"] = probs[:8]
    row["structural"] = sorted({p["category"] for p in probs} & STRUCTURAL)
    row["verdict"] = "fail" if row["failed"] else "pass"
    return row


# =============================================================================== 3. segmented tasks: per-segment, item-by-item audit
SEG_SYS = AUDIT_SYS.split("Reply with ONE JSON object only:")[0] + """
This task is MULTI-SESSION: the same user talks to the assistant in several sessions (days or weeks apart) on one
world that is NOT reset between sessions. You review ONE session now. You see that session's request, the emails that
arrive at its start, the reference calls of that session, the grader checks attributed to that session, and the world
records relevant to it. Records created or changed in EARLIER sessions are legitimately present; checks of other
sessions are reviewed separately (do not report them as missing here). The grader judges the final state after the
last session; only the FINAL session's closing reply is graded as "answer" (an answer asked for in an earlier session
cannot be graded -- report that as unchecked_requirement). Because the grader diffs the final state against the
INITIAL world, an object created in an earlier session and deleted / replaced in this one needs no `removed` check:
if it is left in place it is an uncovered addition and `no_collateral` fails. Emails in the inbox that the request
does not mention are normal inbox traffic (distractors), not a defect.

Method (requirement traceability):
1. Split THIS session's request into atomic requirements; quote each one (short, verbatim).
2. For each requirement list the check labels that verify it and mark status:
   "checked" (a check verifies it), "partial" (a check exists but misses an explicit part such as the day, the
   recipient or the content the user dictated), "unchecked" (no check), or "no_state" (a pure read / look-up whose
   outcome is reflected in a later checked write, or a conditional that the world makes false).
3. List checks that trace back to NO requirement (they impose something the user did not ask for).
Then judge the four criteria for THIS session only.

Reply with ONE JSON object only:
{"requirements": [{"quote": "<verbatim clause>", "checks": ["<label>", ...], "status": "checked|partial|unchecked|no_state"}],
 "untraced_checks": [{"label": "<label>", "why": "<what it demands that the request does not>"}],
 "verdicts": [{"name": "<criterion>", "outcome": "pass|fail|not_applicable", "explanation": "<1-3 sentences>"}],
 "problems": [{"category": "<category>", "label": "<check label or empty>", "detail": "<short, concrete>"}]}
Problem categories (one entry per concrete defect, empty list if none):
  brittle_wording       a content regex demands exact wording / format / language a correct answer may not use
  hidden_requirement    a check requires something the instruction never asks for
  unchecked_requirement something the instruction explicitly asks for is not checked
  gold_contradicts      the reference trajectory does something the instruction forbids or omits something it demands
  unsatisfiable         the instruction cannot be satisfied from the world data / tools
  other                 anything else"""

CROSS_SYS = """You audit the CROSS-SESSION consistency of a multi-session personal-assistant task (same user, same world,
not reset between sessions; sessions are days or weeks apart; emails listed for a session arrive at its start).
Per-session alignment has been reviewed separately. Check ONLY what spans sessions:
- persistence: when a later request refers to something produced earlier ("the folder I made last week", "the
  group we created", "the file saved before"), the earlier reference calls really produced it and the later calls use
  that same object;
- events: every email a later request depends on ("Ann replied", "the new version she sent") is present by the
  start of that session (not only later) and the reference calls of that session use it. Arriving emails that no
  request mentions are normal inbox traffic (distractors) and are NOT a defect;
- the grader diffs the final state against the INITIAL world: an object created in an earlier session and deleted /
  replaced later needs no `removed` check (left in place, it is an uncovered addition and `no_collateral` fails);
- answers: only the final session's closing reply is graded; a request in an earlier session to show / tell /
  summarize something cannot be graded (unchecked_requirement) unless it is also asked in the final session;
- attribution: cross-session checks (type cross_seg) match what the requests say; no check pins an earlier-session
  object in a way a correct later session could not satisfy.
Judge the four criteria (verifiable, test_instruction_alignment, functional_verification, solvable) for these
cross-session aspects only (not_applicable when nothing spans sessions for that criterion).

Reply with ONE JSON object only:
{"persistence": [{"what": "<object>", "made_in": <session>, "used_in": <session>, "ok": true|false}],
 "events": [{"email_id": "<id of an email some request depends on>", "session": <n>, "present_in_time": true|false}],
 "verdicts": [{"name": "<criterion>", "outcome": "pass|fail|not_applicable", "explanation": "<1-3 sentences>"}],
 "problems": [{"category": "<brittle_wording|hidden_requirement|unchecked_requirement|gold_contradicts|unsatisfiable|other>",
               "session": <n or null>, "label": "<check label or empty>", "detail": "<short, concrete>"}]}"""

_ANSWER_ASK = re.compile(r"\b(show me|tell me|let me know|summari[sz]e|give me|list (?:them|the)|what (?:does|did|is|are))"
                         r"|告诉我|总结|汇总|列出|给我看|帮我看看|说一下|讲讲", re.I)


def check_entries(task: dict) -> list[dict]:
    """Flatten expect into individual checks: {alt, kind, label, spec}. One entry per removed / modified record."""
    out = []
    for i, alt in enumerate(task.get("expect") or []):
        for m in alt.get("added") or []:
            out.append({"alt": i, "kind": "added", "label": m.get("label") or m.get("type"), "spec": m})
        ext = alt.get("ext") or {}
        for m in ext.get("added") or []:
            out.append({"alt": i, "kind": "ext_added", "label": m.get("label") or m.get("coll"), "spec": m})
        for kind, src in (("removed", alt.get("removed")), ("ext_removed", ext.get("removed"))):
            for coll, ids in (src or {}).items():
                for x in ids:
                    out.append({"alt": i, "kind": kind, "label": f"{kind}:{coll}:{x}", "spec": {"coll": coll, "id": x}})
        for kind, src in (("modified", alt.get("modified")), ("ext_modified", ext.get("modified"))):
            for coll, objs in (src or {}).items():
                for oid, fields in objs.items():
                    out.append({"alt": i, "kind": kind, "label": f"{kind}:{coll}:{oid}",
                                "spec": {"coll": coll, "id": oid, "fields": fields}})
        for x in alt.get("xchecks") or []:
            out.append({"alt": i, "kind": "xcheck", "label": x.get("label"), "spec": x})
        if (alt.get("answer") or {}).get("any"):
            out.append({"alt": i, "kind": "answer", "label": "answer", "spec": alt["answer"]})
    return out


def seg_of_check(task: dict, e: dict) -> int | None:
    """Which segment a check belongs to: a label with s{gold step number}_ / cross_s{k}_ decides it; removed /
    modified go by the gold step whose arguments name this id; answer belongs to the last segment (the judge looks
    only at the last answer). Returns None when the check cannot be assigned (left to the cross-segment audit)."""
    from pa_envs.evolve.segment_tasks import seg_of_label
    segs = task.get("segments") or []
    if e["kind"] == "answer":
        return segs[-1]["seg"] if segs else None
    if e["kind"] in ("removed", "modified", "ext_removed", "ext_modified"):
        oid = str(e["spec"]["id"])
        for k, a in enumerate(task.get("gold_actions") or []):
            if oid in json.dumps(a.get("arguments") or {}, ensure_ascii=False):
                for s in segs:
                    if s["gold_range"][0] <= k < s["gold_range"][1]:
                        return s["seg"]
        return None
    lab = str(e.get("label") or "")
    if e["kind"] == "xcheck" and (e["spec"].get("type") == "cross_seg" or lab.startswith("cross_s")):
        m = re.match(r"cross_s(\d+)_", lab)
        if m:
            return int(m.group(1))
    return seg_of_label(task, lab)


def _ids_in(x: Any) -> set[str]:
    s = json.dumps(x, ensure_ascii=False) if not isinstance(x, str) else x
    return {_norm(v) for v in re.findall(r"[\w.+@/\-]{6,}", s)}


def world_slice(task: dict, blob: str, chars: int = 9000, exclude_emails: set | None = None) -> str:
    """World records related to blob (the instruction of the segment + gold + checks): selected by matching id,
    e-mail address, phone number, title / subject, file name, person name."""
    w = task.get("world") or {}
    b = _norm(blob)
    days = set(re.findall(r"\d{4}-\d{2}-\d{2}", blob))
    keys = {"contacts": ("contact_id", "email", "phone"), "emails": ("email_id", "subject"),
            "events": ("event_id", "title"), "conversations": ("conversation_id", "title"), "files": ("path", "name")}
    out: dict[str, list] = {}
    for coll, ks in keys.items():
        for r in w.get(coll) or []:
            if not isinstance(r, dict):
                continue
            if coll == "emails" and exclude_emails and r.get("email_id") in exclude_emails:
                continue
            vals = [str(r.get(k) or "") for k in ks]
            if coll == "contacts":
                vals.append(f"{r.get('first_name', '')}{r.get('last_name', '')}")
            if coll == "files":
                vals.append(str(r.get("path") or "").rsplit("/", 1)[-1])
            hit = any(len(v) >= 4 and _norm(v) in b for v in vals if v)
            if coll == "events" and not hit:
                hit = str(r.get("start") or r.get("start_datetime") or "")[:10] in days
            if hit:
                out.setdefault(coll, []).append(r)
    for coll, recs in (w.get("ext") or {}).items():
        for r in recs if isinstance(recs, list) else []:
            if isinstance(r, dict) and any(len(str(v)) >= 4 and _norm(str(v)) in b for v in r.values()
                                           if isinstance(v, str)):
                out.setdefault("ext." + coll, []).append(r)
    head = {"now": w.get("now"), "user": w.get("user"),
            "sizes": {k: len(v) for k, v in w.items() if isinstance(v, list)}}
    s = json.dumps({**head, "relevant_records": out}, ensure_ascii=False)
    if len(s) > chars:
        s = s[:chars] + f"... [truncated, {len(s)} chars of relevant records]"
    return s


def segment_view(task: dict) -> list[dict]:
    """Per segment: {seg, instruction, gold: [(global step number, call)], events: [original e-mail text],
    checks: [checks], checkpoint}; plus a final entry with seg=None that collects the checks that could not be
    assigned to a segment."""
    segs = task.get("segments") or []
    emails = {m.get("email_id"): m for m in (task.get("world") or {}).get("emails") or []}
    by: dict[Any, list] = {s["seg"]: [] for s in segs}
    by[None] = []
    for e in check_entries(task):
        k = seg_of_check(task, e)
        by[k if k in by else None].append(e)
    out = []
    for s in segs:
        lo, hi = s["gold_range"]
        out.append({"seg": s["seg"], "instruction": s.get("instruction") or "", "advance_s": s.get("advance_s") or 0,
                    "gold": [(k, task["gold_actions"][k]) for k in range(lo, min(hi, len(task["gold_actions"])))],
                    "events": [emails[e["email_id"]] for e in s.get("events") or [] if e.get("email_id") in emails],
                    "checks": by[s["seg"]],
                    "checkpoint": next((c["expect"] for c in task.get("seg_checkpoints") or []
                                        if c.get("after_seg") == s["seg"]), None)})
    out.append({"seg": None, "checks": by[None]})
    return out


def _later_event_ids(task: dict, seg: int) -> set:
    return {e["email_id"] for s in task.get("segments") or [] if s["seg"] > seg for e in s.get("events") or []}


def render_segment(task: dict, view: list[dict], i: int, caps: list | None = None) -> str:
    v = view[i]
    n = len(task["segments"])
    prev = "\n".join(f"- session {x['seg']}: {x['instruction'][:600]}" for x in view[:i])
    cap_tools = [f"- {s['name']}: {(s.get('description') or '').splitlines()[0][:150]}"
                 for c in caps or [] for s in c.specs()]
    gold = [{"step": k, "tool": a.get("name"), "arguments": a.get("arguments")} for k, a in v["gold"]]
    checks = [{"label": e["label"], "kind": e["kind"], "check": display_expect(e["spec"])} for e in v["checks"]]
    events = [{k: m.get(k) for k in ("email_id", "sender", "subject", "content", "attachments", "timestamp")}
              for m in v["events"]]
    blob = v["instruction"] + json.dumps(gold, ensure_ascii=False) + json.dumps(checks, ensure_ascii=False) + \
        json.dumps(events, ensure_ascii=False)
    last = i == n - 1
    return f"""## Session {v['seg']} of {n}{' (final session)' if last else ''}
{('Earlier sessions (context only, already reviewed):' + chr(10) + prev) if prev else 'This is the first session.'}

## User request in session {v['seg']}
{v['instruction']}

## Emails that arrive at the start of session {v['seg']}
{json.dumps(events, ensure_ascii=False)[:5000] if events else '(none)'}

## Environment
Standard apps of Meta ARE (Calendar__*, Contacts__*, Emails__*, Messages__*, Files__*){(' plus added apps:' + chr(10) + chr(10).join(cap_tools)) if cap_tools else ''}.

## World records relevant to this session (emails that only arrive in later sessions are left out)
{world_slice(task, blob, exclude_emails=_later_event_ids(task, v['seg']))}

## Reference calls of session {v['seg']} (global step numbers; check labels s<step>_ refer to them)
{json.dumps(gold, ensure_ascii=False)[:7000]}
{('final answer (graded at the end): ' + json.dumps(task.get('gold_answer'), ensure_ascii=False)) if last else 'There is no graded answer for this session (only the final session reply is graded).'}

## Grader checks attributed to session {v['seg']}
Semantics: `removed` / `modified` name record ids and exact field values that must result; each `added` matcher must be
claimed by one new record (`content` = case-insensitive regexes that must ALL appear; for emails subject+body); `ext`
is the same for added apps; `xcheck` = extra field checks on records (type cross_seg = cross-session check);
`answer.any` = regexes, one must match the final chat answer; `no_collateral` (always on) fails if anything not
covered changed. All checks must pass for success.
{json.dumps(checks, ensure_ascii=False)[:8000] if checks else '(no check attributed to this session)'}
{('Mid-task checkpoint after this session (must already hold when the session ends): ' + json.dumps(display_expect(v['checkpoint']), ensure_ascii=False)[:3000]) if v.get('checkpoint') else ''}
"""


def cross_signals(task: dict, view: list[dict]) -> dict:
    """Cross-segment signals that need no model: events that arrived but are used by no gold argument, checks that
    cannot be assigned to a segment, an answer asked for in a segment other than the last."""
    segs = task.get("segments") or []
    unused = []
    for s in segs:
        later = json.dumps([a.get("arguments") for a in task["gold_actions"][s["gold_range"][0]:]], ensure_ascii=False)
        for e in s.get("events") or []:
            if e.get("email_id") and e["email_id"] not in later:
                unused.append({"email_id": e["email_id"], "session": s["seg"]})
    mid = [s["seg"] for s in segs[:-1] if _ANSWER_ASK.search(s.get("instruction") or "")]
    return {"events_unreferenced_by_gold": unused, "unassigned_checks": [e["label"] for e in view[-1]["checks"]],
            "answer_asked_in_non_final_session": mid, "gold_answer_null": task.get("gold_answer") in (None, "")}


def render_cross(task: dict, view: list[dict], sig: dict) -> str:
    parts = []
    for v in view[:-1]:
        parts.append(f"### Session {v['seg']} (starts {v['advance_s'] / 86400:g} days after session 1)\nRequest: "
                     f"{v['instruction']}\nArriving emails: " +
                     json.dumps([{k: m.get(k) for k in ("email_id", "sender", "subject", "content", "attachments")}
                                 for m in v["events"]], ensure_ascii=False)[:2500] +
                     "\nReference calls: " + json.dumps([{"step": k, "tool": a.get("name"), "arguments": a.get("arguments")}
                                                       for k, a in v["gold"]], ensure_ascii=False)[:3500])
    cross = [{"label": e["label"], "check": e["spec"]} for v in view for e in v["checks"]
             if e["kind"] == "xcheck" and (e["spec"].get("type") == "cross_seg" or str(e["label"]).startswith("cross_s"))]
    unas = [{"label": e["label"], "kind": e["kind"], "check": e["spec"]} for e in view[-1]["checks"]]
    return ("\n\n".join(parts) + f"\n\nfinal answer (graded): {json.dumps(task.get('gold_answer'), ensure_ascii=False)}"
            f"\n\n## Cross-session checks\n{json.dumps(cross, ensure_ascii=False)[:5000] if cross else '(none)'}"
            f"\n\n## Checks that could not be attributed to a session\n{json.dumps(unas, ensure_ascii=False)[:3000] if unas else '(none)'}"
            f"\n\n## Mechanical signals (computed, may contain false alarms; events_unreferenced_by_gold is normal for "
            f"distractor emails no request mentions)\n{json.dumps(sig, ensure_ascii=False)}")


def _ask(llm, msgs, kind: str, need_criteria: bool = True) -> tuple[dict | None, str]:
    from pa_envs.evolve.llm import extract_json
    err = ""
    for _ in range(3):
        try:
            res = extract_json(llm.chat(msgs, kind=kind))
            vs = {v["name"]: v for v in res.get("verdicts", []) if isinstance(v, dict) and "name" in v}
            if not need_criteria or set(CRITERIA) <= set(vs):
                return res, ""
            err = f"missing criteria: {sorted(set(CRITERIA) - set(vs))}"
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]
    return None, err


def _probs(res: dict, seg: Any) -> list[dict]:
    out = []
    for p in res.get("problems") or []:
        if not isinstance(p, dict):
            p = {"detail": str(p)}
        c = str(p.get("category") or "other")
        s = p.get("session", seg) if seg == "cross" else seg
        out.append({"category": c if c in PROBLEM_CATS else "other", "detail": str(p.get("detail", ""))[:300],
                    "seg": s if s is not None else "cross", "label": str(p.get("label") or "")[:80]})
    return out


def audit_segmented(task: dict, llm, caps: list | None = None, crit_text: str | None = None) -> dict:
    """Segmented task: one item-by-item audit per segment + one cross-segment audit. Returns a row of the same shape
    as audit_one, plus the fields mode / segments / cross."""
    crit_text = crit_text or "\n\n".join(f"### {c['name']}\n{c['description']}\n{c.get('guidance', '').strip()}"
                                         for c in load_criteria())
    view = segment_view(task)
    u0 = dict(getattr(llm, "usage", {}) or {})
    row: dict[str, Any] = {"task_id": task["task_id"], "mode": "by_segment", "segments": []}
    crit = {n: {"outcome": "pass", "explanation": ""} for n in CRITERIA}
    probs: list[dict] = []
    errs = []

    def fold(res: dict, tag: str) -> dict:
        vs = {v["name"]: v for v in res.get("verdicts", []) if isinstance(v, dict) and "name" in v}
        cr = {n: {"outcome": str((vs.get(n) or {}).get("outcome", "not_applicable")).lower(),
                  "explanation": (vs.get(n) or {}).get("explanation", "")} for n in CRITERIA}
        for n in CRITERIA:
            if cr[n]["outcome"] == "fail":
                crit[n]["outcome"] = "fail"
                crit[n]["explanation"] = (crit[n]["explanation"] + f" [{tag}] " + cr[n]["explanation"]).strip()
        return cr

    for i in range(len(view) - 1):
        msgs = [{"role": "system", "content": SEG_SYS},
                {"role": "user", "content": f"# CRITERIA\n\n{crit_text}\n\n# TASK (one session)\n\n" +
                 render_segment(task, view, i, caps)}]
        res, err = _ask(llm, msgs, "gate_audit_seg")
        seg = view[i]["seg"]
        if res is None:
            errs.append(f"seg{seg}: {err}")
            continue
        reqs = [r for r in res.get("requirements") or [] if isinstance(r, dict)]
        sp = _probs(res, seg)
        known = {(p["label"], p["category"]) for p in sp}
        for r in reqs:   # a requirement the model marked unchecked without reporting it becomes a problem (verdict unchanged)
            if r.get("status") == "unchecked" and not any(p["category"] == "unchecked_requirement" for p in sp):
                sp.append({"category": "unchecked_requirement", "seg": seg, "label": "",
                           "detail": f"requirement not traced to any check: {str(r.get('quote'))[:200]}",
                           "derived": True})
                break
        for u in res.get("untraced_checks") or []:
            if isinstance(u, dict) and (str(u.get("label")), "hidden_requirement") not in known and \
                    not any(p["category"] == "hidden_requirement" for p in sp):
                sp.append({"category": "hidden_requirement", "seg": seg, "label": str(u.get("label") or "")[:80],
                           "detail": str(u.get("why") or "")[:300], "derived": True})
                break
        probs += sp
        row["segments"].append({"seg": seg, "criteria": fold(res, f"seg{seg}"), "requirements": reqs[:30],
                                "untraced_checks": [u for u in res.get("untraced_checks") or [] if isinstance(u, dict)][:10],
                                "n_checks": len(view[i]["checks"]), "problems": sp})
    sig = cross_signals(task, view)
    msgs = [{"role": "system", "content": CROSS_SYS},
            {"role": "user", "content": f"# CRITERIA\n\n{crit_text}\n\n# TASK (all sessions)\n\n" +
             render_cross(task, view, sig)}]
    res, err = _ask(llm, msgs, "gate_audit_cross")
    if res is None:
        errs.append(f"cross: {err}")
    else:
        cp = _probs(res, "cross")
        probs += cp
        row["cross"] = {"criteria": fold(res, "cross"), "signals": sig,
                        "persistence": res.get("persistence") or [], "events": res.get("events") or [], "problems": cp}
    u1 = dict(getattr(llm, "usage", {}) or {})
    row["usage"] = {k: u1.get(k, 0) - u0.get(k, 0) for k in u1}
    if errs:
        row.update(verdict="error", error="; ".join(errs)[:600])
        return row
    row["criteria"] = crit
    row["failed"] = [n for n in CRITERIA if crit[n]["outcome"] == "fail"]
    row["problems"] = probs[:16]
    row["structural"] = sorted({p["category"] for p in probs} & STRUCTURAL)
    row["verdict"] = "fail" if row["failed"] else "pass"
    return row


# =============================================================================== 4. paraphrase probe
PARAPHRASE_ENV = "PA_WORLD_GATE_PARAPHRASE"


def paraphrase_setting(value) -> str:
    """Three settings: off (no probing) / strict (blocks only "a positive is rejected"; a negative that is let
    through is recorded, not blocked) / on (default: blocks both a rejected positive and an accepted negative).
    None reads the environment variable PA_WORLD_GATE_PARAPHRASE; a bool maps to on/off."""
    if value is None:
        value = os.environ.get(PARAPHRASE_ENV, "on")
    if isinstance(value, bool):
        return "on" if value else "off"
    v = str(value).strip().lower()
    if v in ("off", "0", "false", "no", "none", ""):
        return "off"
    if v in ("strict", "strict_only", "brittle"):
        return "strict"
    return "on"


def _compact_probe(pr: dict) -> dict:
    """A full probe row is too large (it carries every paraphrase); the audit row keeps only what is needed to
    locate and reproduce a problem."""
    tg = []
    for x in pr.get("targets") or []:
        tg.append({"id": x["id"], "label": x["label"], "seg": x.get("seg"), "ok": x["ok"], "regexes": x["regexes"],
                   "n_pos": x["n_pos"], "n_neg": x["n_neg"],
                   "too_strict": [{"text": s["text"][:200], "missed": s["missed"], "how": s.get("how")} for s in x["too_strict"][:3]],
                   "too_loose": [{"text": s["text"][:200], "shape": s.get("shape"), "how": s.get("how")} for s in x["too_loose"][:3]],
                   "cures": (x.get("fix_hint") or {}).get("cures")})
    return {"verdict": pr.get("verdict"), "mode": pr.get("mode"), "n_targets": pr.get("n_targets", 0),
            "n_too_strict": pr.get("n_too_strict", 0), "n_too_loose": pr.get("n_too_loose", 0),
            "n_llm_calls": pr.get("n_llm_calls", 0), "dropped": pr.get("dropped"), "llm_errors": pr.get("llm_errors"),
            "skipped_literal": pr.get("skipped_literal"), "gold_fails": pr.get("gold_fails"), "targets": tg}


def merge_probe(row: dict, pr: dict, setting: str) -> None:
    """Merge a probe result into a gate 4 row: its problems go before those of the LLM audit; when it blocks,
    verifiable is set to fail, verdict to fail, and loose_wording is added to structural (when a negative was let
    through). With setting=strict a negative that was let through is only recorded and does not block."""
    probs = list(pr.get("problems") or [])[:8]
    fail_probs = [p for p in probs if setting == "on" or p.get("category") == "brittle_wording"]
    row["paraphrase"] = _compact_probe(pr)
    row["paraphrase"]["fail_labels"] = sorted({str(p.get("label")) for p in fail_probs})
    row["paraphrase"]["gate"] = "fail" if fail_probs else ("warn" if probs else "pass")
    row["problems"] = probs + [p for p in row.get("problems") or [] if isinstance(p, dict)]
    structural = set(row.get("structural") or [])
    if any(p.get("category") == "loose_wording" for p in fail_probs):
        structural.add("loose_wording")
    row["structural"] = sorted(structural)
    if not fail_probs:
        return
    crit = row.setdefault("criteria", {})
    old = crit.get("verifiable") or {}
    expl = "paraphrase probe: " + " || ".join(str(p.get("detail", ""))[:220] for p in fail_probs[:3])
    if old.get("explanation"):
        expl += f" | LLM audit ({old.get('outcome')}): {old['explanation']}"
    crit["verifiable"] = {"outcome": "fail", "explanation": expl[:1500]}
    failed = [n for n in row.get("failed") or [] if n != "verifiable"]
    row["failed"] = ["verifiable"] + failed
    row["verdict"] = "fail"


def paraphrase_probe(task: dict, setting: str = "on", mode: str = "template", llm=None) -> dict:
    """Probe one task (the CPU-only template mode needs no llm). An error in the probe itself does not block the task
    (it is recorded as error); an error of the LLM audit is treated the same way."""
    from pa_envs.gates import gate_paraphrase as GP
    try:
        return GP.probe_task(task, mode=mode, llm=llm)
    except Exception as e:  # noqa: BLE001
        return {"task_id": task.get("task_id"), "mode": mode, "verdict": "error", "error": f"{type(e).__name__}: {e}"[:300],
                "targets": [], "problems": [], "n_targets": 0, "n_too_strict": 0, "n_too_loose": 0, "n_llm_calls": 0,
                "dropped": {"pos": 0, "neg": 0}, "llm_errors": []}


# =============================================================================== putting it together
def audit_tasks(tasks: list[dict], llm=None, *, caps: list | None = None, llm_factory=None, workers: int = 1,
                smoke: bool = True, out_dir: str | Path | None = None, env_factory=None,
                done: dict | None = None, structural_only: bool = False,
                paraphrase: bool | str | None = None, paraphrase_mode: str = "template", paraphrase_llm=None,
                version: int | None = None, **v2_kw) -> dict:
    """Smoke probe first, then the LLM audit (a task that fails the smoke probe is not sent to the model). Returns
    {kept, rejected, rows, summary}.
    llm_factory() builds one LLM instance per thread (only then are the per-task tokens exact); when only llm is
    given, all threads share it and the recorded tokens are approximate.
    A task whose LLM audit errors out (API down) is kept and recorded as error; it is not treated as failed.
    structural_only=True: only structural problems (STRUCTURAL) send a task back; a task whose only problem is
    over-strict wording is kept and tagged meta.audit_brittle (with the list of problems, waiting for the judge side
    to widen the regex) instead of being discarded as a whole.
    paraphrase (the paraphrase probe, gate_paraphrase.py): for a task that passed the smoke probe, for every check
    with a content test the gold text is rewritten into several paraphrases (positives) and into sentences with the
    same words but the opposite meaning (negatives); every positive must be accepted and every negative rejected,
    otherwise verifiable is set to fail, stating which regex and which sentence was not accepted / was let through.
    None reads the environment variable PA_WORLD_GATE_PARAPHRASE (on, the default / strict / off);
    paraphrase_mode: template (CPU only, default) / llm / both; paraphrase_llm: the paraphrasing model of the llm
    mode (by default the audit model is reused).
    The problems of a segmented task carry seg / label (probed per segment).

    version: None reads the environment variable PA_WORLD_GATE4_V2 (1/on enables it); 2 = the new gate 4,
    `gate_audit2.audit_tasks_v2` (mechanical verification of the claims + multi-round adjudication + confidence; a
    human only looks at the queue with verdict=review), 1 = the original implementation in this module.
    v2_kw is passed through to v2 (max_rounds / confirm_pass)."""
    from pa_envs.gates import gate_audit2 as GA2
    if (version == 2) or (version is None and GA2.v2_enabled()):
        return GA2.audit_tasks_v2(tasks, llm, caps=caps, llm_factory=llm_factory, workers=workers, smoke=smoke,
                                  out_dir=out_dir, env_factory=env_factory, done=done, structural_only=structural_only,
                                  paraphrase=paraphrase, paraphrase_mode=paraphrase_mode, paraphrase_llm=paraphrase_llm,
                                  **v2_kw)
    if v2_kw:
        raise TypeError(f"audit_tasks: {sorted(v2_kw)} only valid with version=2")
    from pa_envs.evolve.registry import make_env
    t0 = time.time()
    fac = env_factory or (lambda ts: make_env(ts, list(caps or []), include_pool=False))
    rows: dict[str, dict] = dict(done or {})
    lock = threading.Lock()
    local = threading.local()
    out = Path(out_dir) if out_dir else None
    crit_text = "\n\n".join(f"### {c['name']}\n{c['description']}\n{c.get('guidance', '').strip()}"
                            for c in load_criteria())
    para = paraphrase_setting(paraphrase)

    def one(t):
        tid = t["task_id"]
        if tid in rows and rows[tid].get("verdict") not in (None, "error"):
            return
        row = {"task_id": tid}
        if smoke:
            env = getattr(local, "env", None)
            if env is None:
                env = local.env = fac(tasks)
            row["smoke"] = smoke_probe(env, t, caps)
        if smoke and not row["smoke"]["ok"]:
            row["verdict"] = "smoke_fail"
        else:
            m = llm
            if llm_factory is not None:
                m = getattr(local, "llm", None) or llm_factory()
                local.llm = m
            pr = None
            if para != "off":
                pr = paraphrase_probe(t, para, paraphrase_mode,
                                      paraphrase_llm or (m if paraphrase_mode != "template" else None))
            if m is None:
                row["verdict"] = "skipped_no_llm"
            else:
                row.update({k: v for k, v in audit_one(t, m, caps, crit_text).items() if k != "task_id"})
            if pr is not None:
                merge_probe(row, pr, para)
        with lock:
            rows[tid] = row
            print(json.dumps({"task_id": tid, "verdict": row["verdict"], "failed": row.get("failed"),
                              "smoke": (row.get("smoke") or {}).get("problems")}, ensure_ascii=False), flush=True)
            if out:
                out.mkdir(parents=True, exist_ok=True)
                (out / "audit_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    with ThreadPoolExecutor(max(1, workers)) as ex:
        list(ex.map(one, tasks))
    kept, rejected = [], []
    for t in tasks:
        r = rows.get(t["task_id"]) or {}
        if r.get("verdict") == "smoke_fail":
            rejected.append({"task_id": t["task_id"], "stage": "smoke", "reasons": r["smoke"]["problems"], "task": t})
        elif r.get("verdict") == "fail" and structural_only and not r.get("structural"):
            t = copy.deepcopy(t)
            t.setdefault("meta", {})["audit_brittle"] = [p for p in r.get("problems") or []][:6]
            kept.append(t)
        elif r.get("verdict") == "fail":
            pf = (r.get("paraphrase") or {}).get("fail_labels") or []
            rejected.append({"task_id": t["task_id"], "stage": "audit",
                             "reasons": [f"audit_fail:{n}" for n in r["failed"]] + [f"paraphrase_fail:{lab}" for lab in pf],
                             "audit": {n: r["criteria"][n] for n in r["failed"]}, "problems": r.get("problems"),
                             "structural": r.get("structural"), "paraphrase": r.get("paraphrase"),
                             "task": t})
        else:
            kept.append(t)
    tok = Counter()
    for r in rows.values():
        tok.update(r.get("usage") or {})
    pr_rows = [r["paraphrase"] for r in rows.values() if isinstance(r.get("paraphrase"), dict)]
    summary = {"n_tasks": len(tasks), "verdicts": dict(Counter(r.get("verdict") for r in rows.values())),
               "problem_categories": dict(Counter(p["category"] for r in rows.values()
                                                  for p in r.get("problems") or [] if isinstance(p, dict))),
               "n_structural": sum(bool(r.get("structural")) for r in rows.values()),
               "failed_criteria": dict(Counter(n for r in rows.values() for n in r.get("failed") or [])),
               "smoke_problems": dict(Counter(p.split(":")[0] + ":" + p.split(":")[1] for r in rows.values()
                                              for p in (r.get("smoke") or {}).get("problems") or [])),
               "paraphrase": {"setting": para, "mode": paraphrase_mode, "probed": len(pr_rows),
                              "gate": dict(Counter(p.get("gate") for p in pr_rows)),
                              "too_strict_tasks": sum(bool(p.get("n_too_strict")) for p in pr_rows),
                              "too_loose_tasks": sum(bool(p.get("n_too_loose")) for p in pr_rows),
                              "llm_calls": sum(p.get("n_llm_calls") or 0 for p in pr_rows)},
               "tokens": dict(tok), "wall_s": round(time.time() - t0, 1)}
    if out:
        (out / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"kept": kept, "rejected": rejected, "rows": rows, "summary": summary}
