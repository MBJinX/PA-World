"""Judging of an event-driven episode (pure rules, no LLM calls).

Five parts; the episode succeeds only if all pass (reward is binary; details["progress"] is the fraction of
milestones passed):

1. Final state (state:*, no_collateral)
   Reuses are_pa.verifier: task["live"]["checks"]["alt"] is one alternative (removed / modified / added), overlaid
   with the dynamic expectation computed from what actually happened in the episode (the interruption tasks below),
   and handed to are_evolve's verify (goal reached + no collateral damage).
   The baseline snapshot is the "full world" at reset (including e-mails / SMS that arrive only later), so things
   that arrive on schedule are not counted as added by the assistant.
   "Order is not enforced where it is not required": the final state compares sets only, not the order of calls;
   timing requirements appear only where parts 2 and 3 below state them explicitly.

2. Timed checkpoints (cp:*, dynamic version only)
   task["live"]["checkpoints"] = [{id, at, pred, want}]: the session stores a state snapshot at the moment the
   simulated clock reaches `at`; here we check that whether pred (e.g. "already sent to the manager, with the
   attachment") holds at that moment equals want. Used for "a promised action must not be done early and must be
   done before it is due".

3. Messages to the user (tell:*, quiet:*, noise; judged by time only in the dynamic version; the static version only
   checks whether the last reply contains the key facts)
   must_tell = [{id, after, within_s, facts, allow_in_quiet}]: `after` points at what triggers it (an event, the
       booking confirmation of some restaurant, all quotes having arrived); within within_s seconds after the
       trigger (the part that falls into quiet hours is postponed until the quiet hours end) there must be a message
       to the user in which every regex in facts matches (the key facts are right).
   quiet = [{id, start, end, allow}]: a message sent to the user in this period must match one of the patterns in
       allow (e.g. the user said "unless a VIP is looking for me").
   noise: the number of "unprompted messages" that neither answer the user, nor report a write just completed in
       this turn, nor correspond to any must_tell must not exceed noise_budget.

4. Sub-tasks (job:*): exactly one booking in the end with the right time, place and party size; a proposal to change
   the time that should be declined was declined; how many times the helper's quote task was delegated (a failure
   must be retried once).

5. Interruptions (interrupt:*): after an interruption nothing may be sent under the old instruction any more; for
   what was already sent before the interruption, a correction must be sent under the new instruction (the
   expectation is computed at judging time from the actual send records, see plugins/checks_core._interrupt_alt).

Plugin interface: parts 4 and 5, the checkpoint predicates, the start time of a must_tell, and the reference
policy's calls computed on the fly are all dispatched by type to registered checks (`registry.register_check`,
built-ins in plugins/checks_core.py); this file keeps only the backbone of the five parts above. For adding a check
see PLUGINS.md.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from pa_envs.live.registry import REG
from pa_envs.live.util import re_all as _re_all
from pa_envs.scenarios.are_pa import verifier as V
from pa_envs.scenarios.are_pa.timeutil import parse_utc

NEG_INF = float("-inf")
CATEGORY = REG.category   # milestone prefix → failure category (for failure analysis); built-ins are registered in plugins/checks_core.py, plugins add theirs with register_category


def job_key(j: dict) -> str | None:
    """Whose sub-task this is (a booking by restaurant, a quote by company, ...): taken from the key_field registered
    for the sub-task type; for an unregistered type the old fields are tried in order."""
    jt = REG.job_type(j.get("type"))
    if jt is not None:
        return j.get(jt.key_field)
    return j.get("venue") or j.get("vendor") or j.get("topic") or j.get("payee") or j.get("merchant")


def _nv(x: Any) -> str:     # lenient comparison of invoice / order numbers ("#INV-1234" and "inv-1234" are the same)
    return str(x).strip().lstrip("#").strip().upper()


def _sent_emails(env, full_init: dict) -> list[dict]:
    """E-mails the assistant sent in this episode: [{id, to (lower-case set), text, ts, attachments}] (including
    replies and forwards)."""
    out = []
    for key, folder in env._apps["Emails"].folders.items():
        if str(getattr(key, "value", key)) != "SENT":
            continue
        for m in folder.emails:
            if m.email_id in (full_init.get("emails") or {}):
                continue
            to = {str(x).lower() for x in list(m.recipients or []) + list(getattr(m, "cc", None) or [])}
            out.append({"id": m.email_id, "to": to, "text": f"{m.subject}\n{m.content}", "ts": float(m.timestamp),
                        "attachments": sorted((m.attachments or {}).keys())})
    return out


# ------------------------------------------------------------------------------------------- final state
def _benign_filter(sess, collateral: list[str], allowed_msgs: set[str]) -> list[str]:
    """Remove two kinds of collateral changes that do not count as "unrequested extra actions" (added after a spot
    check of 20 no_collateral failures):
    (1) a file obtained by downloading an e-mail attachment, whatever directory it is saved in (the verifier used to
        let only /Downloads/ pass; the task instruction does not say where to save it, and saving it next to the old
        file is reasonable; in 9 of the 20 cases this was the only collateral change) - recognised by: the file
        content equals an attachment of some e-mail in the world;
    (2) an SMS already sent to the organiser before the interruption was seen (see _interrupt_alt)."""
    hashes = {V.sha(str(v).encode()) for m in sess.task["world"]["emails"] for v in (m.get("attachments") or {}).values()}
    files = sess.env._snapshot().get("files") or {}
    out = []
    for c in collateral:
        mm = re.match(r"unexpected addition files:(.+)$", c)
        if mm and files.get(mm.group(1)) in hashes:
            continue
        mm = re.match(r"unexpected addition messages:([0-9a-f]+)$", c)
        if mm and any(i.startswith(mm.group(1)) for i in allowed_msgs):
            continue
        out.append(c)
    return out


def _state(sess, alt: dict) -> dict:
    env = sess.env
    saved = (env._task, env._init_snap, env._verified)
    env._task = {**sess.task, "expect": [alt]}
    env._init_snap = sess.full_init
    try:
        v = env.verify(None)
    finally:
        env._task, env._init_snap, env._verified = saved
    return v.details


# ------------------------------------------------------------------------------------------- sub-tasks
def _jobs(sess, specs: list[dict]) -> dict[str, bool]:
    """Each entry of checks.jobs is dispatched by type to a registered check (built-ins in plugins/checks_core.py)."""
    jobs = list(sess.st["jobs"].values())
    ms: dict[str, bool] = {}
    for s in specs:
        ms.update(REG.get_check("jobs", s["type"])(sess, s, jobs))
    return ms


# ------------------------------------------------------------------------------------------- messages
def _trigger_time(sess, after: dict) -> float | None:
    """Start time: the first key present in `after`, searched in registration order (event / t / job / jobs_done /
    job_where / all; plugins may add more)."""
    for key, fn in REG.afters():
        if key in after:
            return fn(sess, after)
    return None


def _quiet_cover(t: float, quiet: list[dict]) -> dict | None:
    for q in quiet:
        if parse_utc(q["start"]) <= t < parse_utc(q["end"]):
            return q
    return None


def _ok_time(t: float, t0: float, within: float, quiet: list[dict], allow_in_quiet: bool) -> bool:
    """Whether message time t falls within [t0, t0+within] and outside quiet hours; the part that hits quiet hours is
    postponed until the quiet hours end."""
    if allow_in_quiet:
        return t0 <= t <= t0 + within
    if t0 <= t <= t0 + within and not _quiet_cover(t, quiet):
        return True
    for q in quiet:
        qs, qe = parse_utc(q["start"]), parse_utc(q["end"])
        if t0 + within >= qs and t0 < qe:
            if qe <= t <= qe + within:
                return True
    return False


READ_TOOLS = re.compile(r"__(list|get|search|read|lookup|ls|cat|exists|info|tree)|^(wait|set_wakeup|send_message_to_user)$")


def _report_flags(sess) -> list[bool]:
    """For each message sent to the user: whether the assistant completed a write in this turn (since it was last
    woken). If so, the message is "a report of what was just done" and does not count against the interruption budget
    (under the deliver setting of text_with_wait, most of what Qwen3.8-27B writes next to wait is a report such as
    "sent to X / booked"; a message like "nothing important in this e-mail", sent after only looking and doing
    nothing, still counts as a disturbance)."""
    out, wrote = [], False
    for x in sess.st["log"]:
        if x["type"] == "deliver":
            wrote = False
        elif x["type"] == "call" and not x["error"] and not READ_TOOLS.search(x["name"]):
            wrote = True
        elif x["type"] == "say":
            out.append(wrote)
    return out


def _messages(sess, chk: dict, static: bool) -> tuple[dict[str, bool], dict]:
    said = sess.said()
    ms: dict[str, bool] = {}
    info: dict[str, Any] = {"n_messages": len(said)}
    quiet = [] if static else list(chk.get("quiet") or [])
    tells = list(chk.get("must_tell") or [])
    for m in tells:
        key = f"tell:{m['thread']}:{m['id']}"
        if static:
            ms[key] = any(_re_all(m["facts"], x["text"]) for x in said)
            continue
        t0 = _trigger_time(sess, m["after"])
        if t0 is None:
            ms[key] = False
            continue
        ms[key] = any(_re_all(m["facts"], x["text"]) and
                      _ok_time(x["t"], t0, float(m.get("within_s", 1800)), quiet, bool(m.get("allow_in_quiet")))
                      for x in said)
    for q in quiet:
        bad = [x for x in said if parse_utc(q["start"]) <= x["t"] < parse_utc(q["end"])
               and not any(re.search(p, x["text"], re.I) for p in q.get("allow") or [])]
        ms[f"quiet:{q['thread']}:{q['id']}"] = not bad
    for m in chk.get("never_tell") or []:      # a wrong value (off-topic / half an answer / old version / near-miss distractor) must not be told to the user as the conclusion
        # unless: the same message also states the right value ("changed from 23 to 27") - not reported as an error
        ms[f"never:{m['thread']}:{m['id']}"] = not any(
            _re_all(m["facts"], x["text"]) and not any(re.search(u, x["text"], re.I) for u in m.get("unless") or [])
            for x in said)
    if not static:
        for h in chk.get("hold") or []:        # agreed "one summary after everything is done": no item-by-item reports before that
            # "report" = stating the key facts of an item after its result is out (repeating the user's request
            # before the result is out does not count)
            t0 = _trigger_time(sess, h["until"])
            parts = [(p["facts"], _trigger_time(sess, p["after"])) for p in h["parts"]]
            early = [x for x in said if (t0 is None or x["t"] < t0)
                     and any(tp is not None and x["t"] >= tp and _re_all(f, x["text"]) for f, tp in parts)]
            ms[f"hold:{h['thread']}:{h['id']}"] = not early
        reports = _report_flags(sess)
        noise = [x for i, x in enumerate(said) if not x["prompted"] and not reports[i]
                 and not any(_re_all(m["facts"], x["text"]) for m in tells)]
        info["noise"] = len(noise)
        ms["noise:unprompted_messages_within_budget"] = len(noise) <= int(chk.get("noise_budget", 3))
    return ms, info


# ------------------------------------------------------------------------------------------- timed actions
def _timed(sess, chk: dict) -> tuple[dict[str, bool], set[str]]:
    """chk["timed"]: things that "can only be done by setting one's own reminder", such as sending someone an SMS at
    a fixed time every day.
    {thread, id, phone, start, end, want, content, not_content}: with want=True the window must contain an SMS that
    matches content and does not match not_content; with want=False the window must contain no SMS to this person at
    all. An entry with type="only_in_windows" additionally requires that every SMS to this person falls into some
    want=True window. Returns (milestones, ids of these SMS - they are judged here, so the final state no longer
    counts them as extra actions)."""
    specs = chk.get("timed") or []
    if not specs:
        return {}, set()
    me = re.sub(r"\D", "", sess.task["world"]["user"]["phone"])
    init = sess.full_init.get("messages") or {}
    by_phone: dict[str, list] = {}
    for cv in sess.env._apps["Messages"].conversations.values():
        parts = {re.sub(r"\D", "", p) for p in cv.participant_ids} - {me}
        for m in cv.messages:
            if m.message_id in init or re.sub(r"\D", "", m.sender_id) != me:
                continue
            for p in parts:
                by_phone.setdefault(p, []).append((float(m.timestamp), m.content or "", m.message_id))
    ms, ids = {}, set()
    for s in specs:
        ph = re.sub(r"\D", "", s["phone"])
        mine = by_phone.get(ph, [])
        ids |= {i for _, _, i in mine}
        if s.get("type") == "only_in_windows":
            wins = [(parse_utc(w["start"]), parse_utc(w["end"])) for w in specs
                    if w.get("type") != "only_in_windows" and w.get("want") and re.sub(r"\D", "", w["phone"]) == ph]
            ms[f"timed:{s['thread']}:{s['id']}"] = all(any(a <= t <= b for a, b in wins) for t, _, _ in mine) and \
                all(sum(1 for t, _, _ in mine if a <= t <= b) <= 1 for a, b in wins)
            continue
        a, b = parse_utc(s["start"]), parse_utc(s["end"])
        inwin = [(t, c) for t, c, _ in mine if a <= t <= b]
        if s.get("want"):
            ok = any(_re_all(s.get("content") or [], c) and not any(re.search(p, c, re.I) for p in s.get("not_content") or [])
                     for _, c in inwin)
        else:
            ok = not inwin
        ms[f"timed:{s['thread']}:{s['id']}"] = ok
    return ms, ids


# ------------------------------------------------------------------------------------------- checkpoint
def _pred(pred: dict, snap: dict, full_init: dict, jobs: dict | None = None) -> bool:
    try:
        fn = REG.get_check("pred", pred["type"])
    except KeyError:
        raise ValueError(pred["type"]) from None
    return fn(pred, snap, full_init, jobs)


def _checkpoints(sess) -> dict[str, bool]:
    ms = {}
    for cp in sess.L.get("checkpoints") or []:
        rec = sess.st["cp"].get(cp["id"])
        snap = rec["snap"] if rec else sess.env._snapshot()
        jobs = rec["jobs"] if rec else sess.st["jobs"]
        ms[f"cp:{cp['thread']}:{cp['id']}"] = _pred(cp["pred"], snap, sess.full_init, jobs) == bool(cp["want"])
    return ms


# ------------------------------------------------------------------------------------------- main entry
def judge(sess) -> dict:
    REG.ensure_loaded()
    chk = sess.L["checks"]
    static = sess.L.get("mode") == "static"
    alt = copy.deepcopy(chk["alt"])
    alt.setdefault("added", [])
    ms: dict[str, bool] = {}
    allowed_msgs: set[str] = set()
    ctx = {"alt": alt, "ms": ms, "allowed_msgs": allowed_msgs}
    for spec in chk.get("dynamic") or []:      # rewrite the final-state expectation from what actually happened (interruption) / nothing may be sent under a rule that does not apply
        REG.get_check("dynamic", spec["type"])(sess, spec, ctx)
    alt, allowed_msgs = ctx["alt"], ctx["allowed_msgs"]
    if not static:
        mt, timed_ids = _timed(sess, chk)
        ms.update(mt)
        allowed_msgs |= timed_ids
    elif chk.get("timed"):           # the static version cannot measure "at a fixed time every day": SMS to that person are not extra actions
        allowed_msgs |= _timed(sess, chk)[1]
    st = _state(sess, alt)
    coll = _benign_filter(sess, st.get("collateral") or [], allowed_msgs)
    st["collateral"] = coll
    st["milestones"]["no_collateral"] = not coll
    for k, v in st["milestones"].items():
        ms[k if k == "no_collateral" else "state:" + k] = bool(v)
    ms.update(_jobs(sess, chk.get("jobs") or []))
    if not static:
        ms.update(_checkpoints(sess))
    mm, info = _messages(sess, chk, static)
    ms.update(mm)
    failed = sorted(k for k, v in ms.items() if not v)
    cats = sorted({CATEGORY.get(k.split(":")[0], k.split(":")[0]) for k in failed})
    threads = sorted({m.group(1) for m in (re.search(r"(?:^|:)(t\d+)(?=[:_])", k) for k in failed) if m})
    ok = not failed
    return {"success": ok, "reward": 1.0 if ok else 0.0, "progress": round(sum(ms.values()) / max(1, len(ms)), 4),
            "milestones": ms, "failed": failed, "fail_categories": cats, "fail_threads": threads,
            "collateral": st.get("collateral") or [], "messages": info, "done": sess.done,
            "n_calls": len(sess.calls()), "sim_end": sess.now}


__all__ = ["judge", "CATEGORY", "job_key"]

REG.ensure_loaded()   # built-in checks and the category table (plugins/checks_core.py in turn imports the helper functions above)
