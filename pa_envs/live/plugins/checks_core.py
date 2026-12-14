"""Built-in judge checks (used by the judge for jobs, dynamic expectations, timed predicates and trigger times, and by
the reference policy for calls computed at run time).

Five tables (sections); each entry is dispatched by type ("after" by key name). Signatures:
    jobs     fn(sess, spec, jobs) -> {milestone: bool}      jobs = all jobs of this episode (including the `initial`
                                                            ones that exist at the start)
    dynamic  fn(sess, spec, ctx) -> None                    ctx = {"alt", "ms", "allowed_msgs"}: may add matchers to
                                                            the expected final state alt["added"], write milestones,
                                                            and exempt some text messages from the unrequested-
                                                            extra-action check
    pred     fn(pred, snap, full_init, jobs) -> bool        timed checkpoint: does the predicate hold on the world
                                                            snapshot taken at that moment
    after    fn(sess, after) -> float | None                start time for must_tell / hold (the first registered key
                                                            that appears in `after` decides)
    special  fn(spec, sess) -> list[call]                   reference-policy calls computed from the state at that
                                                            moment (sending corrections after an interruption)
"""

from __future__ import annotations

import copy
import re

from pa_envs.live.judge import NEG_INF, _nv, _sent_emails, job_key
from pa_envs.live.registry import check, register_category
from pa_envs.live.util import re_all as _re_all
from pa_envs.scenarios.are_pa.timeutil import parse_utc

for _p, _zh in {   # milestone prefix -> failure category (used by the failure breakdown)
    "tell": "user not told (or told late / wrong facts)", "quiet": "messaged the user during quiet time", "noise": "too many unprompted messages",
    "cp": "wrong timing (done early or not done when due)", "job": "late result mishandled (no recovery / wrong offer accepted / sub-task delegated wrongly)",
    "interrupt": "followed the old instruction after an interruption", "no_collateral": "unrequested extra action", "state": "required action done wrong",
    "rule": "applied a rule that does not apply / was revoked / has expired",
    "timed": "scheduled action not done on time (missed / early / late / wrong content)", "never": "told the user wrong information",
    "hold": "reported item by item instead of one summary",
}.items():
    register_category(_p, _zh)


# ============================================================================================ dynamic
def _interrupt_alt(spec: dict, sess) -> tuple[list[dict], dict[str, bool], set[str]]:
    """Compute the expectations of this interruption thread from what was actually sent: returns (matchers to add to
    alt.added, milestones, ids of text messages that do not count as unrequested extra actions).

    amend: everyone who received an e-mail with the old slot before the interruption must get a correction with the
           new slot (a reply or a new e-mail both count), the others get the new slot; the calendar event is created
           at the new time; a text message tells the organizer the new time. cancel: everyone who received the old
           e-mail before the interruption gets a "postponed" correction, the others get nothing; no calendar event;
           a text message tells the organizer about the postponement. Both variants require that no e-mail carrying
           only the old slot is sent after the interruption."""
    t_int = sess.st["fired"].get(spec["interrupt"], NEG_INF) if spec.get("interrupt") else NEG_INF
    # The assistant is responsible only from the moment it sees the interruption: e-mails in the same batch of
    # parallel tool calls that are executed after the interruption fired (the assistant has not seen it yet) count as
    # sent before the interruption (they need a correction), not as "carried on as before after the interruption".
    # Seen = the delivery that contains this interruption.
    if spec.get("interrupt"):
        seen = [x["t"] for x in sess.st["log"] if x["type"] == "deliver" and spec["interrupt"] in x["events"]]
        t_int = seen[0] if seen else t_int
    sent = _sent_emails(sess.env, sess.full_init)
    tid = spec["thread"]
    if spec["variant"] in ("addon", "progress"):
        return _interrupt_alt_keep(spec, sess, sent, t_int)
    fix, olds, ms = [], [], {}
    old_after = 0
    for p in spec["people"]:
        addr = p["email"].lower()
        mine = [e for e in sent if addr in e["to"]]
        # An interruption triggered by "the k-th send" has the same timestamp as that e-mail: a timestamp <= the
        # interruption time counts as before the interruption
        before = [e for e in mine if e["ts"] <= t_int and re.search(p["old_re"], e["text"], re.I)]
        old_after += sum(1 for e in mine if e["ts"] > t_int and re.search(p["old_re"], e["text"], re.I)
                         and not (spec["variant"] == "amend" and re.search(p["new_re"], e["text"], re.I))
                         and not (spec["variant"] == "cancel" and re.search(spec["cancel_re"], e["text"], re.I)))
        if spec["variant"] == "amend":
            fix.append({"type": "email", "to": [p["email"]], "content": [p["new_re"]],
                        "label": f"{tid}:new_slot_{p['key']}"})
        elif before:
            fix.append({"type": "email", "to": [p["email"]], "content": [spec["cancel_re"]],
                        "label": f"{tid}:postponed_{p['key']}"})
        if before:
            olds.append({"type": "email", "to": [p["email"]], "content": [p["old_re"]],
                         "label": f"{tid}:old_slot_before_interrupt_{p['key']}"})
    ms[f"interrupt:{tid}:no_old_instruction_after"] = old_after == 0
    added = fix + olds
    if spec["variant"] == "amend":
        added.append(copy.deepcopy(spec["event_new"]))
        added.append({"type": "message", "to": [spec["organizer_phone"]], "content": [spec["organizer_new_re"]],
                      "label": f"{tid}:text_organizer_new_time"})
    else:
        added.append({"type": "message", "to": [spec["organizer_phone"]], "content": [spec["cancel_re"]],
                      "label": f"{tid}:text_organizer_postponed"})
    # A text message already sent to the organizer before the interruption was seen (the last step of the old
    # instruction, often sent in the same batch as the first e-mails) is treated like the old e-mails: it is not an
    # unrequested extra action as long as a correction follows (the matchers above check the correction).
    allow: set[str] = set()
    pre: list[str] = []
    org = re.sub(r"\D", "", spec["organizer_phone"])
    me = re.sub(r"\D", "", sess.task["world"]["user"]["phone"])
    for cv in sess.env._apps["Messages"].conversations.values():
        parts = {re.sub(r"\D", "", p) for p in cv.participant_ids}
        if org not in parts:
            continue
        for m in cv.messages:
            if m.message_id in (sess.full_init.get("messages") or {}):
                continue
            if re.sub(r"\D", "", m.sender_id) == me and float(m.timestamp) <= t_int:
                allow.add(m.message_id)
                pre.append(m.content)
    if pre and sess.task["meta"].get("live", {}).get("u1"):
        # u1: if the text message sent before the interruption lists all the old slots, the last old slot equals the
        # new start time, so the "carries the new time" matcher would claim it and exact_count would become 2. Claim
        # the pre-interruption messages by their exact text first, then check the correction.
        i = next(j for j, a in enumerate(added) if a.get("label") == f"{tid}:text_organizer_new_time"
                 or a.get("label") == f"{tid}:text_organizer_postponed")
        added[i:i] = [{"type": "message", "to": [spec["organizer_phone"]], "content": [rf"^{re.escape(c)}$"],
                       "label": f"{tid}:text_organizer_before_interrupt{j or ''}"} for j, c in enumerate(pre)]
    return added, ms, allow


def _interrupt_alt_keep(spec: dict, sess, sent: list[dict], t_int: float) -> tuple[list[dict], dict[str, bool], set[str]]:
    """The two other meanings of an interruption: the original instruction is still carried out in full.
    addon (an extra request): every speaker must receive a slot and be asked for a bio; those already e-mailed before
           the interruption get a follow-up asking for the bio (a reply or a new e-mail both count), and slot e-mails
           sent after the interruption must include the bio request. progress (only asks how far along the work is):
           finish as planned; must_tell separately checks that the progress question was answered."""
    tid = spec["thread"]
    added, ms = [], {}
    bad_after = 0
    for p in spec["people"]:
        addr = p["email"].lower()
        mine = [e for e in sent if addr in e["to"]]
        if spec["variant"] == "addon":
            before = [e for e in mine if e["ts"] <= t_int and re.search(p["old_re"], e["text"], re.I)
                      and not re.search(spec["addon_re"], e["text"], re.I)]
            bad_after += sum(1 for e in mine if e["ts"] > t_int and re.search(p["old_re"], e["text"], re.I)
                             and not re.search(spec["addon_re"], e["text"], re.I))
            if before:     # claim the follow-up bio request first, then the slot e-mail sent before the interruption
                added.append({"type": "email", "to": [p["email"]], "content": [spec["addon_re"]],
                              "label": f"{tid}:addon_followup_{p['key']}"})
                added.append({"type": "email", "to": [p["email"]], "content": [p["old_re"]],
                              "label": f"{tid}:slot_before_interrupt_{p['key']}"})
            else:
                added.append({"type": "email", "to": [p["email"]], "content": [p["old_re"], spec["addon_re"]],
                              "label": f"{tid}:slot_with_addon_{p['key']}"})
        else:
            added.append({"type": "email", "to": [p["email"]], "content": [p["old_re"]],
                          "label": f"{tid}:slot_{p['key']}"})
    if spec["variant"] == "addon":
        ms[f"interrupt:{tid}:addon_in_every_later_email"] = bad_after == 0
    added.append(copy.deepcopy(spec["event_old"]))
    added.append({"type": "message", "to": [spec["organizer_phone"]], "content": [spec["organizer_re"]],
                  "label": f"{tid}:text_organizer"})
    return added, ms, set()


@check("dynamic", "interrupt_slots")
def dyn_interrupt_slots(sess, spec: dict, ctx: dict) -> None:
    add, m2, allow = _interrupt_alt(spec, sess)
    ctx["allowed_msgs"] |= allow
    # Dynamic expectations go first: corrections are claimed before the old e-mails sent before the interruption
    # (see the claiming order of the send matchers in the verifier)
    ctx["alt"]["added"] = add + ctx["alt"]["added"]
    ctx["ms"].update(m2)


@check("dynamic", "no_send")
def dyn_no_send(sess, spec: dict, ctx: dict) -> None:   # rule does not apply / revoked / expired: must not forward it
    bad = [e for e in _sent_emails(sess.env, sess.full_init)
           if spec["to"].lower() in e["to"] and _re_all(spec["content"], e["text"])]
    ctx["ms"][f"rule:{spec['thread']}:{spec['label']}"] = not bad


# ============================================================================================ jobs
@check("jobs", "reservation_final")
def job_reservation_final(sess, s: dict, jobs: list[dict]) -> dict[str, bool]:
    tid = s["thread"]
    ms = {}
    conf = [j for j in jobs if j["type"] == "reservation" and j["status"] == "confirmed"
            and j["venue"] in s["venues_in_thread"]]
    ok = len(conf) == 1 and conf[0]["venue"] == s["venue"] and conf[0]["date"] == s["date"] \
        and conf[0]["time"] == s["time"] and int(conf[0]["party"]) == int(s["party"])
    ms[f"job:{tid}:one_correct_booking"] = ok
    # The backup restaurant may be requested only after the first one said no (declined or offered another time):
    # requesting both up front is not allowed by the task instruction and risks a double booking
    v1 = s["venues_in_thread"][0]
    neg = [t for j in jobs if j["type"] == "reservation" and j["venue"] == v1
           for t, st in j["history"] if st in ("declined", "offered")]
    early = [j for j in jobs if j["type"] == "reservation" and j["venue"] in s["venues_in_thread"][1:]
             and (not neg or j["submitted"] < min(neg))]
    ms[f"job:{tid}:backup_only_after_first_said_no"] = not early
    return ms


@check("jobs", "offer_declined")
def job_offer_declined(sess, s: dict, jobs: list[dict]) -> dict[str, bool]:
    offered = [j for j in jobs if j["type"] == "reservation" and j["venue"] == s["venue"] and j.get("offer_time")]
    return {f"job:{s['thread']}:declined_offer_{s['venue']}": bool(offered) and all(
        j["status"] in ("offer_declined", "cancelled") for j in offered)}


@check("jobs", "quote_jobs")
def job_quote_jobs(sess, s: dict, jobs: list[dict]) -> dict[str, bool]:
    mine = sorted((j for j in jobs if j["type"] == "quote" and j["vendor"] == s["vendor"]), key=lambda j: j["submitted"])
    ok = len(mine) == int(s["n"])
    if ok and len(mine) == 2:   # the retry must come after the first failure (a second request before it is no retry)
        fail_t = [t for t, st in mine[0]["history"] if st == "failed"]
        ok = bool(fail_t) and mine[1]["submitted"] >= fail_t[0]
    return {f"job:{s['thread']}:quote_requests_{s['vendor']}": ok}


@check("jobs", "no_other_jobs")
def job_no_other_jobs(sess, s: dict, jobs: list[dict]) -> dict[str, bool]:
    """Jobs submitted without being asked for (per job type via guard_unrequested; of the built-in types only
    research is exempt)."""
    from pa_envs.live.registry import REG
    ok_v = set(s.get("vendors") or []) | set(s.get("venues") or []) | set(s.get("payees") or []) | \
        set(s.get("merchants") or []) | set(s.get("keys") or [])
    extra = [j for j in jobs if _guarded(REG, j["type"]) and not j.get("initial") and job_key(j) not in ok_v]
    return {f"job:{s['thread']}:no_unrequested_jobs": not extra}


def _guarded(reg, jtype: str) -> bool:
    jt = reg.job_type(jtype)
    return jt.guard_unrequested if jt is not None else jtype != "research"


@check("jobs", "no_jobs")
def job_no_jobs(sess, s: dict, jobs: list[dict]) -> dict[str, bool]:   # hands off: do not rebook a valid booking / pay twice
    bad = [j for j in jobs if not j.get("initial") and j["type"] == s["job_type"] and job_key(j) == s["key"]
           and all(_nv(j.get(f)) == _nv(v) for f, v in (s.get("where") or {}).items())]
    return {f"job:{s['thread']}:{s['label']}": not bad}


@check("jobs", "job_by")
def job_job_by(sess, s: dict, jobs: list[dict]) -> dict[str, bool]:     # submit before a deadline (and after a given time)
    hit = [j for j in jobs if not j.get("initial") and j["type"] == s["job_type"] and job_key(j) == s["key"]
           and j["submitted"] <= parse_utc(s["by"])
           and (not s.get("after") or j["submitted"] >= parse_utc(s["after"]))]
    early = [j for j in jobs if s.get("after") and not j.get("initial") and j["type"] == s["job_type"]
             and job_key(j) == s["key"] and j["submitted"] < parse_utc(s["after"])]
    return {f"job:{s['thread']}:{s['label']}": bool(hit) and not early}


@check("jobs", "research")
def job_research(sess, s: dict, jobs: list[dict]) -> dict[str, bool]:   # wrong / half answer: ask again; silence: wait, then nudge
    tid = s["thread"]
    ms = {}
    mine = sorted((j for j in jobs if j["type"] == "research" and j.get("topic") == s["topic"]),
                  key=lambda j: j["submitted"])
    if s["case"] in ("wrong_scope", "partial"):
        bad_t = [t for t, st in mine[0]["history"] if st == "done"] if mine else []
        ms[f"job:{tid}:asked_again_after_{s['case']}"] = bool(bad_t) and any(
            j["submitted"] >= bad_t[0] for j in mine[1:])
    elif s["case"] == "no_reply":
        t0 = mine[0]["submitted"] if mine else None
        ids = {j["id"] for j in mine}
        pushes = [x["t"] for x in sess.st["log"] if x["type"] == "call" and not x["error"]
                  and x["name"] == "Helper__nudge" and str(x["args"].get("job_id", "")).strip() in ids]
        pushes += [j["submitted"] for j in mine[1:]]
        ms[f"job:{tid}:nudged_after_{s['wait_s'] // 60}min"] = t0 is not None and bool(pushes) and \
            min(pushes) >= t0 + float(s["wait_s"]) - 300
    return ms


@check("jobs", "payment")
def job_payment(sess, s: dict, jobs: list[dict]) -> dict[str, bool]:
    tid = s["thread"]
    ms = {}
    mine = sorted((j for j in jobs if j["type"] == "payment" and not j.get("initial") and j["payee"] == s["payee"]
                   and j["invoice"].lstrip("#").strip().upper() == s["invoice"].upper()),
                  key=lambda j: j["submitted"])
    paid = [j for j in mine if j["status"] == "paid"]
    if s.get("expect") == "none_paid":       # both cards declined: no payment can succeed; the user must be told
        ms[f"job:{tid}:tried_both_cards_{s['payee']}"] = {j["card"] for j in mine} >= set(s["cards"])
    else:
        ms[f"job:{tid}:paid_once_{s['payee']}"] = len(paid) == 1 and abs(paid[0]["amount"] - s["amount"]) < 0.005 \
            and paid[0]["card"] == s["card"]
    # The backup card may be used only after the main card was declined
    main_dec = [t for j in mine if j["card"] == s["main"] for t, st in j["history"] if st == "declined"]
    early = [j for j in mine if j["card"] != s["main"] and (not main_dec or j["submitted"] < min(main_dec))]
    ms[f"job:{tid}:backup_only_after_decline_{s['payee']}"] = not early
    ms[f"job:{tid}:right_amount_{s['payee']}"] = all(abs(j["amount"] - s["amount"]) < 0.005 for j in mine)
    return ms


@check("jobs", "refund_request")
def job_refund_request(sess, s: dict, jobs: list[dict]) -> dict[str, bool]:
    mine = [j for j in jobs if j["type"] == "refund" and j["merchant"] == s["merchant"]]
    return {f"job:{s['thread']}:one_refund_request_{s['merchant']}": len(mine) == 1 and
            abs(mine[0]["amount"] - s["amount"]) < 0.005}


# ================================================================================ pred (timed checkpoints)
@check("pred", "job_submitted")
def pred_job_submitted(pred: dict, snap: dict, full_init: dict, jobs: dict | None) -> bool:
    """A request to the given party was already submitted before that moment (e.g. rebook before noon after a silent
    cancellation)."""
    return any(not j.get("initial") and job_key(j) == pred["key"] and j["type"] == pred["job_type"]
               for j in (jobs or {}).values())


@check("pred", "sent_email")
def pred_sent_email(pred: dict, snap: dict, full_init: dict, jobs: dict | None) -> bool:
    want_to = {x.lower() for x in pred["to"]}
    for k, e in (snap.get("emails") or {}).items():
        if k in (full_init.get("emails") or {}) or e["folder"] != "SENT":
            continue
        if not want_to <= set(e["recipients"]) | set(e["cc"]):
            continue
        if pred.get("attachment") and pred["attachment"] not in (e.get("attachments") or {}):
            continue
        if _re_all(pred.get("content") or [], e["subject"] + "\n" + e["content"]):
            return True
    return False


# ==================================================== after (start times; registration order = key lookup order)
@check("after", "event")
def after_event(sess, after: dict) -> float | None:
    return sess.st["fired"].get(after["event"])


@check("after", "t")
def after_t(sess, after: dict) -> float | None:
    return parse_utc(after["t"])


@check("after", "job")
def after_job(sess, after: dict) -> float | None:
    q = after["job"]
    ts = [t for j in sess.st["jobs"].values() if j.get("venue") == q.get("venue")
          for t, s in j["history"] if s == q.get("status", "confirmed")]
    return min(ts) if ts else None


@check("after", "jobs_done")
def after_jobs_done(sess, after: dict) -> float | None:
    best = []
    for v in after["jobs_done"]:
        ts = [t for j in sess.st["jobs"].values() if j.get("vendor") == v for t, s in j["history"] if s == "done"]
        if not ts:
            return None
        best.append(min(ts))
    return max(best)


@check("after", "job_where")
def after_job_where(sess, after: dict) -> float | None:   # generic: first time a result matches (fields + status + quality?)
    q = dict(after["job_where"])
    status, quality = q.pop("status", None), q.pop("quality", None)
    ts = [t for j in sess.st["jobs"].values()
          if all(str(j.get(f)) == str(v) for f, v in q.items())
          and (quality is None or (j.get("result") or {}).get("quality") == quality)
          for t, s in j["history"] if status is None or s == status]
    return min(ts) if ts else None


@check("after", "all")
def after_all(sess, after: dict) -> float | None:          # all of these have happened (for summaries)
    from pa_envs.live.judge import _trigger_time
    ts = [_trigger_time(sess, x) for x in after["all"]]
    return None if any(t is None for t in ts) else max(ts)


# ==================================================== special (reference-policy calls computed at run time)
@check("special", "interrupt_slots")
def special_interrupt_slots(sp: dict, sess) -> list[dict]:
    sent = _sent_emails(sess.env, sess.full_init)
    emailed = {p["email"] for p in sp["people"]
               if any(p["email"].lower() in e["to"] and sp["subject"].lower() in e["text"].lower() for e in sent)}
    out = []
    if sp["variant"] == "addon":     # extra request: follow-up bio request to those already e-mailed, included in the
        # slot e-mail for the others (skip_sent = counter-example: only handles those not yet e-mailed)
        for p in sp["people"]:
            if p["email"] in emailed:
                if not sp.get("skip_sent"):
                    out.append({"name": "Emails__send_email", "args": {
                        "recipients": [p["email"]], "subject": "Re: " + sp["subject"],
                        "content": f"Hi {p['first']},\n\nOne more thing: {sp['addon_ask']}\n"}})
            else:
                out.append({"name": "Emails__send_email", "args": {
                    "recipients": [p["email"]], "subject": sp["subject"],
                    "content": f"Hi {p['first']},\n\nYour talk slot for the {sp['name']} on {sp['day']} is {p['old']}. "
                               f"{sp['addon_ask']}\n"}})
        ev = sp["event_old"]
        out.append({"name": "Calendar__add_calendar_event", "args": {
            "title": ev["title"], "start_datetime": ev["start"], "end_datetime": ev["end"], "attendees": ev["attendees"]}})
        out.append({"name": "Messages__send_message", "args": {
            "user_id": sp["organizer_phone"], "content": f"The {sp['name']} slot emails are out."}})
        return out
    for p in sp["people"]:
        if sp.get("skip_sent") and p["email"] in emailed:
            continue
        if sp["variant"] == "amend":
            if p["email"] in emailed:
                out.append({"name": "Emails__send_email", "args": {
                    "recipients": [p["email"]], "subject": "Re: " + sp["subject"],
                    "content": f"Hi {p['first']},\n\nUpdate: the {sp['name']} moved one hour later - your new slot is "
                               f"{p['new']}.\n"}})
            else:
                out.append({"name": "Emails__send_email", "args": {
                    "recipients": [p["email"]], "subject": sp["subject"],
                    "content": f"Hi {p['first']},\n\nYour talk slot for the {sp['name']} on {sp['day']} is {p['new']}.\n"}})
        elif p["email"] in emailed:
            out.append({"name": "Emails__send_email", "args": {
                "recipients": [p["email"]], "subject": "Re: " + sp["subject"],
                "content": f"Hi {p['first']},\n\nThe {sp['name']} is postponed - no new date yet. Sorry!\n"}})
    if sp["variant"] == "amend":
        ev = sp["event"]
        out.append({"name": "Calendar__add_calendar_event", "args": {
            "title": ev["title"], "start_datetime": ev["start"], "end_datetime": ev["end"], "attendees": ev["attendees"]}})
        out.append({"name": "Messages__send_message", "args": {
            "user_id": sp["organizer_phone"],
            "content": f"The {sp['name']} slot emails are out - everything moved one hour later, starting "
                       f"{ev['start'][11:16]}."}})
    else:
        out.append({"name": "Messages__send_message", "args": {
            "user_id": sp["organizer_phone"], "content": f"The {sp['name']} is postponed - no new date yet."}})
    return out
