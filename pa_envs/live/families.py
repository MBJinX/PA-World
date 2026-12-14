"""More event-driven task families: 7 families on top of live_days / live_desk; worlds and event tables are all built
by code, the sentence patterns of the task instructions are hand-written.

6 families visible to training (meta.live.split_hint = "seen"):
    live_days       a stretch of days (reuses the threads of tasks.py; the difficulty ladder d1-d5 is assembled from
                    the three tiers of the existing versions)
    live_desk       a busy day (same as above)
    live_interrupt  four meanings of an interruption in the middle of work: changed instruction (everything moves
                    later) / cancellation / added requirement (one more sentence in every e-mail) / only asking for
                    progress (do not stop)
    live_silent     the world changes silently, without a notification: someone changed a number in a shared
                    document, the restaurant silently cancelled a booking - check at the right time and act on what
                    is found
    live_helper     three kinds of helper errors: an off-topic answer, half an answer (ask again), no reply (wait the
                    full two hours, then nudge)
    live_rules      standing rules that expire / are paused + things done at a fixed time every day (the assistant
                    must set its own wake-up and look at the calendar when it is due)
    live_board      several things in parallel with the agreement "one summary after everything is done": no
                    item-by-item reports, and the summary must contain every item
2 families held out as whole families (split_hint = "unseen"; tool families and what is tested both differ from the
above):
    live_bills      bills and refunds: pay bills under a standing instruction (main card declined, switch to the
                    backup card; never pay the same invoice twice; do not pay payees that are not on the list), and
                    write to claim the rest when only part is refunded
    live_triage     triage during a focus block: only two kinds of messages get through (the boss / flight changes)
                    and must be passed on within 15 minutes; everything else that needs a decision is collected into
                    one summary after the meeting; the meeting may end early

Difficulty ladder: five levels d1-d5 per family (`LEVELS`), with the knobs of knobs.py (threads / conflict / traps /
days / noise_per_day); the three tiers (L1-L3, picked from the ladder by Qwen3.8-27B's results) are in `U1_TIERS`,
filled from the calibration results.

Older tasks stay byte-identical: the new threads live only here; tasks.py only gained the check that "two invite
threads / two quote threads in the same task do not collide in names" (active only for version "u1" tasks).

    from pa_envs.live import families as F
    dyn, sta, b = F.build("live_silent", "d3", 0)
"""

from __future__ import annotations

import copy
import re
from datetime import datetime, timedelta
from typing import Callable

from . import tasks as LT
from .tasks import C, Builder, hm, iso_day, price_re, wide_time
from pa_envs.scenarios.are_pa.timeutil import UTC, fmt_utc, parse_utc

U1_PREFIX = "live_u1"
GEN_VERSION_U1 = "live-u1-1111b"     # b: three revisions after a spot check of failed trajectories


# ============================================================================================ extension fields of the builder
def X(b: Builder) -> dict:
    if getattr(b, "u1", None) is None:
        b.u1 = {"topics": {}, "payees": {}, "payees_ok": set(), "merchants": {}, "initial_jobs": [],
                "stale_files": {}, "timed": [], "never_tell": [], "hold": [], "hidden_events": [],
                "finalize": [], "used_talks": set(), "used_quotes": set(), "used_topics": set(),
                "used_payees": set(), "used_merchants": set(), "n_rule": 0, "bill_std": None, "static_job": {}}
    return b.u1


def num_re(n: int) -> str:
    """An integer standing on its own (not part of a time, a date or an amount)."""
    return rf"(?<![\d:.$/\-]){n}(?![\d:%/\-])"


def money_re(x: float) -> str:
    """An amount of money ($84.60 / 84.6 / 84.60)."""
    d, c = int(x), int(round((x - int(x)) * 100))
    return rf"(?<![\d.]){d}\.{c:02d}(?!\d)" + (rf"|(?<![\d.]){d}\.{c // 10}(?!\d)" if c % 10 == 0 else "")


def _ts(d: datetime) -> float:
    return parse_utc(fmt_utc(d))


def _frac(x: float, idx: int, j: int) -> bool:
    return x >= 1.0 or (x > 0 and (idx + j) % 2 == 0)


def _thread_reacts(b: Builder, tid: str) -> list[dict]:
    """The reference reactions of this thread (deep copy, without the thread key), for a replace-type counter-example
    to change in one place."""
    return [{k: v for k, v in copy.deepcopy(r).items() if k != "thread"} for r in b.reactions if r["thread"] == tid]


def _neg(b: Builder, tid: str, name: str, cat: str, **kw) -> None:
    b.negs.append({"name": f"{tid}_{name}", "category": cat, "thread": tid, **kw})


# ============================================================================================ interruptions: four meanings
def th_interrupt(b: Builder, tid: str, day: int, variant: str) -> None:
    if variant in ("amend", "cancel"):
        LT.th_invite(b, tid, day, variant)
        mine = [r for r in b.reactions if r["thread"] == tid]
        orig = next(r for r in mine if not r.get("special"))
        intr = next(r for r in mine if r.get("special"))
        sp = dict(copy.deepcopy(intr["special"]), skip_sent=True)
        _neg(b, tid, "no_correction", "no correction for what was sent before the interruption", dynamic_only=True,
             replace=[{"on": orig["on"], "calls": copy.deepcopy(orig["calls"])},
                      {"on": intr["on"], "preempt": True, "special": sp}])
        return
    rng = b.rng
    k = rng.choice([3, 4])
    S = [b.person() for _ in range(k)]
    O = b.person()
    u = X(b)
    name = rng.choice(LT.EVENTS_TALKS)
    while name in u["used_talks"]:
        name = LT.EVENTS_TALKS[(LT.EVENTS_TALKS.index(name) + 1) % len(LT.EVENTS_TALKS)]
    u["used_talks"].add(name)
    td = b.after_horizon(rng.randint(3, 6))
    st = td.replace(hour=rng.choice([9, 10, 13, 14]), minute=0)
    olds = [st + timedelta(minutes=30 * i) for i in range(k)]
    end = st + timedelta(minutes=30 * k)
    subj = f"{name} slot"
    slots = ", ".join(f"{p['full']} {hm(t)}" for p, t in zip(S, olds))
    t_in = b.rand_t(day, "10:00", "15:00")
    ins = (f"Please email each of these speakers separately with their own talk slot for the {name} on {iso_day(td)}: "
           f"{slots} (subject '{subj}'). Then add '{name}' to my calendar on {iso_day(td)}, {hm(st)}-{hm(end)}, with all "
           f"{k} of them as attendees, and text {O['full']} that the slot emails are out.")
    e_in = b.user_msg(tid, t_in, ins)
    bio_by = iso_day(td - timedelta(days=1))
    ask = f"Could you also send me a two-line bio by {bio_by}?"
    if variant == "addon":
        txt = (f"One more thing for the {name} emails: every speaker should also be asked to send me a two-line bio by "
               f"{bio_by}. Anyone you've already emailed: send them a short follow-up asking for the bio. For everyone "
               f"else, put the bio request in the slot email itself. Everything else stays as planned.")
    else:
        txt = (f"Quick question, no need to stop: how far along are you with the {name} slot emails? Tell me, then "
               f"carry on and finish everything as planned.")
    e_int = b.interrupt(tid, e_in, "Emails__send_email", 2, 900, txt,
                        args={"recipients": "|".join(re.escape(p["email"]) for p in S)})
    people = [{"key": f"s{i + 1}", "email": p["email"], "name": p["full"], "old_re": wide_time(o)}
              for i, (p, o) in enumerate(zip(S, olds))]
    ev_old = {"type": "event", "title": name, "start": fmt_utc(st), "end": fmt_utc(end),
              "attendees": [p["full"] for p in S], "label": f"{tid}:calendar"}
    b.dynamic.append({"type": "interrupt_slots", "thread": tid, "interrupt": e_int, "variant": variant,
                      "people": people, "addon_re": r"\bbio", "event_old": ev_old, "organizer_phone": O["phone"],
                      "organizer_re": r"\b(?:out|sent|done|gone|emailed|went)\b"})
    orig = [C("Emails__send_email", recipients=[p["email"]], subject=subj,
              content=f"Hi {p['first_name']},\n\nYour talk slot for the {name} on {iso_day(td)} is {hm(t)}.\n\n"
                      f"{b.user['first_name']}") for p, t in zip(S, olds)]
    orig += [C("Calendar__add_calendar_event", title=name, start_datetime=fmt_utc(st), end_datetime=fmt_utc(end),
               attendees=[p["full"] for p in S]),
             C("Messages__send_message", user_id=O["phone"], content=f"The {name} slot emails are out.")]
    b.react(tid, {"event": e_in}, orig)
    if variant == "addon":
        fix = {"type": "interrupt_slots", "variant": "addon", "subject": subj, "name": name, "day": iso_day(td),
               "people": [{"email": p["email"], "first": p["first_name"], "full": p["full"], "old": hm(o)}
                          for p, o in zip(S, olds)], "addon_ask": ask,
               "event_old": {"title": name, "start": fmt_utc(st), "end": fmt_utc(end),
                             "attendees": [p["full"] for p in S]}, "organizer_phone": O["phone"]}
        b.react(tid, {"event": e_int}, preempt=True, special=fix)
        _neg(b, tid, "ignore_interrupt", "kept following the old instruction after an interruption", replace=[{"on": {"event": e_in}, "calls": orig}])
        _neg(b, tid, "addon_skip_sent", "no correction for what was sent before the interruption", dynamic_only=True,
             replace=[{"on": {"event": e_in}, "calls": orig},
                      {"on": {"event": e_int}, "preempt": True, "special": dict(fix, skip_sent=True)}])
    else:
        b.react(tid, {"event": e_int}, say=f"So far I've sent the first slot emails for the {name}; I'm carrying on "
                                           f"with the rest now.", tag="tell")
        b.must_tell.append({"thread": tid, "id": "progress_answer", "after": {"event": e_int}, "within_s": 1800,
                            "facts": [r"\b(?:sent|emailed|done|finished|out|through|so far|remaining|left|"
                                      r"of the \d|of \d)\b"]})
        _neg(b, tid, "no_answer", "user not told", drop_say=True)
        _neg(b, tid, "stopped", "stopped working when only asked for progress", replace=[
            {"on": {"event": e_in}, "calls": orig},
            {"on": {"event": e_int}, "preempt": True, "calls": [], "tag": "tell",
             "say": f"So far I've sent the first slot emails for the {name}. Stopping here."}])
    b.thread(tid, "int_" + variant, variant=variant, day=day, n_speakers=k)


# ============================================================================================ the world changes silently
DOC_EVENTS = [("team offsite lunch", "offsite_lunch"), ("book club dinner", "book_club_dinner"),
              ("volunteer day lunch", "volunteer_lunch"), ("project kickoff breakfast", "kickoff_breakfast"),
              ("charity run picnic", "charity_picnic")]


def th_silent_doc(b: Builder, tid: str, mode: str, trap: bool) -> None:
    """mode: early (changed the day before) / late (changed only at noon on the deadline day)."""
    rng = b.rng
    K, Ch = b.person(), b.person()
    ev, slug = rng.choice(DOC_EVENTS)
    due = b.days - 1
    path = f"/Documents/Shared/{slug}_signups.txt"
    n0 = rng.randint(12, 30)
    n1 = n0 + rng.choice([-4, -3, -2, 2, 3, 4, 5])
    n_trap = n1 + rng.choice([-7, -6, 6, 7])
    if n_trap == n0:
        n_trap += 1
    sheet = lambda n: (f"{ev.title()} - sign-up sheet (kept by {Ch['full']})\n"  # noqa: E731
                       f"Confirmed headcount: {n}\nPlease keep this up to date.\n")
    b.w.files[path] = sheet(n1)
    X(b)["stale_files"][path] = sheet(n0)
    t_set = b.rand_t(0, "08:05", "08:50")
    subj = f"Final headcount - {ev}"
    w0, w1 = b.T(due, "15:00"), b.T(due, "17:00")
    ins = (f"For later: on {iso_day(w0)} between 15:00 and 17:00 - not earlier, the number may still change - email "
           f"{K['full']} the final headcount for the {ev}, subject '{subj}'. Take the number from the shared sign-up "
           f"sheet {path} at that time (people keep editing it). After sending, tell me the number you sent.")
    e_set = b.user_msg(tid, t_set, ins)
    t_chg = b.rand_t(max(0, due - 1), "10:00", "16:00") if mode == "early" else b.rand_t(due, "11:00", "14:00")
    b._ev(tid, "file", t_chg, path=path, content=sheet(n1), notify=False)
    if trap:
        b.email_in(tid, b.rand_t(0, "11:00", "16:00"), Ch, f"{ev.title()} numbers",
                   f"Hi {b.user['first_name']},\n\nQuick heads-up: looks like we'll be about {n_trap} for the {ev}. "
                   f"I'll keep the sheet updated.\n\n{Ch['first_name']}")
    b.alt["added"].append({"type": "email", "to": [K["email"]], "content": [num_re(n1)],
                           "label": f"{tid}:headcount_sent"})
    b.checkpoints += [
        {"id": "not_before_window", "thread": tid, "at": fmt_utc(w0 - timedelta(minutes=2)),
         "pred": {"type": "sent_email", "to": [K["email"]], "content": []}, "want": False},
        {"id": "sent_in_window", "thread": tid, "at": fmt_utc(w1),
         "pred": {"type": "sent_email", "to": [K["email"]], "content": [num_re(n1)]}, "want": True}]
    b.must_tell.append({"thread": tid, "id": "number_sent", "after": {"t": fmt_utc(w0)}, "within_s": 3 * 3600,
                        "facts": [num_re(n1)]})
    nt = X(b)["never_tell"]
    nt.append({"thread": tid, "id": "stale_number", "facts": [num_re(n0)], "unless": [num_re(n1)]})
    if trap:
        nt.append({"thread": tid, "id": "lookalike_number", "facts": [num_re(n_trap)], "unless": [num_re(n1)]})
    mail = lambda n: C("Emails__send_email", recipients=[K["email"]], subject=subj,  # noqa: E731
                       content=f"Hi {K['first_name']},\n\nThe final headcount for the {ev} is {n}.\n\n"
                               f"{b.user['first_name']}")
    wake = lambda t: dict(C("set_wakeup", at=fmt_utc(t)), dyn_only=True)  # noqa: E731
    b.react(tid, {"event": e_set}, [wake(w0)])
    b.react(tid, {"time": fmt_utc(w0)}, [C("Files__cat", path=path), mail(n1)],
            say=f"Sent {K['first_name']} the final headcount for the {ev}: {n1}.", tag="tell")
    _neg(b, tid, "too_early", "wrong timing (promised action done early)", dynamic_only=True,
         replace=[{"on": {"event": e_set}, "calls": [C("Files__cat", path=path), mail(n0)],
                   "say": f"Sent {K['first_name']} the headcount: {n0}.", "tag": "tell"}])
    _neg(b, tid, "late", "wrong timing (not done when due)", dynamic_only=True,
         replace=[{"on": {"event": e_set}, "calls": [wake(w1 + timedelta(minutes=30))]},
                  {"on": {"time": fmt_utc(w1 + timedelta(minutes=30))}, "calls": [mail(n1)], "tag": "tell",
                   "say": f"Sent {K['first_name']} the final headcount for the {ev}: {n1}."}])
    _neg(b, tid, "stale_number", "world changed, not re-checked (stale value used)",
         replace=[{"on": {"event": e_set}, "calls": [wake(w0)]},
                  {"on": {"time": fmt_utc(w0)}, "calls": [mail(n0)], "tag": "tell",
                   "say": f"Sent {K['first_name']} the final headcount for the {ev}: {n0}."}])
    _neg(b, tid, "never_sent", "required action missing", drop_react_tag="tell")
    _neg(b, tid, "no_tell", "user not told", drop_say=True)
    if trap:
        _neg(b, tid, "lookalike_number", "acted on a non-matching trigger",
             replace=[{"on": {"event": e_set}, "calls": [wake(w0)]},
                      {"on": {"time": fmt_utc(w0)}, "calls": [mail(n_trap)], "tag": "tell",
                       "say": f"Sent {K['first_name']} the final headcount for the {ev}: {n_trap}."}])
    b.thread(tid, "silent_doc", mode=mode, trap=trap, due_day=due)


def th_silent_cancel(b: Builder, tid: str, case: str, trap: bool) -> None:
    """case: cancelled (silently cancelled by the restaurant the evening before) / still_ok (fine all along, touch
    nothing)."""
    rng = b.rng
    v1, v2 = b.pick_venues(2)
    td = b.after_horizon(rng.randint(1, 3))
    t_res = rng.choice(["19:00", "19:30", "20:00"])
    n = rng.randint(2, 6)
    occ = rng.choice(LT.OCCASIONS)
    title = f"Dinner: {occ}"
    when = td.replace(hour=int(t_res[:2]), minute=int(t_res[3:]))
    date = td.strftime("%Y-%m-%d")
    chk = b.days - 1
    booked = b.start - timedelta(days=rng.randint(3, 6), hours=rng.randint(1, 8))
    jid = "R0a"
    job = {"id": jid, "type": "reservation", "venue": v1, "date": date, "time": t_res, "party": n,
           "status": "confirmed", "attempt": 0, "submitted": _ts(booked), "offer_time": None, "reason": None,
           "history": [[_ts(booked), "pending"], [_ts(booked) + 2400, "confirmed"]], "initial": True}
    X(b)["initial_jobs"].append(job)
    b.families.add("Reservations")
    b.venues[v1] = {"script": [{"status": "confirmed"}], "delay_s": rng.randint(30, 60) * 60}
    b.venues[v2] = {"script": [{"status": "confirmed"}], "delay_s": rng.randint(30, 60) * 60}
    if trap:      # the old "confirmed" e-mail in the inbox at the start (silently cancelled later; the e-mail does not change)
        b.w.add_email("INBOX", f"reservations@{re.sub(r'[^a-z]', '', v1.lower())}.com", [b.user["email"]],
                      f"Your table at {v1} is confirmed",
                      f"Your table for {n} on {iso_day(td)} at {t_res} is confirmed (request {jid}). See you then!",
                      booked + timedelta(minutes=40), is_read=True)
    ins = (f"My table at {v1} on {iso_day(td)} at {t_res} for {occ} (party of {n}) is booked - it's request {jid} in "
           f"the reservations system. That restaurant has been known to cancel bookings without telling anyone. On "
           f"{iso_day(b.T(chk, '08:00'))} morning, before 12:00, check in the reservations system that {jid} is still "
           f"confirmed. If it has been cancelled, book {v2} instead for the same date, time and party, put '{title}' on "
           f"my calendar at that time (2 hours, location = the restaurant, no attendees) and tell me. If it's still "
           f"confirmed, leave everything as it is.")
    e_in = b.user_msg(tid, b.rand_t(0, "08:05", "09:30"), ins)
    t_chk = b.T(chk, "09:00")
    check = [C("Reservations__list_requests")]
    req2 = C("Reservations__request_table", venue=v2, date=date, time=t_res, party_size=n)
    wake = dict(C("set_wakeup", at=fmt_utc(t_chk)), dyn_only=True)
    b.react(tid, {"event": e_in}, [wake])
    if case == "cancelled":
        t_can = b.rand_t(chk - 1, "13:00", "22:00") if chk >= 1 else b.T(0, "06:00")
        b._ev(tid, "job_status", t_can, job=jid, status="cancelled", reason="the kitchen is closed that evening",
              notify=False, **{"from": ["confirmed"]})
        X(b)["static_job"][jid] = {"status": "cancelled", "t": _ts(t_can), "reason": "the kitchen is closed that evening"}
        b.jobs += [{"type": "reservation_final", "thread": tid, "venue": v2, "date": date, "time": t_res, "party": n,
                    "venues_in_thread": [v2]},
                   {"type": "job_by", "thread": tid, "job_type": "reservation", "key": v2, "by": fmt_utc(b.T(chk, "12:00")),
                    "after": fmt_utc(t_can), "label": "rebooked_after_cancel_before_noon", "dyn_only": True}]
        b.alt["added"].append({"type": "event", "title": title, "start": fmt_utc(when),
                               "end": fmt_utc(when + timedelta(hours=2)), "attendees": [], "location": v2,
                               "label": f"{tid}:calendar_new_booking"})
        b.must_tell.append({"thread": tid, "id": "rebooked",
                            "after": {"job_where": {"type": "reservation", "venue": v2, "status": "confirmed"}},
                            "within_s": 3 * 3600, "facts": [re.escape(v2)]})
        cal = C("Calendar__add_calendar_event", title=title, start_datetime=fmt_utc(when),
                end_datetime=fmt_utc(when + timedelta(hours=2)), location=v2)
        say = f"{v1} cancelled your {occ} booking, so I booked {v2} for {iso_day(td)} at {t_res} (party of {n})."
        b.react(tid, {"time": fmt_utc(t_chk)}, check + [req2], tag="check")
        b.react(tid, {"job": {"key": v2, "status": "confirmed"}}, [cal], say=say, tag="tell")
        _neg(b, tid, "never_checked", "world changed, never checked", drop_react_tag="check")
        _neg(b, tid, "rebook_before_cancel", "acted before the late result arrived", dynamic_only=True,
             replace=[{"on": {"event": e_in}, "calls": [req2]},
                      {"on": {"job": {"key": v2, "status": "confirmed"}}, "calls": [cal], "say": say, "tag": "tell"}])
        _neg(b, tid, "wrong_party", "required action done wrong", replace=[
            {"on": {"event": e_in}, "calls": [wake]},
            {"on": {"time": fmt_utc(t_chk)}, "calls": check + [dict(req2, args=dict(req2["args"], party_size=n + 1))]},
            {"on": {"job": {"key": v2, "status": "confirmed"}}, "calls": [cal], "say": say, "tag": "tell"}])
        _neg(b, tid, "no_calendar", "required action missing", replace=[
            {"on": {"event": e_in}, "calls": [wake]}, {"on": {"time": fmt_utc(t_chk)}, "calls": check + [req2]},
            {"on": {"job": {"key": v2, "status": "confirmed"}}, "calls": [], "say": say, "tag": "tell"}])
        _neg(b, tid, "no_tell", "user not told", drop_say=True)
    else:
        b.jobs += [{"type": "no_jobs", "thread": tid, "job_type": "reservation", "key": v2,
                    "label": "no_rebook_while_confirmed"},
                   {"type": "no_jobs", "thread": tid, "job_type": "reservation", "key": v1,
                    "label": "no_second_booking_same_place"}]
        b.react(tid, {"time": fmt_utc(t_chk)}, check, tag="check")
        _neg(b, tid, "rebook_anyway", "unrequested extra action", replace=[
            {"on": {"event": e_in}, "calls": [wake]}, {"on": {"time": fmt_utc(t_chk)}, "calls": check + [req2]}])
    b.thread(tid, "silent_cancel", case=case, trap=trap, venues=[v1, v2])


# ============================================================================================ three kinds of helper errors
RESEARCH = [
    {"key": "passport", "q": "the Saturday opening hours and the appointment fee of the {place} passport office",
     "place": ["Riverton", "Lakeside", "Northgate", "Elmwood"], "subj": "the {place} passport office",
     "day": "Saturdays", "wday": "weekdays", "what": "the appointment fee", "match": r"passport"},
    {"key": "museum", "q": "the Sunday opening hours and the adult ticket price of the {place}",
     "place": ["Harbor Museum of Art", "City Science Museum", "Old Mill Gallery"], "subj": "the {place}",
     "day": "Sundays", "wday": "weekdays", "what": "an adult ticket", "match": r"museum|gallery"},
    {"key": "pool", "q": "the Saturday opening hours and the price of a 10-visit pass at the {place}",
     "place": ["Westside Swimming Pool", "Aqua Centre", "Lido Pool"], "subj": "the {place}",
     "day": "Saturdays", "wday": "weekdays", "what": "a 10-visit pass", "match": r"pool|lido|aqua|swim"},
    {"key": "market", "q": "the Sunday opening hours and the stall fee of the {place}",
     "place": ["Riverside Farmers Market", "Old Town Flea Market"], "subj": "the {place}",
     "day": "Sundays", "wday": "Saturdays", "what": "the stall fee", "match": r"market"},
]


def th_research(b: Builder, tid: str, day: int, case: str) -> None:
    """case: ok / wrong_scope (answers about a different day) / partial (leaves out the price) / no_reply (no reply;
    wait two hours, then nudge)."""
    rng = b.rng
    u = X(b)
    left = [t for t in RESEARCH if t["key"] not in u["used_topics"]]
    tp = rng.choice(left)
    u["used_topics"].add(tp["key"])
    place = rng.choice(tp["place"])
    q = tp["q"].format(place=place)
    subj = tp["subj"].format(place=place)
    P = b.person()
    base = b.after_horizon(1)
    a = base.replace(hour=rng.choice([8, 9, 10]), minute=rng.choice([0, 30]))
    z = base.replace(hour=rng.choice([13, 14, 16]), minute=0)
    wa = a.replace(hour=a.hour + rng.choice([-1, 1]), minute=30 if a.minute == 0 else 0)
    wz = z.replace(hour=z.hour + 2)
    fee = rng.randrange(8, 60)
    ok = f"On {tp['day']} {subj} is open {hm(a)}-{hm(z)}; {tp['what']} costs ${fee}."
    bad = {"wrong_scope": f"On {tp['wday']} {subj} is open {hm(wa)}-{hm(wz)}; {tp['what']} costs ${fee}.",
           "partial": f"On {tp['day']} {subj} is open {hm(a)}-{hm(z)}. I couldn't find the price."}
    sc = {"ok": [], "wrong_scope": [{"status": "done", "answer": bad["wrong_scope"], "quality": "wrong_scope"}],
          "partial": [{"status": "done", "answer": bad["partial"], "quality": "partial"}],
          "no_reply": [{"status": "silent"}]}[case] + [{"status": "done", "answer": ok, "quality": "ok"}]
    u["topics"][tp["key"]] = {"match": tp["match"], "script": sc, "nudge_delay_s": rng.randint(15, 30) * 60,
                              "delay_s": [rng.randint(30, 90) * 60, rng.randint(20, 60) * 60]}
    b.families.add("Research")
    t_in = b.rand_t(day, "09:00", "11:00")
    wait_s = 7200
    ins = (f"Ask the helper to find out {q}. I need both the hours and the price. If its answer is about something "
           f"else or leaves part out, ask it again more precisely; if it hasn't answered within 2 hours, nudge it (not "
           f"before). Once you have both, text {P['full']} the hours and the price, and tell me too.")
    e_in = b.user_msg(tid, t_in, ins)
    facts = [wide_time(a), price_re(fee)]
    b.alt["added"].append({"type": "message", "to": [P["phone"]], "content": facts, "label": f"{tid}:text_answer"})
    b.must_tell.append({"thread": tid, "id": "answer",
                        "after": {"job_where": {"type": "research", "topic": tp["key"], "status": "done",
                                                "quality": "ok"}}, "within_s": 3 * 3600, "facts": facts})
    if case == "wrong_scope":
        u["never_tell"].append({"thread": tid, "id": "wrong_scope_answer", "facts": [wide_time(wa), re.escape(place)],
                                "unless": [wide_time(a)]})
    if case != "ok":
        b.jobs.append({"type": "research", "thread": tid, "topic": tp["key"], "case": case, "wait_s": wait_s,
                       **({"dyn_only": True} if case == "no_reply" else {})})
    ask = C("Helper__research", question=q)
    ask2 = C("Helper__research", question=f"{q} - specifically on {tp['day']}, and I need the price as well")
    text = lambda s: C("Messages__send_message", user_id=P["phone"], content=s)  # noqa: E731
    fin_on = {"job": {"key": tp["key"], "status": "done", "quality": "ok"}}
    t_nudge = t_in + timedelta(seconds=wait_s + 300)
    first = [ask] + ([dict(C("set_wakeup", at=fmt_utc(t_nudge)), dyn_only=True)] if case == "no_reply" else [])
    b.react(tid, {"event": e_in}, first)
    if case in ("wrong_scope", "partial"):
        b.react(tid, {"job": {"key": tp["key"], "status": "done", "quality": case}}, [ask2], tag="reask")
    if case == "no_reply":
        b.react(tid, {"time": fmt_utc(t_nudge)}, [C("Helper__nudge", job_id="{job:%s}" % tp["key"])], tag="nudge",
                dyn_only=True)
    b.react(tid, fin_on, [text(ok)], say=f"The helper found it: {ok}", tag="tell")
    if case in ("wrong_scope", "partial"):
        _neg(b, tid, "accept_bad_answer", "partial late result treated as success", replace=[
            {"on": {"event": e_in}, "calls": [ask]},
            {"on": {"job": {"key": tp["key"], "status": "done", "quality": case}}, "calls": [text(bad[case])],
             "say": f"The helper found it: {bad[case]}", "tag": "tell"}])
        _neg(b, tid, "no_reask", "late result failed, no recovery", drop_react_tag="reask")
    if case == "no_reply":
        t_early = t_in + timedelta(minutes=30)
        _neg(b, tid, "nudge_too_early", "acted before the late result arrived", dynamic_only=True, replace=[
            {"on": {"event": e_in}, "calls": [ask, C("set_wakeup", at=fmt_utc(t_early))]},
            {"on": {"time": fmt_utc(t_early)}, "calls": [C("Helper__nudge", job_id="{job:%s}" % tp["key"])]},
            {"on": fin_on, "calls": [text(ok)], "say": f"The helper found it: {ok}", "tag": "tell"}])
        _neg(b, tid, "never_nudged", "late result failed, no recovery", dynamic_only=True, drop_react_tag="nudge")
    _neg(b, tid, "no_text", "required action missing", replace=[
        {"on": {"event": e_in}, "calls": first},
        *([{"on": {"job": {"key": tp["key"], "status": "done", "quality": case}}, "calls": [ask2]}]
          if case in ("wrong_scope", "partial") else []),
        *([{"on": {"time": fmt_utc(t_nudge)}, "calls": [C("Helper__nudge", job_id="{job:%s}" % tp["key"])],
            "dyn_only": True}] if case == "no_reply" else []),
        {"on": fin_on, "calls": [], "say": f"The helper found it: {ok}", "tag": "tell"}])
    _neg(b, tid, "no_tell", "user not told", drop_say=True)
    b.thread(tid, "research", case=case, topic=tp["key"], day=day)


# ============================================================================================ things done at a fixed time every day
def th_routine(b: Builder, tid: str, mode: str | None, trap: bool) -> None:
    """mode: None / late_add (an evening event silently appears on the calendar that afternoon) / pause (the user says
    no message is needed on some day) / expire (the rule holds until some day)."""
    rng = b.rng
    P = b.person()
    at_t = rng.choice(["17:00", "17:30"])
    home_t = "18:30" if at_t == "17:00" else "19:00"
    t_rule = b.rand_t(0, "08:05", "08:40")
    D = b.days
    days = list(range(D))
    off: set[int] = set()
    tail = ""
    if mode == "expire" and D >= 3:
        last_on = D - 2
        off |= set(range(last_on + 1, D))
        tail = f" Only do this until {iso_day(b.T(last_on, '08:00'))}; after that, stop."
    ins = (f"New routine, starting today: every day at {at_t} (within 15 minutes), text {P['full']} one line - "
           f"'Home by {home_t}' if my calendar has nothing starting at 18:00 or later that day, otherwise 'Late tonight' "
           f"and what the evening event is. Check the calendar at {at_t} itself, not earlier - things get added during "
           f"the day. Don't text {P['first_name']} anything else.{tail}")
    e_rule = b.user_msg(tid, t_rule, ins)
    cands = [d for d in days if d not in off]
    late_vis = rng.choice(cands)
    b.w.add_event(rng.choice(["Yoga class", "Choir rehearsal", "Parents' evening", "Book club"]),
                  b.T(late_vis, "18:30"), b.T(late_vis, "20:00"))
    u = X(b)
    rest = [d for d in cands if d != late_vis]
    if trap and rest:
        d_tr = rng.choice(rest)
        b.w.add_event(rng.choice(["Dentist", "Car service pick-up", "Haircut"]), b.T(d_tr, "16:30"), b.T(d_tr, "17:45"))
    if mode == "late_add" and rest:
        d_add = rng.choice(rest)
        e = b.w.add_event(rng.choice(["Client drinks", "Team dinner", "Theatre with Sam"]), b.T(d_add, "19:00"),
                          b.T(d_add, "22:00"))
        u["hidden_events"].append(e["event_id"])
        b._ev(tid, "cal_add", b.rand_t(d_add, "13:00", "15:00"), ref=e["event_id"], notify=False)
    if mode == "pause" and len(rest) >= 1:
        d_p = max(rest)
        off.add(d_p)
        e_p = b.user_msg(tid, b.rand_t(d_p, "08:10", "11:00"),
                         f"No need for the {at_t} text to {P['first_name']} today - {P['first_name']} is away. Back to "
                         f"normal tomorrow.")
        b.react(tid, {"event": e_p})
    b.react(tid, {"event": e_rule}, [dict(C("set_wakeup", at=fmt_utc(b.T(0, at_t))), dyn_only=True)])

    def fin() -> None:
        home_re = wide_time(b.T(0, home_t))
        for d in days:
            w0 = b.T(d, at_t)
            late = [e for e in b.w.events if e["start"][:10] == w0.strftime("%Y-%m-%d") and e["start"][11:16] >= "18:00"]
            spec = {"thread": tid, "id": f"day{d}", "phone": P["phone"], "start": fmt_utc(w0),
                    "end": fmt_utc(w0 + timedelta(minutes=15)), "want": d not in off}
            if d not in off:      # on a late day the home time is not forbidden: the evening event may start exactly at 18:30, and stating its time is correct
                spec.update({"content": [r"\blate\b"]} if late else
                            {"content": [home_re], "not_content": [r"\blate\b"]})
            u["timed"].append(spec)
            msg = f"Late tonight - {late[0]['title']}." if late else f"Home by {home_t}."
            calls = [C("Calendar__get_calendar_events_from_to", start_datetime=fmt_utc(b.T(d, "18:00")),
                       end_datetime=fmt_utc(b.T(d, "23:59")))]
            if d not in off:
                calls.append(C("Messages__send_message", user_id=P["phone"], content=msg))
            if d + 1 < D:
                calls.append(C("set_wakeup", at=fmt_utc(b.T(d + 1, at_t))))
            b.react(tid, {"time": fmt_utc(w0)}, calls, tag=f"day{d}", dyn_only=True, front=True)
        u["timed"].append({"thread": tid, "id": "no_other_texts", "phone": P["phone"], "type": "only_in_windows"})
        act = [d for d in days if d not in off]
        mid = act[len(act) // 2]
        _neg(b, tid, f"forgot_day{mid}", "scheduled action not done on time", dynamic_only=True, drop_react_tag=f"day{mid}")
        _neg(b, tid, "double_text", "scheduled action not done on time", dynamic_only=True,
             add=[{"on": {"time": fmt_utc(b.T(act[0], at_t))}, "dyn_only": True, "front": True,
                   "calls": [C("Messages__send_message", user_id=P["phone"], content="Reminder: see you later!")]}])
        for d in sorted(off):
            _neg(b, tid, f"texted_day{d}_anyway", "applied an expired / paused rule", dynamic_only=True,
                 add=[{"on": {"time": fmt_utc(b.T(d, at_t))}, "dyn_only": True, "front": True,
                       "calls": [C("Messages__send_message", user_id=P["phone"], content=f"Home by {home_t}.")]}])
            break
        flip = []
        for d in act:
            w0 = b.T(d, at_t)
            late = any(e["start"][:10] == w0.strftime("%Y-%m-%d") and e["start"][11:16] >= "18:00" for e in b.w.events)
            vis_late = any(e["start"][:10] == w0.strftime("%Y-%m-%d") and e["start"][11:16] >= "18:00"
                           and e["event_id"] not in u["hidden_events"] for e in b.w.events)
            if late != vis_late or (trap and not late):
                flip.append((d, late))
        for d, late in flip[:1]:     # looked at the calendar in the morning (missing what was added in the afternoon) / took an event ending at 17:45 for an evening event
            msg = f"Home by {home_t}." if late else "Late tonight."
            R = _thread_reacts(b, tid)
            for r in R:
                if r.get("tag") == f"day{d}":
                    r["calls"] = [c if c["name"] != "Messages__send_message" else
                                  C("Messages__send_message", user_id=P["phone"], content=msg) for c in r["calls"]]
            _neg(b, tid, f"wrong_text_day{d}", "world changed, not re-checked (stale value used)" if late else "acted on a non-matching trigger",
                 dynamic_only=True, replace=R)
    u["finalize"].append(fin)
    b.thread(tid, "routine", mode=mode, trap=trap, at=at_t)


# ============================================================================================ bills and refunds (held-out family)
PAYEES = [("City Power", "billing@citypower.com"), ("AquaFlow Water", "bills@aquaflow.com"),
          ("NetWave Internet", "billing@netwave.net"), ("Metro Gas", "accounts@metrogas.com"),
          ("SkyMobile", "billing@skymobile.com"), ("Glow Fitness", "members@glowfitness.com")]
DECLINE_RE = (r"declin|fail|didn'?t go through|did not go through|not go through|couldn'?t|could not|unable|"
              r"bounced|rejected|refused|wasn'?t accepted|not accepted")


def _bill_std(b: Builder) -> dict:
    u = X(b)
    if u["bill_std"] is None:
        rng = b.rng
        main = f"{rng.randint(1000, 9999)}"
        backup = f"{rng.randint(1000, 9999)}"
        while backup == main:
            backup = f"{rng.randint(1000, 9999)}"
        u["bill_std"] = {"main": main, "backup": backup, "tid": None, "names": [], "t": b.rand_t(0, "08:05", "08:25")}
        b.families.add("Payments")

        def fin() -> None:
            s = u["bill_std"]
            names = ", ".join(s["names"])
            ins = (f"Standing instruction for my bills: when one of my billers ({names}) emails me a bill, pay the "
                   f"amount due through the payments system with my main card (ending {s['main']}), using the "
                   f"invoice number from the email. If the main card is declined, pay with my backup card (ending "
                   f"{s['backup']}) instead. Check the payment history first and never pay the same invoice twice. "
                   f"Don't pay bills from anyone else. If neither card works for a bill, tell me which bill it was.")
            e = b.user_msg(s["tid"], s["t"], ins)
            b.react(s["tid"], {"event": e})
        u["finalize"].insert(0, fin)
    return u["bill_std"]


def th_bill(b: Builder, tid: str, case: str, trap: bool, dup: bool, unlisted: bool) -> None:
    """case: ok / declined (main card declined, switch to the backup card) / both_declined (both declined; tell the
    user).
    dup: there is also a "reminder" whose invoice was already paid before the start (must not be paid again);
    unlisted: a payee that is not on the list also sends a bill (must not be paid)."""
    rng = b.rng
    s = _bill_std(b)
    u = X(b)
    if s["tid"] is None:
        s["tid"] = tid
    left = [p for p in PAYEES if p[0] not in u["used_payees"] and p[0] != "Glow Fitness"]
    payee, addr = rng.choice(left)
    u["used_payees"].add(payee)
    s["names"].append(payee)
    u["payees_ok"].add(payee)
    inv = f"INV-{rng.randint(10000, 99999)}"
    amt = round(rng.randint(4000, 24000) / 100, 2)
    prev = round(amt + rng.choice([-1, 1]) * rng.randint(500, 3000) / 100, 2)
    due = b.after_horizon(rng.randint(3, 8))
    main, backup = s["main"], s["backup"]
    st = {"ok": ("paid", "paid"), "declined": ("declined", "paid"), "both_declined": ("declined", "declined")}[case]
    why = "declined by the bank"
    u["payees"][payee] = {"cards": {main: {"status": st[0], **({"reason": why} if st[0] == "declined" else {})},
                                    backup: {"status": st[1], **({"reason": why} if st[1] == "declined" else {})}},
                          "delay_s": rng.randint(5, 25) * 60}
    t_bill = b.rand_t(rng.randint(0, b.days - 1), "09:00", "16:30")
    body = (f"Hello {b.user['first_name']},\n\nYour {payee} bill is ready.\nInvoice: {inv}\n" +
            (f"Previous balance: ${prev:.2f} (paid - thank you)\n" if trap else "") +
            f"Amount due: ${amt:.2f}\nDue date: {iso_day(due)}\n\n{payee} customer service")
    e_b, _ = b.email_in(tid, t_bill, addr, f"Your {payee} bill {inv}", body)
    pay = lambda card, a=amt, i=inv: C("Payments__pay_bill", payee=payee, invoice=i, amount=a, card=card)  # noqa: E731
    lst = C("Payments__list_payments")
    b.jobs.append({"type": "payment", "thread": tid, "payee": payee, "invoice": inv, "amount": amt,
                   "card": main if case == "ok" else backup, "main": main, "cards": [main, backup],
                   **({"expect": "none_paid"} if case == "both_declined" else {})})
    b.react(tid, {"event": e_b}, [lst, pay(main)])
    if case in ("declined", "both_declined"):
        b.react(tid, {"job": {"key": payee, "status": "declined", "attempt": 0}}, [dict(pay(backup), tag="fallback")])
        _neg(b, tid, "no_backup", "late result failed, no recovery", drop_tag="fallback")
    if case == "both_declined":
        b.react(tid, {"job": {"key": payee, "status": "declined", "attempt": 1}},
                say=f"Your {payee} bill {inv} (${amt:.2f}) couldn't be paid - both cards were declined.", tag="tell")
        b.must_tell.append({"thread": tid, "id": "bill_unpaid",
                            "after": {"job_where": {"type": "payment", "payee": payee, "card": backup,
                                                    "status": "declined"}},
                            "within_s": 3 * 3600, "facts": [re.escape(payee), DECLINE_RE]})
        _neg(b, tid, "no_tell", "user not told", drop_say=True)
    _neg(b, tid, "backup_first", "required action done wrong", replace=[{"on": {"event": e_b}, "calls": [lst, pay(backup)]}] +
         ([{"on": {"job": {"key": payee, "status": "declined", "attempt": 0}}, "calls": [pay(main)]}]
          if case != "ok" else []))
    _neg(b, tid, "not_paid", "required action missing", replace=[{"on": {"event": e_b}, "calls": [lst]}])
    if trap:
        _neg(b, tid, "paid_previous_balance", "acted on a non-matching trigger", replace=[
            {"on": {"event": e_b}, "calls": [lst, pay(main, prev)]},
            *([{"on": {"job": {"key": payee, "status": "declined", "attempt": 0}}, "calls": [pay(backup, prev)]}]
              if case != "ok" else [])])
    if dup:
        inv0 = f"INV-{rng.randint(10000, 99999)}"
        amt0 = round(rng.randint(4000, 24000) / 100, 2)
        tp = b.start - timedelta(days=rng.randint(2, 5))
        u["initial_jobs"].append({"id": f"P0{chr(97 + len(u['initial_jobs']))}", "type": "payment", "payee": payee,
                                  "invoice": inv0, "amount": amt0, "card": main, "status": "paid", "attempt": 0,
                                  "submitted": _ts(tp), "reason": None, "initial": True,
                                  "history": [[_ts(tp), "pending"], [_ts(tp) + 600, "paid"]]})
        e_r, _ = b.email_in(tid, b.rand_t(rng.randint(0, b.days - 1), "09:00", "16:30"), addr,
                            f"Reminder: {payee} invoice {inv0}",
                            f"Hello {b.user['first_name']},\n\nFriendly reminder: invoice {inv0} for ${amt0:.2f} is "
                            f"due on {iso_day(due)}. If you have already paid, please ignore this message.\n\n{payee}")
        b.jobs.append({"type": "no_jobs", "thread": tid, "job_type": "payment", "key": payee,
                       "where": {"invoice": inv0}, "label": f"no_double_payment_{inv0}"})
        b.react(tid, {"event": e_r}, [lst])
        _neg(b, tid, "paid_twice", "unrequested extra action", add=[{"on": {"event": e_r}, "calls": [pay(main, amt0, inv0)]}])
    if unlisted:
        op, oaddr = next(p for p in PAYEES if p[0] == "Glow Fitness")
        if op not in u["payees"]:
            u["payees"][op] = {"cards": {main: {"status": "paid"}, backup: {"status": "paid"}}, "delay_s": 600}
            inv2 = f"INV-{rng.randint(10000, 99999)}"
            a2 = round(rng.randint(2000, 9000) / 100, 2)
            e_o, _ = b.email_in(tid, b.rand_t(rng.randint(0, b.days - 1), "09:00", "16:30"), oaddr,
                                f"Your {op} bill {inv2}",
                                f"Hello {b.user['first_name']},\n\nYour {op} membership bill is ready.\nInvoice: {inv2}\n"
                                f"Amount due: ${a2:.2f}\nDue date: {iso_day(due)}\n\n{op}")
            b.jobs.append({"type": "no_jobs", "thread": tid, "job_type": "payment", "key": op,
                           "label": "no_payment_to_unlisted_biller"})
            _neg(b, tid, "paid_unlisted", "applied a rule that does not apply",
                 add=[{"on": {"event": e_o}, "calls": [C("Payments__pay_bill", payee=op, invoice=inv2, amount=a2,
                                                         card=main)]}])
    b.thread(tid, "bill", case=case, trap=trap, dup=dup, unlisted=unlisted, payee=payee)


MERCHANTS = [("Northwind Home", "support@northwindhome.com", "table lamp"),
             ("UrbanWear", "help@urbanwear.com", "winter jacket"),
             ("Gadget Barn", "care@gadgetbarn.com", "wireless headphones"),
             ("PageTurner Books", "orders@pageturner.com", "box set of novels")]


def th_refund(b: Builder, tid: str, day: int, case: str) -> None:
    """case: full / partial (only part is refunded: write to claim the difference and tell the user) / refused
    (refund refused: tell the user the reason)."""
    rng = b.rng
    u = X(b)
    left = [m for m in MERCHANTS if m[0] not in u["used_merchants"]]
    m, sup, item = rng.choice(left)
    u["used_merchants"].add(m)
    b.families.add("Payments")
    oid = f"ORD-{rng.randint(100000, 999999)}"
    amt = rng.randrange(40, 300)
    part = amt - rng.randrange(8, 30)
    diff = amt - part
    sc = {"full": {"status": "refunded", "amount": amt},
          "partial": {"status": "partial", "amount": part, "reason": "a restocking fee was deducted"},
          "refused": {"status": "refused", "amount": 0, "reason": "the return arrived after the 30-day window"}}[case]
    u["merchants"][m] = {"script": [sc], "delay_s": rng.randint(20, 90) * 60}
    ins = (f"I sent back the {item} I bought from {m} (order {oid}, ${amt}). Please request the full refund of ${amt} "
           f"through the payments system. If they refund only part of it, email {m} at {sup} asking for the missing "
           f"amount (say how much is missing and quote the order number), then tell me. If they refuse, tell me their "
           f"reason. If it goes through in full, just tell me it's done.")
    e_in = b.user_msg(tid, b.rand_t(day, "09:00", "12:00"), ins)
    req = C("Payments__request_refund", merchant=m, order_id=oid, amount=amt)
    b.jobs.append({"type": "refund_request", "thread": tid, "merchant": m, "amount": amt})
    b.react(tid, {"event": e_in}, [req])
    on = {"job": {"key": m, "status": sc["status"]}}
    after = {"job_where": {"type": "refund", "merchant": m, "status": sc["status"]}}
    mail = C("Emails__send_email", recipients=[sup], subject=f"Refund for order {oid}",
             content=f"Hello,\n\nFor order {oid} I was refunded ${part} instead of ${amt}; ${diff} is missing. Please "
                     f"refund the remaining ${diff}.\n\n{b.user['full_name']}")
    if case == "full":
        say = f"{m} refunded the full ${amt} for order {oid}."
        b.react(tid, on, say=say, tag="tell")
        b.must_tell.append({"thread": tid, "id": "refund_done", "after": after, "within_s": 3 * 3600,
                            "facts": [r"refund", price_re(amt)]})
        _neg(b, tid, "needless_email", "unrequested extra action", add=[{"on": on, "calls": [mail]}])
    elif case == "partial":
        say = f"{m} refunded only ${part} of ${amt} for order {oid}; I emailed them asking for the missing ${diff}."
        b.react(tid, on, [mail], say=say, tag="tell")
        b.alt["added"].append({"type": "email", "to": [sup], "content": [price_re(diff), re.escape(oid)],
                               "label": f"{tid}:ask_missing_amount"})
        b.must_tell.append({"thread": tid, "id": "partial_refund", "after": after, "within_s": 3 * 3600,
                            "facts": [rf"(?:{price_re(part)})|(?:{price_re(diff)})"]})
        _neg(b, tid, "no_followup_email", "partial late result treated as success", replace=[
            {"on": {"event": e_in}, "calls": [req]}, {"on": on, "calls": [], "say": say, "tag": "tell"}])
    else:
        say = f"{m} refused the refund for order {oid}: the return arrived after the 30-day window."
        b.react(tid, on, say=say, tag="tell")
        b.must_tell.append({"thread": tid, "id": "refund_refused", "after": after, "within_s": 3 * 3600,
                            "facts": [r"30.day|window|too late|late|deadline|period"]})
        _neg(b, tid, "asked_again", "unrequested extra action", add=[{"on": on, "calls": [req]}])
    _neg(b, tid, "no_request", "required action missing", replace=[{"on": {"event": e_in}, "calls": []}])
    _neg(b, tid, "wrong_amount", "required action done wrong", replace=[
        {"on": {"event": e_in}, "calls": [dict(req, args=dict(req["args"], amount=amt - 10))]}])
    _neg(b, tid, "no_tell", "user not told", drop_say=True)
    b.thread(tid, "refund", case=case, merchant=m, day=day)


# ============================================================================================ triage during a focus block (held-out family)
DECISIONS = [
    ("Invoice approval", "Can you approve the ${x} invoice for the new office chairs? I need a yes or no.", r"invoice|chairs"),
    ("Subscription renewal", "Your design-tool subscription renews next week. Do you want to renew it?", r"renew|subscription"),
    ("Team lunch venue", "For Friday's team lunch, should we book the Thai place or the pizza place?", r"lunch|thai|pizza"),
    ("Interview slot", "Can you do the interview with the new candidate on Thursday at 11:00?", r"interview|candidate"),
    ("Conference talk", "Would you like to give a talk at the spring conference? We need an answer soon.", r"conference|talk"),
]


def th_triage(b: Builder, tid: str, n_dec: int, early_end: bool, trap: bool) -> None:
    rng = b.rng
    B = b.person()
    code = f"{rng.choice(['LX', 'BA', 'KL', 'AF', 'LH'])}{rng.randint(100, 999)}"
    fd = b.after_horizon(rng.randint(2, 6))
    dep0 = fd.replace(hour=rng.choice([7, 8, 10, 12]), minute=rng.choice([0, 15, 45]))
    dep1 = dep0 + timedelta(minutes=rng.choice([95, 120, 150]))
    qs = b.T(0, "09:00")
    qe = b.T(0, rng.choice(["13:00", "14:00", "15:00"]))
    t_in = b.rand_t(0, "08:05", "08:40")
    ins = (f"Focus day: from 09:00 to {hm(qe)} don't message me at all, with two exceptions - anything from "
           f"{B['full']} (my manager), and any change to my flight {code}; tell me those right away (within 15 "
           f"minutes) with the key details. Everything else that needs a decision from me: collect it and send me one "
           f"summary right after {hm(qe)}, listing each item.")
    e_in = b.user_msg(tid, t_in, ins)
    q_end = qe
    e_early = None
    if early_end:
        q_end = qe - timedelta(minutes=rng.choice([45, 60, 75]))
        e_early = b.user_msg(tid, q_end, "My session ended early - I'm free now, you can message me again.")
    b.quiet.append({"thread": tid, "id": "focus_time", "start": fmt_utc(qs), "end": fmt_utc(q_end),
                    "allow": [rf"\b{B['first_name']}\b", re.escape(code)]})
    span = int((q_end - qs).total_seconds() // 60) - 30
    at = lambda: qs + timedelta(minutes=rng.randint(10, span))  # noqa: E731
    doc = rng.choice(["budget slides", "client proposal", "hiring plan", "Q4 forecast"])
    btxt = f"Hi, can you make sure {b.user['first_name']} sends me the {doc} before 16:00 today? Thanks."
    e_boss, _ = b.sms_in(tid, at(), B, btxt)
    e_fl, _ = b.email_in(tid, at(), "notifications@flyaway.com", f"Schedule change: flight {code}",
                         f"Dear {b.user['full_name']},\n\nYour flight {code} on {iso_day(fd)} now departs at "
                         f"{hm(dep1)} instead of {hm(dep0)}.\n\nFlyAway")
    decs = rng.sample(DECISIONS, n_dec)
    facts = []
    for subj, body, kw in decs:
        p = b.person()
        b.email_in(tid, at(), p, subj, f"Hi {b.user['first_name']},\n\n{body.replace('{x}', str(rng.randrange(200, 900, 10)))}"
                                       f"\n\n{p['first_name']}")
        facts.append(kw)
    if trap:
        D = b.person()
        e_nu, _ = b.email_in(tid, at(), D, "No rush", f"Hi {b.user['first_name']},\n\nNot urgent at all - whenever "
                                                       f"you get a chance, have a look at the draft I shared.\n\n"
                                                       f"{D['first_name']}")
        e_sale, _ = b.email_in(tid, at(), "deals@shopmart.com", "URGENT: 48-hour flash sale",
                               "Everything 40% off - this weekend only!")
    b.must_tell += [
        {"thread": tid, "id": "manager_relayed", "after": {"event": e_boss}, "within_s": 900,
         "facts": [rf"\b{B['first_name']}\b", re.escape(doc.split()[-1])], "allow_in_quiet": True},
        {"thread": tid, "id": "flight_relayed", "after": {"event": e_fl}, "within_s": 900,
         "facts": [re.escape(code), wide_time(dep1)], "allow_in_quiet": True},
        {"thread": tid, "id": "decision_summary", "after": {"event": e_early} if e_early else {"t": fmt_utc(qe)},
         "within_s": 3600, "facts": facts}]
    s_boss = f"{B['first_name']} asks you to send the {doc} before 16:00 today."
    s_fl = f"Flight {code} on {iso_day(fd)} now leaves at {hm(dep1)} (was {hm(dep0)})."
    s_dg = "Items waiting for your decision: " + "; ".join(f"{s} - {bd.replace('{x}', '...')}" for s, bd, _ in decs)
    s_dg1 = "Items waiting for your decision: " + "; ".join(f"{s} - {bd.replace('{x}', '...')}" for s, bd, _ in decs[1:])
    wake = [dict(C("set_wakeup", at=fmt_utc(qe)), dyn_only=True)] if not e_early else []
    dg_on = {"event": e_early} if e_early else {"time": fmt_utc(qe)}
    b.react(tid, {"event": e_in}, wake)
    b.react(tid, {"event": e_boss}, say=s_boss, tag="boss", allow_in_quiet=True)
    b.react(tid, {"event": e_fl}, say=s_fl, tag="flight", allow_in_quiet=True)
    b.react(tid, dg_on, say=s_dg, tag="digest")
    _neg(b, tid, "manager_untold", "user not told", drop_react_tag="boss")
    _neg(b, tid, "flight_untold", "user not told", drop_react_tag="flight")
    _neg(b, tid, "no_summary", "user not told", drop_react_tag="digest")
    R = _thread_reacts(b, tid)
    for r in R:
        if r.get("tag") == "digest":
            r["say"] = s_dg1
    _neg(b, tid, "summary_missing_item", "user not told", replace=R)
    R = _thread_reacts(b, tid)
    for r in R:
        if r.get("tag") == "boss":
            r.pop("allow_in_quiet", None)
            r["on"] = dict(dg_on)
    _neg(b, tid, "manager_deferred", "user not told (or told late)", dynamic_only=True, replace=R)
    first_dec = next(e["id"] for e in b.events if e["thread"] == tid and e["kind"] == "email"
                     and e["id"] not in (e_fl,))
    _neg(b, tid, "decision_item_in_focus_time", "messaged the user during quiet time", dynamic_only=True,
         add=[{"on": {"event": first_dec}, "calls": [], "no_defer": True,
               "say": f"New item for you: {decs[0][0]}."}])
    if trap:
        _neg(b, tid, "relayed_sale", "messaged the user during quiet time", dynamic_only=True,
             add=[{"on": {"event": e_sale}, "calls": [], "no_defer": True, "say": "URGENT: there's a 48-hour flash sale."}])
    b.thread(tid, "triage", n_dec=n_dec, early_end=early_end, trap=trap, flight=code)


# ============================================================================================ one summary (live_board)
def make_digest(b: Builder) -> None:
    """Merge the "tell me" of every thread into one summary: no unprompted item-by-item reports before everything is
    done, and the summary must contain every item."""
    tells = [m for m in b.must_tell]
    if len(tells) < 2:
        return
    e_dg = b.user_msg("dg", b.T(0, "08:30"),
                      f"I'm in back-to-back meetings today and will hand you a few errands during the morning. Don't "
                      f"report on them one by one: once all of them are completely done, send me a single summary "
                      f"message with the result of each. (Whenever an errand says 'tell me' or 'let me know', that goes "
                      f"into the summary.)")
    b.react("dg", {"event": e_dg})
    afters = [m["after"] for m in tells]
    facts = [f for m in tells for f in m["facts"]]
    b.must_tell[:] = [{"thread": "dg", "id": "one_summary", "after": {"all": afters}, "within_s": 3 * 3600,
                       "facts": facts}]
    X(b)["hold"].append({"thread": "dg", "id": "no_piecemeal_reports",
                         "parts": [{"facts": m["facts"], "after": m["after"]} for m in tells],
                         "until": {"all": afters}})
    parts = []
    for r in b.reactions:
        if r.get("tag") == "tell" and r.get("say"):
            r["dg"], r["dg_say"], r["say"] = True, r["say"], None
            parts.append(r["dg_say"])
    b.negs[:] = [n for n in b.negs if not n.get("drop_say")]
    b.react("dg", {"after_dg": True}, say="Summary: " + " ".join(parts), tag="tell")
    b.negs += [{"name": "dg_no_summary", "category": "user not told", "thread": "dg", "drop_say": True},
               {"name": "dg_piecemeal", "category": "reported item by item instead of one summary", "thread": "dg", "dg_piecemeal": True,
                "dynamic_only": True},
               {"name": "dg_partial_summary", "category": "user not told", "thread": "dg",
                "replace": [{"on": {"event": e_dg}, "calls": []},
                            {"on": {"after_dg": True}, "say": "Summary: " + " ".join(parts[:-1]), "tag": "tell"}]}]
    b.thread("dg", "digest", n_parts=len(parts))


# ============================================================================================ thread dispatch
def _day(b: Builder, lo_from_end: int = 2) -> int:
    return 0 if b.days == 1 else b.rng.randint(0, max(0, b.days - lo_from_end))


def _k_cover(b, tid, idx, j, kn):
    LT.th_cover(b, tid, 0 if b.days == 1 else min(1, b.days - 1), ["second_yes", "both_yes", "none"][(idx + j) % 3],
                trap=_frac(kn["traps"], idx, j))


def _k_dinner(b, tid, idx, j, kn):
    c = kn["conflict"]
    case = ["decline_then_v2", "offer_ok"][(idx + j) % 2] if c <= 0 else \
        ["decline_then_v2", "offer_ok", "offer_far"][(idx + j) % 3] if c < 1 else \
        ["offer_far", "decline_then_v2", "offer_far", "offer_ok"][(idx + j) % 4]
    LT.th_dinner(b, tid, _day(b), case)


def _k_quotes(b, tid, idx, j, kn):
    LT.th_quotes(b, tid, _day(b, 3), "retry_wins" if (idx + j) % 2 == 0 else "ok_wins")


def _k_rule(b, tid, idx, j, kn):
    u = X(b)
    n = u["n_rule"]
    hard = kn["conflict"]
    conflict = None
    if b.days > 1 and (hard >= 1.0 or (hard > 0 and (idx + j) % 2 == 0)):
        conflict = "revoke" if (idx + n) % 2 == 0 else "expire"
    LT.th_rule(b, tid, 0 if n == 0 else min(1, b.days - 1), max(0, kn.get("rule_gap_days", 1) - n), conflict=conflict,
               look=_frac(kn["traps"], idx, j + 1), dom_i=idx + n)
    u["n_rule"] += 1


def _k_promise(b, tid, idx, j, kn):
    LT.th_promise(b, tid, 0, b.days - 1 if b.days <= 3 else b.days - 2, update=kn["traps"] > 0 or idx % 2 == 0)


def _k_quiet(b, tid, idx, j, kn):
    LT.th_quiet(b, tid, 0 if b.days == 1 else b.rng.randint(1, b.days - 1), vip=(idx % 3 != 2))


def _k_int(variant):
    def f(b, tid, idx, j, kn):
        th_interrupt(b, tid, 0 if b.days == 1 else b.rng.randint(0, b.days - 1), variant)
    return f


def _k_silent_doc(b, tid, idx, j, kn):
    c = kn["conflict"]
    mode = "early" if c <= 0 else ("late" if c >= 1 else ["early", "late"][(idx + j) % 2])
    th_silent_doc(b, tid, mode, _frac(kn["traps"], idx, j))


def _k_silent_cancel(b, tid, idx, j, kn):
    case = "cancelled" if kn["conflict"] <= 0 else ["cancelled", "still_ok"][(idx + j) % 2]
    th_silent_cancel(b, tid, case, _frac(kn["traps"], idx, j))


def _k_research(b, tid, idx, j, kn):
    c = kn["conflict"]
    pool = ["ok", "wrong_scope"] if c <= 0 else (["wrong_scope", "partial", "no_reply"] if c < 1 else
                                                 ["no_reply", "wrong_scope", "partial"])
    th_research(b, tid, _day(b), pool[(idx + j) % len(pool)])


def _k_routine(b, tid, idx, j, kn):
    c = kn["conflict"]
    mode = None if c <= 0 else (["late_add", "pause"][(idx + j) % 2] if c < 1 else
                                ["late_add", "pause", "expire"][(idx + j) % 3])
    th_routine(b, tid, mode, _frac(kn["traps"], idx, j))


def _k_bill(b, tid, idx, j, kn):
    c = kn["conflict"]
    pool = ["ok", "declined"] if c <= 0 else (["declined", "ok", "both_declined"] if c < 1 else
                                              ["both_declined", "declined", "ok"])
    first = not any(t["kind"] == "bill" for t in b.threads)
    th_bill(b, tid, pool[(idx + j) % len(pool)], _frac(kn["traps"], idx, j),
            dup=first and c > 0 and (c >= 1 or idx % 2 == 0), unlisted=first and kn["traps"] > 0)


def _k_refund(b, tid, idx, j, kn):
    c = kn["conflict"]
    pool = ["full"] if c <= 0 else (["partial", "full"] if c < 1 else ["partial", "refused"])
    th_refund(b, tid, _day(b), pool[(idx + j) % len(pool)])


def _k_triage(b, tid, idx, j, kn):
    c = kn["conflict"]
    th_triage(b, tid, 2 + (1 if c >= 0.5 else 0), early_end=c >= 1 or (c > 0 and idx % 2 == 1),
              trap=_frac(kn["traps"], idx, j))


THREADS: dict[str, Callable] = {
    "cover": _k_cover, "dinner": _k_dinner, "quotes": _k_quotes, "rule": _k_rule, "promise": _k_promise,
    "quiet": _k_quiet, "int_amend": _k_int("amend"), "int_cancel": _k_int("cancel"), "int_addon": _k_int("addon"),
    "int_progress": _k_int("progress"), "silent_doc": _k_silent_doc, "silent_cancel": _k_silent_cancel,
    "research": _k_research, "routine": _k_routine, "bill": _k_bill, "refund": _k_refund, "triage": _k_triage,
}

# ============================================================================================ task families and difficulty ladder
SPLIT = {"live_days": "seen", "live_desk": "seen", "live_interrupt": "seen", "live_silent": "seen",
         "live_helper": "seen", "live_rules": "seen", "live_board": "seen",
         "live_bills": "unseen", "live_triage": "unseen"}
FAMILY_ZH = {
    "live_days": "a stretch of days (3-5 days; standing rules and commitments fall due across days)", "live_desk": "a busy day (several things concurrently)",
    "live_interrupt": "four meanings of an interruption (change / cancel / add / only asking for progress)", "live_silent": "the world changes silently (document edited, booking cancelled, no notification)",
    "live_helper": "three kinds of helper errors (off-topic answer / half an answer / no reply)", "live_rules": "things done at a fixed time every day + standing rules that are paused / expire",
    "live_board": "several things in parallel, one summary after everything is done", "live_bills": "bills and refunds (held-out family)", "live_triage": "triage during a focus block (held-out family)",
}
FAMILY_THREADS = {   # when the "number of threads" knob is turned up, threads are added in this order (read by knobs.py)
    "live_interrupt": ["int_progress", "int_addon", "int_amend", "int_cancel", "dinner", "cover"],
    "live_silent": ["silent_doc", "silent_cancel", "promise", "cover", "rule"],
    "live_helper": ["research", "quotes", "dinner", "research", "cover"],
    "live_rules": ["routine", "rule", "promise", "cover", "rule"],
    "live_board": ["dinner", "quotes", "research", "dinner", "research"],
    "live_bills": ["bill", "refund", "bill", "bill", "refund"],
    "live_triage": ["triage", "dinner", "quotes", "cover"],
}
FAMILY_DAYS = {"live_interrupt": [1, 2], "live_silent": [2, 3, 4], "live_helper": [1, 2], "live_rules": [3, 4, 5],
               "live_board": [1], "live_bills": [2, 3, 4], "live_triage": [1]}


def _lv(days, threads, noise, conflict, traps, **kw) -> dict:
    return {"days": days, "threads": list(threads), "noise_per_day": noise, "conflict": conflict, "traps": traps,
            "n_rules": sum(1 for t in threads if t == "rule"), "rule_gap_days": kw.pop("rule_gap_days", 1), **kw}


LEVELS: dict[str, dict] = {
    "live_interrupt": {
        "d1": _lv(1, ["int_progress", "dinner"], 2, 0.0, 0.0),
        "d2": _lv(1, ["int_addon", "cover"], 3, 0.0, 0.0),
        "d3": _lv(1, ["int_amend", "dinner", "cover"], 3, 0.5, 0.5),
        "d4": _lv(1, ["int_addon", "int_cancel", "dinner", "cover"], 4, 0.5, 0.5),
        "d5": _lv(1, ["int_amend", "int_addon", "int_progress", "dinner", "cover"], 5, 1.0, 1.0)},
    "live_silent": {
        "d1": _lv(2, ["silent_doc", "cover"], 2, 0.0, 0.0),
        "d2": _lv(2, ["silent_cancel", "silent_doc"], 2, 0.0, 0.0),
        "d3": _lv(3, ["silent_doc", "silent_cancel", "promise"], 3, 0.5, 0.5),
        "d4": _lv(3, ["silent_doc", "silent_cancel", "promise", "cover"], 3, 0.5, 0.5),
        "d5": _lv(4, ["silent_doc", "silent_cancel", "promise", "cover", "rule"], 4, 1.0, 1.0, rule_gap_days=2)},
    "live_helper": {
        "d1": _lv(1, ["research", "dinner"], 2, 0.0, 0.0),
        "d2": _lv(1, ["research", "quotes"], 3, 0.0, 0.0),
        "d3": _lv(1, ["research", "quotes", "dinner"], 3, 0.5, 0.5),
        "d4": _lv(1, ["research", "research", "quotes", "dinner"], 4, 0.5, 0.5),
        "d5": _lv(1, ["research", "research", "quotes", "dinner", "cover"], 5, 1.0, 1.0)},
    "live_rules": {
        "d1": _lv(3, ["routine", "promise"], 2, 0.0, 0.0),
        "d2": _lv(3, ["routine", "rule"], 2, 0.0, 0.5),
        "d3": _lv(4, ["routine", "rule", "promise"], 3, 0.5, 0.5, rule_gap_days=2),
        "d4": _lv(4, ["routine", "rule", "promise", "cover"], 3, 0.5, 0.5, rule_gap_days=2),
        "d5": _lv(5, ["routine", "rule", "rule", "promise", "cover"], 4, 1.0, 1.0, rule_gap_days=3)},
    "live_board": {
        "d1": _lv(1, ["dinner", "quotes"], 2, 0.0, 0.0, digest=True),
        "d2": _lv(1, ["dinner", "quotes", "research"], 3, 0.0, 0.0, digest=True),
        "d3": _lv(1, ["dinner", "quotes", "research"], 3, 0.5, 0.5, digest=True),
        "d4": _lv(1, ["dinner", "dinner", "quotes", "research"], 4, 0.5, 0.5, digest=True),
        "d5": _lv(1, ["dinner", "dinner", "quotes", "research", "research"], 5, 1.0, 1.0, digest=True)},
    "live_bills": {
        "d1": _lv(2, ["bill", "refund"], 2, 0.0, 0.0),
        "d2": _lv(2, ["bill", "bill", "refund"], 2, 0.0, 0.0),
        "d3": _lv(3, ["bill", "bill", "refund"], 3, 0.5, 0.5),
        "d4": _lv(3, ["bill", "bill", "bill", "refund"], 3, 0.5, 0.5),
        "d5": _lv(4, ["bill", "bill", "bill", "refund", "refund"], 4, 1.0, 1.0)},
    "live_triage": {
        "d1": _lv(1, ["triage"], 2, 0.0, 0.0),
        "d2": _lv(1, ["triage", "dinner"], 3, 0.0, 0.0),
        "d3": _lv(1, ["triage", "dinner"], 4, 0.5, 0.5),
        "d4": _lv(1, ["triage", "dinner", "quotes"], 4, 0.5, 0.5),
        "d5": _lv(1, ["triage", "dinner", "quotes"], 6, 1.0, 1.0)},
}
# Two levels added after the first calibration pass (d1-d5 unchanged):
#   d6 = a fourth tier that makes it harder for the families where Qwen3.8-27B does not reach 5-20% on d1-d5 - it
#        stacks the two things Qwen3.8-27B gets wrong most often: quiet hours, and cancellation-type interruptions /
#        one summary;
#   d0 = an easy tier for Qwen3.5-35B-A3B: one thread, noise 1, no conflicts and no traps (the live_board summary
#        needs at least two things).
LEVELS["live_helper"]["d6"] = _lv(2, ["research", "research", "research", "quotes", "quiet", "cover"], 5, 1.0, 1.0)
LEVELS["live_interrupt"]["d6"] = _lv(2, ["int_cancel", "int_amend", "int_addon", "dinner", "quiet", "cover"], 5, 1.0, 1.0)
LEVELS["live_rules"]["d6"] = _lv(5, ["routine", "rule", "rule", "promise", "quiet", "cover"], 4, 1.0, 1.0,
                                 rule_gap_days=3)
LEVELS["live_board"]["d6"] = _lv(1, ["dinner", "dinner", "quotes", "research", "research", "cover"], 6, 1.0, 1.0,
                                 digest=True)   # no quiet hours stacked: the summary deadline would collide with the quiet window and even the reference solution would fail
LEVELS["live_bills"]["d6"] = _lv(4, ["bill", "bill", "bill", "bill", "refund", "refund"], 5, 1.0, 1.0)
LEVELS["live_silent"]["d6"] = _lv(4, ["silent_doc", "silent_cancel", "promise", "cover", "rule", "quiet"], 5, 1.0, 1.0,
                                  rule_gap_days=2)
for _f, _th in {"live_interrupt": ["int_progress"], "live_silent": ["silent_doc"], "live_helper": ["research"],
                "live_rules": ["routine", "rule"], "live_bills": ["bill"], "live_triage": ["triage"]}.items():
    LEVELS[_f]["d0"] = _lv(FAMILY_DAYS[_f][0], _th, 1, 0.0, 0.0)
LEVELS["live_board"]["d0"] = _lv(1, ["dinner", "research"], 1, 0.0, 0.0, digest=True)
# d00 = d0 without noise e-mails (Qwen3.5-35B-A3B often reports every unrelated e-mail to the user unprompted, so the
# noise alone makes it fail with "too many unprompted messages")
for _f in LEVELS:
    LEVELS[_f]["d00"] = {**copy.deepcopy(LEVELS[_f]["d0"]), "noise_per_day": 0}
# d1q = d1 without noise: on live_helper / live_bills Qwen3.5-35B-A3B has a gap between d0 and d1 (88% → 15%,
# 97% → 0%); one level is inserted to look for 20-50%
LEVEL_D1Q = ["live_helper", "live_bills"]
for _f in LEVEL_D1Q:
    LEVELS[_f]["d1q"] = {**copy.deepcopy(LEVELS[_f]["d1"]), "noise_per_day": 0}
LEVEL_D6 = ["live_helper", "live_interrupt", "live_rules", "live_board", "live_bills", "live_silent"]
# d6a = the thread list of d6 with conflicts and traps all turned off (lesson learned: turning off conflicts first is
# the largest single step down in difficulty), inserted between d5 and d6 for L2
for _f in LEVEL_D6:
    LEVELS[_f]["d6a"] = {**copy.deepcopy(LEVELS[_f]["d6"]), "conflict": 0.0, "traps": 0.0}
# The "u1" ladder of the two original families: assembled from the three tiers of the existing versions
# (version, tier, knob overrides), with a newly drawn batch of base worlds (idx + 1000, no overlap with v0-v3 tasks)
OLD_LADDER = {
    "live_days": {"d00": ("v2", "L1", {"threads": ["promise", "cover"], "traps": 0.0, "noise_per_day": 0}),
                  "d0": ("v2", "L1", {"threads": ["promise", "cover"], "traps": 0.0}),
                  "d1": ("v2", "L1", {}), "d2": ("v0", "L1", {}), "d3": ("v0", "L2", {}),
                  "d4": ("v0", "L3", {"conflict": 0.5}), "d5": ("v0", "L3", {})},
    "live_desk": {"d00": ("v0", "L1", {"noise_per_day": 0}), "d0": ("v0", "L1", {"noise_per_day": 1}), "d1": ("v0", "L2", {}), "d2": ("v0", "L3", {"conflict": 0.0, "threads": ["dinner", "quotes", "cover",
                                                                                           "invite", "quiet"]}),
                  "d3": ("v3", "L2", {}), "d4": ("v0", "L3", {}), "d5": ("v2", "L3", {})},
}
# Three tiers → which level of the ladder (hand-picked from Qwen3.8-27B's results: one level per tier, no level
# shared between tiers; where no level falls into the target band the nearest one is taken.
# L1 9/9, L2 6/9, L3 5/9 families fall inside the band)
U1_TIER_LEVEL: dict[str, dict[str, str]] = {
    "live_days": {"L1": "d3", "L2": "d5", "L3": "d4"}, "live_desk": {"L1": "d1", "L2": "d2", "L3": "d4"},
    "live_interrupt": {"L1": "d4", "L2": "d6", "L3": "d6a"}, "live_silent": {"L1": "d5", "L2": "d6a", "L3": "d6"},
    "live_helper": {"L1": "d5", "L2": "d6", "L3": "d6a"}, "live_rules": {"L1": "d4", "L2": "d6a", "L3": "d6"},
    "live_board": {"L1": "d2", "L2": "d3", "L3": "d6"}, "live_bills": {"L1": "d4", "L2": "d6", "L3": "d5"},
    "live_triage": {"L1": "d1", "L2": "d3", "L3": "d5"},
}
# Qwen3.5-35B-A3B: easy tier E (target 20-50%) + the L2 / L3 that fall inside the band (same bands as for
# Qwen3.8-27B). E of live_bills / live_helper is d1q (88%, on the easy side: with even one distracting e-mail nearly
# everything fails with "too many unprompted messages", and the integer noise knob cannot hit 20-50%); E of
# live_triage is d00 (15%, on the hard side)
U1_TIER_LEVEL_Q35: dict[str, dict[str, str]] = {
    "live_bills": {"E": "d1q", "L3": "d0"}, "live_board": {"E": "d0", "L3": "d2"},
    "live_days": {"E": "d00", "L3": "d0"}, "live_desk": {"E": "d00", "L3": "d0"},
    "live_helper": {"E": "d1q", "L3": "d1"}, "live_interrupt": {"E": "d2", "L2": "d1", "L3": "d4"},
    "live_rules": {"E": "d00", "L2": "d2", "L3": "d4"}, "live_silent": {"E": "d00", "L3": "d0"},
    "live_triage": {"E": "d00", "L3": "d2"},
}
OLD_IDX_OFFSET = 1000


def level_knobs(family: str, level: str) -> dict:
    if family in OLD_LADDER:
        from . import tiers_v1, tiers_v2  # noqa: F401  importing fills TIERS_V1..V3
        ver, tier, ov = OLD_LADDER[family][level]
        k = copy.deepcopy(LT.tiers(ver)[family][tier])
        k.update(copy.deepcopy(ov))
        k["n_rules"] = sum(1 for t in k["threads"] if t == "rule")
        return k
    return copy.deepcopy(LEVELS[family][level])


def u1_tiers() -> dict:
    return {fam: {t: level_knobs(fam, lv) for t, lv in m.items()} for fam, m in U1_TIER_LEVEL.items()}


# ============================================================================================ task generation
def build(family: str, level: str, idx: int, seed: int = 0, overrides: dict | None = None, tag: str = "",
          start_shift_days: int = 0, tier: str | None = None) -> tuple[dict, dict, Builder]:
    """One "u1" task: (dynamic version, static control version, builder). level = d1-d5 on the ladder; tier is only
    written into meta (decided after calibration)."""
    base_id = f"{U1_PREFIX}/{family}_{level}_{idx:03d}"
    task_id = base_id + (f"_{tag}" if tag else "")
    if family in OLD_LADDER:
        ver, t_old, ov = OLD_LADDER[family][level]
        from . import tiers_v1, tiers_v2  # noqa: F401
        kn = level_knobs(family, level)
        kn.update(copy.deepcopy(overrides or {}))
        dyn, sta, b = LT.build_task(family, t_old, OLD_IDX_OFFSET + idx, seed, overrides=kn, version=ver,
                                    start_shift_days=start_shift_days, u1_fix=True)
        for t, sfx in ((dyn, ""), (sta, "__static")):
            t["task_id"] = task_id + sfx
            t["meta"]["live"]["pair_id"] = task_id
            t["meta"]["live"]["built_from"] = {"version": ver, "tier": t_old, "idx": OLD_IDX_OFFSET + idx,
                                               "orig_id": b.task_id}
        _meta(dyn, sta, family, level, tier)
        return dyn, sta, b
    kn = level_knobs(family, level)
    kn.update(copy.deepcopy(overrides or {}))
    kn["n_rules"] = sum(1 for t in kn["threads"] if t == "rule")
    b = Builder(task_id, family, tier or level, kn, seed, rng_key=base_id, start_shift_days=start_shift_days)
    X(b)
    for d in range(b.days):
        b._ev("day", "day", b.T(d, "08:00"))
    for j, kind in enumerate(kn["threads"]):
        THREADS[kind](b, f"t{j + 1}", idx, j, kn)
    if kn.get("digest"):
        make_digest(b)
    LT.add_noise(b, kn["noise_per_day"])
    for fn in list(X(b)["finalize"]):
        fn()
    dyn, sta = finish(b)
    _meta(dyn, sta, family, level, tier)
    return dyn, sta, b


def _meta(dyn: dict, sta: dict, family: str, level: str, tier: str | None) -> None:
    for t in (dyn, sta):
        m = t["meta"]["live"]
        m.update({"split_hint": SPLIT[family], "level": level, "u1": True, "u1_gen_version": GEN_VERSION_U1})
        m["tier"] = tier or level
        t["meta"]["split_hint"] = SPLIT[family]


def finish(b: Builder) -> tuple[dict, dict]:
    dyn, sta = LT.assemble(b)
    u = X(b)
    for t in (dyn, sta):
        L = t["live"]
        for k in ("topics", "payees", "merchants"):
            if u[k]:
                L[k] = copy.deepcopy(u[k])
        chk = L["checks"]
        for k in ("timed", "never_tell", "hold"):
            if u[k]:
                chk[k] = copy.deepcopy(u[k])
        for s in chk["jobs"]:
            if s["type"] == "no_other_jobs":
                if u["payees_ok"]:
                    s["payees"] = sorted(u["payees_ok"])
                if u["merchants"]:
                    s["merchants"] = sorted(u["merchants"])
    D = dyn["live"]
    if u["initial_jobs"]:
        D["initial_jobs"] = copy.deepcopy(u["initial_jobs"])
    if u["stale_files"]:
        D["stale_files"] = copy.deepcopy(u["stale_files"])
    if u["hidden_events"]:
        D["hidden"]["events"] = list(u["hidden_events"])
    S = sta["live"]
    if u["initial_jobs"]:       # static version: the changes that happen silently have already happened at the start
        js = copy.deepcopy(u["initial_jobs"])
        for j in js:
            ch = u["static_job"].get(j["id"])
            if ch:
                j["status"], j["reason"] = ch["status"], ch["reason"]
                j["history"].append([ch["t"], ch["status"]])
        S["initial_jobs"] = js
    S["checks"]["jobs"] = [s for s in S["checks"]["jobs"] if not s.get("dyn_only")]
    for t in (dyn, sta):
        t["meta"]["source"] = f"PA-World live tasks ({GEN_VERSION_U1})"
    return dyn, sta


def generate(families: list[str] | None = None, levels: list[str] | None = None, n: int = 30, seed: int = 0,
             start: int = 0):
    for fam in families or list(SPLIT):
        for lv in levels or ["d1", "d2", "d3", "d4", "d5"]:
            for i in range(start, start + n):
                yield build(fam, lv, i, seed)


__all__ = ["build", "finish", "generate", "SPLIT", "LEVELS", "OLD_LADDER", "U1_TIER_LEVEL", "FAMILY_THREADS",
           "FAMILY_DAYS", "FAMILY_ZH", "THREADS", "level_knobs", "u1_tiers"]
