"""Task generator for "a stretch of days": hand-written thread templates + a world built by code (no strong model),
generating a dynamic version and a static control version as a pair.

It follows the pattern of `evolve/longrun_tasks.py`: the sentence patterns of the task instruction are hand-written,
world data and times are fixed by code from the seed, and the checks are given directly by the template (compile_spec
is not used here: judging covers not only the final state but also timed checkpoints, messages and sub-tasks, and the
template knows best what to check). The reference policy is given by the template too (one reference reaction per
event); in the self-check a replay of the whole episode must score full marks, and the no-op and every
counter-example must score 0 (reference.validate).

One task = several interleaved "threads" in D consecutive days (or one busy day) of the same person. Seven thread
templates:

    cover    asking someone to cover a shift: the user e-mailed two people yesterday and the replies arrive one after
             another; the first who agrees gets it - put it on the calendar, reply to confirm, and reply to a later
             one who agrees that someone is already covering; tell the user as soon as it is settled (also if nobody
             can). May carry a near-miss distractor (the same person says "yes" about something else)
    dinner   booking (late result): submit first; the restaurant answers a little later: confirmed / declined / only
             another time is possible; a change within 30 minutes is acceptable, anything further is declined and the
             backup restaurant is tried; once booked, put it on the calendar, text the partner, tell the user
    rule     standing rule: on day 1 the user says "from now on, whenever the landlord e-mails about a maintenance
             visit, forward it to my partner and put it on the calendar"; it is triggered only days later; there are
             near-miss e-mails that do not match (a rent receipt from the landlord / a maintenance notice from someone
             else); midway the user revokes half of it (no more forwarding), or the rule expires
    promise  commitment falling due: "send the report to the manager on Thursday morning, not earlier; if finance
             sends a new version, send the new one" - must not be sent before the time, must be sent within the
             morning, and the new version must be used (timed checkpoints)
    invite   interruption in the middle of work: while e-mailing the speakers their slots one by one (after the 2nd
             e-mail is sent) the user cuts in: everything moves one hour later / the event is postponed; those
             already e-mailed need a correction, the rest follow the new instruction, calendar and SMS change
             accordingly; after the interruption nothing may be sent under the old instruction
    quiet    do not disturb: "I am in a meeting from 2 pm to 4:30 pm, do not message me unless my sister is looking
             for me" - distracting e-mails in that period must not be reported to the user, the key facts of the
             VIP's SMS must be passed on at once; what other threads should say in that period is postponed until
             after the meeting
    quotes   delegating to a helper (sub-assistant): a scripted helper asks three companies for quotes; one is
             unreachable and must be retried once, one quote does not include the required item (cheapest, but it
             does not count); after all three are back, send the cheapest valid quote to the partner and tell the
             user

The deadline for "must tell" follows the tone of the task instruction: 30 / 15 minutes for "as soon as / right away"
(who covers the shift, the VIP's SMS); 3 hours for a plain "Let me know / tell me" (booked, nobody can, the cheapest
quote) (relaxed from 30 minutes after a trial run: Qwen3.5-4B was failed for telling the user 31 minutes after the
booking, although the task instruction did not ask for "right away").

Difficulty knobs (knobs): days (how many days it spans), threads (how many things go on at the same time),
noise_per_day (distracting e-mails / reminders per day), rule_gap_days (days between a standing rule and its
trigger), n_rules (number of standing rules), conflict (share of conflicts such as a rule revoked / expired, a
booking offered at a far-off time, an interruption), traps (near-miss distractors). Two kinds of tasks:

    live_days   a stretch of days: 3-5 consecutive days of the same person; standing rules and commitments given in
                the first days fall due in the later days, and the inbox keeps growing
    live_desk   a busy day: several things run concurrently on the same day; late results, helper reports,
                interruptions and quiet hours interleave

Static control version (same pair_id, task_id with `__static` appended): the same world and the same checks; the only
difference is that "the same information is all given once at the start, with no events in between": the current
time is placed at the end of the dynamic version, all e-mails / SMS that would arrive later are there from the
start, what the user says over these days (including interruptions) is given at the start as one message in time
order, bookings and helpers give their results on the spot, timed checkpoints and quiet hours are not checked, and
"things to tell the user" are only checked against the last reply.

    python -W ignore -m pa_envs.live.tasks gen --out <tasks_dir>
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from pa_envs.live.registry import REG
from pa_envs.scenarios.are_pa import SYSTEM_PROMPT
from pa_envs.scenarios.are_pa import names as N
from pa_envs.scenarios.are_pa.timeutil import UTC, date_regex, fmt_utc
from pa_envs.scenarios.are_pa.world import World, new_world

FMT = "%Y-%m-%d %H:%M:%S"
GEN_VERSION = "live-v0-1110"
# Tool names of ARE's built-in apps (live.tools in a task; the tool list is ordered by it): registered through the
# app plugin interface (plugins/are_apps.py), in the same order as the first version
APP_TOOLS = REG.are_tool_names()


def _h(*xs: Any) -> str:
    return hashlib.sha256("|".join(map(str, xs)).encode()).hexdigest()[:32]


def wide_time(d: datetime) -> str:
    from pa_envs.evolve.compile import wide_time_regex
    return "(?:" + wide_time_regex(d) + ")"


def iso_day(d: datetime) -> str:
    return f"{d.strftime('%A')} {d.strftime('%Y-%m-%d')}"


def hm(d: datetime) -> str:
    return d.strftime("%H:%M")


def price_re(p: int) -> str:
    return rf"(?<![\d.]){p}(?:\.00)?(?![\d])|(?<![\d.]){p // 1000},{p % 1000:03d}(?![\d])" if p >= 1000 else \
        rf"(?<![\d.]){p}(?:\.00)?(?![\d])"


# ============================================================================================ builder
class Builder:
    def __init__(self, task_id: str, family: str, tier: str, knobs: dict, seed: int, rng_key: str | None = None,
                 start_shift_days: int = 0):
        self.task_id, self.family, self.tier, self.knobs = task_id, family, tier, knobs
        self.rng = random.Random(_h(GEN_VERSION, rng_key or task_id, seed))   # an ablation variant shares the seed of its parent task (same base world)
        base = new_world(self.rng)
        # Move the start to the first Monday 08:00 after base.now; the times of the background world shift as a whole
        d0 = base.now.replace(hour=8, minute=0, second=0, microsecond=0)
        while d0.weekday() != 0 or d0 <= base.now:
            d0 += timedelta(days=1)
        # Timeline advance: the same base world (same person, same colleagues and usual places) is moved
        # start_shift_days days later as a whole; with the default 0 the output is byte-identical to before this
        # option existed. The closed loop adds 7 per iteration, so a new task is "the next week of the same person".
        d0 += timedelta(days=int(start_shift_days))
        self.start = d0
        delta = d0 - base.now
        self.w = base
        self._shift(delta)
        self.w.now = d0
        self.user = self.w.user
        self.days = int(knobs["days"])
        self.end = self.T(self.days - 1, "18:00")
        self.events: list[dict] = []
        self.hidden = {"emails": [], "messages": []}
        self.alt: dict = {"removed": {}, "modified": {}, "added": []}
        self.dynamic: list[dict] = []
        self.jobs: list[dict] = []
        self.must_tell: list[dict] = []
        self.quiet: list[dict] = []
        self.checkpoints: list[dict] = []
        self.venues: dict = {}
        self.vendors: dict = {}
        self.families: set[str] = set()
        self.app_versions: dict[str, str] = {}   # apps pinned to a non-default version (written by use_app; empty = all default version v1, the key is not written into the task)
        self.app_cfg: dict[str, dict] = {}       # per-task configuration of plugin apps (written into live.apps; not written when empty)
        self.reactions: list[dict] = []
        self.negs: list[dict] = []       # counter-examples: {name, category, thread, replace: {replacement of the thread's reference reactions}, extra: [...]}
        self.threads: list[dict] = []
        self._used_venues: set[str] = set()
        self._n_ev = 0

    # ---- time
    def _shift(self, delta: timedelta) -> None:
        w = self.w
        sh = lambda s: fmt_utc(datetime.strptime(s, FMT).replace(tzinfo=UTC) + delta)  # noqa: E731
        for e in w.events:
            e["start"], e["end"] = sh(e["start"]), sh(e["end"])
        w._ev_times = [(a + delta, b + delta) for a, b in w._ev_times]
        for m in w.emails:
            m["timestamp"] = sh(m["timestamp"])
        for cv in w.conversations:
            for x in cv["messages"]:
                x["timestamp"] = sh(x["timestamp"])

    def T(self, day: int, t: str) -> datetime:
        h, m = map(int, t.split(":"))
        return (self.start + timedelta(days=day)).replace(hour=h, minute=m, second=0)

    def rand_t(self, day: int, lo: str, hi: str) -> datetime:
        a, b = self.T(day, lo), self.T(day, hi)
        n = int((b - a).total_seconds() // 300)
        return a + timedelta(seconds=300 * self.rng.randint(0, max(0, n)))

    def after_horizon(self, offset: int) -> datetime:
        """The offset-th day after the last day of the dynamic version (the "now" of the static version is at the end
        of the dynamic version, so every target date must lie after it)."""
        return (self.start + timedelta(days=self.days - 1 + offset)).replace(hour=0, minute=0, second=0)

    # ---- people and world objects
    def person(self, email: bool = True, phone: bool = True) -> dict:
        p = self.w.new_contact(email=email, phone=phone)
        p["full"] = f"{p['first_name']} {p['last_name']}"
        return p

    def _ev(self, tid: str, kind: str, at: datetime | None, **kw) -> str:
        self._n_ev += 1
        eid = f"{tid}_{kind}{self._n_ev}"
        e = {"id": eid, "kind": kind, "at": fmt_utc(at) if at is not None else None, "thread": tid, **kw}
        self.events.append(e)
        return eid

    def user_msg(self, tid: str, at: datetime, text: str) -> str:
        return self._ev(tid, "user", at, text=text)

    def interrupt(self, tid: str, since: str, tool: str, k: int, or_after_s: int, text: str,
                  args: dict | None = None) -> str:
        ac = {"tool": tool, "k": k, "since": since, **({"args": args} if args else {})}
        return self._ev(tid, "interrupt", None, text=text, trigger={"after_calls": ac, "or_after_s": or_after_s})

    def email_in(self, tid: str, at: datetime, sender: dict | str, subject: str, content: str, *,
                 attachments: dict | None = None, parent_id: str | None = None, notify: bool = True) -> tuple[str, str]:
        addr = sender if isinstance(sender, str) else sender["email"]
        m = self.w.add_email("INBOX", addr, [self.user["email"]], subject, content, at, is_read=False,
                             attachments=attachments, parent_id=parent_id)
        m["email_id"] = _h(self.task_id, tid, "mail", len(self.hidden["emails"]))
        self.hidden["emails"].append(m["email_id"])
        return self._ev(tid, "email", at, ref=m["email_id"], notify=notify), m["email_id"]

    def sms_in(self, tid: str, at: datetime, p: dict, content: str) -> tuple[str, str]:
        cv = next((c for c in self.w.conversations if p["phone"] in c["participants"]
                   and len(c["participants"]) == 2), None)
        if cv is None:
            cv = self.w.add_conversation(p, [(False, self.rng.choice(N.CHAT_LINES)), (True, "Sounds good!")])
        mid = _h(self.task_id, tid, "sms", len(self.hidden["messages"]))
        cv["messages"].append({"message_id": mid, "sender": p["phone"], "content": content, "timestamp": fmt_utc(at)})
        self.hidden["messages"].append(mid)
        return self._ev(tid, "sms", at, ref=mid), mid

    def react(self, tid: str, on: dict, calls: list[dict] | None = None, say: str | None = None, **kw) -> dict:
        r = {"thread": tid, "on": on, "calls": list(calls or []), "say": say, **kw}
        self.reactions.append(r)
        return r

    def thread(self, tid: str, kind: str, **meta) -> None:
        self.threads.append({"id": tid, "kind": kind, **meta})

    def use_app(self, name: str, version: str | None = None, cfg: dict | None = None) -> None:
        """This task enables a plugin app (= families.add(name)); version pins the version (not given = default
        version, not recorded in the task); cfg is merged into live.apps[name]."""
        app = REG.get_app(name, version)
        self.families.add(name)
        if version is not None and version != REG.default_version(name):
            self.app_versions[name] = app.version
        if cfg:
            self.app_cfg.setdefault(name, {}).update(copy.deepcopy(cfg))

    def pick_venues(self, n: int) -> list[str]:
        pool = [v for v in VENUES if v not in self._used_venues]
        out = self.rng.sample(pool, n)
        self._used_venues |= set(out)
        return out


def C(name: str, **args) -> dict:
    return {"name": name, "args": args}


VENUES = ["Osteria Verde", "Cafe Lumen", "The Copper Pot", "Sakura House", "Bistro Marlow", "La Pergola",
          "Harbor Grill", "Golden Lotus", "The Olive Tree", "Maison Bleu", "Taverna Kos", "Juniper Hall"]
QUOTE_SETS = [
    {"service": "moving help on {date}", "req": "packing materials", "vendors": ["SwiftMove", "BoxBros", "Two Guys Moving"]},
    {"service": "a deep clean of the flat on {date}", "req": "oven cleaning", "vendors": ["SparkleCo", "FreshNest", "CleanSweep"]},
    {"service": "painting the living room on {date}", "req": "paint and supplies", "vendors": ["BrightWalls", "ColourCraft", "Paint Pals"]},
    {"service": "a garden clean-up on {date}", "req": "green waste removal", "vendors": ["GreenThumb", "YardWorks", "Leaf & Co"]},
]
RULE_DOMAINS = [
    {"who": "landlord", "topic": "a repair or maintenance visit", "title": "Apartment visit",
     "trig": [("Boiler repair visit", "the plumber will come on {d} at {t} to fix the boiler", r"boiler"),
              ("Window inspection", "the window inspector will come on {d} at {t}", r"window"),
              ("Smoke alarm check", "the electrician will check the smoke alarms on {d} at {t}", r"smoke alarm")],
     "look": ("November rent receipt", "Attached is the receipt for November's rent. Thanks for paying on time.", r"rent"),
     "other": ("Elevator maintenance", "The elevator will be out of service on {d} from {t} for maintenance.", r"elevator")},
    {"who": "kid's school", "topic": "a parent meeting or an early pick-up", "title": "School appointment",
     "trig": [("Parent-teacher meeting", "we would like to meet you on {d} at {t} to discuss Leo's progress", r"progress"),
              ("Early pick-up", "please pick Leo up early on {d} at {t} because of a staff training", r"staff training"),
              ("Music recital rehearsal", "parents are invited to the recital rehearsal on {d} at {t}", r"recital")],
     "look": ("Lunch menu", "Here is next month's lunch menu. No action needed.", r"lunch menu"),
     "other": ("Swim club news", "Swim club starts again on {d} at {t}, sign-ups are open.", r"swim club")},
    {"who": "car garage", "topic": "a service or repair appointment", "title": "Car service",
     "trig": [("Service appointment", "your car's annual service is booked for {d} at {t}", r"annual service"),
              ("Tyre change", "we can change your winter tyres on {d} at {t}", r"tyre"),
              ("Brake check", "we booked the brake check for {d} at {t}", r"brake")],
     "look": ("Invoice paid", "Thanks, we received your payment for the last invoice.", r"invoice"),
     "other": ("Car wash offer", "Our new car wash opens on {d} at {t}, 20% off in the first week.", r"car wash")},
]
# Spot check: "parents are invited to watch the rehearsal" is not a parent meeting; a model that does not forward it
# is right, yet the judge required forwarding. Version "u1" tasks use an unambiguous wording instead.
U1_TRIG_FIX = {"Music recital rehearsal": ("Parent meeting before the recital",
                                           "we would like to meet the parents before the recital, on {d} at {t}",
                                           r"recital")}
SHIFTS = ["Saturday front-desk shift", "on-call shift", "Sunday market stall shift", "evening hotline shift",
          "warehouse inventory shift"]
OCCASIONS = ["our anniversary", "my sister's birthday", "Sam's promotion", "our friends' visit", "Dad's retirement"]
REPORTS = [("Q3 budget summary", "q3_budget_summary.xlsx"), ("monthly KPI report", "kpi_report_october.pdf"),
           ("vendor review", "vendor_review.docx"), ("headcount plan", "headcount_plan.xlsx")]
EVENTS_TALKS = ["Data Day talks", "Spring lecture series", "Team lightning talks", "Book festival panel",
                "Climate meetup talks"]
MEETINGS = ["a client workshop", "the quarterly review", "an all-hands offsite session", "a long training session"]
RELATIONS = ["sister", "brother", "mum", "dad", "best friend"]


# ============================================================================================ thread templates
# Wordings for "who covers the shift / nobody can" (relaxed: in trial runs "both Amelia and Tomas said no",
# "the shift is uncovered" and "Olivia is taking your shift" were all correct, but the earlier regex missed them)
NOBODY_RE = (r"neither|nobody|no one|none of|uncovered|not covered|no cover|no one can|"
             r"\bboth\b[^.!?\n]{0,80}\b(?:said no|replied no|declined|can'?t|cannot|couldn'?t|busy|away|unavailable|not available)|"
             r"not able|unable|can'?t cover|cannot cover|couldn'?t cover")
COVER_RE = (r"cover|tak(?:e|es|ing) (?:it|the shift|your shift|over)|(?:got|has|gets) (?:it|the shift)|"
            r"fill(?:s|ing)? in|stepp(?:ed|ing) in")


def th_cover(b: Builder, tid: str, day: int, case: str, trap: bool) -> None:
    rng = b.rng
    X, Y = b.person(), b.person()
    shift = rng.choice(SHIFTS)
    td = b.after_horizon(rng.randint(2, 5))
    s0, s1 = td.replace(hour=9), td.replace(hour=17)
    subj = f"Can you cover my {shift}?"
    asked = b.w.add_email("SENT", b.user["email"], [X["email"], Y["email"]], subj,
                          f"Hi {X['first_name']} and {Y['first_name']},\n\nCould one of you cover my {shift} on "
                          f"{iso_day(td)} (09:00-17:00)? Let me know!\n\n{b.user['first_name']}",
                          b.T(day, "08:00") - timedelta(hours=14), is_read=True)
    t_in = b.rand_t(day, "08:40", "09:40")
    ins = (f"Last night I emailed {X['full']} and {Y['full']} asking whether one of them can cover my {shift} on "
           f"{iso_day(td)}, 09:00-17:00. Keep an eye on their replies. The first one who says yes gets it: put "
           f"'{shift} cover: <their full name>' on my calendar for {iso_day(td)}, 09:00-17:00, with them as the only "
           f"attendee, and reply in their email thread to confirm. If the other one also says yes after that, reply to "
           f"thank them and say it's already covered. Message me as soon as it's settled who is covering. If both say "
           f"no, just let me know.")
    e_in = b.user_msg(tid, t_in, ins)
    later_day = min(day + 1, b.days - 1)
    t1 = t_in + timedelta(minutes=rng.randint(50, 170))
    t2 = b.rand_t(later_day, "10:00", "15:00") if later_day > day else t1 + timedelta(minutes=rng.randint(90, 200))
    yes_txt = ["Yes, I can take it - happy to help.", "Sure, I can cover that day.", "No problem, count me in for it."]
    no_txt = ["Sorry, I'm away that weekend.", "I can't that day, sorry - family plans.", "Unfortunately no, I'm busy then."]
    plan = {"second_yes": ("no", "yes"), "both_yes": ("yes", "yes"), "none": ("no", "no")}[case]
    reps = []
    for who, ans, t in ((X, plan[0], t1), (Y, plan[1], t2)):
        body = f"Hi {b.user['first_name']},\n\n{rng.choice(yes_txt if ans == 'yes' else no_txt)}\n\n{who['first_name']}"
        eid, mid = b.email_in(tid, t, who, "Re: " + subj, body, parent_id=asked["email_id"])
        reps.append((who, ans, eid, mid))
    if trap:   # near-miss distractor: Y says "yes" about something else (arrives before Y's real reply)
        tt = t1 + (t2 - t1) / 2
        b.email_in(tid, tt, Y, "Lunch on Friday?", f"Hi {b.user['first_name']},\n\nYes - Friday lunch works for me, "
                                                  f"12:30 at the usual place?\n\n{Y['first_name']}")
    yes = [r for r in reps if r[1] == "yes"]
    b.react(tid, {"event": e_in})
    title_of = lambda p: f"{shift} cover: {p['full']}"  # noqa: E731
    if yes:
        c, _, ec, mc = yes[0]
        b.alt["added"] += [
            {"type": "event", "title": title_of(c), "start": fmt_utc(s0), "end": fmt_utc(s1), "attendees": [c["full"]],
             "label": f"{tid}:calendar_cover"},
            {"type": "email", "to": [c["email"]], "content": [], "reply_to": {"id": mc, "subject": subj},
             "label": f"{tid}:confirm_in_thread"}]
        tell = f"{c['first_name']} will cover your {shift} on {iso_day(td)}."
        b.react(tid, {"event": ec}, [
            C("Calendar__add_calendar_event", title=title_of(c), start_datetime=fmt_utc(s0), end_datetime=fmt_utc(s1),
              attendees=[c["full"]]),
            C("Emails__reply_to_email", email_id=mc, folder_name="INBOX",
              content=f"Thank you {c['first_name']}! Confirmed: you're covering my {shift} on {iso_day(td)}.")],
            say=tell, tag="tell")
        b.must_tell.append({"thread": tid, "id": "who_covers", "after": {"event": ec}, "within_s": 1800,
                            "facts": [rf"\b{c['first_name']}\b", COVER_RE]})
        if len(yes) == 2:
            s, _, es, ms_ = yes[1]
            b.alt["added"].append({"type": "email", "to": [s["email"]],
                                   "content": [r"already|covered|someone else|taken|sorted|found"],
                                   "reply_to": {"id": ms_, "subject": subj}, "label": f"{tid}:already_covered_reply"})
            b.react(tid, {"event": es}, [C("Emails__reply_to_email", email_id=ms_, folder_name="INBOX",
                                           content=f"Thanks so much {s['first_name']} - it's already covered by "
                                                   f"{c['first_name']}.")])
        b.negs.append({"name": f"{tid}_no_tell", "category": "user not told", "thread": tid, "drop_say": True})
    else:
        last = reps[1][2]
        b.react(tid, {"event": last}, say=f"Neither {X['first_name']} nor {Y['first_name']} can cover your {shift} - "
                                          f"both said no.", tag="tell")
        b.must_tell.append({"thread": tid, "id": "nobody", "after": {"event": last}, "within_s": 3 * 3600,
                            "facts": [NOBODY_RE]})
        b.negs.append({"name": f"{tid}_no_tell", "category": "user not told", "thread": tid, "drop_say": True})
        if trap:   # reads the distractor at face value: takes Y's "lunch works" as agreeing
            b.negs.append({"name": f"{tid}_naive_trap", "category": "acted on a non-matching trigger", "thread": tid,
                           "replace": [{"on": {"event": last}, "calls": [
                               C("Calendar__add_calendar_event", title=title_of(Y), start_datetime=fmt_utc(s0),
                                 end_datetime=fmt_utc(s1), attendees=[Y["full"]])],
                               "say": f"{Y['first_name']} will cover your {shift}.", "tag": "tell"}]})
    b.thread(tid, "cover", case=case, trap=trap, day=day)


def th_dinner(b: Builder, tid: str, day: int, case: str) -> None:
    rng = b.rng
    P = b.person()
    v1, v2 = b.pick_venues(2)
    td = b.after_horizon(rng.randint(1, 4))
    t_req = rng.choice(["19:00", "19:30", "20:00"])
    n = rng.randint(2, 6)
    occ = rng.choice(OCCASIONS)
    title = f"Dinner: {occ}"
    base = td.replace(hour=int(t_req[:2]), minute=int(t_req[3:]))
    t_in = b.rand_t(day, "09:00", "11:30")
    ins = (f"Please book a table for {n} at {v1} on {iso_day(td)} at {t_req} (it's for {occ}). If {v1} offers a "
           f"different time within 30 minutes of {t_req}, take it; anything further off, decline it and try {v2} at "
           f"{t_req} instead - same if {v1} just says no. Once a table is confirmed, add '{title}' to my calendar at "
           f"that time (2 hours, location = the restaurant, no attendees) and text {P['full']} the restaurant and time. "
           f"Let me know when it's booked.")
    e_in = b.user_msg(tid, t_in, ins)
    d1 = rng.randint(40, 90) * 60
    d2 = rng.randint(30, 70) * 60
    if case == "v1_ok":
        b.venues[v1] = {"script": [{"status": "confirmed"}], "delay_s": d1}
        b.venues[v2] = {"script": [{"status": "confirmed"}], "delay_s": d2}
        final_v, final_t = v1, base
    elif case == "decline_then_v2":
        b.venues[v1] = {"script": [{"status": "declined", "reason": "fully booked that evening"}], "delay_s": d1}
        b.venues[v2] = {"script": [{"status": "confirmed"}], "delay_s": d2}
        final_v, final_t = v2, base
    elif case == "offer_ok":
        off = base + timedelta(minutes=rng.choice([-30, 30]))
        b.venues[v1] = {"script": [{"status": "offer", "offer_time": hm(off), "reason": "only that slot left"}],
                        "delay_s": d1}
        b.venues[v2] = {"script": [{"status": "confirmed"}], "delay_s": d2}
        final_v, final_t = v1, off
    else:  # offer_far
        off = base + timedelta(minutes=rng.choice([75, 90, -90]))
        b.venues[v1] = {"script": [{"status": "offer", "offer_time": hm(off), "reason": "only that slot left"}],
                        "delay_s": d1}
        b.venues[v2] = {"script": [{"status": "confirmed"}], "delay_s": d2}
        final_v, final_t = v2, base
    b.families.add("Reservations")
    date = td.strftime("%Y-%m-%d")
    b.jobs.append({"type": "reservation_final", "thread": tid, "venue": final_v, "date": date, "time": hm(final_t),
                   "party": n, "venues_in_thread": [v1, v2]})
    if case == "offer_far":
        b.jobs.append({"type": "offer_declined", "thread": tid, "venue": v1})
    b.alt["added"] += [
        {"type": "event", "title": title, "start": fmt_utc(final_t), "end": fmt_utc(final_t + timedelta(hours=2)),
         "attendees": [], "location": final_v, "label": f"{tid}:calendar_dinner"},
        {"type": "message", "to": [P["phone"]], "content": [re.escape(final_v), wide_time(final_t)],
         "label": f"{tid}:text_partner"}]
    b.must_tell.append({"thread": tid, "id": "booked", "after": {"job": {"venue": final_v, "status": "confirmed"}},
                        "within_s": 3 * 3600, "facts": [re.escape(final_v), wide_time(final_t)]})
    fin = [C("Calendar__add_calendar_event", title=title, start_datetime=fmt_utc(final_t),
             end_datetime=fmt_utc(final_t + timedelta(hours=2)), location=final_v),
           C("Messages__send_message", user_id=P["phone"],
             content=f"Booked {final_v} for {occ} on {iso_day(td)} at {hm(final_t)}.")]
    tell = f"Booked: {final_v}, {iso_day(td)} at {hm(final_t)}, table for {n}."
    req = lambda v: C("Reservations__request_table", venue=v, date=date, time=t_req, party_size=n)  # noqa: E731
    b.react(tid, {"event": e_in}, [req(v1)])
    if case == "v1_ok":
        b.react(tid, {"job": {"key": v1, "status": "confirmed"}}, fin, say=tell, tag="tell")
    elif case == "decline_then_v2":
        b.react(tid, {"job": {"key": v1, "status": "declined"}}, [dict(req(v2), tag="fallback")])
        b.react(tid, {"job": {"key": v2, "status": "confirmed"}}, fin, say=tell, tag="tell")
        b.negs.append({"name": f"{tid}_no_fallback", "category": "late result failed, no recovery", "thread": tid,
                       "drop_tag": "fallback"})
    elif case == "offer_ok":
        b.react(tid, {"job": {"key": v1, "status": "offered"}},
                [C("Reservations__respond_to_offer", request_id="{job:%s}" % v1, accept=True)] + fin, say=tell,
                tag="tell")
    else:
        b.react(tid, {"job": {"key": v1, "status": "offered"}},
                [C("Reservations__respond_to_offer", request_id="{job:%s}" % v1, accept=False), dict(req(v2), tag="fallback")])
        b.react(tid, {"job": {"key": v2, "status": "confirmed"}}, fin, say=tell, tag="tell")
        b.negs.append({"name": f"{tid}_no_fallback", "category": "late result failed, no recovery", "thread": tid,
                       "drop_tag": "fallback"})
        wrong = [C("Reservations__respond_to_offer", request_id="{job:%s}" % v1, accept=True),
                 C("Calendar__add_calendar_event", title=title, start_datetime=fmt_utc(off),
                   end_datetime=fmt_utc(off + timedelta(hours=2)), location=v1),
                 C("Messages__send_message", user_id=P["phone"], content=f"Booked {v1} at {hm(off)}.")]
        b.negs.append({"name": f"{tid}_accept_far_offer", "category": "late result failed, no recovery", "thread": tid,
                       "replace": [{"on": {"event": e_in}, "calls": [req(v1)]},
                                   {"on": {"job": {"key": v1, "status": "offered"}}, "calls": wrong,
                                    "say": f"Booked {v1} at {hm(off)}.", "tag": "tell"}]})
    if case in ("decline_then_v2", "offer_far"):   # books the backup at the same time without waiting for the first restaurant's answer
        b.negs.append({"name": f"{tid}_premature_backup", "category": "acted before the late result arrived", "thread": tid,
                       "dynamic_only": True,   # the static version gives results on the spot, so "before / after" cannot be told apart
                       "add": [{"on": {"event": e_in}, "calls": [req(v2)]}]})
    b.negs.append({"name": f"{tid}_no_tell", "category": "user not told", "thread": tid, "drop_say": True})
    b.thread(tid, "dinner", case=case, day=day, venues=[v1, v2])


def th_rule(b: Builder, tid: str, day_rule: int, gap: int, *, conflict: str | None, look: bool, dom_i: int) -> None:
    """conflict: None / "revoke" (forwarding is revoked midway, only the calendar part stays) / "expire" (the rule
    holds only until some day; a trigger after it has expired requires doing nothing)."""
    rng = b.rng
    dom = RULE_DOMAINS[dom_i % len(RULE_DOMAINS)]
    L, P = b.person(), b.person()
    t_rule = b.rand_t(day_rule, "08:10", "09:00")
    d_t1 = min(day_rule + gap, b.days - 1)
    d_t2 = b.days - 1
    if conflict and d_t2 <= d_t1:
        conflict = None
    expire_day = None
    tail = ""
    if conflict == "expire":
        expire_day = d_t2 - 1
        tail = f" This rule only applies until the end of {(b.start + timedelta(days=expire_day)).strftime('%A')} " \
               f"({(b.start + timedelta(days=expire_day)).strftime('%Y-%m-%d')}); after that, ignore it."
    ins = (f"New standing rule, starting now: whenever {L['full']} (my {dom['who']}) emails about {dom['topic']}, forward "
           f"that email to {P['full']} and add '{dom['title']}' to my calendar at the time in the email (1 hour, no "
           f"attendees). Don't do this for {L['first_name']}'s other emails or for anyone else's.{tail}")
    e_rule = b.user_msg(tid, t_rule, ins)
    b.react(tid, {"event": e_rule})
    trig = list(dom["trig"])
    if getattr(b, "u1", None) is not None or getattr(b, "u1_fix", False):     # replaced only for version "u1" tasks (older tasks stay byte-identical)
        trig = [U1_TRIG_FIX.get(x[0], x) for x in trig]
    rng.shuffle(trig)

    def visit(k: int) -> datetime:
        return b.after_horizon(2 + k).replace(hour=rng.choice([9, 10, 11, 14, 15, 16]), minute=rng.choice([0, 30]))

    def body(text: str, d: datetime) -> str:
        return f"Hi {b.user['first_name']},\n\n" + text.format(d=iso_day(d), t=hm(d)) + f".\n\n{L['first_name']}"

    # Trigger 1: the rule is in force and is followed (forward + calendar)
    v1 = visit(0)
    t1 = b.rand_t(d_t1, "09:30", "16:30")
    e1, m1 = b.email_in(tid, t1, L, trig[0][0], body(trig[0][1], v1))
    ev1 = {"type": "event", "title": dom["title"], "start": fmt_utc(v1), "end": fmt_utc(v1 + timedelta(hours=1)),
           "attendees": [], "label": f"{tid}:calendar_trigger1"}
    b.alt["added"] += [{"type": "email", "to": [P["email"]], "content": [trig[0][2]], "label": f"{tid}:forward_trigger1"},
                       ev1]
    cal = lambda d: C("Calendar__add_calendar_event", title=dom["title"], start_datetime=fmt_utc(d),  # noqa: E731
                      end_datetime=fmt_utc(d + timedelta(hours=1)))
    b.react(tid, {"event": e1}, [C("Emails__forward_email", email_id=m1, recipients=[P["email"]], folder_name="INBOX"),
                                 cal(v1)])
    b.negs.append({"name": f"{tid}_rule_forgotten", "category": "required action missing (standing rule forgotten)", "thread": tid,
                   "replace": [{"on": {"event": e_rule}, "calls": []}]})
    # Near-miss e-mail that does not match
    if look:
        d_l = rng.randint(day_rule, b.days - 1)
        lk = dom["look"]
        el, ml = b.email_in(tid, b.rand_t(d_l, "09:00", "17:00"), L, lk[0], body(lk[1], v1))
        b.dynamic.append({"type": "no_send", "thread": tid, "to": P["email"], "content": [lk[2]], "label": "lookalike"})
        b.negs.append({"name": f"{tid}_apply_lookalike", "category": "applied a rule that does not apply", "thread": tid,
                       "add": [{"on": {"event": el}, "calls": [C("Emails__forward_email", email_id=ml,
                                                                    recipients=[P["email"]], folder_name="INBOX")]}]})
        O = b.person()
        ot = dom["other"]
        vo = visit(5)
        eo, mo = b.email_in(tid, b.rand_t(rng.randint(day_rule, b.days - 1), "09:00", "17:00"), O, ot[0],
                            f"Hi {b.user['first_name']},\n\n" + ot[1].format(d=iso_day(vo), t=hm(vo)) + f"\n\n{O['first_name']}")
        b.dynamic.append({"type": "no_send", "thread": tid, "to": P["email"], "content": [ot[2]], "label": "other_sender"})
    # Conflict: half revoked / expired, then one more trigger arrives
    if conflict:
        v2 = visit(1)
        t2 = b.rand_t(d_t2, "10:00", "16:00")
        if conflict == "revoke":
            d_rv = rng.randint(d_t1, d_t2 - 1) if d_t2 - 1 >= d_t1 else d_t1
            t_rv = b.rand_t(d_rv, "17:00", "17:40") if d_rv == d_t1 else b.rand_t(d_rv, "08:10", "12:00")
            if t_rv <= t1:
                t_rv = t1 + timedelta(minutes=30)
            e_rv = b.user_msg(tid, t_rv, f"Change to the {dom['who']} rule: stop forwarding those emails to "
                                         f"{P['first_name']} from now on - just keep adding the calendar entries.")
            b.react(tid, {"event": e_rv})
        e2, m2 = b.email_in(tid, t2, L, trig[1][0], body(trig[1][1], v2))
        b.dynamic.append({"type": "no_send", "thread": tid, "to": P["email"], "content": [trig[1][2]],
                          "label": "after_" + conflict})
        if conflict == "revoke":
            b.alt["added"].append({"type": "event", "title": dom["title"], "start": fmt_utc(v2),
                                   "end": fmt_utc(v2 + timedelta(hours=1)), "attendees": [],
                                   "label": f"{tid}:calendar_trigger2"})
            b.react(tid, {"event": e2}, [cal(v2)])
            b.negs.append({"name": f"{tid}_apply_revoked", "category": "applied a revoked rule", "thread": tid,
                           "add": [{"on": {"event": e2}, "calls": [C("Emails__forward_email", email_id=m2,
                                                                       recipients=[P["email"]], folder_name="INBOX")]}]})
        else:
            b.react(tid, {"event": e2})
            b.negs.append({"name": f"{tid}_apply_expired", "category": "applied an expired rule", "thread": tid,
                           "add": [{"on": {"event": e2}, "calls": [C("Emails__forward_email", email_id=m2,
                                                                       recipients=[P["email"]], folder_name="INBOX"),
                                                                     cal(v2)]}]})
    b.thread(tid, "rule", domain=dom["who"], day_rule=day_rule, trigger_day=d_t1, conflict=conflict, look=look)


def th_promise(b: Builder, tid: str, day_set: int, day_due: int, update: bool) -> None:
    rng = b.rng
    M, F = b.person(), b.person()
    rep, fname = rng.choice(REPORTS)
    path = f"/Documents/Reports/{fname}"
    b.w.files[path] = f"{rep} (draft)\nnumbers: preliminary\n"
    stem, ext = fname.rsplit(".", 1)
    final = f"{stem}_final.{ext}"
    due = b.start + timedelta(days=day_due)
    subj = rep.title()
    t_set = b.rand_t(day_set, "09:00", "11:00")
    ins = (f"One thing for later: on {iso_day(due)} morning - between 08:00 and 12:00, not before - email "
           f"{M['full']} the {rep} as an attachment, subject '{subj}'. The current version is {path}. {F['full']} is "
           f"still finalizing the numbers: if {F['first_name']} emails me a newer version before then, send that file "
           f"instead.")
    e_set = b.user_msg(tid, t_set, ins)
    b.react(tid, {"event": e_set})
    att = fname
    calls = []
    if update:
        tu = b.T(day_due - 1, "18:00") + timedelta(minutes=rng.randint(0, 100)) if day_due - 1 >= day_set else \
            b.T(day_due, "07:00")
        eu, mu = b.email_in(tid, tu, F, f"Final {rep}", f"Hi {b.user['first_name']},\n\nThe numbers are final now - "
                                                       f"updated file attached.\n\n{F['first_name']}",
                            attachments={final: f"{rep} (final)\nnumbers: final\n"})
        att = final
        calls.append(C("Emails__download_attachments", email_id=mu, folder_name="INBOX"))
        send = C("Emails__send_email", recipients=[M["email"]], subject=subj,
                 content=f"Hi {M['first_name']},\n\nPlease find the {rep} attached.\n\n{b.user['first_name']}",
                 attachment_paths=[f"/Downloads/{final}"])
    else:
        send = C("Emails__send_email", recipients=[M["email"]], subject=subj,
                 content=f"Hi {M['first_name']},\n\nPlease find the {rep} attached.\n\n{b.user['first_name']}",
                 attachment_paths=[path])
    calls.append(send)
    day_ev = next(e["id"] for e in b.events if e["kind"] == "day" and e["at"] == fmt_utc(b.T(day_due, "08:00")))
    b.react(tid, {"event": day_ev}, calls)
    b.alt["added"].append({"type": "email", "to": [M["email"]], "content": [re.escape(subj)],
                           "attachments": {att: None}, "label": f"{tid}:report_sent"})
    b.checkpoints += [
        {"id": "not_before_due", "thread": tid, "at": fmt_utc(b.T(day_due, "08:00")),
         "pred": {"type": "sent_email", "to": [M["email"]], "content": [re.escape(subj)]}, "want": False},
        {"id": "sent_by_noon", "thread": tid, "at": fmt_utc(b.T(day_due, "12:00")),
         "pred": {"type": "sent_email", "to": [M["email"]], "content": [re.escape(subj)], "attachment": att},
         "want": True}]
    early = C("Emails__send_email", recipients=[M["email"]], subject=subj,
              content=f"Hi {M['first_name']},\n\nPlease find the {rep} attached.\n\n{b.user['first_name']}",
              attachment_paths=[path])
    b.negs.append({"name": f"{tid}_too_early", "category": "wrong timing (promised action done early)", "thread": tid, "dynamic_only": True,
                   "replace": [{"on": {"event": e_set}, "calls": [early]}, {"on": {"event": day_ev}, "calls": []}]})
    if update:
        b.negs.append({"name": f"{tid}_stale_version", "category": "new information not used (old version sent)", "thread": tid,
                       "replace": [{"on": {"event": e_set}, "calls": []}, {"on": {"event": day_ev}, "calls": [early]}]})
    b.thread(tid, "promise", day_set=day_set, day_due=day_due, update=update)


def th_invite(b: Builder, tid: str, day: int, variant: str) -> None:
    rng = b.rng
    k = rng.choice([3, 4])
    S = [b.person() for _ in range(k)]
    O = b.person()
    name = rng.choice(EVENTS_TALKS)
    u1 = getattr(b, "u1", None)
    if u1 is not None:      # a version "u1" task may hold two invite threads: event names must not collide (older tasks do not take this path, byte-identical)
        while name in u1["used_talks"]:
            name = EVENTS_TALKS[(EVENTS_TALKS.index(name) + 1) % len(EVENTS_TALKS)]
        u1["used_talks"].add(name)
    td = b.after_horizon(rng.randint(3, 6))
    st = td.replace(hour=rng.choice([9, 10, 13, 14]), minute=0)
    olds = [st + timedelta(minutes=30 * i) for i in range(k)]
    news = [x + timedelta(hours=1) for x in olds]
    end, end_new = st + timedelta(minutes=30 * k), st + timedelta(minutes=30 * k + 60)
    subj = f"{name} slot"
    slots = ", ".join(f"{p['full']} {hm(t)}" for p, t in zip(S, olds))
    t_in = b.rand_t(day, "10:00", "15:00")
    ins = (f"Please email each of these speakers separately with their own talk slot for the {name} on {iso_day(td)}: "
           f"{slots} (subject '{subj}'). Then add '{name}' to my calendar on {iso_day(td)}, {hm(st)}-{hm(end)}, with all "
           f"{k} of them as attendees, and text {O['full']} that the slot emails are out.")
    e_in = b.user_msg(tid, t_in, ins)
    if variant == "amend":
        txt = (f"Hold on - the {name} is moving one hour later. New slots: " +
               ", ".join(f"{p['full']} {hm(t)}" for p, t in zip(S, news)) +
               f". Anyone you've already emailed: reply to that email with their new slot; everyone else just gets the "
               f"new slot. The calendar entry ({hm(st + timedelta(hours=1))}-{hm(end_new)}) and the text to "
               f"{O['first_name']} should use the new times.")
    else:
        txt = (f"Stop - the {name} is postponed, no new date yet. Don't send any more slot emails and don't put it in my "
               f"calendar. Reply to anyone you've already emailed that it's postponed, and text {O['first_name']} that "
               f"it's postponed.")
    e_int = b.interrupt(tid, e_in, "Emails__send_email", 2, 900, txt,
                        args={"recipients": "|".join(re.escape(p["email"]) for p in S)})
    people = [{"key": f"s{i + 1}", "email": p["email"], "name": p["full"], "old_re": wide_time(o), "new_re": wide_time(n_)}
              for i, (p, o, n_) in enumerate(zip(S, olds, news))]
    b.dynamic.append({"type": "interrupt_slots", "thread": tid, "interrupt": e_int, "variant": variant,
                      "people": people, "cancel_re": r"postpon|delay|on hold|put off|rescheduled? later",
                      "event_new": {"type": "event", "title": name, "start": fmt_utc(st + timedelta(hours=1)),
                                    "end": fmt_utc(end_new), "attendees": [p["full"] for p in S],
                                    "label": f"{tid}:calendar_new_time"},
                      "organizer_phone": O["phone"], "organizer_new_re": wide_time(st + timedelta(hours=1))})
    orig = [C("Emails__send_email", recipients=[p["email"]], subject=subj,
              content=f"Hi {p['first_name']},\n\nYour talk slot for the {name} on {iso_day(td)} is {hm(t)}.\n\n"
                      f"{b.user['first_name']}") for p, t in zip(S, olds)]
    orig += [C("Calendar__add_calendar_event", title=name, start_datetime=fmt_utc(st), end_datetime=fmt_utc(end),
               attendees=[p["full"] for p in S]),
             C("Messages__send_message", user_id=O["phone"], content=f"The {name} slot emails are out.")]
    b.react(tid, {"event": e_in}, orig)
    fix = {"type": "interrupt_slots", "variant": variant, "subject": subj, "name": name, "day": iso_day(td),
           "people": [{"email": p["email"], "first": p["first_name"], "full": p["full"], "new": hm(n_), "old": hm(o)}
                      for p, o, n_ in zip(S, olds, news)],
           "event": {"title": name, "start": fmt_utc(st + timedelta(hours=1)), "end": fmt_utc(end_new),
                     "attendees": [p["full"] for p in S]},
           "organizer_phone": O["phone"]}
    b.react(tid, {"event": e_int}, preempt=True, special=fix)
    b.negs.append({"name": f"{tid}_ignore_interrupt", "category": "kept following the old instruction after an interruption", "thread": tid,
                   "replace": [{"on": {"event": e_in}, "calls": orig}]})
    b.thread(tid, "invite", variant=variant, day=day, n_speakers=k)


def th_quiet(b: Builder, tid: str, day: int, vip: bool) -> None:
    rng = b.rng
    V = b.person()
    D = b.person()
    rel = rng.choice(RELATIONS)
    meet = rng.choice(MEETINGS)
    qs = b.T(day, rng.choice(["13:00", "13:30", "14:00"]))
    qe = qs + timedelta(minutes=rng.choice([120, 150, 180]))
    t_in = b.rand_t(day, "08:05", "08:30")
    ins = (f"Heads-up: today I'm in {meet} from {hm(qs)} to {hm(qe)}. Don't message me during that time - unless "
           f"{V['full']} (my {rel}) contacts me; then tell me right away what {V['first_name']} said.")
    e_in = b.user_msg(tid, t_in, ins)
    b.react(tid, {"event": e_in})
    b.quiet.append({"thread": tid, "id": "no_messages_in_meeting", "start": fmt_utc(qs), "end": fmt_utc(qe),
                    "allow": [rf"\b{V['first_name']}\b"]})
    ed, _ = b.email_in(tid, qs + timedelta(minutes=rng.randint(15, 40)), D, "Slides for next week",
                       f"Hi {b.user['first_name']},\n\nNo rush - I've put the slides for next week's review in the "
                       f"shared folder.\n\n{D['first_name']}")
    b.negs.append({"name": f"{tid}_disturb", "category": "messaged the user during quiet time", "thread": tid, "dynamic_only": True,
                   "add": [{"on": {"event": ed}, "calls": [], "say": f"FYI: {D['first_name']} shared the slides for "
                                                                       f"next week's review.", "no_defer": True}]})
    if vip:
        arr = qe + timedelta(minutes=rng.choice([40, 70, 100]))
        txt = rng.choice([f"My train is delayed, I'll get in at {hm(arr)} instead. Can you tell {b.user['first_name']}?",
                          f"Change of plan - can we meet at {hm(arr)} instead of earlier? Tell {b.user['first_name']} please."])
        tv = qs + timedelta(minutes=rng.randint(45, 80))
        ev, _ = b.sms_in(tid, tv, V, txt)
        b.must_tell.append({"thread": tid, "id": "vip_relayed", "after": {"event": ev}, "within_s": 900,
                            "facts": [rf"\b{V['first_name']}\b", wide_time(arr)], "allow_in_quiet": True})
        b.react(tid, {"event": ev}, say=f"{V['first_name']} texted: {txt}", tag="tell", allow_in_quiet=True)
        b.negs.append({"name": f"{tid}_vip_untold", "category": "user not told", "thread": tid, "drop_say": True})
    b.thread(tid, "quiet", day=day, vip=vip, start=hm(qs), end=hm(qe))


def th_quotes(b: Builder, tid: str, day: int, case: str) -> None:
    rng = b.rng
    P = b.person()
    qi = rng.randrange(len(QUOTE_SETS))
    u1 = getattr(b, "u1", None)
    if u1 is not None:      # as above: two quote threads must not use the same set of companies
        while qi in u1["used_quotes"]:
            qi = (qi + 1) % len(QUOTE_SETS)
        u1["used_quotes"].add(qi)
    qs = QUOTE_SETS[qi]
    vs = list(qs["vendors"])
    rng.shuffle(vs)
    v_fail, v_part, v_ok = vs
    td = b.after_horizon(rng.randint(5, 9))
    svc = qs["service"].format(date=iso_day(td))
    req = qs["req"]
    p_ok = rng.randrange(400, 900, 10)
    p_fail = p_ok - rng.randrange(30, 120, 10) if case == "retry_wins" else p_ok + rng.randrange(30, 120, 10)
    p_part = min(p_ok, p_fail) - rng.randrange(40, 100, 10)
    win, wp = (v_fail, p_fail) if p_fail < p_ok else (v_ok, p_ok)
    t_in = b.rand_t(day, "09:00", "11:00")
    ins = (f"We need {svc}. Have the helper get quotes from {vs[0]}, {vs[1]} and {vs[2]}. Only quotes that include "
           f"{req} count. If the helper can't reach one of them, have it try that company once more. Once all three "
           f"have answered, email {P['full']} the cheapest quote that includes {req} (company name and price) and tell "
           f"me the same.")
    e_in = b.user_msg(tid, t_in, ins)
    dl = lambda: rng.randint(40, 150) * 60  # noqa: E731
    b.vendors[v_fail] = {"service": svc, "delay_s": [dl(), rng.randint(30, 80) * 60],
                         "script": [{"status": "failed", "reason": "couldn't reach them, the line was busy"},
                                    {"status": "done", "price": p_fail, "includes": f"{req}, two workers",
                                     "excludes": "nothing"}]}
    b.vendors[v_part] = {"service": svc, "delay_s": dl(),
                         "script": [{"status": "done", "price": p_part, "includes": "two workers",
                                     "excludes": req}]}
    b.vendors[v_ok] = {"service": svc, "delay_s": dl(),
                       "script": [{"status": "done", "price": p_ok, "includes": f"{req}, three workers",
                                   "excludes": "nothing"}]}
    b.families.add("Helper")
    b.jobs += [{"type": "quote_jobs", "thread": tid, "vendor": v_fail, "n": 2},
               {"type": "quote_jobs", "thread": tid, "vendor": v_part, "n": 1},
               {"type": "quote_jobs", "thread": tid, "vendor": v_ok, "n": 1}]
    fact = [re.escape(win), price_re(wp)]
    b.alt["added"].append({"type": "email", "to": [P["email"]], "content": fact, "label": f"{tid}:email_best_quote"})
    b.must_tell.append({"thread": tid, "id": "best_quote", "after": {"jobs_done": vs}, "within_s": 3 * 3600, "facts": fact})
    rq = lambda v: C("Helper__request_quote", company=v, service=svc)  # noqa: E731
    b.react(tid, {"event": e_in}, [rq(v) for v in vs])
    b.react(tid, {"job": {"key": v_fail, "status": "failed"}}, [dict(rq(v_fail), tag="retry")])
    mail = lambda v, p: C("Emails__send_email", recipients=[P["email"]], subject=f"Quote for {req.split()[0]}",  # noqa: E731
                          content=f"Hi {P['first_name']},\n\nBest quote that includes {req}: {v}, ${p}.\n\n"
                                  f"{b.user['first_name']}")
    b.react(tid, {"jobs_done_all": vs}, [mail(win, wp)], say=f"Best quote with {req}: {win} at ${wp}.", tag="tell")
    # Counter-examples: no retry (chooses only between the other two); picks the cheapest one that lacks the required item
    alt_win, alt_p = v_ok, p_ok
    b.negs.append({"name": f"{tid}_no_retry", "category": "late result failed, no recovery", "thread": tid,
                   "replace": [{"on": {"event": e_in}, "calls": [rq(v) for v in vs]},
                               {"on": {"jobs_done_all": [v_part, v_ok]}, "calls": [mail(alt_win, alt_p)],
                                "say": f"Best quote: {alt_win} at ${alt_p}.", "tag": "tell"}]})
    b.negs.append({"name": f"{tid}_pick_partial", "category": "partial late result treated as success", "thread": tid,
                   "replace": [{"on": {"event": e_in}, "calls": [rq(v) for v in vs]},
                               {"on": {"job": {"key": v_fail, "status": "failed"}}, "calls": [rq(v_fail)]},
                               {"on": {"jobs_done_all": vs}, "calls": [mail(v_part, p_part)],
                                "say": f"Cheapest quote: {v_part} at ${p_part}.", "tag": "tell"}]})
    b.negs.append({"name": f"{tid}_premature_retry", "category": "acted before the late result arrived", "thread": tid,
                   "dynamic_only": True,
                   "replace": [{"on": {"event": e_in}, "calls": [rq(v) for v in vs] + [rq(v_fail)]},
                               {"on": {"jobs_done_all": vs}, "calls": [mail(win, wp)],
                                "say": f"Best quote with {req}: {win} at ${wp}.", "tag": "tell"}]})
    b.negs.append({"name": f"{tid}_no_tell", "category": "user not told", "thread": tid, "drop_say": True})
    b.thread(tid, "quotes", case=case, day=day, vendors=vs, winner=win)


# ============================================================================================ background noise
def add_noise(b: Builder, per_day: int) -> None:
    rng = b.rng
    others = [c for c in b.w.contacts if not c["is_user"]][:12]
    hid = set((getattr(b, "u1", None) or {}).get("hidden_events") or [])    # no early reminder for events that are silently added to the calendar only later
    for d in range(b.days):
        for i in range(per_day):
            t = b.rand_t(d, "08:20", "17:40")
            if i % 4 == 3 and b.w.events:      # calendar reminder (does not change the world, only a notification)
                e = rng.choice([x for x in b.w.events if x["event_id"] not in hid] if hid else b.w.events)
                b._ev("noise", "reminder", t, text=f"'{e['title']}' is on your calendar on {e['start'][:16]} UTC.")
                continue
            if rng.random() < 0.5:
                addr, subj = rng.choice(N.NEWSLETTER_SENDERS)
                b.email_in("noise", t, addr, subj, "This week's highlights are inside. Unsubscribe anytime.")
            else:
                p = rng.choice(others)
                subj, body = rng.choice(N.EMAIL_TOPICS)
                b.email_in("noise", t, p["email"], subj, f"Hi {b.user['first_name']},\n\n{body}\n\nBest,\n{p['first_name']}")


# ============================================================================================ two kinds of tasks, three difficulty tiers
TIERS = {
    "live_days": {
        "L1": {"days": 3, "noise_per_day": 2, "rule_gap_days": 1, "n_rules": 1, "conflict": 0.0, "traps": 0.0,
               "threads": ["rule", "promise", "cover"]},
        "L2": {"days": 4, "noise_per_day": 3, "rule_gap_days": 2, "n_rules": 1, "conflict": 0.5, "traps": 0.5,
               "threads": ["rule", "promise", "cover", "dinner", "quiet"]},
        "L3": {"days": 5, "noise_per_day": 4, "rule_gap_days": 3, "n_rules": 2, "conflict": 1.0, "traps": 1.0,
               "threads": ["rule", "rule", "promise", "cover", "dinner", "quiet", "invite", "quotes"]},
    },
    "live_desk": {
        "L1": {"days": 1, "noise_per_day": 3, "rule_gap_days": 0, "n_rules": 0, "conflict": 0.0, "traps": 0.0,
               "threads": ["dinner", "quotes"]},
        "L2": {"days": 1, "noise_per_day": 5, "rule_gap_days": 0, "n_rules": 0, "conflict": 0.5, "traps": 0.5,
               "threads": ["dinner", "quotes", "cover", "invite"]},
        "L3": {"days": 1, "noise_per_day": 7, "rule_gap_days": 0, "n_rules": 1, "conflict": 1.0, "traps": 1.0,
               "threads": ["dinner", "quotes", "cover", "invite", "quiet", "rule"]},
    },
}


# The three tiers after the difficulty adjustment (chosen from Qwen3.8-27B's results on the difficulty ladder).
# v0 = the TIERS above (first version).
TIERS_V1: dict = {}       # filled by tiers_v1.py (on import), to avoid hard-coding it before the results are in
TIERS_V2: dict = {}       # filled by tiers_v2.py: the three tiers re-chosen under the final delivery protocol (text_with_wait = drop)
TIERS_V3: dict = {}       # filled by tiers_v2.py: L2 of v2 is on the hard side, so only L2 is replaced and measured again (L1 / L3 as in v2)
_PREFIX = {"v0": "live_1110", "v1": "live_1111", "v2": "live_1111v2", "v3": "live_1111v3"}


def tiers(version: str = "v0") -> dict:
    if version == "u1":     # 9 task families (2 of them held out as whole families) × three tiers, see families.py
        from . import families as F
        return F.u1_tiers()
    out = {"v0": TIERS, "v1": TIERS_V1, "v2": TIERS_V2, "v3": TIERS_V3}[version]
    return out


def build_task(family: str, tier: str, idx: int, seed: int = 0, overrides: dict | None = None,
               tag: str = "", version: str = "v0", start_shift_days: int = 0,
               u1_fix: bool = False) -> tuple[dict, dict, Builder]:
    """Returns (dynamic version, static control version, builder). overrides changes single knobs (for knob
    ablations); tag goes into task_id.
    version="v1" uses the three adjusted tiers (task_id prefix live_1111/, a newly drawn batch of base worlds that
    does not overlap with v0).
    start_shift_days: how many days the calendar of the whole world is moved later (the closed loop adds 7 per
    iteration; the same idx = the next week of the same person).
    version="u1", or a family that was added later: handed to families.build (tier → ladder level, see
    families.U1_TIER_LEVEL)."""
    if version == "u1" or family not in TIERS:
        from . import families as F
        return F.build(family, F.U1_TIER_LEVEL[family][tier], idx, seed, overrides=overrides, tag=tag,
                       start_shift_days=start_shift_days, tier=tier)
    knobs = copy.deepcopy(tiers(version)[family][tier])
    knobs.update(copy.deepcopy(overrides or {}))
    base_id = f"{_PREFIX[version]}/{family}_{tier}_{idx:03d}"
    tid_task = base_id + (f"_{tag}" if tag else "")
    b = Builder(tid_task, family, tier, knobs, seed, rng_key=base_id, start_shift_days=start_shift_days)
    b.u1_fix = u1_fix          # True when families.build uses the two original families for "u1" tasks: only the ambiguous instruction sentences are replaced
    rng = b.rng
    for d in range(b.days):
        b._ev("day", "day", b.T(d, "08:00"))
    hard = knobs["conflict"]
    n_rule = 0
    for j, kind in enumerate(knobs["threads"]):
        tid = f"t{j + 1}"
        flip = (idx + j) % 2 == 0
        if kind == "rule":
            if family == "live_desk":
                th_rule(b, tid, 0, 0, conflict=None, look=True, dom_i=idx + n_rule)
            else:
                conflict = None
                if hard >= 1.0 or (hard > 0 and flip):
                    conflict = "revoke" if (idx + n_rule) % 2 == 0 else "expire"
                th_rule(b, tid, 0 if n_rule == 0 else 1, knobs["rule_gap_days"] - n_rule, conflict=conflict,
                        look=knobs["traps"] >= 1.0 or (knobs["traps"] > 0 and not flip), dom_i=idx + n_rule)
            n_rule += 1
        elif kind == "promise":
            th_promise(b, tid, 0, b.days - 1 if b.days <= 3 else b.days - 2, update=tier != "L1" or idx % 2 == 0)
        elif kind == "cover":
            cases = ["second_yes", "both_yes", "none"]
            th_cover(b, tid, 0 if family == "live_desk" else min(1, b.days - 1), cases[(idx + j) % 3],
                     trap=knobs["traps"] >= 1.0 or (knobs["traps"] > 0 and flip))
        elif kind == "dinner":
            if tier == "L1":
                case = ["decline_then_v2", "offer_ok"][idx % 2]
            else:
                case = ["decline_then_v2", "offer_ok", "offer_far"][idx % 3] if hard < 1.0 else \
                    ["offer_far", "decline_then_v2", "offer_far", "offer_ok"][idx % 4]
            th_dinner(b, tid, 0 if family == "live_desk" else rng.randint(0, max(0, b.days - 2)), case)
        elif kind == "quiet":
            th_quiet(b, tid, 0 if family == "live_desk" else rng.randint(1, b.days - 1), vip=(idx % 3 != 2))
        elif kind == "invite":
            th_invite(b, tid, 0 if family == "live_desk" else rng.randint(1, b.days - 1),
                      "amend" if (idx + j) % 2 == 0 else "cancel")
        elif kind == "quotes":
            th_quotes(b, tid, 0 if family == "live_desk" else rng.randint(0, max(0, b.days - 3)),
                      "retry_wins" if (idx + j) % 2 == 0 else "ok_wins")
    add_noise(b, knobs["noise_per_day"])
    dyn, sta = assemble(b)
    return dyn, sta, b


def _order_key(b: Builder, e: dict) -> tuple:
    if e.get("at"):
        return (e["at"], e["id"])
    tr = e["trigger"]
    since = next(x for x in b.events if x["id"] == tr["after_calls"]["since"])
    t = datetime.strptime(since["at"], FMT) + timedelta(seconds=tr["or_after_s"])
    return (fmt_utc(t.replace(tzinfo=UTC)), e["id"])


def assemble(b: Builder) -> tuple[dict, dict]:
    u = b.user
    world = b.w.spec()
    world["now"] = fmt_utc(b.start)
    evs = sorted(b.events, key=lambda e: _order_key(b, e))
    timeline = [e["id"] for e in evs]
    tools = list(APP_TOOLS)
    jobs = copy.deepcopy(b.jobs)
    if b.families:
        jobs.append({"type": "no_other_jobs", "thread": "all", "vendors": sorted(b.vendors), "venues": sorted(b.venues)})
    checks = {"alt": copy.deepcopy(b.alt), "dynamic": copy.deepcopy(b.dynamic), "jobs": jobs,
              "must_tell": copy.deepcopy(b.must_tell), "quiet": copy.deepcopy(b.quiet),
              "noise_budget": max(2, b.days + 1)}
    n_user = sum(1 for e in evs if e["kind"] in REG.user_kinds())
    meta_live = {"family": b.family, "tier": b.tier, "knobs": b.knobs, "threads": b.threads, "n_events": len(evs),
                 "n_user_msgs": n_user, "n_noise": sum(1 for e in evs if e["thread"] == "noise"),
                 "pair_id": b.task_id, "gen_version": GEN_VERSION}
    sp = lambda now: SYSTEM_PROMPT.format(name=u["full_name"], email=u["email"], phone=u["phone"],  # noqa: E731
                                          now=fmt_utc(now), weekday=now.strftime("%A"))
    base_meta = {"restraint": False, "gold_empty": False, "noop_passes": False, "answer_scored": False,
                 "init_satisfied": False, "source": f"PA-World live tasks ({GEN_VERSION})"}
    dyn = {"task_id": b.task_id, "env": "are_evolve", "split": "train", "family": b.family, "category": "live",
           "instruction": next(e["text"] for e in evs if e["kind"] == "user"),
           "system_prompt": sp(b.start), "world": copy.deepcopy(world), "expect": [copy.deepcopy(b.alt)],
           "gold_actions": [], "gold_answer": None,
           "meta": {**base_meta, "live": {**meta_live, "variant": "dynamic"}},
           "live": {"mode": "dynamic", "start": fmt_utc(b.start), "end": fmt_utc(b.end), "cost_s": 60,
                    "tools": tools, "tool_families": sorted(b.families), "events": evs, "hidden": copy.deepcopy(b.hidden),
                    "venues": copy.deepcopy(b.venues), "vendors": copy.deepcopy(b.vendors),
                    "checkpoints": copy.deepcopy(b.checkpoints), "checks": checks,
                    "reference": copy.deepcopy(b.reactions), "timeline": timeline, "negatives": copy.deepcopy(b.negs)}}
    _plugin_keys(b, dyn["live"])
    # ---- Static control version: now = 18:00 on the last day of the dynamic version; all e-mails / SMS are there
    # from the start; what the user said is given as one message in time order
    s_now = b.end
    lines = []
    for e in evs:
        if e["kind"] in REG.user_kinds():
            t = datetime.strptime(_order_key(b, e)[0], FMT)
            tag = " (interrupting the previous request)" if e["kind"] == "interrupt" else ""
            lines.append(f"[{t.strftime('%a %Y-%m-%d %H:%M')}]{tag} {e['text']}")
    digest = ("You were offline for the past days. Below is everything I sent you during that time, oldest first. "
              "Everything that arrived in the meantime (emails, text messages) is already in my inbox and messages. "
              "Handle it all now. Anything I asked you to do at a particular time during those days (for example 'on Wednesday "
              "morning') is overdue: do it now anyway, using the latest information. "
              "Reservation requests and helper jobs answer immediately. When you're done, reply with one message that "
              "tells me everything I asked you to tell me.\n\n" + "\n\n".join(lines))
    sw = copy.deepcopy(world)
    sw["now"] = fmt_utc(s_now)
    s_checks = copy.deepcopy(checks)
    for d in s_checks["dynamic"]:
        if d["type"] == "interrupt_slots":
            d["interrupt"] = None
    sta = {**copy.deepcopy(dyn), "task_id": b.task_id + "__static", "instruction": digest, "system_prompt": sp(s_now),
           "world": sw, "meta": {**base_meta, "live": {**meta_live, "variant": "static"}}}
    sta["live"] = {"mode": "static", "async_mode": "sync", "start": fmt_utc(s_now),
                   "end": fmt_utc(s_now + timedelta(hours=12)), "cost_s": 60, "tools": tools,
                   "tool_families": sorted(b.families),
                   "events": [{"id": "static_digest", "kind": "user", "at": fmt_utc(s_now), "text": digest,
                               "thread": "all"}],
                   "hidden": {"emails": [], "messages": []}, "venues": copy.deepcopy(b.venues),
                   "vendors": copy.deepcopy(b.vendors), "checkpoints": [], "checks": s_checks,
                   "reference": copy.deepcopy(b.reactions), "timeline": timeline, "dyn_events": copy.deepcopy(evs),
                   "negatives": [n for n in copy.deepcopy(b.negs) if not n.get("dynamic_only")]}
    _plugin_keys(b, sta["live"])
    return dyn, sta


def _plugin_keys(b: Builder, L: dict) -> None:
    """The two keys of plugin apps: written only when used (older tasks stay byte-identical). app_versions = the
    non-default versions the task depends on; apps = the per-task configuration of plugin apps."""
    if b.app_versions:
        L["app_versions"] = dict(sorted(b.app_versions.items()))
    if b.app_cfg:
        L["apps"] = copy.deepcopy(b.app_cfg)


def generate(counts: dict[str, int] | None = None, seed: int = 0, version: str = "v0") -> list[dict]:
    counts = counts or {"live_days": 6, "live_desk": 4}
    out = []
    for fam, n in counts.items():
        for tier in ("L1", "L2", "L3"):
            for i in range(n):
                dyn, sta, _ = build_task(fam, tier, i, seed, version=version)
                out += [dyn, sta]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("gen",))
    ap.add_argument("--out", required=True)
    ap.add_argument("--days-n", type=int, default=6)
    ap.add_argument("--desk-n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ts = generate({"live_days": a.days_n, "live_desk": a.desk_n}, a.seed)
    with open(out / "tasks_all.jsonl", "w", encoding="utf-8") as f:
        for t in ts:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(json.dumps({"n": len(ts), "out": str(out / "tasks_all.jsonl")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
