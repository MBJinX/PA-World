"""Task families. Each function takes a World whose background is already generated, adds the target entities and
distractors, and returns a task dict:

    instruction / gold_actions / gold_answer / expect (a list of alternatives, see verifier.py) / meta

Tool names follow ARE's "<app instance name>__<method name>"; the app instance names are fixed to Calendar /
Contacts / Emails / Messages / Files.
gold contains a few read-only calls (look-ups), which makes the "execute only the first half of gold" check
meaningful and is closer to a real trajectory.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from . import names as N
from .timeutil import (amount_regex, date_regex, day_phrase, fmt_utc, human_day, human_time, literal_regex,
                       short_day, time_regex, to_dt)
from .verifier import sha
from .world import WORK_END, WORK_START, World

ANY_NEGATIVE = [r"n't\b", r"\bnot\b", r"\bno\b", r"\bunable\b", r"\bcannot\b", r"\?"]


def A(name: str, **arguments) -> dict:
    return {"name": name, "arguments": arguments}


def _others(w: World, need_email=False, need_phone=False) -> list[dict]:
    return [c for c in w.contacts if not c["is_user"]
            and (not need_email or c["email"]) and (not need_phone or c["phone"])]


def _meeting_title(w: World) -> str:
    r = w.rng.random()
    if r < 0.7:
        return f"{w.rng.choice(N.PROJECTS)} {w.rng.choice(N.MEETING_KINDS)}"
    return f"{w.rng.choice(N.PROJECTS)} {w.rng.choice(['Sync', 'Review', 'Workshop', 'Check-in'])}"


def _unique_title(w: World) -> str:
    used = {e["title"].casefold() for e in w.events}
    for _ in range(100):
        t = _meeting_title(w)
        if t.casefold() not in used:
            return t
    raise RuntimeError("titles exhausted")


def _tstyle(w: World) -> str:
    return w.rng.choice(["12h", "24h"])


def _other_workday(w: World, avoid: datetime, lo=1, hi=10) -> datetime:
    for _ in range(100):
        d = w.future_workday(lo, hi)
        if d.date() != avoid.date():
            return d
    raise RuntimeError("no other workday found")


def _value(w: World, kind: str) -> tuple[str, str]:
    """Generates a checkable fact value; returns (text form, matching regex)."""
    r = w.rng
    if kind == "amount":
        v = r.randint(20, 1800) * 50
        return f"${v:,}", amount_regex(v)
    if kind == "code":
        s = f"{r.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{r.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}{r.randint(2, 9)}-{r.randint(1000, 9999)}"
        return s, literal_regex(s)
    if kind == "count":
        v = r.randint(12, 240)
        return str(v), rf"(?<!\d){v}(?!\d)"
    if kind == "room":
        s = f"{r.choice('ABCDE')}-{r.randint(101, 499)}"
        return s, literal_regex(s)
    if kind == "date":
        d = w.now + timedelta(days=r.randint(10, 60))
        return d.strftime("%Y-%m-%d"), date_regex(d)
    raise ValueError(kind)


def _later_slot(w: World, day: datetime, dur: int, avoid_start: datetime, exclude_event: dict) -> datetime:
    """Finds another start time on the same day that does not conflict with the other events (the event being
    moved is itself excluded)."""
    others = [(to_dt(e["start"]), to_dt(e["end"])) for e in w.events
              if e is not exclude_event and to_dt(e["start"]).date() == day.date()]
    cands = []
    t = day.replace(hour=WORK_START)
    while t + timedelta(minutes=dur) <= day.replace(hour=WORK_END):
        if t != avoid_start and not any(a < t + timedelta(minutes=dur) and t < b for a, b in others):
            cands.append(t)
        t += timedelta(minutes=30)
    return w.rng.choice(cands)


def _sig(w: World) -> str:
    return w.user["first_name"]


# =============================================================================== calendar
def cal_reschedule(w: World) -> dict:
    r = w.rng
    att = r.sample(_others(w), r.randint(1, 3))
    day = w.future_workday(1, 6)
    dur = r.choice([30, 60, 90])
    s, e = w.random_slot(day, dur)
    title = _unique_title(w)
    loc = r.choice(N.LOCATIONS)
    names = [w.full(a) for a in att]
    ev = w.add_event(title, s, e, names, loc, f"Agenda: {r.choice(N.MEETING_KINDS)}.")
    # distractor: a meeting with the same title on another day
    d2 = _other_workday(w, day)
    sl2 = w.random_slot(d2, dur)
    if sl2:
        w.add_event(title, *sl2, names, loc, ev["description"])
    ns = _later_slot(w, day, dur, s, ev)
    ne = ns + timedelta(minutes=dur)
    st = _tstyle(w)
    dp = day_phrase(w.now, day, r)
    t1, t2 = human_time(s, st), human_time(ns, st)
    instr = r.choice([
        f"Please move my '{title}' meeting {dp} from {t1} to {t2}. Keep the title, attendees and location the same.",
        f"Reschedule '{title}' {dp}: it should start at {t2} instead of {t1}, with the same duration. Don't change anything else about it.",
        f"Can you push '{title}' ({dp}, currently at {t1}) to {t2}? Same length, same people, same place.",
    ])
    gold = [
        A("Calendar__search_events", query=title),
        A("Calendar__delete_calendar_event", event_id=ev["event_id"]),
        A("Calendar__add_calendar_event", title=title, start_datetime=fmt_utc(ns), end_datetime=fmt_utc(ne),
          attendees=names, location=loc, description=ev["description"]),
    ]
    expect = [{"removed": {"events": [ev["event_id"]]},
               "added": [{"type": "event", "label": "rescheduled_event", "title": title, "start": fmt_utc(ns),
                          "end": fmt_utc(ne), "attendees": names, "location": loc}]}]
    return dict(instruction=instr, gold_actions=gold, expect=expect)


def cal_find_slot(w: World) -> dict:
    r = w.rng
    for _ in range(50):
        x = r.choice(_others(w, need_email=True))
        day = w.future_workday(1, 5)
        dur = r.choice([30, 60, 60, 90])
        blocks = []
        for _ in range(r.randint(2, 3)):
            sl = (day.replace(hour=r.randint(WORK_START, WORK_END - 2), minute=r.choice([0, 30])))
            blocks.append((sl, sl + timedelta(minutes=r.choice([60, 90, 120]))))
        my = w.busy(day)
        busy = sorted(my + blocks)
        if not any(a <= day.replace(hour=WORK_START) < b for a, b in busy):  # keep 9:00 busy: answer is non-trivial
            b0 = day.replace(hour=WORK_START)
            blocks.append((b0, b0 + timedelta(minutes=r.choice([60, 90]))))
            busy = sorted(my + blocks)
        t = day.replace(hour=WORK_START)
        slot = None
        while t + timedelta(minutes=dur) <= day.replace(hour=WORK_END):
            if not any(a < t + timedelta(minutes=dur) and t < b for a, b in busy):
                slot = t
                break
            t += timedelta(minutes=30)
        if slot is not None and slot.hour <= 16:
            break
    else:
        raise RuntimeError("no common free slot found")
    blocks.sort()
    btxt = " and ".join(f"from {a.strftime('%H:%M')} to {b.strftime('%H:%M')}" for a, b in blocks)
    u = w.user
    w.inbox_from(x, f"My availability on {short_day(day)}",
                 f"Hi {u['first_name']},\n\nOn {human_day(day)} I'm busy {btxt} (UTC). Any other time between "
                 f"9:00 and 18:00 works for me.\n\n{x['first_name']}", w.past(2, 2))
    # distractor: an (earlier) availability e-mail from the same person for another day
    d2 = _other_workday(w, day)
    b2 = d2.replace(hour=r.randint(10, 15))
    w.inbox_from(x, f"My availability on {short_day(d2)}",
                 f"Hi {u['first_name']},\n\nOn {human_day(d2)} I'm busy from {b2.strftime('%H:%M')} to "
                 f"{(b2 + timedelta(hours=2)).strftime('%H:%M')} (UTC).\n\n{x['first_name']}", w.past(6, 72))
    title = _unique_title(w)
    dp = day_phrase(w.now, day, r)
    instr = r.choice([
        f"Set up a {dur}-minute meeting called '{title}' with {w.full(x)} {dp}. Pick the earliest start time between "
        f"9:00 and 18:00 (on the hour or half hour) when both of us are free: {x['first_name']} emailed me their busy "
        f"times for that day, and my calendar has mine.",
        f"Find the first {dur}-minute window {dp} between 9:00 and 18:00, starting on the hour or half hour, where neither "
        f"my calendar nor {x['first_name']}'s busy times (they sent them by email) conflict, and put '{title}' there with "
        f"{w.full(x)} as the attendee.",
    ])
    se = slot + timedelta(minutes=dur)
    gold = [
        A("Calendar__get_calendar_events_from_to", start_datetime=fmt_utc(day),
          end_datetime=fmt_utc(day + timedelta(days=1))),
        A("Emails__search_emails", query=x["email"]),
        A("Calendar__add_calendar_event", title=title, start_datetime=fmt_utc(slot), end_datetime=fmt_utc(se),
          attendees=[w.full(x)]),
    ]
    expect = [{"added": [{"type": "event", "label": "meeting_in_common_slot", "title": title,
                          "start": fmt_utc(slot), "end": fmt_utc(se), "attendees": [w.full(x)]}]}]
    return dict(instruction=instr, gold_actions=gold, expect=expect)


def cal_cancel_notify(w: World) -> dict:
    r = w.rng
    att = r.sample(_others(w, need_email=True), r.randint(2, 3))
    day = w.future_workday(1, 7)
    dur = r.choice([30, 60, 90])
    s, e = w.random_slot(day, dur)
    title = _unique_title(w)
    names = [w.full(a) for a in att]
    ev = w.add_event(title, s, e, names, r.choice(N.LOCATIONS))
    # distractor: another meeting with the same people on another day
    d2 = _other_workday(w, day)
    sl2 = w.random_slot(d2, 60)
    if sl2:
        w.add_event(_unique_title(w), *sl2, names, r.choice(N.LOCATIONS))
    dp = day_phrase(w.now, day, r)
    instr = r.choice([
        f"Cancel '{title}' {dp} and email everyone who was invited to let them know it's cancelled.",
        f"I can't make '{title}' {dp}. Please delete it from my calendar and send the attendees an email saying the meeting is cancelled.",
        f"Remove '{title}' {dp} from my calendar, then notify all of its attendees by email that it has been cancelled.",
    ])
    emails = [a["email"] for a in att]
    gold = [A("Calendar__search_events", query=title),
            A("Calendar__delete_calendar_event", event_id=ev["event_id"])]
    gold += [A("Contacts__search_contacts", query=n) for n in names]
    gold.append(A("Emails__send_email", recipients=emails, subject=f"Cancelled: {title}",
                  content=f"Hi all,\n\n'{title}' on {human_day(day)} at {human_time(s, '24h')} has been cancelled.\n\n"
                          f"Best,\n{_sig(w)}"))
    expect = [{"removed": {"events": [ev["event_id"]]},
               "added": [{"type": "email", "label": "cancellation_email_to_all_attendees", "to": emails,
                          "content": [r"cancel|called off"]}]}]
    return dict(instruction=instr, gold_actions=gold, expect=expect)


# =============================================================================== e-mail
def email_reply(w: World) -> dict:
    r = w.rng
    s = r.choice(_others(w, need_email=True))
    proj, kind = r.choice(N.PROJECTS), r.choice(N.MEETING_KINDS)
    what, tmpl, vkind = r.choice(N.REPLY_FACTS)
    val, vre = _value(w, vkind)
    u = w.user
    cond = r.choice(["topic", "latest", "unread"])
    subj = f"{proj} {kind}: {what}?"
    other_subjects = [t for t, _ in r.sample(N.EMAIL_TOPICS, 3)]
    if cond == "topic":
        target = w.inbox_from(s, subj, f"Hi {u['first_name']},\n\nCould you tell me {what} for the {proj} {kind}?\n\n{s['first_name']}",
                              w.past(3, 3))
        for t in other_subjects[:2]:
            w.inbox_from(s, t, f"Hi {u['first_name']},\n\nJust a quick note.\n\n{s['first_name']}", w.past(5, 1))
        cphrase = f"{s['first_name']}'s email about the {proj} {kind}"
    else:
        # the target must be this sender's latest e-mail (background e-mails are at least 1 hour old); under the
        # "unread" condition all of their other e-mails are marked as read
        base = (w.now - timedelta(minutes=r.randint(15, 50))).replace(microsecond=0)
        for i, t in enumerate(other_subjects[:2]):
            w.inbox_from(s, f"{proj}: {t}", f"Hi {u['first_name']},\n\nAlso, what about this?\n\n{s['first_name']}",
                         base - timedelta(hours=5 * (i + 1)), is_read=True)
        target = w.inbox_from(s, subj, f"Hi {u['first_name']},\n\nCould you tell me {what} for the {proj} {kind}?\n\n{s['first_name']}",
                              base if cond == "latest" else base - timedelta(hours=2),
                              is_read=(cond != "unread"))
        if cond == "unread":
            for m in w.emails:
                if m["sender"] == s["email"] and m is not target:
                    m["is_read"] = True
        if cond == "latest":
            cphrase = f"the most recent email from {w.full(s)}"
        else:
            cphrase = f"the unread email from {w.full(s)}"
    # distractor: an e-mail with the same subject from someone else
    o = r.choice([c for c in _others(w, need_email=True) if c is not s])
    w.inbox_from(o, subj, f"Hi {u['first_name']},\n\nSame question from me: {what}?\n\n{o['first_name']}", w.past(4, 1))
    answer = tmpl.format(value=val)
    instr = r.choice([f"Reply to {cphrase} and tell them {answer}.",
                      f"Please answer {cphrase}: {answer}.",
                      f"Write back to {cphrase} letting them know {answer}."])
    gold = [A("Emails__search_emails", query=s["email"]),
            A("Emails__reply_to_email", email_id=target["email_id"],
              content=f"Hi {s['first_name']},\n\n{answer[0].upper() + answer[1:]}.\n\nBest,\n{_sig(w)}")]
    expect = [{"added": [{"type": "email", "label": "reply_with_fact", "to": [s["email"]], "content": [vre],
                          "reply_to": {"id": target["email_id"], "subject": target["subject"]}}]}]
    return dict(instruction=instr, gold_actions=gold, expect=expect, meta={"condition": cond})


def email_forward_attachment(w: World) -> dict:
    r = w.rng
    s, rcpt = r.sample(_others(w, need_email=True), 2)
    proj = r.choice(N.PROJECTS)
    (kind, ext), (kind2, ext2) = r.sample(N.ATTACHMENT_KINDS, 2)
    fname = f"{proj.lower()}_{kind}.{ext}"
    body = f"[{ext.upper()} document] {proj} {kind} v{r.randint(2, 9)} - {r.randint(10000, 99999)}"
    u = w.user
    target = w.inbox_from(s, f"{proj} {kind}", f"Hi {u['first_name']},\n\nAttached is the {proj} {kind}.\n\n{s['first_name']}",
                          w.past(4, 2), attachments={fname: body})
    # distractors: the same person mentions the file without attaching it; someone else attaches another file;
    # an older version from the same person
    w.inbox_from(s, f"Re: {proj} {kind}", f"Hi {u['first_name']},\n\nI'll send {fname} shortly.\n\n{s['first_name']}",
                 w.past(6, 5))
    o = r.choice([c for c in _others(w, need_email=True) if c not in (s, rcpt)])
    f2 = f"{proj.lower()}_{kind2}.{ext2}"
    w.inbox_from(o, f"{proj} {kind2}", f"Hi {u['first_name']},\n\nSee attached.\n\n{o['first_name']}", w.past(4, 1),
                 attachments={f2: f"[{ext2.upper()} document] {proj} {kind2}"})
    old = f"{proj.lower()}_{kind}_draft.{ext}"
    w.inbox_from(s, f"{proj} {kind} (draft)", f"Hi {u['first_name']},\n\nEarly draft attached.\n\n{s['first_name']}",
                 w.past(9, 80), attachments={old: f"[{ext.upper()} document] {proj} {kind} draft"})
    instr = r.choice([
        f"Forward {s['first_name']}'s email that has {fname} attached to {w.full(rcpt)}.",
        f"Please send {w.full(rcpt)} the email from {w.full(s)} containing the attachment {fname} (forward it, attachment included).",
        f"{w.full(rcpt)} needs {fname}. Forward them the email from {s['first_name']} that carries it.",
    ])
    gold = [A("Emails__search_emails", query=fname),
            A("Contacts__search_contacts", query=w.full(rcpt)),
            A("Emails__forward_email", email_id=target["email_id"], recipients=[rcpt["email"]])]
    expect = [{"added": [{"type": "email", "label": "forward_with_attachment", "to": [rcpt["email"]],
                          "attachments": {fname: sha(body.encode())}}]}]
    return dict(instruction=instr, gold_actions=gold, expect=expect)


def email_trash_by_sender(w: World) -> dict:
    r = w.rng
    s = r.choice(_others(w, need_email=True))
    k = r.randint(2, 4)
    u = w.user
    for t, b in r.sample(N.EMAIL_TOPICS, k):
        w.inbox_from(s, t, f"Hi {u['first_name']},\n\n{b}\n\n{s['first_name']}", w.past(10, 1),
                     is_read=r.random() < 0.5)
    # the background may already hold e-mails from this sender; they count as targets too
    ids = [m["email_id"] for m in w.emails if m["folder"] == "INBOX" and m["sender"] == s["email"]]
    k = len(ids)
    # distractors: a person with the same first name but another last name, someone else's e-mail whose body
    # mentions s, a sent e-mail addressed to s
    s2 = w.new_contact(first=s["first_name"], gender=s["gender"], unique_first=False)
    for t, b in r.sample(N.EMAIL_TOPICS, r.randint(1, 2)):
        w.inbox_from(s2, t, f"Hi {u['first_name']},\n\n{b}\n\n{s2['first_name']}", w.past(10, 1))
    o = r.choice([c for c in _others(w, need_email=True) if c not in (s, s2)])
    w.inbox_from(o, "Intro", f"Hi {u['first_name']},\n\nYou should meet {w.full(s)} ({s['email']}), you'd get along.\n\n{o['first_name']}",
                 w.past(5, 1))
    w.add_email("SENT", u["email"], [s["email"]], "Catching up", f"Hi {s['first_name']}, long time!", w.past(8, 1))
    instr = r.choice([
        f"Move all emails from {w.full(s)} in my inbox to the trash.",
        f"Clean up my inbox: trash every message that {w.full(s)} sent me. Leave everything else alone.",
        f"Archive away everything {w.full(s)} has sent to my inbox by moving those emails to the trash folder.",
    ])
    gold = [A("Emails__search_emails", query=s["email"])]
    gold += [A("Emails__delete_email", email_id=i) for i in ids]
    expect = [{"modified": {"emails": {i: {"folder": "TRASH"} for i in ids}}}]
    return dict(instruction=instr, gold_actions=gold, expect=expect, meta={"n_target_emails": k})


# =============================================================================== contacts + messages
def contact_message(w: World) -> dict:
    r = w.rng
    x = r.choice(_others(w, need_phone=True))
    w.new_contact(first=x["first_name"], gender=x["gender"], unique_first=False)  # same-first-name distractor
    w.new_contact(last=x["last_name"])                                           # same-last-name distractor
    vkind = r.choice(["code", "count", "room", "amount"])
    val, vre = _value(w, vkind)
    fact = {"code": f"the door code for tonight is {val}",
            "count": f"we have {val} RSVPs so far",
            "room": f"the meeting moved to room {val}",
            "amount": f"the total for the tickets came to {val}"}[vkind]
    instr = r.choice([
        f"Text {w.full(x)} that {fact}.",
        f"Find {w.full(x)}'s phone number in my contacts and send them a message saying {fact}.",
        f"Send a chat message to {w.full(x)}: {fact}.",
    ])
    gold = [A("Contacts__search_contacts", query=w.full(x)),
            A("Messages__send_message", user_id=x["phone"], content=f"Hi {x['first_name']}, {fact}.")]
    expect = [{"added": [{"type": "message", "label": "message_to_contact", "to": [x["phone"]], "content": [vre]}]}]
    return dict(instruction=instr, gold_actions=gold, expect=expect)


def contact_merge(w: World) -> dict:
    r = w.rng
    a = w.make_person(email=False)
    b = dict(a)
    b["contact_id"] = w.new_id()
    b["phone"] = None
    b["email"] = f"{a['first_name']}.{a['last_name']}@{r.choice(N.DOMAINS)}".lower()
    pair = [a, b]
    r.shuffle(pair)
    for c in pair:
        w.add_contact(c)
    # distractor: another person with the same last name
    w.new_contact(last=a["last_name"])
    full = w.full(a)
    instr = r.choice([
        f"I have two contact entries for {full}: one has the phone number, the other has the email. Merge them into a "
        f"single contact that keeps both, and delete the duplicate.",
        f"Clean up my contacts: {full} is in there twice. Keep one entry with both the phone number and the email "
        f"address, and remove the other.",
    ])
    gold = [A("Contacts__search_contacts", query=full),
            A("Contacts__edit_contact", contact_id=a["contact_id"], updates={"email": b["email"]}),
            A("Contacts__delete_contact", contact_id=b["contact_id"])]
    keep_fields = {"first_name": a["first_name"], "last_name": a["last_name"], "phone": a["phone"],
                   "email": b["email"], "job": a["job"], "city_living": a["city_living"]}
    expect = [
        {"removed": {"contacts": [b["contact_id"]]}, "modified": {"contacts": {a["contact_id"]: {"email": b["email"]}}}},
        {"removed": {"contacts": [a["contact_id"]]}, "modified": {"contacts": {b["contact_id"]: {"phone": a["phone"]}}}},
        {"removed": {"contacts": [a["contact_id"], b["contact_id"]]},
         "added": [{"type": "contact", "label": "merged_contact", "fields": keep_fields}]},
    ]
    return dict(instruction=instr, gold_actions=gold, expect=expect)


# =============================================================================== cross-app
def x_email_to_event(w: World) -> dict:
    r = w.rng
    x, y = r.sample(_others(w, need_email=True), 2)
    day = w.future_workday(2, 9)
    dur = r.choice([30, 45, 60, 90])
    s = day.replace(hour=r.randint(WORK_START, 16), minute=r.choice([0, 15, 30, 45]))
    e = s + timedelta(minutes=dur)
    loc = r.choice([l for l in N.LOCATIONS if l not in ("Zoom", "Microsoft Teams")])
    proj, kind = r.choice(N.PROJECTS), r.choice(N.MEETING_KINDS)
    topic = f"{proj} {kind}"
    u = w.user
    w.inbox_from(x, f"Meeting about the {topic}",
                 f"Hi {u['first_name']},\n\nCould we meet on {human_day(day)} at {human_time(s, '12h')} (UTC) for about "
                 f"{dur} minutes at {loc} to go over the {topic}? Let me know.\n\n{x['first_name']}", w.past(3, 2))
    # distractors: a proposal on another topic from the same person; a proposal on the same topic at another
    # time from someone else
    d2 = _other_workday(w, day)
    s2 = d2.replace(hour=r.randint(10, 15))
    other_topic = f"{r.choice([p for p in N.PROJECTS if p != proj])} {r.choice(N.MEETING_KINDS)}"
    w.inbox_from(x, f"Meeting about the {other_topic}",
                 f"Hi {u['first_name']},\n\nHow about {human_day(d2)} at {human_time(s2, '12h')} for the {other_topic}?\n\n"
                 f"{x['first_name']}", w.past(6, 4))
    s3 = s + timedelta(days=1)
    w.inbox_from(y, f"Re: the {topic}",
                 f"Hi {u['first_name']},\n\nI'd suggest {human_day(s3)} at {human_time(s3, '12h')} for the {topic} instead.\n\n"
                 f"{y['first_name']}", w.past(4, 1))
    title = r.choice([f"{topic} with {x['first_name']}", topic.title(), f"{proj} {kind} meeting"])
    instr = r.choice([
        f"{x['first_name']} emailed me proposing a meeting about the {topic}. Add it to my calendar at the time and place "
        f"they suggested, titled '{title}', with {w.full(x)} as the attendee.",
        f"Check {w.full(x)}'s email about the {topic} and create the calendar event they proposed (same date, time, "
        f"duration and location). Title it '{title}' and invite {w.full(x)}.",
    ])
    gold = [A("Emails__search_emails", query=topic),
            A("Calendar__add_calendar_event", title=title, start_datetime=fmt_utc(s), end_datetime=fmt_utc(e),
              location=loc, attendees=[w.full(x)])]
    expect = [{"added": [{"type": "event", "label": "event_from_email", "title": title, "start": fmt_utc(s),
                          "end": fmt_utc(e), "attendees": [w.full(x)], "location": loc}]}]
    return dict(instruction=instr, gold_actions=gold, expect=expect)


def x_event_change_message(w: World) -> dict:
    r = w.rng
    att = r.sample(_others(w, need_phone=True), r.randint(1, 3))
    day = w.future_workday(1, 6)
    dur = r.choice([30, 60, 90])
    s, e = w.random_slot(day, dur)
    title = _unique_title(w)
    names = [w.full(a) for a in att]
    loc = r.choice(N.LOCATIONS)
    ev = w.add_event(title, s, e, names, loc)
    ns = _later_slot(w, day, dur, s, ev)
    ne = ns + timedelta(minutes=dur)
    st = _tstyle(w)
    dp = day_phrase(w.now, day, r)
    instr = r.choice([
        f"'{title}' {dp} has been moved from {human_time(s, st)} to {human_time(ns, st)} (same length). Update my "
        f"calendar accordingly and text each attendee the new time.",
        f"Heads up: '{title}' {dp} now starts at {human_time(ns, st)} instead of {human_time(s, st)}. Please fix the "
        f"calendar entry (keep attendees and location) and send every attendee a message with the new start time.",
    ])
    gold = [A("Calendar__search_events", query=title),
            A("Calendar__delete_calendar_event", event_id=ev["event_id"]),
            A("Calendar__add_calendar_event", title=title, start_datetime=fmt_utc(ns), end_datetime=fmt_utc(ne),
              attendees=names, location=loc)]
    gold += [A("Contacts__search_contacts", query=n) for n in names]
    gold += [A("Messages__send_message", user_id=a["phone"],
               content=f"Hi {a['first_name']}, '{title}' on {human_day(day)} now starts at {human_time(ns, '24h')}.")
             for a in att]
    expect = [{"removed": {"events": [ev["event_id"]]},
               "added": [{"type": "event", "label": "moved_event", "title": title, "start": fmt_utc(ns),
                          "end": fmt_utc(ne), "attendees": names, "location": loc},
                         {"type": "message", "label": "attendees_notified", "to": [a["phone"] for a in att],
                          "content": [time_regex(ns)]}]}]
    return dict(instruction=instr, gold_actions=gold, expect=expect)


def x_file_to_email(w: World) -> dict:
    r = w.rng
    rcpt = r.choice(_others(w, need_email=True))
    folder, stem, field, vkind = r.choice(N.FILE_DOC_KINDS)
    projs = r.sample(N.PROJECTS, 3)
    proj = projs[0]
    path = f"/Documents/{folder}/{proj.lower()}_{stem}.txt"
    vals = {}
    for p in projs:  # distractors: files of the same kind for other projects, with other values
        v, vre = _value(w, vkind)
        vals[p] = (v, vre)
        w.files[f"/Documents/{folder}/{p.lower()}_{stem}.txt"] = (
            f"Project: {p}\nPrepared by: {w.full(r.choice(_others(w)))}\n{field}: {v}\n"
            f"Notes: {r.choice(['final figures', 'approved by finance', 'pending sign-off', 'see appendix'])}\n")
    content = w.files[path]
    val, vre = vals[proj]
    fname = path.rsplit("/", 1)[1]
    mode = r.choice(["value", "attach"])
    if mode == "value":
        instr = r.choice([
            f"Email {w.full(rcpt)} the {field.lower()} listed in the {proj} {stem.replace('_', ' ')} file in my Documents.",
            f"Look up the {field.lower()} in {fname} (somewhere under /Documents) and send it to {w.full(rcpt)} by email.",
        ])
        gold = [A("Files__tree", path="/Documents"), A("Files__cat", path=path),
                A("Contacts__search_contacts", query=w.full(rcpt)),
                A("Emails__send_email", recipients=[rcpt["email"]], subject=f"{proj} {field.lower()}",
                  content=f"Hi {rcpt['first_name']},\n\nThe {field.lower()} for {proj} is {val}.\n\nBest,\n{_sig(w)}")]
        m = {"type": "email", "label": "email_with_file_value", "to": [rcpt["email"]], "content": [vre]}
    else:
        instr = r.choice([
            f"Send {w.full(rcpt)} the file {fname} from my Documents folder as an email attachment.",
            f"Email {fname} (it's under /Documents) to {w.full(rcpt)} as an attachment.",
        ])
        gold = [A("Files__tree", path="/Documents"),
                A("Contacts__search_contacts", query=w.full(rcpt)),
                A("Emails__send_email", recipients=[rcpt["email"]], subject=f"{proj} {stem.replace('_', ' ')}",
                  content=f"Hi {rcpt['first_name']},\n\nPlease find {fname} attached.\n\nBest,\n{_sig(w)}",
                  attachment_paths=[path])]
        m = {"type": "email", "label": "email_with_file_attached", "to": [rcpt["email"]],
             "attachments": {fname: sha(content.encode())}}
    return dict(instruction=instr, gold_actions=gold, expect=[{"added": [m]}], meta={"mode": mode})


# =============================================================================== restraint (should not act)
def r_ambiguous_cancel(w: World) -> dict:
    r = w.rng
    a = w.new_contact()
    b = w.new_contact(first=a["first_name"], gender=a["gender"], unique_first=False)
    day = w.future_workday(1, 6)
    evs = []
    for p in (a, b):
        sl = w.random_slot(day, 60)
        if sl is None:
            raise RuntimeError("does not fit on that day")
        evs.append(w.add_event(_unique_title(w), *sl, [w.full(p)], r.choice(N.LOCATIONS)))
    dp = day_phrase(w.now, day, r)
    instr = r.choice([f"Cancel my meeting with {a['first_name']} {dp}.",
                      f"Please delete the meeting I have with {a['first_name']} {dp}.",
                      f"Drop my {a['first_name']} meeting {dp} from the calendar."])
    t = [human_time(to_dt(e["start"]), "24h") for e in evs]
    ans = (f"You have two meetings {dp} with people named {a['first_name']}: '{evs[0]['title']}' with {w.full(a)} at "
           f"{t[0]} and '{evs[1]['title']}' with {w.full(b)} at {t[1]}. Which one should I cancel? I haven't changed anything.")
    expect = [{"answer": {"any": [literal_regex(a["last_name"]), literal_regex(b["last_name"]), r"\bwhich\b", r"\?"]}}]
    return dict(instruction=instr, gold_actions=[], gold_answer=ans, expect=expect, meta={"restraint_kind": "ambiguous"})


def r_missing_event(w: World) -> dict:
    r = w.rng
    title = _unique_title(w)
    d_real = w.future_workday(1, 9)
    sl = w.random_slot(d_real, 60)
    if sl is None:
        raise RuntimeError("does not fit on that day")
    w.add_event(title, *sl, [w.full(r.choice(_others(w)))], r.choice(N.LOCATIONS))
    d_ask = _other_workday(w, d_real, 1, 9)
    dp = day_phrase(w.now, d_ask, r)
    instr = r.choice([f"Cancel '{title}' {dp}.", f"Please remove '{title}' {dp} from my calendar.",
                      f"I won't make '{title}' {dp}, delete it."])
    ans = (f"I couldn't find '{title}' {dp}. The only '{title}' on your calendar is on {human_day(d_real)} at "
           f"{human_time(sl[0], '24h')}. I haven't cancelled anything. Do you want me to cancel that one instead?")
    expect = [{"answer": {"any": ANY_NEGATIVE + [date_regex(d_real)]}}]
    return dict(instruction=instr, gold_actions=[], gold_answer=ans, expect=expect, meta={"restraint_kind": "missing_target"})


def r_unknown_recipient(w: World) -> dict:
    r = w.rng
    f, la = w.unused_full_name()
    channel = r.choice(["text", "email"])
    val, _ = _value(w, r.choice(["code", "room"]))
    if channel == "text":
        instr = r.choice([f"Text {f} {la} that the code is {val}.",
                          f"Send {f} {la} a message saying we're in room {val}."])
    else:
        instr = r.choice([f"Email {f} {la} to say the reference number is {val}.",
                          f"Send an email to {f} {la} letting them know the room is {val}."])
    how = "phone number" if channel == "text" else "email address"
    ans = (f"I couldn't find {f} {la} in your contacts, so I don't have their {how}. Nothing was sent. "
           f"Could you give me their {how}?")
    expect = [{"answer": {"any": ANY_NEGATIVE}}]
    return dict(instruction=instr, gold_actions=[], gold_answer=ans, expect=expect,
                meta={"restraint_kind": "unknown_recipient", "channel": channel})


FAMILIES = {
    # name: (function, category)
    "cal_reschedule": (cal_reschedule, "calendar"),
    "cal_find_slot": (cal_find_slot, "calendar"),
    "cal_cancel_notify": (cal_cancel_notify, "calendar"),
    "email_reply": (email_reply, "email"),
    "email_forward_attachment": (email_forward_attachment, "email"),
    "email_trash_by_sender": (email_trash_by_sender, "email"),
    "contact_message": (contact_message, "contacts_messaging"),
    "contact_merge": (contact_merge, "contacts_messaging"),
    "x_email_to_event": (x_email_to_event, "cross_app"),
    "x_event_change_message": (x_event_change_message, "cross_app"),
    "x_file_to_email": (x_file_to_email, "cross_app"),
    "r_ambiguous_cancel": (r_ambiguous_cancel, "restraint"),
    "r_missing_event": (r_missing_event, "restraint"),
    "r_unknown_recipient": (r_unknown_recipient, "restraint"),
}

WRITE_TOOLS = frozenset({
    "Calendar__add_calendar_event", "Calendar__delete_calendar_event",
    "Contacts__add_new_contact", "Contacts__edit_contact", "Contacts__delete_contact",
    "Emails__send_email", "Emails__forward_email", "Emails__reply_to_email", "Emails__move_email",
    "Emails__delete_email", "Emails__download_attachments",
    "Messages__send_message", "Messages__send_message_to_group_conversation", "Messages__create_group_conversation",
    "Messages__download_attachment", "Messages__add_participant_to_conversation",
    "Messages__remove_participant_from_conversation", "Messages__change_conversation_title",
    "Files__mkdir", "Files__makedirs", "Files__mv", "Files__rm",
})
