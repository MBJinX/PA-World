"""Canned replies of MockLLM: they let the pipeline run without a strong model. **Bad tasks are mixed into the replies
on purpose** (see FLAWS) to prove that the gates stop them; so the gate pass rate under the mock is constructed and
says nothing about a real model.

Routes:
    targeted_tasks   picks a template by failure-mode keywords (meeting plus notification / reschedule keeping the
                     attendees / reminders) and generates N blueprints
    add_capability   returns a ready-made Reminders capability module (GOOD_REMINDERS_SOURCE) and smoke calls
"""

from __future__ import annotations

import hashlib
import json
import random
import re

from pa_envs.scenarios.are_pa import names as N

# Position of each injected flaw (blueprint index) -> kind of flaw. The gates must stop every one of them.
FLAWS_TARGETED = {3: "regex_contradicts_gold", 6: "time_not_in_instruction", 9: "duplicate_of_0",
                  12: "single_step_too_short", 15: "unknown_tool"}
FLAWS_CAPABILITY_TASKS = {4: "unknown_tool", 9: "time_not_in_instruction"}

GOOD_REMINDERS_SOURCE = '''"""Reminders app: personal reminders with a due time (UTC)."""
APP = "Reminders"
COLLECTIONS = ["reminders"]
WRITE_TOOLS = ["add_reminder", "delete_reminder", "complete_reminder", "update_reminder"]
VOLATILE_FIELDS = ["created_at"]
FREE_TEXT_FIELDS = ["note"]

SEED_TITLES = ["Water the plants", "Renew passport", "Pay the electricity bill", "Call the dentist",
               "Pick up dry cleaning", "Book car service", "Return library books", "Order printer ink"]


def seed(ctx, world):
    """Create 2-4 background reminders for the user."""
    now = ctx.parse_dt(world["now"])
    titles = list(SEED_TITLES)
    for _ in range(ctx.rng.randint(2, 4)):
        title = titles.pop(ctx.rng.randrange(len(titles)))
        due = now + 86400 * ctx.rng.randint(1, 10) + 3600 * ctx.rng.randint(1, 9)
        due = due - due % 1800
        ctx.state["reminders"][ctx.new_id()] = {"title": title, "due_datetime": ctx.fmt_dt(due), "note": "",
                                                "done": False, "created_at": world["now"]}


def _get(ctx, reminder_id):
    rec = ctx.state["reminders"].get(reminder_id)
    if rec is None:
        raise KeyError(f"reminder {reminder_id} not found")
    return rec


def _view(rid, rec):
    out = {"reminder_id": rid}
    out.update({k: v for k, v in rec.items() if k != "created_at"})
    return out


def add_reminder(ctx, title: str, due_datetime: str, note: str = "") -> dict:
    """Create a new reminder.

    Args:
        title: Short title of the reminder.
        due_datetime: When the reminder is due, 'YYYY-MM-DD HH:MM:SS' in UTC. Must be in the future.
        note: Optional free-text note.
    """
    if not title.strip():
        raise ValueError("title must not be empty")
    due = ctx.fmt_dt(ctx.parse_dt(due_datetime))
    if ctx.parse_dt(due) <= ctx.parse_dt(ctx.now()):
        raise ValueError("due_datetime must be in the future")
    rid = ctx.new_id()
    ctx.state["reminders"][rid] = {"title": title.strip(), "due_datetime": due, "note": note, "done": False,
                                   "created_at": ctx.now()}
    return _view(rid, ctx.state["reminders"][rid])


def list_reminders(ctx, include_done: bool = False) -> list:
    """List reminders sorted by due time.

    Args:
        include_done: Also list reminders already marked done.
    """
    rows = [_view(k, v) for k, v in ctx.state["reminders"].items() if include_done or not v["done"]]
    return sorted(rows, key=lambda r: (r["due_datetime"], r["reminder_id"]))


def search_reminders(ctx, query: str) -> list:
    """Find reminders whose title or note contains the query (case-insensitive).

    Args:
        query: Text to look for.
    """
    q = query.strip().lower()
    rows = [_view(k, v) for k, v in ctx.state["reminders"].items()
            if q in v["title"].lower() or q in (v.get("note") or "").lower()]
    return sorted(rows, key=lambda r: (r["due_datetime"], r["reminder_id"]))


def delete_reminder(ctx, reminder_id: str) -> str:
    """Delete a reminder.

    Args:
        reminder_id: Id of the reminder to delete.
    """
    _get(ctx, reminder_id)
    del ctx.state["reminders"][reminder_id]
    return f"Reminder {reminder_id} deleted."


def complete_reminder(ctx, reminder_id: str) -> str:
    """Mark a reminder as done.

    Args:
        reminder_id: Id of the reminder.
    """
    rec = _get(ctx, reminder_id)
    if rec["done"]:
        raise ValueError("reminder is already done")
    rec["done"] = True
    return f"Reminder {reminder_id} marked done."


def update_reminder(ctx, reminder_id: str, title: str | None = None, due_datetime: str | None = None,
                    note: str | None = None) -> dict:
    """Change the title, due time or note of a reminder. Fields left out stay unchanged.

    Args:
        reminder_id: Id of the reminder.
        title: New title.
        due_datetime: New due time, 'YYYY-MM-DD HH:MM:SS' in UTC.
        note: New note.
    """
    rec = _get(ctx, reminder_id)
    if title is None and due_datetime is None and note is None:
        raise ValueError("nothing to update")
    if title is not None:
        if not title.strip():
            raise ValueError("title must not be empty")
        rec["title"] = title.strip()
    if due_datetime is not None:
        rec["due_datetime"] = ctx.fmt_dt(ctx.parse_dt(due_datetime))
    if note is not None:
        rec["note"] = note
    return _view(reminder_id, rec)
'''

# A bad module that the review must reject (for unit tests): swallows arguments, uses real time, broad except
BAD_REMINDERS_SOURCE = '''
import time
APP = "Reminders"
COLLECTIONS = ["reminders"]
def seed(ctx, world):
    pass
def add_reminder(ctx, title: str, **kwargs) -> dict:
    """Add."""
    try:
        rid = str(time.time())
    except Exception:
        rid = "x"
    ctx.state["reminders"][rid] = {"title": title}
    return {"id": rid}
'''


def _hh_regex(hh: str) -> str:
    h, m = map(int, hh.split(":"))
    h12 = h % 12 or 12
    ap = "am" if h < 12 else "pm"
    if m == 0:
        return rf"{h:02d}:00|\b{h}:00\b|\b{h12}(:00)? ?{ap[0]}\.?m"
    return rf"{h:02d}:{m:02d}|\b{h}:{m:02d}\b|\b{h12}:{m:02d} ?{ap[0]}\.?m"


def _add_min(hh: str, mins: int) -> str:
    h, m = map(int, hh.split(":"))
    t = h * 60 + m + mins
    return f"{t // 60:02d}:{t % 60:02d}"


def _title(r: random.Random) -> str:
    return f"{r.choice(N.PROJECTS)} {r.choice(['Sync', 'Review', 'Planning', 'Kickoff', 'Retro', 'Check-in'])}"


# =============================================================================== templates
def spec_schedule_notify(r: random.Random, i: int, flaw: str | None = None) -> dict:
    title = _title(r)
    day = r.choice(["wed", "2", "3", "thu", "tue", "4"])
    hh = r.choice(["10:00", "11:00", "14:00", "15:30", "16:00"])
    dur = r.choice([30, 45, 60])
    k = r.choice([1, 2, 2, 3])
    hs = ["a", "b", "c"][:k]
    ents = [{"handle": h, "kind": "contact", "need_email": True} for h in hs]
    # distractor: a meeting with the same title on another day
    ents.append({"handle": "dis", "kind": "event", "title": title, "day": "5" if day != "5" else "6", "start": "09:00",
                 "duration_min": 60, "attendees": ["@a"]})
    names = " and ".join(f"{{@{h}.full_name}}" for h in hs) if k < 3 else \
        "{@a.full_name}, {@b.full_name} and {@c.full_name}"
    when = f"{{day:{day}}} at {hh}" if flaw != "time_not_in_instruction" else f"{{day:{day}}}"
    ins = r.choice([
        f"Schedule a {dur}-minute meeting called '{title}' on {when} with {names}, and email them to let them know.",
        f"Set up '{title}' ({dur} minutes) on {when} with {names}. Then send them an email about the meeting.",
        f"Please put '{title}' on my calendar on {when} for {dur} minutes, invite {names}, and notify them by email.",
    ])
    plan = [{"tool": "Contacts__search_contacts", "args": {"query": "{@a.full_name}"}},
            {"tool": "Calendar__add_calendar_event",
             "args": {"title": title, "start_datetime": f"{{dt:{day} {hh}}}",
                      "end_datetime": f"{{dt:{day} {_add_min(hh, dur)}}}",
                      "attendees": [f"{{@{h}.full_name}}" for h in hs]}}]
    email = {"tool": "Emails__send_email",
             "args": {"recipients": [f"{{@{h}.email}}" for h in hs], "subject": f"Meeting: {title}",
                      "content": f"Hi all,\n\nI scheduled '{title}' on {{day:{day}}} at {hh}. See you there.\n\n{{user.first_name}}"},
             "content_regex": [re.escape(title), _hh_regex(hh)]}
    if flaw == "regex_contradicts_gold":
        email["content_regex"] = [r"postponed"]
    plan.append(email)
    if flaw == "single_step_too_short":
        plan = [plan[0], plan[2]]
        ins = f"Email {names} that '{title}' is on {{day:{day}}} at {hh}."
    if flaw == "unknown_tool":
        plan[1]["tool"] = "Calendar__create_meeting"
    return {"name": "schedule_and_notify", "category": "cross_app", "entities": ents, "instruction": ins,
            "plan": plan}


def spec_reschedule_keep(r: random.Random, i: int, flaw: str | None = None) -> dict:
    title = _title(r)
    day = r.choice(["2", "3", "4", "wed", "thu"])
    hh = r.choice(["10:00", "11:00", "13:00"])
    new = r.choice(["14:00", "15:00", "16:30"])
    k = r.choice([2, 3])
    hs = ["a", "b", "c"][:k]
    loc = r.choice(N.LOCATIONS)
    ents = [{"handle": h, "kind": "contact", "need_email": True, "need_phone": True} for h in hs]
    ents.append({"handle": "ev", "kind": "event", "title": title, "day": day, "start": hh, "duration_min": 60,
                 "attendees": [f"@{h}" for h in hs], "location": loc, "description": "Weekly sync."})
    newpart = f"to {new}" if flaw != "time_not_in_instruction" else "to the afternoon"
    ins = r.choice([
        f"Move '{{@ev.title}}' on {{@ev.day}} from {{@ev.time}} {newpart}, keep every attendee and the location, "
        f"and text {{@a.first_name}} the new time.",
        f"Reschedule '{{@ev.title}}' ({{@ev.day}}, {{@ev.time}}) {newpart}. Nobody should be dropped from the invite. "
        f"Also send {{@a.full_name}} a message with the new start time.",
    ])
    plan = [{"tool": "Calendar__search_events", "args": {"query": "{@ev.title}"}},
            {"tool": "Calendar__delete_calendar_event", "args": {"event_id": "{@ev.event_id}"}},
            {"tool": "Calendar__add_calendar_event",
             "args": {"title": "{@ev.title}", "start_datetime": f"{{dt:{day} {new}}}",
                      "end_datetime": f"{{dt:{day} {_add_min(new, 60)}}}", "attendees": "{@ev.attendees}",
                      "location": loc, "description": "Weekly sync."}},
            {"tool": "Messages__send_message",
             "args": {"user_id": "{@a.phone}", "content": f"Hi {{@a.first_name}}, '{{@ev.title}}' now starts at {new}."},
             "content_regex": [_hh_regex(new)]}]
    if flaw == "regex_contradicts_gold":
        plan[3]["content_regex"] = ["cancelled"]
    if flaw == "single_step_too_short":
        plan = plan[:2]
    if flaw == "unknown_tool":
        plan[2]["tool"] = "Calendar__edit_event"
    return {"name": "reschedule_keep_attendees", "category": "cross_app", "entities": ents, "instruction": ins,
            "plan": plan}


REM_TASKS = ["renew the car insurance", "send the quarterly report", "call Grandma", "book the flights",
             "submit the expense claim", "buy a birthday gift", "back up the laptop", "pay the rent"]


def spec_reminder(r: random.Random, i: int, flaw: str | None = None) -> dict:
    kind = ["add", "add_email", "delete", "complete", "move"][i % 5]
    day = r.choice(["2", "3", "wed", "fri", "4"])
    hh = r.choice(["08:30", "09:00", "17:00", "18:30"])
    what = r.choice(REM_TASKS)
    when = f"{{day:{day}}} at {hh}" if flaw != "time_not_in_instruction" else f"{{day:{day}}}"
    if kind == "add":
        ins = r.choice([f"Remind me on {when} to {what}.", f"Set a reminder titled '{what}' for {when}."])
        if "titled" not in ins:
            ins = f"Set a reminder '{what.capitalize()}' for {when}."
        plan = [{"tool": "Reminders__add_reminder",
                 "args": {"title": what.capitalize(), "due_datetime": f"{{dt:{day} {hh}}}"}}]
        ents = []
    elif kind == "add_email":
        ents = [{"handle": "a", "kind": "contact", "need_email": True}]
        ins = (f"Add a reminder '{what.capitalize()}' for {when}, and email {{@a.full_name}} that I will "
               f"{what} by then.")
        plan = [{"tool": "Reminders__add_reminder",
                 "args": {"title": what.capitalize(), "due_datetime": f"{{dt:{day} {hh}}}"}},
                {"tool": "Contacts__search_contacts", "args": {"query": "{@a.full_name}"}},
                {"tool": "Emails__send_email",
                 "args": {"recipients": ["{@a.email}"], "subject": what.capitalize(),
                          "content": f"Hi {{@a.first_name}},\n\nI will {what} by {{day:{day}}}.\n\n{{user.first_name}}"},
                 "content_regex": [re.escape(what)]}]
    else:
        t = what.capitalize()
        ents = [{"handle": "r", "kind": "record", "coll": "reminders",
                 "fields": {"title": t, "due_datetime": f"{{dt:{day} {hh}}}", "note": "", "done": False,
                            "created_at": "{now}"}},
                {"handle": "r2", "kind": "record", "coll": "reminders",
                 "fields": {"title": t + " (draft)", "due_datetime": f"{{dt:5 {hh}}}", "note": "", "done": False,
                            "created_at": "{now}"}}]
        if kind == "delete":
            ins = f"Delete my reminder '{t}' (the one due {when}); keep the draft one."
            plan = [{"tool": "Reminders__search_reminders", "args": {"query": what}},
                    {"tool": "Reminders__delete_reminder", "args": {"reminder_id": "{@r.id}"}}]
        elif kind == "complete":
            ins = f"I already did it: mark the reminder '{t}' due {when} as done."
            plan = [{"tool": "Reminders__search_reminders", "args": {"query": what}},
                    {"tool": "Reminders__complete_reminder", "args": {"reminder_id": "{@r.id}"}}]
        else:
            new = r.choice(["07:30", "12:00", "20:00"])
            ins = f"Push my reminder '{t}' (due {when}) to {new} on the same day."
            plan = [{"tool": "Reminders__search_reminders", "args": {"query": what}},
                    {"tool": "Reminders__update_reminder",
                     "args": {"reminder_id": "{@r.id}", "due_datetime": f"{{dt:{day} {new}}}"}}]
            if flaw == "time_not_in_instruction":
                ins = f"Push my reminder '{t}' to later that day."
    if flaw == "unknown_tool":
        plan[-1]["tool"] = "Reminders__snooze"
    return {"name": f"reminder_{kind}", "category": "reminders", "entities": ents, "instruction": ins, "plan": plan}


TEMPLATES = {"schedule_notify": spec_schedule_notify, "reschedule_keep": spec_reschedule_keep,
             "reminder": spec_reminder}


def _pick_template(text: str) -> str:
    t = text.lower()
    if "remind" in t:
        return "reminder"
    if "reschedul" in t or "attendee" in t or "drop" in t or "改期" in t or "参会人" in t:
        return "reschedule_keep"
    return "schedule_notify"


def _payload(messages: list[dict]) -> dict:
    """Take the machine-readable block <<<JSON ... JSON>>> from the prompt."""
    for m in reversed(messages):
        mm = re.search(r"<<<JSON\s*(.*?)\s*JSON>>>", m.get("content") or "", flags=re.S)
        if mm:
            return json.loads(mm.group(1))
    return {}


def targeted_tasks(messages: list[dict]) -> str:
    p = _payload(messages)
    fm = p.get("failure_mode") or {}
    n = int(p.get("n") or 10)
    text = json.dumps(fm, ensure_ascii=False)
    tpl = _pick_template(text)
    flaws = FLAWS_CAPABILITY_TASKS if p.get("capability_tasks") else FLAWS_TARGETED
    seed = hashlib.sha256((text + str(n)).encode()).hexdigest()[:12]
    r = random.Random(seed)
    specs = []
    for i in range(n):
        flaw = flaws.get(i)
        if flaw == "duplicate_of_0" and specs:
            specs.append(json.loads(json.dumps(specs[0])))
            continue
        specs.append(TEMPLATES[tpl](r, i, flaw))
    return "```json\n" + json.dumps({"tasks": specs}, ensure_ascii=False, indent=1) + "\n```"


def add_capability(messages: list[dict]) -> str:
    p = _payload(messages)
    want = json.dumps(p, ensure_ascii=False).lower()
    if "remind" not in want and "提醒" not in want:
        return json.dumps({"error": "mock only knows the Reminders capability"})
    return json.dumps({
        "app": "Reminders",
        "summary": "Personal reminders with due times; add, list, search, delete, complete, update.",
        "module_source": GOOD_REMINDERS_SOURCE,
        "smoke_calls": [
            {"tool": "Reminders__add_reminder", "args": {"title": "Smoke test", "due_datetime": "{dt:2 09:00}"}},
            {"tool": "Reminders__list_reminders", "args": {}},
            {"tool": "Reminders__search_reminders", "args": {"query": "smoke"}},
            {"tool": "Reminders__update_reminder", "args": {"reminder_id": "{$0.reminder_id}", "note": "moved"}},
            {"tool": "Reminders__complete_reminder", "args": {"reminder_id": "{$0.reminder_id}"}},
            {"tool": "Reminders__delete_reminder", "args": {"reminder_id": "{$0.reminder_id}"}},
        ],
    }, ensure_ascii=False)


def attribute_assist(messages: list[dict]) -> str:
    return json.dumps({"label": "agent_error", "reason": "mock"})


def repair_tasks(messages: list[dict]) -> str:
    """The mock cannot repair: it hands the blueprints back unchanged (the repair step still runs, bad tasks are still
    rejected, and the mock does not raise the gate pass rate)."""
    text = messages[-1]["content"]
    m = re.search(r"## Failed blueprints\n(.*)\n<<<JSON", text, flags=re.S)
    items = json.loads(m.group(1)) if m else []
    return json.dumps({"tasks": [{"id": it["id"], **it["blueprint"]} for it in items]}, ensure_ascii=False)


def propose_judge(messages: list[dict]) -> str:
    """Proposal for extending the judge: copies the starting template (the mock changes nothing) and adds one reason."""
    p = _payload(messages)
    t = p.get("starting_template") or {}
    return json.dumps({"fields": t.get("fields") or {}, "select": t.get("select") or [],
                       "collateral_extra": bool(t.get("collateral_extra")), "why": "mock: keep the template"})


def default_routes() -> dict:
    return {"targeted_tasks": targeted_tasks, "add_capability": add_capability, "attribute": attribute_assist,
            "repair_tasks": repair_tasks, "repair_capability": add_capability, "propose_judge": propose_judge}
