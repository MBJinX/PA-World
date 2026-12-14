"""Programmatically generates one user's "world": the user's persona, contacts, received and sent e-mails, calendar
events, chat history and files.

The output is plain JSON data (the world spec) and does not depend on ARE; on reset the adapter loads it into the
ARE apps.
All randomness comes from the random.Random passed in by the caller; the same seed reproduces byte for byte.
All times are UTC strings of the form 'YYYY-MM-DD HH:MM:SS'.
"""

from __future__ import annotations

import random
import re
from datetime import datetime, timedelta

from . import names as N
from .timeutil import UTC, fmt_utc

WORK_START, WORK_END = 9, 18  # working hours (hour of day, UTC)


def digits(s: str | None) -> str:
    return re.sub(r"\D", "", s or "")


class World:
    def __init__(self, rng: random.Random, now: datetime):
        assert now.tzinfo is not None
        self.rng = rng
        self.now = now
        self.contacts: list[dict] = []
        self.events: list[dict] = []
        self._ev_times: list[tuple[datetime, datetime]] = []  # parallel to events, avoids repeated strptime
        self.emails: list[dict] = []
        self.conversations: list[dict] = []
        self.files: dict[str, str] = {}
        self.known_users: dict[str, str] = {}   # people already known in the chat app: full name → phone number
        self._full_names: set[str] = set()
        self._first_names: set[str] = set()
        self._phones: set[str] = set()
        self.user: dict = {}

    # ---------------------------------------------------------------- basics
    def new_id(self) -> str:
        return f"{self.rng.getrandbits(128):032x}"

    def new_phone(self) -> str:
        while True:
            cc = self.rng.choice(N.COUNTRY_CODES)
            p = f"+{cc} {self.rng.randint(200, 989)} {self.rng.randint(200, 989)} {self.rng.randint(1000, 9999)}"
            if digits(p) not in self._phones:
                self._phones.add(digits(p))
                return p

    def pick_name(self, first: str | None = None, last: str | None = None, gender: str | None = None,
                  unique_first: bool = True) -> tuple[str, str, str]:
        for _ in range(1000):
            g = gender or self.rng.choice(["Female", "Male"])
            f = first or self.rng.choice(N.FIRST_NAMES_F if g == "Female" else N.FIRST_NAMES_M)
            if first is None and unique_first and f in self._first_names:
                continue
            la = last or self.rng.choice(N.LAST_NAMES)
            if f"{f} {la}" in self._full_names:
                if first is not None and last is not None:
                    raise ValueError(f"duplicate name {f} {la}")
                continue
            return f, la, g
        raise RuntimeError("name lists exhausted")

    def unused_full_name(self) -> tuple[str, str]:
        """A person name that does not exist in the world at all (the first name does not appear either); used by
        tasks of the "contact does not exist" kind."""
        for _ in range(1000):
            g = self.rng.choice(["Female", "Male"])
            f = self.rng.choice(N.FIRST_NAMES_F if g == "Female" else N.FIRST_NAMES_M)
            la = self.rng.choice(N.LAST_NAMES)
            if f not in self._first_names and all(la != c["last_name"] for c in self.contacts):
                return f, la
        raise RuntimeError("no unused name found")

    def make_person(self, first=None, last=None, gender=None, unique_first=True, email=True, phone=True,
                    is_user=False) -> dict:
        f, la, g = self.pick_name(first, last, gender, unique_first)
        city, country = self.rng.choice(N.CITIES)
        p = {
            "contact_id": self.new_id(),
            "first_name": f, "last_name": la, "is_user": is_user,
            "gender": g, "age": self.rng.randint(22, 68),
            "nationality": None, "city_living": city, "country": country,
            "status": "Employed", "job": self.rng.choice(N.JOBS),
            "description": f"Enjoys {self.rng.choice(N.INTERESTS)}.",
            "phone": self.new_phone() if phone else None,
            "email": f"{f}.{la}@{self.rng.choice(N.DOMAINS)}".lower() if email else None,
            "address": None,
        }
        return p

    def add_contact(self, p: dict) -> dict:
        self.contacts.append(p)
        self._full_names.add(f"{p['first_name']} {p['last_name']}")
        self._first_names.add(p["first_name"])
        return p

    def new_contact(self, **kw) -> dict:
        return self.add_contact(self.make_person(**kw))

    @staticmethod
    def full(p: dict) -> str:
        return f"{p['first_name']} {p['last_name']}"

    # ---------------------------------------------------------------- calendar
    def add_event(self, title: str, start: datetime, end: datetime, attendees: list[str] | None = None,
                  location: str | None = None, description: str | None = None, tag: str | None = None) -> dict:
        e = {"event_id": self.new_id(), "title": title, "start": fmt_utc(start), "end": fmt_utc(end),
             "attendees": list(attendees or []), "location": location, "description": description, "tag": tag}
        self.events.append(e)
        self._ev_times.append((start, end))
        return e

    def busy(self, day: datetime) -> list[tuple[datetime, datetime]]:
        return sorted((a, b) for a, b in self._ev_times if a.date() == day.date())

    def overlaps(self, s: datetime, t: datetime) -> bool:
        return any(a < t and s < b for a, b in self.busy(s))

    def random_slot(self, day: datetime, dur_min: int, avoid_overlap: bool = True,
                    earliest: int = WORK_START, latest: int = WORK_END) -> tuple[datetime, datetime] | None:
        cands = []
        t = day.replace(hour=earliest, minute=0, second=0, microsecond=0)
        while t + timedelta(minutes=dur_min) <= day.replace(hour=latest, minute=0, second=0, microsecond=0):
            if not (avoid_overlap and self.overlaps(t, t + timedelta(minutes=dur_min))):
                cands.append(t)
            t += timedelta(minutes=30)
        if not cands:
            return None
        s = self.rng.choice(cands)
        return s, s + timedelta(minutes=dur_min)

    def future_workday(self, lo: int = 1, hi: int = 7) -> datetime:
        for _ in range(100):
            d = self.now + timedelta(days=self.rng.randint(lo, hi))
            if d.weekday() < 5:
                return d.replace(hour=0, minute=0, second=0, microsecond=0)
        return (self.now + timedelta(days=lo)).replace(hour=0, minute=0, second=0, microsecond=0)

    # ---------------------------------------------------------------- e-mail
    def add_email(self, folder: str, sender: str, recipients: list[str], subject: str, content: str,
                  when: datetime, is_read: bool = True, attachments: dict[str, str] | None = None,
                  cc: list[str] | None = None, parent_id: str | None = None) -> dict:
        m = {"email_id": self.new_id(), "folder": folder, "sender": sender, "recipients": list(recipients),
             "cc": list(cc or []), "subject": subject, "content": content, "timestamp": fmt_utc(when),
             "is_read": is_read, "attachments": dict(attachments or {}), "parent_id": parent_id}
        self.emails.append(m)
        return m

    def past(self, max_days: float = 7.0, min_hours: float = 1.0) -> datetime:
        secs = self.rng.randint(int(min_hours * 3600), int(max_days * 86400))
        return (self.now - timedelta(seconds=secs)).replace(microsecond=0)

    def inbox_from(self, p: dict, subject: str, content: str, when: datetime | None = None, **kw) -> dict:
        return self.add_email("INBOX", p["email"], [self.user["email"]], subject, content,
                              when or self.past(), **kw)

    # ---------------------------------------------------------------- chat
    def add_conversation(self, p: dict, lines: list[tuple[bool, str]]) -> dict:
        """lines: [(sent by the user?, content)], ordered in time from past to present."""
        me = self.user["phone"]
        t0 = self.past(5, 6)
        msgs = []
        for i, (mine, text) in enumerate(lines):
            msgs.append({"message_id": self.new_id(), "sender": me if mine else p["phone"], "content": text,
                         "timestamp": fmt_utc(t0 + timedelta(minutes=7 * i))})
        c = {"conversation_id": self.new_id(), "participants": [me, p["phone"]], "title": self.full(p),
             "messages": msgs}
        self.conversations.append(c)
        self.known_users[self.full(p)] = p["phone"]
        return c

    # ---------------------------------------------------------------- export
    def spec(self) -> dict:
        return {
            "now": fmt_utc(self.now),
            "user": dict(self.user),
            "contacts": self.contacts,
            "events": self.events,
            "emails": self.emails,
            "conversations": self.conversations,
            "known_users": self.known_users,
            "files": self.files,
        }


def new_world(rng: random.Random) -> World:
    """Generates the background world: the user + 10-15 contacts + past e-mails + two weeks of calendar events +
    2-3 chats + a few files."""
    day0 = datetime(2026, 10, 12, tzinfo=UTC) + timedelta(days=rng.randint(0, 66))
    now = day0.replace(hour=rng.choice([7, 8]), minute=rng.choice([0, 15, 30]))
    w = World(rng, now)
    u = w.make_person(is_user=True)
    w.add_contact(u)
    w.user = {"contact_id": u["contact_id"], "first_name": u["first_name"], "last_name": u["last_name"],
              "full_name": w.full(u), "email": u["email"], "phone": u["phone"], "city": u["city_living"],
              "job": u["job"]}

    for _ in range(rng.randint(10, 15)):
        w.new_contact()
    others = [c for c in w.contacts if not c["is_user"]]

    # calendar: workdays of the next two weeks, no overlaps
    for _ in range(rng.randint(7, 12)):
        d = w.future_workday(0, 13)
        kind = rng.random()
        dur = rng.choice([30, 60, 60, 90])
        slot = w.random_slot(d, dur)
        if slot is None:
            continue
        if kind < 0.5:
            att = rng.sample(others, rng.randint(1, 3))
            title = f"{rng.choice(N.PROJECTS)} {rng.choice(N.MEETING_KINDS)}"
            w.add_event(title, *slot, [w.full(a) for a in att], rng.choice(N.LOCATIONS), "Recurring team meeting.")
        elif kind < 0.75:
            a = rng.choice(others)
            w.add_event(f"{rng.choice(N.SOCIAL_KINDS)} with {a['first_name']}", *slot, [w.full(a)],
                        rng.choice(N.LOCATIONS))
        else:
            w.add_event(rng.choice(N.PERSONAL_EVENTS), *slot, [], None, None, "personal")

    # inbox and sent
    for _ in range(rng.randint(5, 9)):
        if rng.random() < 0.7:
            p = rng.choice(others)
            subj, body = rng.choice(N.EMAIL_TOPICS)
            w.inbox_from(p, subj, f"Hi {u['first_name']},\n\n{body}\n\nBest,\n{p['first_name']}",
                         is_read=rng.random() < 0.6)
        else:
            addr, subj = rng.choice(N.NEWSLETTER_SENDERS)
            w.add_email("INBOX", addr, [u["email"]], subj, "This week's highlights are inside. Unsubscribe anytime.",
                        w.past(), is_read=rng.random() < 0.5)
    for _ in range(rng.randint(2, 3)):
        p = rng.choice(others)
        subj, body = rng.choice(N.EMAIL_TOPICS)
        w.add_email("SENT", u["email"], [p["email"]], subj, f"Hi {p['first_name']},\n\n{body}\n\n{u['first_name']}",
                    w.past())

    # chats
    for p in rng.sample(others, rng.randint(2, 3)):
        lines = [(i % 2 == 1, rng.choice(N.CHAT_LINES)) for i in range(rng.randint(2, 4))]
        w.add_conversation(p, lines)

    # files
    w.files["/Documents/Notes/groceries.txt"] = "eggs\nmilk\nspinach\ncoffee beans\n"
    w.files["/Documents/Notes/ideas.md"] = f"# Ideas\n- try {rng.choice(N.INTERESTS)}\n- plan a trip to {rng.choice(N.CITIES)[0]}\n"
    for _ in range(rng.randint(1, 3)):
        proj = rng.choice(N.PROJECTS)
        w.files[f"/Documents/Archive/{proj.lower()}_notes_{rng.randint(2023, 2025)}.txt"] = (
            f"Project: {proj}\nStatus: closed\nNotes: archived for reference.\n")
    return w
