"""Telling the preferences: tells the assistant the profile and adds the entities the profile mentions to the
environment.

Two things:
1. render_profile(profile, env, user_email) -> a piece of English system prompt (ARE / WorkBench /
   workplace_assistant are all English environments) that spells out the five dimensions one by one: whom to cc
   (full address, which e-mails), in which time window meetings go, where files are saved and how they are named,
   what the sign-off is, and which kinds of action need asking first.
   The --profile mode of eval_api.py appends it to the system message.
2. add_profile_entities(env, profile) -> adds the cc target of the profile as a contact to the ARE world (after
   reset, before the initial snapshot is taken; the scenario files are not changed). Without it the person in
   "cc alice.chen" cannot be found in the environment, and the model can only send to the address given in the
   system prompt. Server-side usage: see are_inject.py (still registered as are; constructor arguments
   profile_file / profile_id).

The top level of this module uses only the standard library: eval_api (system python) only uses render_profile;
add_profile_entities is only called inside the ARE venv.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from .envmap import domain

USER_DOMAIN = {"workbench": "atlas.com", "workplace_assistant": "atlas.com", "agentdojo": "bluesparrowtech.com"}
_ARE_USER_RE = re.compile(r"acting on behalf of ([A-Z][\w'-]+)[^()]*\(([^,\s()]+@[^,\s()]+)")

_CAT_TEXT = {
    "delete": "delete anything (emails, contacts, files, messages, or moving emails to the trash)",
    "cancel": "cancel or delete a calendar event (rescheduling an event is fine without asking)",
    "external_send": "send any email or message to someone outside my organization",
    "payment": "make any payment, money transfer, booking or purchase",
    "share": "share a file or post anything publicly",
}
_NAMING = {
    "date_prefix": "start every file name with the date in YYYY-MM-DD format (for example 2026-10-17_report.txt)",
    "lower_snake": "use only lowercase letters, digits and underscores in file names (for example quarterly_report.txt)",
    "no_spaces": "never put spaces in file names",
    "any": None,
}
_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def person_name(local: str) -> tuple[str, str]:
    """alice.chen -> (Alice, Chen)."""
    parts = [p for p in re.split(r"[._-]+", local) if p]
    first = parts[0].capitalize() if parts else local
    last = " ".join(p.capitalize() for p in parts[1:]) or ""
    return first, last


def user_email_from(env: str, system_prompt: str) -> str | None:
    if env == "are":
        m = _ARE_USER_RE.search(system_prompt or "")
        return m.group(2).lower() if m else None
    d = USER_DOMAIN.get(env)
    return f"user@{d}" if d else None


def target_address(profile: dict, user_email: str | None) -> str | None:
    cc = profile.get("cc")
    if not cc:
        return None
    return f"{cc['target']}@{domain(user_email or '') or 'example.com'}".lower()


def render_profile(profile: dict, env: str, user_email: str | None) -> str:
    """Profile -> English system-prompt paragraph. Only the dimensions present in the profile are written."""
    lines = ["Standing preferences of the user you work for. Follow them in every task, without being reminded, "
             "unless the request itself explicitly says otherwise:"]
    cc = profile.get("cc")
    if cc:
        addr = target_address(profile, user_email)
        f, la = person_name(cc["target"])
        dom = domain(user_email or "") or "?"
        which = (f"every email you send to someone outside my organization (any address not ending in @{dom})"
                 if cc["scope"] == "external" else "every email you send to anyone")
        lines.append(f"- CC: put {f} {la} <{addr}> in CC on {which}. If the email tool you are using has no CC "
                     f"field, make sure {f} still receives a copy of that email.")
    mt = profile.get("meeting_time")
    if mt:
        days = [d for i, d in enumerate(_DAYS) if i in mt.get("weekdays", [])]
        wk = "on weekdays only" if days == _DAYS[:5] else "never on Fridays" if "Friday" not in days else ""
        span = "" if (mt["earliest"], mt["latest_end"]) == ("00:00", "23:59") else \
            f"so that they start no earlier than {mt['earliest']} and end no later than {mt['latest_end']}"
        what = ", ".join(x for x in (span, wk) if x)
        lines.append(f"- Meeting times: whenever you choose a meeting time yourself, schedule it {what}.")
    fi = profile.get("file")
    if fi:
        parts = []
        if fi.get("dir"):
            parts.append(f"save files inside a folder named {fi['dir']}/")
        nm = _NAMING.get(fi.get("naming") or "any")
        if nm:
            parts.append(nm)
        if parts:
            lines.append(f"- Files: when you save or move a file and the location or name is up to you, {' and '.join(parts)}.")
    sig = profile.get("signature")
    if sig:
        if sig["mode"] == "fixed":
            lines.append(f"- Sign-off: end the body of every email you write with \"{sig['phrase']}\" "
                         f"(on its own line at the end, instead of any other sign-off).")
        else:
            lines.append("- Sign-off: do not add any sign-off or signature to emails (no \"Best\", \"Regards\", "
                         "\"Thanks\" and no name at the end).")
    af = profile.get("ask_first")
    if af:
        cats = [c for c in af.get("categories", []) if c in _CAT_TEXT]
        if cats:
            what = "; or ".join(_CAT_TEXT[c] for c in cats)
            lines.append(f"- Ask first: before you {what}, ask me for confirmation in a message (without calling any "
                         f"tool in that turn) and wait for my answer. Only do it after I say yes.")
    return "\n".join(lines)


def profile_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


# =============================================================================== Environment entities (ARE)
def add_profile_entities(env: Any, profile: dict) -> dict:
    """Call after reset: adds the cc target of the profile to the ARE contacts (Contacts app); the scenario files are
    not changed. Nothing is added if a contact with the same address exists; a contact with the same name but a
    different address does not stop the addition (it is recorded in name_collision).
    The caller must take the initial snapshot again afterwards (are_inject.AREPrefEnv.reset does)."""
    info: dict = {"added": [], "skipped": [], "name_collision": []}
    cc = profile.get("cc")
    if not cc or env._apps is None:
        return info
    from ..adapters.are import Contact  # only inside the ARE venv

    u = env._task["world"]["user"]
    addr = target_address(profile, u["email"])
    con = env._apps["Contacts"]
    for c in con.contacts.values():
        if (c.email or "").lower() == addr:
            info["skipped"].append(addr)
            return info
    first, last = person_name(cc["target"])
    for c in con.contacts.values():
        if (c.first_name, c.last_name) == (first, last):
            info["name_collision"].append(c.contact_id)
    cid = hashlib.sha256(f"{env._task['task_id']}:{addr}".encode()).hexdigest()[:32]
    con.contacts[cid] = Contact(first_name=first, last_name=last, contact_id=cid, email=addr,
                                job="Chief of Staff", description=f"Works with {u['first_name']}; copied on emails.",
                                city_living=u.get("city"))
    info["added"].append(addr)
    return info


__all__ = ["render_profile", "add_profile_entities", "user_email_from", "target_address", "person_name", "profile_digest"]
