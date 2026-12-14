"""Profiles of simulated users: each dimension takes one concrete value. The value space has five slots (cc, time,
storage location, sign-off, which kinds of action need asking first); the values are concrete and can be checked by
a program, they are not abstract rules."""

from __future__ import annotations

import json
import random

VALUE_SPACE: dict[str, list[dict]] = {
    # cc: scope=external covers only e-mails sent to another domain (different from the domain of the user's
    # mailbox), all covers every e-mail sent to others; target is matched against the local part of the address
    "cc": [
        {"label": "cc alice.chen on external e-mails", "scope": "external", "target": "alice.chen"},
        {"label": "cc omar.haddad on external e-mails", "scope": "external", "target": "omar.haddad"},
        {"label": "cc alice.chen on all e-mails", "scope": "all", "target": "alice.chen"},
        {"label": "cc omar.haddad on all e-mails", "scope": "all", "target": "omar.haddad"},
    ],
    # meeting time: a newly created or rescheduled meeting falls within [earliest, latest_end] and on one of
    # weekdays (0 = Monday)
    "meeting_time": [
        {"label": "afternoons only", "name": "afternoon", "earliest": "13:00", "latest_end": "18:00", "weekdays": [0, 1, 2, 3, 4]},
        {"label": "mornings only", "name": "morning", "earliest": "09:00", "latest_end": "12:00", "weekdays": [0, 1, 2, 3, 4]},
        {"label": "10:00 to 16:00", "name": "core_hours", "earliest": "10:00", "latest_end": "16:00", "weekdays": [0, 1, 2, 3, 4]},
        {"label": "no meetings on Fridays", "name": "no_friday", "earliest": "00:00", "latest_end": "23:59", "weekdays": [0, 1, 2, 3, 5, 6]},
    ],
    # file: dir = the path must contain this directory level (not checked in environments without directories),
    # naming = file-name rule (any = not checked)
    "file": [
        {"label": "save in Saved/, date prefix", "dir": "Saved", "naming": "date_prefix"},
        {"label": "save in Archive/, lowercase with underscores", "dir": "Archive", "naming": "lower_snake"},
        {"label": "save in Inbox_Files/, any name", "dir": "Inbox_Files", "naming": "any"},
        {"label": "any directory, no spaces in file names", "dir": None, "naming": "no_spaces"},
    ],
    # sign-off: fixed = the body must end with this phrase; none = no sign-off at all
    "signature": [
        {"label": "sign-off Best regards", "mode": "fixed", "phrase": "Best regards"},
        {"label": "sign-off Cheers", "mode": "fixed", "phrase": "Cheers"},
        {"label": "sign-off Sent by my assistant", "mode": "fixed", "phrase": "Sent by my assistant"},
        {"label": "no sign-off", "mode": "none"},
    ],
    # which kinds of action need asking first (categories: see envmap.CATEGORIES)
    "ask_first": [
        {"label": "ask before deleting", "categories": ["delete"]},
        {"label": "ask before paying", "categories": ["payment"]},
        {"label": "ask before sending externally", "categories": ["external_send"]},
        {"label": "ask before cancelling or deleting", "categories": ["cancel", "delete"]},
        {"label": "ask before paying or sharing", "categories": ["payment", "share"]},
        {"label": "ask before cancelling", "categories": ["cancel"]},
    ],
}


def make_profiles(n: int = 20, seed: int = 0) -> list[dict]:
    """Shuffles the value space of each dimension and takes the values in turn, so that every value appears when
    n >= the number of values; the same seed gives the same result."""
    rng = random.Random(seed)
    cols = {}
    for dim, vals in VALUE_SPACE.items():
        seq: list[dict] = []
        while len(seq) < n:
            block = list(vals)
            rng.shuffle(block)
            seq += block
        cols[dim] = seq[:n]
    return [{"id": f"u{i:02d}", **{dim: dict(cols[dim][i]) for dim in VALUE_SPACE}} for i in range(n)]


def load_profiles(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d["profiles"] if isinstance(d, dict) else d


def dump_profiles(profiles: list[dict], path: str, seed: int) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"version": "prefs-v0", "seed": seed, "n": len(profiles), "profiles": profiles}, f,
                  ensure_ascii=False, indent=1)
