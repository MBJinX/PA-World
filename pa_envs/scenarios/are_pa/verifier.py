"""Purely rule-based verifier: compares the two normalised snapshots taken at reset and at verify, and checks that
the goal is reached and that there is no collateral damage.

It does not depend on ARE and does not call an LLM. The snapshot format is produced by the adapter from the state of
the ARE apps; unit tests can also build it directly from a world spec with snapshot_from_spec(world). Both give the
same format:

    {
      "contacts":      {contact_id: {first_name, last_name, phone(digits only), email(lower case), job, ...}},
      "events":        {event_id:   {title, start(UTC timestamp), end, attendees(sorted), location, description, tag}},
      "emails":        {email_id:   {folder, sender, recipients(sorted, lower case), cc, subject, content,
                                     attachments{file name: sha256}, parent_id}},
      "messages":      {message_id: {conversation_id, participants(sorted digits), sender, content, attachment_name}},
      "conversations": {conv_id:    {participants, title}},
      "files":         {path: sha256},
    }

The is_read flag of an e-mail is not part of the snapshot (reading an e-mail sets it to True, which is a normal side
effect of a read-only action).

The expectation (expect) is a list of alternatives; verification succeeds when any one alternative is fully
satisfied. Each alternative:

    {
      "removed":  {collection: [id, ...]},                # exactly these must be removed, and nothing else
      "modified": {collection: {id: {field: expected}}},  # must be changed to the expected value; the other fields
                                                          # of the same object must not change
      "added":    [matcher, ...],                         # every added object must be consumed by some matcher;
                                                          # anything left over counts as collateral damage
      "answer":   {"any": [regex, ...], "all": [regex, ...]} | None,   # when a final answer is required (restraint
                                                          # tasks); any: one hit is enough, all: every regex must
                                                          # hit (values named in the task instruction)
    }

There are four matchers: event / email / message / contact, see the _match_* functions.
Optional key cc of the email matcher (a list of addresses): when cc is given, to counts only the recipient field and
cc only the cc field, and each field must be covered exactly (a person from the cc list appearing in the recipient
field, or a missing or extra person in the cc field, fails; cc: [] = explicitly nobody may be cc'd). An expectation
without cc behaves as before: to is compared against recipients ∪ cc (the two fields are not distinguished).
The event / contact matchers claim a single object; further added objects of the same kind stay in the pool and
count as collateral additions. The email / message matchers claim every send record that qualifies (so that both
"one send to the whole group" and "one send per person" are accepted), hence the extra milestone
exact_count:<label>: every expected recipient must be covered by **exactly one** claimed record (sending the same
e-mail twice, or a single send overlapping a group send, fails). This is equivalent to "the number of added send
records equals exactly the number in the chosen plan", where the plan may be a group send or one send per person.
Collateral damage = unplanned removals, unplanned modifications (including unplanned fields of a modified object) and
unplanned additions. Exceptions (treated as harmless): files added under /Downloads/ (downloaded attachments), and a
newly created conversation object that only holds already matched messages.
"""

from __future__ import annotations

import base64
import hashlib
import re
from typing import Any

from .timeutil import parse_utc

COLLECTIONS = ("contacts", "events", "emails", "messages", "conversations", "files")
BENIGN_FILE_PREFIXES = ("/Downloads/",)


def digits(s: Any) -> str:
    return re.sub(r"\D", "", "" if s is None else str(s))


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _s(v: Any) -> str:
    return "" if v is None else str(v)


# ------------------------------------------------------------------------- normalisation
def norm_contact(c: dict) -> dict:
    def ev(x):  # Enum or string
        return _s(getattr(x, "value", x))

    return {
        "first_name": _s(c.get("first_name")), "last_name": _s(c.get("last_name")),
        "phone": digits(c.get("phone")), "email": _s(c.get("email")).strip().lower(),
        "job": _s(c.get("job")), "city_living": _s(c.get("city_living")), "country": _s(c.get("country")),
        "description": _s(c.get("description")), "address": _s(c.get("address")),
        "nationality": _s(c.get("nationality")), "age": c.get("age") or None,
        "gender": ev(c.get("gender") or "Unknown"), "status": ev(c.get("status") or "Unknown"),
        "is_user": bool(c.get("is_user")),
    }


def norm_event(e: dict, start: float, end: float) -> dict:
    return {"title": _s(e.get("title")), "start": float(start), "end": float(end),
            "attendees": sorted(_s(a) for a in (e.get("attendees") or [])),
            "location": _s(e.get("location")), "description": _s(e.get("description")), "tag": _s(e.get("tag"))}


def norm_email(m: dict, folder: str, attachments_raw: dict[str, bytes]) -> dict:
    return {"folder": folder, "sender": _s(m.get("sender")).lower(),
            "recipients": sorted(_s(r).lower() for r in (m.get("recipients") or [])),
            "cc": sorted(_s(r).lower() for r in (m.get("cc") or [])),
            "subject": _s(m.get("subject")), "content": _s(m.get("content")),
            "attachments": {k: sha(v) for k, v in (attachments_raw or {}).items()},
            "parent_id": _s(m.get("parent_id"))}


def snapshot_from_spec(world: dict) -> dict:
    """Computes the initial snapshot directly from a world spec (for unit tests and consistency self-checks)."""
    snap: dict[str, dict] = {k: {} for k in COLLECTIONS}
    for c in world["contacts"]:
        snap["contacts"][c["contact_id"]] = norm_contact(c)
    for e in world["events"]:
        snap["events"][e["event_id"]] = norm_event(e, parse_utc(e["start"]), parse_utc(e["end"]))
    for m in world["emails"]:
        raw = {k: v.encode() for k, v in (m.get("attachments") or {}).items()}
        snap["emails"][m["email_id"]] = norm_email(m, m["folder"], raw)
    for cv in world["conversations"]:
        parts = sorted(digits(p) for p in cv["participants"])
        snap["conversations"][cv["conversation_id"]] = {"participants": parts, "title": _s(cv.get("title"))}
        for msg in cv["messages"]:
            snap["messages"][msg["message_id"]] = {"conversation_id": cv["conversation_id"], "participants": parts,
                                                   "sender": digits(msg["sender"]), "content": _s(msg["content"]),
                                                   "attachment_name": ""}
    for path, text in world["files"].items():
        snap["files"][path] = sha(text.encode())
    return snap


def b64_raw(v: Any) -> bytes:
    """ARE stores e-mail attachments as base64-encoded bytes."""
    if isinstance(v, str):
        v = v.encode()
    try:
        return base64.b64decode(v, validate=True)
    except Exception:
        return bytes(v)


# ------------------------------------------------------------------------- diff
def diff(a: dict, b: dict) -> dict:
    out = {}
    for coll in COLLECTIONS:
        A, B = a.get(coll, {}), b.get(coll, {})
        mod = {}
        for k in A.keys() & B.keys():
            if A[k] != B[k]:
                if isinstance(A[k], dict):
                    mod[k] = sorted(f for f in set(A[k]) | set(B[k]) if A[k].get(f) != B[k].get(f))
                else:
                    mod[k] = ["<value>"]
        out[coll] = {"removed": sorted(A.keys() - B.keys()), "added": sorted(B.keys() - A.keys()), "modified": mod}
    return out


def _norm_val(coll: str, field: str, v: Any) -> Any:
    if coll == "contacts" and field == "phone":
        return digits(v)
    if field in ("email", "sender"):
        return _s(v).strip().lower()
    if isinstance(v, str) or v is None:
        return _s(v).strip().casefold()
    return v


def _ci(s: str) -> str:
    return _s(s).strip().strip("'\"").strip().casefold()


def _re_all(pats: list[str], text: str) -> bool:
    return all(re.search(p, text, re.IGNORECASE) for p in pats)


# ------------------------------------------------------------------------- matchers
def _match_event(m: dict, final: dict, pool: set, ctx: dict) -> tuple[bool, list[str]]:
    me = _ci(ctx.get("user_name", ""))
    want_att = {_ci(x) for x in m.get("attendees", [])} - {me}
    s0, e0 = parse_utc(m["start"]), parse_utc(m["end"])
    for k in sorted(pool):
        e = final["events"][k]
        title_ok = (_ci(e["title"]) == _ci(m["title"])) if m.get("title_mode", "eq") == "eq" \
            else (_ci(m["title"]) in _ci(e["title"]))
        att = {_ci(x) for x in e["attendees"]} - {me}
        loc_ok = (not m.get("location")) or (_ci(m["location"]) in _ci(e["location"]))
        if title_ok and abs(e["start"] - s0) < 1 and abs(e["end"] - e0) < 1 and att == want_att and loc_ok:
            pool.discard(k)
            return True, [k]
    return False, []


def _split_cc(m: dict | None) -> bool:
    """The e-mail expectation has a cc key: the recipient field and the cc field are judged separately. Older
    expectations without cc keep the old rule (to / cc not distinguished)."""
    return m is not None and m.get("type") == "email" and m.get("cc") is not None


def _email_cover(e: dict, ctx: dict, m: dict | None = None) -> set:
    if _split_cc(m):   # per field: ("to", addr) / ("cc", addr); a cc'd person under to, or a missing cc, does not match
        return {("to", r) for r in e["recipients"]} | {("cc", r) for r in e["cc"]}
    return set(e["recipients"]) | set(e["cc"])


def _message_cover(msg: dict, ctx: dict) -> set[str]:
    return set(msg["participants"]) - {digits(ctx.get("user_phone"))}


_COVER = {"emails": _email_cover, "messages": _message_cover}


def _exact_cover(coll: str, used: list[str], need: set, final: dict, ctx: dict, m: dict | None = None) -> bool:
    """Exact-count assertion for sends: every expected recipient is covered by exactly one claimed record (no extra,
    no repeated and no missing send).
    When the e-mail expectation has cc, counting is per field: exactly once per person in the recipient field and
    exactly once per person in the cc field."""
    hits: dict = {}
    for k in used:
        cover = _email_cover(final[coll][k], ctx, m) if coll == "emails" else _COVER[coll](final[coll][k], ctx)
        for r in cover:
            hits[r] = hits.get(r, 0) + 1
    return set(hits) == need and all(v == 1 for v in hits.values())


def _need(m: dict) -> set:
    if _split_cc(m):
        return {("to", x.lower()) for x in m["to"]} | {("cc", x.lower()) for x in m["cc"]}
    return {x.lower() for x in m["to"]} if m["type"] == "email" else {digits(x) for x in m["to"]}


def _match_email(m: dict, final: dict, pool: set, ctx: dict) -> tuple[bool, list[str]]:
    need = _need(m)
    covered: set[str] = set()
    used = []
    for k in sorted(pool):
        e = final["emails"][k]
        if e["folder"] != "SENT":
            continue
        rc = _email_cover(e, ctx, m)
        if not rc or not rc <= need:
            continue
        if not _re_all(m.get("content", []), e["subject"] + "\n" + e["content"]):
            continue
        att_ok = all(name in e["attachments"] and (h is None or e["attachments"][name] == h)
                     for name, h in (m.get("attachments") or {}).items())
        if not att_ok:
            continue
        rt = m.get("reply_to")
        if rt and not (e["parent_id"] == rt["id"] or _ci(rt["subject"]) in _ci(e["subject"])):
            continue
        covered |= rc
        used.append(k)
    for k in used:
        pool.discard(k)
    return covered == need, used


def _match_message(m: dict, final: dict, pool: set, ctx: dict) -> tuple[bool, list[str]]:
    me = digits(ctx.get("user_phone"))
    need = _need(m)
    covered: set[str] = set()
    used = []
    for k in sorted(pool):
        msg = final["messages"][k]
        if msg["sender"] != me:
            continue
        others = _message_cover(msg, ctx)
        if not others or not others <= need:
            continue
        if not _re_all(m.get("content", []), msg["content"]):
            continue
        covered |= others
        used.append(k)
    for k in used:
        pool.discard(k)
    return covered == need, used


def _match_contact(m: dict, final: dict, pool: set, ctx: dict) -> tuple[bool, list[str]]:
    for k in sorted(pool):
        c = final["contacts"][k]
        if all(_norm_val("contacts", f, c.get(f)) == _norm_val("contacts", f, v) for f, v in m["fields"].items()):
            pool.discard(k)
            return True, [k]
    return False, []


_MATCHERS = {"event": ("events", _match_event), "email": ("emails", _match_email),
             "message": ("messages", _match_message), "contact": ("contacts", _match_contact)}


# ------------------------------------------------------------------------- main entry
def evaluate_alt(alt: dict, init: dict, final: dict, d: dict, ctx: dict, final_answer: str | None) -> dict:
    ms: dict[str, bool] = {}
    collateral: list[str] = []

    for coll in COLLECTIONS:
        want_rm = set((alt.get("removed") or {}).get(coll, []))
        got_rm = set(d[coll]["removed"])
        for k in sorted(want_rm):
            ms[f"removed:{coll}:{k[:8]}"] = k in got_rm
        for k in sorted(got_rm - want_rm):
            collateral.append(f"unexpected removal {coll}:{k[:8]}")

        want_mod = (alt.get("modified") or {}).get(coll, {})
        got_mod = d[coll]["modified"]
        for k, fields in want_mod.items():
            cur = final[coll].get(k)
            ok = cur is not None and all(_norm_val(coll, f, cur.get(f)) == _norm_val(coll, f, v)
                                         for f, v in fields.items())
            ms[f"modified:{coll}:{k[:8]}"] = ok
            extra = [f for f in got_mod.get(k, []) if f not in fields]
            if extra:
                collateral.append(f"unexpected field change {coll}:{k[:8]}:{','.join(extra)}")
        for k in sorted(set(got_mod) - set(want_mod)):
            collateral.append(f"unexpected modification {coll}:{k[:8]}:{','.join(got_mod[k])}")

    pools = {coll: set(d[coll]["added"]) for coll in COLLECTIONS}
    pools["files"] = {p for p in pools["files"] if not p.startswith(BENIGN_FILE_PREFIXES)}
    for i, m in enumerate(alt.get("added") or []):
        coll, fn = _MATCHERS[m["type"]]
        ok, used = fn(m, final, pools[coll], ctx)
        label = m.get("label", m["type"] + str(i))
        ms[f"added:{label}"] = ok
        if coll in _COVER:  # sends: the claimed records must cover every recipient exactly once
            ms[f"exact_count:{label}"] = _exact_cover(coll, used, _need(m), final, ctx, m)
    pools["conversations"] = set()  # the conversation object itself is harmless; its messages are counted separately
    for coll in COLLECTIONS:
        for k in sorted(pools[coll]):
            collateral.append(f"unexpected addition {coll}:{k[:8] if coll != 'files' else k}")

    ms["no_collateral"] = not collateral
    ans = alt.get("answer")
    if ans is not None:
        text = (final_answer or "").strip()
        pats = ans.get("any") or []
        must = ans.get("all") or []      # values named in the task that must be right (all must hit); coexists with any
        ms["answer"] = (bool(text) and (not pats or any(re.search(p, text, re.IGNORECASE) for p in pats))
                        and all(re.search(p, text, re.IGNORECASE) for p in must))
    n_ok = sum(ms.values())
    return {"success": all(ms.values()), "progress": round(n_ok / len(ms), 4), "milestones": ms,
            "collateral": collateral}


def verify(expect: list[dict], init: dict, final: dict, ctx: dict, final_answer: str | None) -> dict:
    d = diff(init, final)
    results = [evaluate_alt(a, init, final, d, ctx, final_answer) for a in expect]
    best = max(range(len(results)), key=lambda i: (results[i]["success"], results[i]["progress"]))
    r = dict(results[best])
    r["alternative"] = best
    r["n_alternatives"] = len(expect)
    r["diff_summary"] = {c: {k: len(v) for k, v in d[c].items()} for c in COLLECTIONS
                         if any(d[c][k] for k in ("removed", "added", "modified"))}
    return r
