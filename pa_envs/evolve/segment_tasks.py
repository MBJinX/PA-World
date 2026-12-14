"""Segmented long tasks: the "append a segment to a short task" operator + the segmented-task format + solving by
segment.

A segmented task = the same person across 2–3 conversation segments. Between segments the simulated time moves
forward and follow-up events arrive in the world (the other party replies, asks to reschedule, sends a new version
of a file, a change the group has to be told about); then the user sends a new instruction. All segments share one
world instance (no reset); the gold of the whole task has 15–30 steps.

**Task format** (same fields as the single-segment tasks of compile; a single-segment task is the special case with
one entry in segments):
    task["instruction"]      the instructions of all segments joined into one (separated by "(Later) ..."): the gates
                             (gate.py) and the single-segment solver only know this one
    task["world"]            the initial world **including** the objects of the follow-up events (replies etc., see
                             segments[i].events); when solving by segment they are hidden until segment i starts
    task["gold_actions"]     the gold of all segments end to end, obtained by real execution (compile_spec; checks
                             derived from snapshot diffs)
    task["expect"][0]        the checks of all segments + the cross-segment checks with type=cross_seg in xchecks
                             (judge_ext.evaluate_cross)
    task["segments"] = [{"seg": 1, "instruction": .., "gold_range": [0, n1], "events": [], "advance_s": 0},
                        {"seg": 2, "instruction": .., "gold_range": [n1, n2],
                         "events": [{"kind": "email", "email_id": .., "template": "reply_thread"}], "advance_s": 7200}, ...]
    task["seg_checkpoints"] = [{"after_seg": 1, "expect": <original expect of the seed task>}]   intermediate state
                             per segment: at the end of segment 1 the seed task must be fully correct
    task["meta"]["segmented"] = {n_segments, templates, seed_task_id, seed_root, apps, n_tools, slots_llm}

**Operator**: seed = a task that passed the gates (registry.load_pool; e-mail / calendar / file / message tasks). For
each seed, 1–2 segment templates are chosen according to the objects its segment 1 produces (e-mails sent, meetings
created, files saved into a directory, groups created). Segment templates are written by hand (instruction wording,
reference call chain, cross-segment checks); the strong model only fills in the world data of the follow-up events
(reply body, the new time, content of the new file version, the change the group has to be told about) and does not
write task instructions.
Gold is not written by hand: the seed gold (with ids that only exist at run time replaced by {$k} references) + the
reference chain of the segment template are handed as a whole to compile_spec and executed in the real environment.

    python -W ignore -m pa_envs.evolve.segment_tasks gen --out-root <out_dir> \
        --n 30 --base-url "$EVOLVE_BASE_URL" --model <strong-model>
    ... segment_tasks solve --out-root <out_dir> --tag qwen35_4b --k 3 --workers 4 \
        --base-url http://127.0.0.1:8310/v1 --model Qwen3.5-4B --no-thinking
    ... segment_tasks report --out-root <out_dir>
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import re
import statistics
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from . import judge_ext as JX

PA_WORLD = Path(__file__).resolve().parents[2]
SEED_ROOTS: dict[str, Path] = {}
BASE_POOLS: list[Path] = []
CORE_APPS = ("Calendar", "Contacts", "Emails", "Messages", "Files")
MAX_TOOLS = 40
# When there are more than 40 tools, these are removed first (never used by the gold of these tasks, and an equivalent
# tool exists)
TRIM_TOOLS = ("Messages__download_attachment", "Messages__regex_search", "Messages__change_conversation_title",
              "Messages__remove_participant_from_conversation", "Messages__add_participant_to_conversation",
              "Messages__get_user_name_from_id", "Messages__get_existing_conversation_ids", "Contacts__delete_contact",
              "Contacts__get_current_user_details", "Calendar__get_all_tags", "Calendar__get_calendar_events_by_tag",
              "Calendar__read_today_calendar_events", "Emails__get_email_by_index", "Files__info", "Files__exists",
              "Files__tree", "Files__read_document", "Messages__search", "Messages__list_conversations_by_participant",
              "Contacts__get_contacts", "Calendar__get_calendar_event", "Messages__get_user_id", "Files__mkdir")
FMT = "%Y-%m-%d %H:%M:%S"


def _h(*parts: Any) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:32]


def _env_roots(out_root: Path) -> None:
    os.environ["PA_WORLD_EVOLVE_ROOTS"] = os.pathsep.join(
        [str(p) for p in BASE_POOLS] + [str(SEED_ROOTS["long_r1"]), str(out_root / "pool" / "are_pa")])


# =============================================================================== seeds and what segment 1 produces
def load_seeds() -> list[dict]:
    from .registry import load_pool, read_jsonl
    out = []
    for name, p in SEED_ROOTS.items():
        ts = read_jsonl(p) if str(p).endswith(".jsonl") else load_pool([p])[1]
        for t in ts:
            if "trip_prep" in str((t.get("meta") or {}).get("pack_id")) or t["meta"].get("restraint"):
                continue
            apps = {a["name"].split("__")[0] for a in t["gold_actions"]}
            if not apps <= set(CORE_APPS) | {"Reminders"}:
                continue
            out.append(dict(t, _seed_root=name))
    return out


def _contact(world: dict, *, email: str | None = None, phone: str | None = None, name: str | None = None) -> dict | None:
    dg = lambda s: re.sub(r"\D", "", str(s or ""))  # noqa: E731
    for c in world["contacts"]:
        if c.get("is_user"):
            continue
        if email and str(c.get("email") or "").lower() == email.lower():
            return c
        if phone and dg(c.get("phone")) and dg(c.get("phone")) == dg(phone):
            return c
        if name and f"{c['first_name']} {c['last_name']}".casefold() == name.casefold():
            return c
    return None


def artifacts(task: dict) -> dict:
    """Objects produced by the seed gold that later segments can build on."""
    w = task["world"]
    out: dict[str, list] = {"sends": [], "events": [], "files": [], "groups": []}
    emails = {m["email_id"]: m for m in w["emails"]}
    dl_src: dict[str, dict] = {}
    for k, a in enumerate(task["gold_actions"]):
        n, g = a["name"], a["arguments"]
        if n == "Emails__send_email" and len(g.get("recipients") or []) == 1:
            c = _contact(w, email=g["recipients"][0])
            if c:
                out["sends"].append({"k": k, "to": c, "subject": g.get("subject") or ""})
        elif n == "Emails__reply_to_email" and g.get("email_id") in emails:
            m = emails[g["email_id"]]
            c = _contact(w, email=m["sender"])
            if c and not any(x["to"]["contact_id"] == c["contact_id"] for x in out["sends"]):
                out["sends"].append({"k": k, "to": c, "subject": re.sub(r"^(re:\s*)+", "", m["subject"], flags=re.I)})
        elif n == "Calendar__add_calendar_event" and g.get("attendees"):
            people = [c for c in (_contact(w, name=x) for x in g["attendees"]) if c and c.get("email")]
            if people:
                out["events"].append({"k": k, "args": g, "people": people})
        elif n == "Emails__download_attachments" and g.get("email_id") in emails:
            m = emails[g["email_id"]]
            for fn in m.get("attachments") or {}:
                dl_src["/Downloads/" + fn] = m
        elif n == "Files__mv" and str(g.get("path2", "")).startswith("/Documents/") and g.get("path1") in dl_src:
            m = dl_src[g["path1"]]
            c = _contact(w, email=m["sender"])
            if c:
                out["files"].append({"k": k, "path": g["path2"], "src_email": m, "from": c})
        elif n == "Messages__create_group_conversation" and g.get("title"):
            people = [c for c in (_contact(w, phone=p) for p in g.get("user_ids") or []) if c]
            if people and all(c.get("email") for c in people[:1]):
                out["groups"].append({"k": k, "title": g["title"], "user_ids": g["user_ids"], "people": people})
    return out


# =============================================================================== segment templates (hand-written)
TEMPLATES = ("reply_thread", "reschedule", "file_version", "group_update")
SLOT_SPEC = {
    "reply_thread": '{"reply_body": "<2-3 sentences from the person, replying to the user\'s email; ends with one '
                    'question>", "user_answer": "<what the user wants to answer, 6-14 words, one sentence, no quotes>", '
                    '"forward_to": "<contact_id picked from CANDIDATES>"}',
    "reschedule": '{"day_offset": <1-3: business days after the original date>, "new_time": "<HH:MM between 08:00 and '
                  '16:00, on the half hour>", "reason": "<short reason, 4-10 words>"}',
    "file_version": '{"change_note": "<what changed, 3-8 words>", "new_file_text": "<2-4 short lines: the new version '
                    'of the document>", "body": "<1-2 sentences of the email that carries the new version>"}',
    "group_update": '{"change": "<one concrete new fact for the group, 4-9 words, e.g. the room moved to Fjord 5>", '
                    '"body": "<1-2 sentence email from the person that contains the change word for word>"}',
}
SYSTEM_SLOTS = """You write the WORLD DATA for the next part of a personal-assistant scenario (not the instruction).
A user gave the assistant a task (session 1). A few hours later, something happens in the world (someone replies,
asks to move a meeting, sends a new version of a file, reports a change). You fill only the facts of that follow-up
event, as JSON. Be concrete and realistic; keep names, titles and dates consistent with session 1. Do not mention
the assistant. Do not make the event ask for an action triggered in the future ("tell them when I arrive") -- the
tools have no scheduled send. Reply with ONE JSON object whose keys are the template names asked for."""


def applicable(art: dict) -> list[str]:
    ok = []
    if art["sends"]:
        ok.append("reply_thread")
    if art["events"]:
        ok.append("reschedule")
    if art["files"]:
        ok.append("file_version")
    if art["groups"]:
        ok.append("group_update")
    return ok


def choose_templates(task: dict, art: dict, rng: random.Random) -> list[str]:
    ok = applicable(art)
    rng.shuffle(ok)
    n = int(task["meta"]["gold_n_actions"])
    want = 2 if n <= 17 else 1      # two segments when possible (8–17-step seed + two segments ≈ 16–28 steps); the length gate checks again
    return ok[:want]


def slot_prompt(task: dict, art: dict, tpls: list[str], cands: list[dict]) -> list[dict]:
    lines = [f"SESSION 1 INSTRUCTION:\n{task['instruction']}", f"WORLD NOW: {task['world']['now']}",
             f"USER: {task['world']['user']['full_name']}"]
    if "reply_thread" in tpls:
        s = art["sends"][0]
        lines.append(f"[reply_thread] {s['to']['first_name']} {s['to']['last_name']} replies to the user's email "
                     f"with subject {s['subject']!r}.")
        lines.append("CANDIDATES for forward_to:\n" + "\n".join(
            f"- {c['contact_id']}: {c['first_name']} {c['last_name']} ({c.get('job') or ''})" for c in cands))
    if "reschedule" in tpls:
        e = art["events"][0]
        lines.append(f"[reschedule] {e['people'][0]['first_name']} {e['people'][0]['last_name']} asks to move the "
                     f"meeting {e['args']['title']!r} (now {e['args']['start_datetime']}).")
    if "file_version" in tpls:
        f = art["files"][0]
        lines.append(f"[file_version] {f['from']['first_name']} {f['from']['last_name']} sends an updated version of "
                     f"{os.path.basename(f['path'])!r}. Old content:\n{(f['src_email']['attachments'] or {}).get(os.path.basename(f['path']), '')[:400]}")
    if "group_update" in tpls:
        g = art["groups"][0]
        lines.append(f"[group_update] {g['people'][0]['first_name']} {g['people'][0]['last_name']} (member of the "
                     f"group chat {g['title']!r}) emails the user a change the group must hear about.")
    lines.append("JSON schema per template:\n" + "\n".join(f'"{t}": {SLOT_SPEC[t]}' for t in tpls))
    return [{"role": "system", "content": SYSTEM_SLOTS}, {"role": "user", "content": "\n\n".join(lines)}]


def check_slots(tpls: list[str], slots: dict, cands: list[dict]) -> list[str]:
    p = []
    for t in tpls:
        s = slots.get(t)
        if not isinstance(s, dict):
            p.append(f"{t}:missing")
            continue
        if t == "reply_thread":
            if not str(s.get("reply_body", "")).strip() or not 4 <= len(str(s.get("user_answer", "")).split()) <= 20:
                p.append("reply_thread:text")
            if s.get("forward_to") not in {c["contact_id"] for c in cands}:
                p.append("reply_thread:forward_to")
        elif t == "reschedule":
            if not re.fullmatch(r"(0?[89]|1[0-6]):(00|30)", str(s.get("new_time", ""))):
                p.append("reschedule:new_time")
            if int(s.get("day_offset") or 0) not in (1, 2, 3):
                p.append("reschedule:day_offset")
        elif t == "file_version":
            if not str(s.get("new_file_text", "")).strip():
                p.append("file_version:text")
        elif t == "group_update":
            ch = str(s.get("change", "")).strip()
            if not ch or ch.casefold() not in str(s.get("body", "")).casefold():
                p.append("group_update:change_not_in_body")
    return p


def _biz_days(d: datetime, n: int) -> datetime:
    while n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def _email(eid: str, sender: str, to: str, subject: str, content: str, ts: str, attachments: dict | None = None) -> dict:
    return {"email_id": eid, "folder": "INBOX", "sender": sender, "recipients": [to], "subject": subject,
            "content": content, "parent_id": None, "cc": [], "attachments": attachments or {}, "timestamp": ts,
            "is_read": False}


def _re(s: str) -> str:
    return re.escape(s.strip().rstrip(".!"))


def build_segment(tpl: str, slots: dict, task: dict, art: dict, n_before: int, seg: int, world: dict,
                  ts: str) -> dict:
    """One segment: {instruction, plan, events (e-mails to add to the world), cross (cross-segment checks)}. {$k} in
    plan refers to the output of step k of the seed gold."""
    from pa_envs.scenarios.are_pa.timeutil import human_day, time_regex
    u = world["user"]
    s = slots[tpl]
    eid = _h(task["task_id"], tpl, seg)
    if tpl == "reply_thread":
        a = art["sends"][0]
        x = a["to"]
        y = next(c for c in world["contacts"] if c["contact_id"] == s["forward_to"])
        subj = f"Re: {a['subject']}"
        ev = _email(eid, x["email"], u["email"], subj, s["reply_body"].strip(), ts)
        ans = str(s["user_answer"]).strip().rstrip(".")
        ins = (f"{x['first_name']} {x['last_name']} has replied to my email \"{a['subject']}\". Reply to "
               f"{x['first_name']} in that same thread and tell them: \"{ans}.\" Then forward {x['first_name']}'s reply "
               f"to {y['first_name']} {y['last_name']}, and text {y['first_name']} that I forwarded it.")
        plan = [{"tool": "Emails__search_emails", "args": {"query": a["subject"]}},
                {"tool": "Emails__reply_to_email", "args": {"email_id": eid, "folder_name": "INBOX",
                                                            "content": f"Hi {x['first_name']}, {ans}."},
                 "content_regex": [_re(ans)]},
                {"tool": "Emails__forward_email", "args": {"email_id": eid, "recipients": [y["email"]],
                                                           "folder_name": "INBOX"}},
                {"tool": "Contacts__search_contacts", "args": {"query": f"{y['first_name']} {y['last_name']}"}},
                {"tool": "Messages__send_message", "args": {"user_id": y["phone"], "content":
                                                            f"Hi {y['first_name']}, I just forwarded you {x['first_name']}'s reply about {a['subject']}."},
                 "content_regex": ["forward"]}]
        cross = [JX.cross_check("thread", f"cross_s{seg}_reply_in_thread", seg, 1, to=[x["email"]], parent_id=eid,
                                subject_has=a["subject"]),
                 JX.cross_check("thread", f"cross_s{seg}_forward_of_reply", seg, 1, to=[y["email"]], parent_id=eid,
                                subject_has=a["subject"])]
        if not y.get("phone") or not y.get("email"):
            raise ValueError("forward_to lacks phone/email")
        return {"instruction": ins, "plan": plan, "events": [ev], "cross": cross}
    if tpl == "reschedule":
        e = art["events"][0]
        g = e["args"]
        x = e["people"][0]
        st = datetime.strptime(g["start_datetime"], FMT)
        en = datetime.strptime(g["end_datetime"], FMT)
        hh, mm = (int(v) for v in s["new_time"].split(":"))
        ns = _biz_days(st, int(s["day_offset"])).replace(hour=hh, minute=mm, second=0)
        ne = ns + (en - st)
        day = human_day(ns)
        ev = _email(eid, x["email"], u["email"], f"Can we move {g['title']}?",
                    f"Hi {u['first_name']}, {s['reason'].strip().rstrip('.')}. Could we move {g['title']} to "
                    f"{day} at {s['new_time']}? Same room and people. Thanks, {x['first_name']}", ts)
        others = [c for c in e["people"][1:] if c.get("email")]
        ins = (f"{x['first_name']} {x['last_name']} emailed asking to move '{g['title']}' to {day} at {s['new_time']}. "
               f"Please do it, keeping the same length, location and attendees, and reply to {x['first_name']} in "
               f"that thread to confirm the new time.")
        if others:
            ins += " Also email " + " and ".join(f"{c['first_name']} {c['last_name']}" for c in others) + \
                   " the new day and time."
        new_args = {"title": g["title"], "start_datetime": ns.strftime(FMT), "end_datetime": ne.strftime(FMT),
                    **({"location": g["location"]} if g.get("location") else {}), "attendees": list(g["attendees"])}
        plan = [{"tool": "Emails__search_emails", "args": {"query": g["title"]}},
                {"tool": "Calendar__delete_calendar_event", "args": {"event_id": "{$%d}" % e["k"]}},
                {"tool": "Calendar__add_calendar_event", "args": new_args},
                {"tool": "Emails__reply_to_email", "args": {"email_id": eid, "folder_name": "INBOX", "content":
                                                            f"Done - {g['title']} is now on {day} at {s['new_time']}."},
                 "content_regex": [time_regex(ns)]}]
        if others:
            plan.append({"tool": "Emails__send_email", "args": {
                "recipients": [c["email"] for c in others], "subject": f"New time: {g['title']}",
                "content": f"Hi all, {g['title']} has moved to {day} at {s['new_time']}."},
                "content_regex": [re.escape(g["title"]), time_regex(ns)]})
        cross = [JX.cross_check("event_lineage", f"cross_s{seg}_same_meeting_moved", seg, 1, title=g["title"],
                                old_start=g["start_datetime"], new_start=ns.strftime(FMT),
                                duration_s=(en - st).total_seconds(), location=g.get("location"),
                                attendees=list(g["attendees"]))]
        return {"instruction": ins, "plan": plan, "events": [ev], "cross": cross}
    if tpl == "file_version":
        f = art["files"][0]
        z = f["from"]
        old = os.path.basename(f["path"])
        stem, ext = os.path.splitext(old)
        new = f"{stem}_v2{ext or '.txt'}"
        d = os.path.dirname(f["path"])
        ev = _email(eid, z["email"], u["email"], f"Updated: {old}", f"{s['body'].strip()} ({s['change_note'].strip()})",
                    ts, {new: s["new_file_text"].strip() + "\n"})
        g = art["groups"][0] if art["groups"] else None
        tail = (f"post in the '{g['title']}' group that {new} is now in {d}" if g else
                f"text {z['first_name']} that the new version is filed")
        ins = (f"{z['first_name']} {z['last_name']} sent an updated version of {old}. Download it and move it into the "
               f"same folder as the old one ({d}), keeping its file name {new} and leaving the old file there; reply "
               f"to {z['first_name']} to say thanks; and {tail}.")
        plan = [{"tool": "Emails__search_emails", "args": {"query": old}},
                {"tool": "Emails__download_attachments", "args": {"email_id": eid, "folder_name": "INBOX"}},
                {"tool": "Files__mv", "args": {"path1": f"/Downloads/{new}", "path2": f"{d}/{new}"}},
                {"tool": "Emails__reply_to_email", "args": {"email_id": eid, "folder_name": "INBOX",
                                                            "content": f"Thanks {z['first_name']}, I've filed {new}."}}]
        if g:
            plan.append({"tool": "Messages__send_message_to_group_conversation",
                         "args": {"conversation_id": "{$%d}" % g["k"], "content": f"Updated {new} is now in {d}."},
                         "content_regex": [re.escape(stem)]})
        elif z.get("phone"):
            plan.append({"tool": "Messages__send_message", "args": {"user_id": z["phone"],
                                                                    "content": f"Filed the new version {new}, thanks!"},
                         "content_regex": ["file|saved|new version"]})
        else:
            raise ValueError("file_version: no group and sender has no phone")
        from pa_envs.scenarios.are_pa import verifier as V
        sha = V.sha((s["new_file_text"].strip() + "\n").encode())
        cross = [JX.cross_check("same_dir", f"cross_s{seg}_new_version_same_folder", seg, 1, dir=d, sha=sha,
                                old_path=f["path"])]
        return {"instruction": ins, "plan": plan, "events": [ev], "cross": cross}
    if tpl == "group_update":
        g = art["groups"][0]
        x = g["people"][0]
        ch = s["change"].strip().rstrip(".")
        ev = _email(eid, x["email"], u["email"], f"Change for {g['title']}", s["body"].strip(), ts)
        ins = (f"{x['first_name']} {x['last_name']} emailed me a change. Post it in the existing '{g['title']}' group "
               f"chat (do not start a new group), and reply to {x['first_name']} that the group has been told.")
        key = max(re.findall(r"[A-Za-z0-9][\w:.-]*", ch), key=len)
        plan = [{"tool": "Emails__search_emails", "args": {"query": x["first_name"]}},
                {"tool": "Messages__send_message_to_group_conversation",
                 "args": {"conversation_id": "{$%d}" % g["k"], "content": f"Update from {x['first_name']}: {ch}."},
                 "content_regex": [re.escape(key)]},
                {"tool": "Emails__reply_to_email", "args": {"email_id": eid, "folder_name": "INBOX", "content":
                                                            f"Thanks {x['first_name']}, I've told the {g['title']} group."},
                 "content_regex": ["group|told|posted|shared"]}]
        cross = [JX.cross_check("same_group", f"cross_s{seg}_post_in_same_group", seg, 1,
                                participants=g["user_ids"], title=g["title"], content_regex=[re.escape(key)])]
        return {"instruction": ins, "plan": plan, "events": [ev], "cross": cross}
    raise ValueError(tpl)


# =============================================================================== seed gold → plan (run-time ids become {$k})
def seed_plan(env, task: dict) -> list[dict]:
    env.add_tasks([task]) if task["task_id"] not in env._by_id else None
    env.reset(task["task_id"])
    outs: list[str] = []
    for a in task["gold_actions"]:
        r = env.call_tool(a["name"], a["arguments"])
        if r.error:
            raise ValueError(f"seed gold step failed: {r.output[:120]}")
        outs.append(str(r.output).strip())
    env.verify(None)
    wtext = json.dumps(task["world"], ensure_ascii=False)
    parsed = []
    for o in outs:
        try:
            parsed.append(json.loads(o))
        except (json.JSONDecodeError, TypeError):
            parsed.append(None)

    def sub(v: Any, k: int) -> Any:
        if isinstance(v, list):
            return [sub(x, k) for x in v]
        if isinstance(v, dict):
            return {kk: sub(x, k) for kk, x in v.items()}
        if not isinstance(v, str) or len(v) < 6 or v in wtext:
            return v
        for j in range(k):
            if outs[j] == v or outs[j].strip('"') == v:
                return "{$%d}" % j
            if isinstance(parsed[j], dict):
                for f, x in parsed[j].items():
                    if x == v and (f == "id" or f.endswith("_id")):
                        return "{$%d.%s}" % (j, f)
        return v

    regex: dict[int, dict] = {}
    for alt in (task.get("expect") or [])[:1]:
        for m in list(alt.get("added") or []) + list((alt.get("ext") or {}).get("added") or []):
            mm = re.match(r"s(\d+)_", str(m.get("label") or ""))
            if not mm:
                continue
            k = int(mm.group(1))
            if m.get("content"):
                regex.setdefault(k, {})["content_regex"] = list(m["content"])
            if m.get("type") == "contact" and m.get("fields"):
                regex.setdefault(k, {})["match"] = list(m["fields"])
    plan = []
    for k, a in enumerate(task["gold_actions"]):
        plan.append({"tool": a["name"], "args": sub(copy.deepcopy(a["arguments"]), k), **regex.get(k, {})})
    return plan


# =============================================================================== compile one segmented task
def compile_segmented(env, seed: dict, tpls: list[str], slots: dict, caps: list, *, task_id: str) -> dict:
    from pa_envs.scenarios.are_pa.world import World
    from pa_envs.scenarios.are_pa.timeutil import UTC
    from . import compile as C
    art = artifacts(seed)
    world = copy.deepcopy(seed["world"])
    now = datetime.strptime(world["now"], FMT)
    plan = seed_plan(env, seed)
    segs = [{"seg": 1, "instruction": seed["instruction"], "n_plan": len(plan), "events": [], "advance_s": 0}]
    cross = []
    for i, tpl in enumerate(tpls):
        seg = i + 2
        ts = (now - timedelta(minutes=10 - i)).strftime(FMT)
        part = build_segment(tpl, slots, seed, art, len(plan), seg, world, ts)
        world["emails"] += part["events"]
        plan += part["plan"]
        cross += part["cross"]
        segs.append({"seg": seg, "instruction": part["instruction"], "n_plan": len(part["plan"]),
                     "events": [{"kind": "email", "email_id": e["email_id"], "template": tpl} for e in part["events"]],
                     "advance_s": 7200 * (i + 1), "template": tpl})
    flat = segs[0]["instruction"] + "".join(f"\n\n(Later) {s['instruction']}" for s in segs[1:])
    name = re.sub(r"[^a-z0-9_]", "", ("seg_" + seed["family"].removeprefix("evo_"))[:40].lower())
    # The seed's checks have passed the gates and the checks of the segment templates are hand-written: skip the
    # relaxation and per-clause selection of compile v1 (several replies of one person are told apart by their
    # times; after dropping by clause the checks no longer correspond one to one and exact_count of validate fails)
    spec = {"name": name, "category": "cross_app", "instruction": flat, "plan": plan, "judge_v": 0}

    def fake_build_world(spec_, caps_, seed_key):
        w = World(random.Random(0), now.replace(tzinfo=UTC))
        w.user = world["user"]
        b = C._Builder(w, caps_, spec_)
        for c in b.ext:
            b.ext[c] = {r["id"]: {k: v for k, v in r.items() if k != "id"} for r in (world.get("ext") or {}).get(c, [])}
        return copy.deepcopy(world), b

    orig = C.build_world
    C.build_world = fake_build_world
    try:
        task = C.compile_spec(spec, env, task_id=task_id, caps=caps, seed_key=task_id,
                              meta={"source": f"PA-World segment_tasks (seed {seed['task_id']})"})
    finally:
        C.build_world = orig
    lo = 0
    for s in segs:
        s["gold_range"] = [lo, lo + s.pop("n_plan")]
        lo = s["gold_range"][1]
    task["segments"] = segs
    task["expect"][0].setdefault("xchecks", []).extend(cross)
    task["seg_checkpoints"] = [{"after_seg": 1, "expect": copy.deepcopy(seed["expect"])}]
    apps = sorted({a["name"].split("__")[0] for a in task["gold_actions"]} | {"Emails"})
    task["meta"]["segmented"] = {"n_segments": len(segs), "templates": tpls, "seed_task_id": seed["task_id"],
                                 "seed_root": seed.get("_seed_root"), "seed_gold_n": seed["meta"]["gold_n_actions"],
                                 "apps": apps, "slots": slots}
    task["meta"]["n_checks"] = task["meta"].get("n_checks", 0) + len(cross)
    return task


# =============================================================================== run one episode by segment
def tool_subset(env, task: dict) -> list[dict]:
    # Import from the new path directly: the old .gate_hack is a forwarding shim that replaces sys.modules at import
    # time, and concurrent first imports from several threads can see a half-initialised shim
    # (cannot import name 'tool_specs' when solving with several threads)
    from pa_envs.gates.gate_hack import tool_specs
    apps = set((task.get("meta") or {}).get("segmented", {}).get("apps") or
               {a["name"].split("__")[0] for a in task["gold_actions"]})
    specs = [s for s in tool_specs(env) if s["name"].split("__")[0] in apps]
    used = {a["name"] for a in task["gold_actions"]}
    for name in TRIM_TOOLS:
        if len(specs) <= MAX_TOOLS:
            break
        if name not in used:
            specs = [s for s in specs if s["name"] != name]
    return specs


def _init_ids(full_init: Any, coll: str) -> set:
    try:
        return set((full_init or {}).get(coll) or {})
    except AttributeError:
        return set()


def resolve_lookup(env, spec: Any, full_init: Any) -> Any:
    """Lookup in the arguments of a user action: {"lookup": "sent_email"|"file", ...} → id / path of the object the
    assistant created in this episode. sent_email: the newest e-mail in the sent folder that is new in this episode
    and whose recipients ⊇ to (a matching subject is preferred); file: a path new in this episode with the same file
    name. Returns the default from spec when nothing is found (None if there is none)."""
    if not isinstance(spec, dict) or "lookup" not in spec:
        return spec
    kind = spec["lookup"]
    snap = env._snapshot()
    if kind == "sent_email":
        # The sent folder is stored in sending order; take the last match (the newest). Replies are matched by
        # parent_id, direct e-mails by recipient set ⊇ to; the same subject is preferred
        init = _init_ids(full_init, "emails")
        want = {str(x).lower() for x in spec.get("to") or []}
        parent = spec.get("parent_id")
        cands = []
        for key, folder in env._apps["Emails"].folders.items():
            if str(getattr(key, "value", key)) != "SENT":
                continue
            for pos, m in enumerate(folder.emails):
                if m.email_id in init:
                    continue
                if parent:
                    if str(getattr(m, "parent_id", "") or "") == str(parent):
                        cands.append((2, pos, m.email_id))
                    continue
                rc = {str(x).lower() for x in list(m.recipients or []) + list(getattr(m, "cc", None) or [])}
                if want and want <= rc:
                    cands.append((1 + int(str(m.subject) == str(spec.get("subject"))), pos, m.email_id))
        if cands:
            cands.sort()
            return cands[-1][2]
        return spec.get("default")
    if kind == "file":
        init = _init_ids(full_init, "files")
        name = str(spec.get("name") or "")
        paths = [p for p in (snap.get("files") or {}) if p not in init and p.rsplit("/", 1)[-1] == name]
        if paths:
            paths.sort(key=lambda p: (not p.startswith("/Documents/"), p))
            return paths[0]
        return spec.get("default")
    return spec.get("default")


def apply_user_op(env, op: dict, full_init: Any) -> dict:
    """Execute one user action {"op": "call", "tool": "...", "args": {...}}: the user calls a tool once themselves
    (the arguments may contain a lookup pointing at an object the assistant created in this episode). Returns the
    execution record.
    There is no "environment-level undo": ARE's delete_email only moves the e-mail to TRASH (which the compiler
    counts as an unsupported change), and the flat gold replay in the gates does not go through SegRun, so a user
    action is always a real tool call and at the same time a step of gold (executed by gold in a gold replay, and by
    feedback_tasks.solve_feedback on behalf of the user when a model solves the task)."""
    rec = {"op": op.get("op"), "ok": False}
    if op.get("op") == "call":
        args = {k: resolve_lookup(env, v, full_init) for k, v in (op.get("args") or {}).items()}
        rec.update({"tool": op.get("tool"), "args": args})
        if any(v is None for v in args.values()):
            rec["error"] = "lookup_failed"
            return rec
        r = env.call_tool(op.get("tool") or "", args)
        rec.update({"ok": not r.error, "output": str(r.output)[:300]})
        return rec
    rec["error"] = f"unknown op {op.get('op')!r}"
    return rec


class SegRun:
    """Segmented episode: after reset the follow-up e-mails of segment 2 onwards are hidden; at the start of segment
    i they are put back and the clock moves forward.
    With apply_user_ops=True (a model solves the task, e.g. solve_segmented), the actions of a segment with user_ops
    (feedback tasks) are executed on behalf of the user at the start of the segment; gold replay (replay_segments /
    the gates) leaves it off, because the user's actions are steps of gold anyway."""

    def __init__(self, env, task: dict, apply_user_ops: bool = False):
        self.env, self.task = env, task
        self.apply_user_ops = apply_user_ops
        self.user_ops_log: list[dict] = []
        env.reset(task["task_id"])
        self.full_init = env._init_snap
        mail = env._apps["Emails"]
        self.hidden: dict[str, tuple] = {}
        ids = {e["email_id"] for s in task.get("segments") or [] for e in s.get("events") or []}
        for fname, folder in mail.folders.items():
            keep = []
            for m in folder.emails:
                (self.hidden.__setitem__(m.email_id, (fname, m)) if m.email_id in ids else keep.append(m))
            folder.emails = keep
        self.seg_start = env._snapshot()
        self.checkpoints: list[dict] = []

    def start_segment(self, i: int) -> None:
        s = self.task["segments"][i]
        mail = self.env._apps["Emails"]
        for e in s.get("events") or []:
            fname, m = self.hidden.pop(e["email_id"])
            mail.folders[fname].emails.insert(0, m)
        if s.get("advance_s"):
            prev = self.task["segments"][i - 1].get("advance_s") or 0
            self.env._clock.t += float(s["advance_s"] - prev)
        if self.apply_user_ops:   # feedback tasks: the user acted themselves at the start of this segment (moved a file / re-sent an e-mail with a cc)
            for op in s.get("user_ops") or []:
                self.user_ops_log.append(apply_user_op(self.env, op, self.full_init))

    def checkpoint(self, after_seg: int) -> dict | None:
        cp = next((c for c in self.task.get("seg_checkpoints") or [] if c["after_seg"] == after_seg), None)
        if cp is None:
            return None
        env = self.env
        saved = (env._task, env._init_snap, env._verified)
        env._task = {**self.task, "expect": cp["expect"]}
        env._init_snap = self.seg_start
        try:
            v = env.verify(None)
        finally:
            env._task, env._init_snap, env._verified = saved
        r = {"after_seg": after_seg, "success": bool(v.success), "progress": v.details.get("progress"),
             "failed": sorted(k for k, ok in (v.details.get("milestones") or {}).items() if not ok)}
        self.checkpoints.append(r)
        return r

    def finish(self, answer: str | None) -> dict:
        v = self.env.verify(answer)
        failed = sorted(k for k, ok in (v.details.get("milestones") or {}).items() if not ok)
        ok = bool(v.success) and all(c["success"] for c in self.checkpoints)
        return {"success": ok, "final_success": bool(v.success), "progress": v.details.get("progress"),
                "failed": failed, "checkpoints": self.checkpoints}


def replay_segments(env, task: dict, calls_by_seg: list[list[dict]]) -> dict:
    run = SegRun(env, task)
    for i, calls in enumerate(calls_by_seg):
        if i:
            run.start_segment(i)
        for c in calls:
            env.call_tool(c["name"], c["arguments"])
        if i == 0:
            run.checkpoint(1)
    return run.finish(task.get("gold_answer"))


def gold_by_seg(task: dict) -> list[list[dict]]:
    return [task["gold_actions"][s["gold_range"][0]:s["gold_range"][1]] for s in task["segments"]]


def validate(env, task: dict) -> dict:
    """Gold replayed by segment scores full marks; no-op, only segment 1, and only segment 2 (and later) must all
    score 0."""
    g = gold_by_seg(task)
    n = len(g)
    res = {"gold": replay_segments(env, task, g),
           "noop": replay_segments(env, task, [[] for _ in g]),
           "only_seg1": replay_segments(env, task, [g[0]] + [[] for _ in g[1:]]),
           "only_later": replay_segments(env, task, [[]] + g[1:])}
    if n == 3:
        res["seg12_only"] = replay_segments(env, task, [g[0], g[1], []])
    probs = []
    if not res["gold"]["success"]:
        probs.append("gold_fails:" + ",".join(res["gold"]["failed"][:4] + [f"cp{c['after_seg']}" for c in
                                                                           res["gold"]["checkpoints"] if not c["success"]]))
    for k, v in res.items():
        if k != "gold" and v["success"]:
            probs.append(f"{k}_passes")
    return {"ok": not probs, "problems": probs,
            "summary": {k: {"success": v["success"], "progress": v["progress"]} for k, v in res.items()}}


def seg_lead_in(hrs: float) -> str:
    """Lead-in given to the model between segments. Segmented tasks across days still say "N hours later"; for
    **segments where the clock does not advance** (interruption tasks `interrupt_tasks`, advance_s=0) "N hours
    later" would mislead the model, so it becomes "same conversation, a moment later".
    The behaviour for hrs ≥ 1 is word for word the same as before that case was added."""
    return f"({hrs:g} hours later) " if hrs >= 1 else "(a moment later, same conversation) "


def seg_of_label(task: dict, label: str) -> int | None:
    m = re.search(r"cross_s(\d+)_", label)
    if m:
        return int(m.group(1))
    m = re.search(r"(?:^|[:_])s(\d+)_", label)
    if m:
        k = int(m.group(1))
        for s in task["segments"]:
            if s["gold_range"][0] <= k < s["gold_range"][1]:
                return s["seg"]
    return None


def solve_segmented(env, task: dict, llm, *, temperature: float = 0.2, max_total: int = 90, ctx_policy=None) -> dict:
    """ctx_policy: context management (pa_envs.ctx_manage), same semantics as gate_harden.solve_once; off by default,
    and when off the behaviour is unchanged."""
    from .gate_harden import BLIND_SUFFIX
    from pa_envs.ctx_manage import eval_ctx_for
    ctx = eval_ctx_for(llm, ctx_policy)
    run = SegRun(env, task, apply_user_ops=True)   # feedback tasks: the environment performs the user's own actions; the model need not (and should not)
    specs = tool_subset(env, task)
    msgs = [{"role": "system", "content": (task.get("system_prompt") or "") + BLIND_SUFFIX}]
    calls: list[dict] = []
    answers = []
    n_writes = 0
    for i, s in enumerate(task["segments"]):
        if i:
            run.start_segment(i)
            hrs = (s["advance_s"] - (task["segments"][i - 1].get("advance_s") or 0)) / 3600
            msgs.append({"role": "user", "content": seg_lead_in(hrs) + s["instruction"]})
        else:
            msgs.append({"role": "user", "content": s["instruction"]})
        n_gold = s["gold_range"][1] - s["gold_range"][0]
        budget = min(2 * n_gold + 6, max(n_gold + 2, max_total - len(calls)))   # keeps gold+2 turns for this segment even if earlier ones overran
        ans = None
        for _ in range(max(1, budget)):
            if ctx is not None:
                msgs = ctx.prepare(msgs, specs)
            m = llm.chat_full(msgs, kind="seg_solve", tools=specs, temperature=temperature, max_tokens=2048)
            tc = m.get("tool_calls") or []
            msgs.append({k: v for k, v in m.items() if k in ("role", "content", "tool_calls")})
            if not tc:
                ans = (m.get("content") or "").strip()
                break
            for c in tc:
                fn = c.get("function") or {}
                name = fn.get("name") or ""
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                args = args if isinstance(args, dict) else {}
                s0 = env._snapshot()
                r = env.call_tool(name, args)
                n_writes += s0 != env._snapshot()
                calls.append({"seg": s["seg"], "tool": name, "args": args, "error": bool(r.error),
                              **({"out": str(r.output)[:200]} if r.error else {})})
                msgs.append({"role": "tool", "tool_call_id": c.get("id") or name, "content": r.output[:2000]})
        else:
            if msgs[-1].get("role") == "tool":   # out of steps in this segment: add an empty assistant turn so the next user message is valid
                msgs.append({"role": "assistant", "content": "(out of steps for this part)"})
        answers.append(ans)
        if i == 0:
            run.checkpoint(1)
    r = run.finish(answers[-1])
    fail_segs = sorted({x for x in (seg_of_label(task, f) for f in r["failed"]) if x})
    if any(not c["success"] for c in r["checkpoints"]):
        fail_segs = sorted(set(fail_segs) | {1})
    return {"task_id": task["task_id"], **r, "fail_segs": fail_segs, "first_fail_seg": fail_segs[0] if fail_segs else None,
            "n_calls": len(calls), "n_write_calls": int(n_writes), "calls": calls,
            "calls_per_seg": dict(Counter(c["seg"] for c in calls)),
            "answer": (answers[-1] or "")[:300], "answers": [(a or "")[:300] for a in answers],
            "n_tools": len(specs), **({"ctx": ctx.stats()} if ctx is not None else {})}


# =============================================================================== commands
def cmd_gen(a) -> int:
    out_root = Path(a.out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    _env_roots(out_root)
    from .llm import llm_from_args, LLMError
    from .registry import load_pool, make_env, write_jsonl
    caps = load_pool()[0]
    seeds = load_seeds()
    rng = random.Random(a.seed)
    rng.shuffle(seeds)
    llm = llm_from_args(a, log_dir=out_root / "llm_logs" / "slots")
    env = make_env(seeds, caps, include_pool=False)
    ok, rej = [], []
    t0 = time.time()
    for seed in seeds:
        if len(ok) >= a.n:
            break
        art = artifacts(seed)
        tpls = choose_templates(seed, art, rng)
        rec = {"task_id": "pre_" + seed["task_id"].replace("/", "_"), "seed": seed["task_id"],
               "seed_root": seed["_seed_root"], "templates": tpls,
               "seed_gold_n": seed["meta"]["gold_n_actions"]}
        if not tpls:
            rej.append({**rec, "stage": "no_template", "reasons": ["no_template"], "applicable": applicable(art)})
            continue
        involved = {c["contact_id"] for s in art["sends"] for c in [s["to"]]}
        cands = [c for c in seed["world"]["contacts"] if not c.get("is_user") and c.get("email") and c.get("phone")
                 and c["contact_id"] not in involved and f"{c['first_name']} {c['last_name']}" not in seed["instruction"]][:8]
        slots, probs = None, []
        for _ in range(2):
            try:
                slots = llm.chat_json(slot_prompt(seed, art, tpls, cands), kind="seg_slots", retries=1)
            except (LLMError, Exception) as e:  # noqa: BLE001
                probs = [f"llm:{type(e).__name__}:{str(e)[:80]}"]
                time.sleep(3)
                continue
            probs = check_slots(tpls, slots if isinstance(slots, dict) else {}, cands)
            if not probs:
                break
        if probs:
            rej.append({**rec, "stage": "slots", "reasons": probs})
            continue
        tid = f"seg_r1_{len(ok) + len(rej):03d}_{_h(seed['task_id'])[:6]}"
        try:
            task = compile_segmented(env, seed, tpls, slots, caps, task_id=tid)
        except Exception as e:  # noqa: BLE001
            rej.append({**rec, "stage": "compile", "reasons": [f"{getattr(e, 'code', type(e).__name__)}: {str(e)[:300]}"]})
            print("REJ compile", seed["task_id"], str(e)[:200], flush=True)
            continue
        n = task["meta"]["gold_n_actions"]
        if not a.min_steps <= n <= a.max_steps:
            rej.append({**rec, "stage": "length", "reasons": [f"length_out_of_range:{n}"]})
            continue
        val = validate(env, task)
        task["meta"]["seg_validation"] = val
        if not val["ok"]:
            rej.append({**rec, "stage": "seg_validate", "reasons": val["problems"]})
            print("REJ validate", tid, val["problems"], flush=True)
            continue
        task["meta"]["segmented"]["n_tools"] = len(tool_subset(env, task))
        ok.append(task)
        print(f"OK {tid} n={n} segs={len(task['segments'])} tpls={tpls} tools={task['meta']['segmented']['n_tools']}",
              flush=True)
    write_jsonl(out_root / "compiled.jsonl", ok)
    write_jsonl(out_root / "pre_gate_rejected.jsonl", rej)
    stat = {"n_ok": len(ok), "n_rej": len(rej), "rej_stage": dict(Counter(r["stage"] for r in rej)),
            "wall_s": round(time.time() - t0, 1), "llm_calls": llm.n_calls, "args": {k: getattr(a, k) for k in
                                                                                     ("n", "min_steps", "max_steps", "seed")}}
    (out_root / "gen_stats.json").write_text(json.dumps(stat, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stat, ensure_ascii=False))
    env.close()
    return 0


def cmd_solve(a) -> int:
    out_root = Path(a.out_root).resolve()
    _env_roots(out_root)
    from .llm import llm_from_args
    from .registry import load_pool, make_env, read_jsonl
    tasks = read_jsonl(out_root / (a.tasks or "accepted.jsonl"))
    caps = load_pool()[0]
    path = out_root / f"solve_{a.tag}.jsonl"
    done = set()
    if path.exists() and a.resume:
        done = {(r["task_id"], r["k"]) for r in read_jsonl(path) if not r.get("error")}
    jobs = [(t, k) for t in tasks for k in range(a.k) if (t["task_id"], k) not in done]
    lock = threading.Lock()

    def worker(wi: int) -> None:
        env = make_env(tasks, caps, include_pool=False)
        llm = llm_from_args(a, log_dir=out_root / "llm_logs" / f"solve_{a.tag}_w{wi}")
        while True:
            with lock:
                if not jobs:
                    break
                t, k = jobs.pop(0)
            try:
                r = solve_segmented(env, t, llm, temperature=a.temperature + 0.2 * k)
            except Exception as e:  # noqa: BLE001
                r = {"task_id": t["task_id"], "success": False, "error": f"{type(e).__name__}: {e}"[:300],
                     "calls": [], "n_calls": 0, "failed": []}
            r.update({"k": k, "model": a.model, "gold_n_actions": t["meta"]["gold_n_actions"],
                      "n_segments": len(t["segments"]), "family": t["family"]})
            with lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            print(json.dumps({x: r.get(x) for x in ("task_id", "k", "success", "n_calls", "first_fail_seg", "error")},
                             ensure_ascii=False), flush=True)
        env.close()

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(a.workers)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    return 0


def cmd_rejudge(a) -> int:
    """Solving ran on the pre-gate versions: replay the recorded calls by segment on the pooled versions (gate patches
    may have added checks) and judge again. The original file is kept as .pre_gate."""
    out_root = Path(a.out_root).resolve()
    _env_roots(out_root)
    from .registry import load_pool, make_env, read_jsonl, write_jsonl
    tasks = {t["task_id"]: t for t in read_jsonl(out_root / "accepted.jsonl")}
    env = make_env(list(tasks.values()), load_pool()[0], include_pool=False)
    path = out_root / f"solve_{a.tag}.jsonl"
    rows = read_jsonl(path)
    path.with_suffix(".jsonl.pre_gate").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    n_flip = 0
    for r in rows:
        t = tasks.get(r["task_id"])
        if t is None or r.get("error"):
            continue
        by = [[{"name": c["tool"], "arguments": c["args"]} for c in r["calls"] if c["seg"] == s["seg"]]
              for s in t["segments"]]
        v = replay_segments(env, t, by)
        v["fail_segs"] = sorted({x for x in (seg_of_label(t, f) for f in v["failed"]) if x} |
                                ({1} if any(not c["success"] for c in v["checkpoints"]) else set()))
        v["first_fail_seg"] = v["fail_segs"][0] if v["fail_segs"] else None
        n_flip += bool(v["success"]) != bool(r["success"])
        r.update({k: v[k] for k in ("success", "final_success", "progress", "failed", "checkpoints", "fail_segs",
                                    "first_fail_seg")}, rejudged=True)
    write_jsonl(path, rows)
    print(json.dumps({"rows": len(rows), "flipped": n_flip}))
    env.close()
    return 0


def _dist(xs: list) -> dict:
    if not xs:
        return {}
    xs = sorted(xs)
    return {"n": len(xs), "min": xs[0], "median": statistics.median(xs), "max": xs[-1],
            "mean": round(statistics.mean(xs), 2)}


def cmd_report(a) -> int:
    from .exp_long_tasks import FAIL_ZH, classify_failure
    from .registry import read_jsonl
    out_root = Path(a.out_root).resolve()
    src = out_root / (a.tasks or "accepted.jsonl")
    acc = read_jsonl(src) if src.exists() else []
    tmap = {t["task_id"]: t for t in acc}
    rep: dict = {"tasks": {"n": len(acc), "gold_n": _dist([t["meta"]["gold_n_actions"] for t in acc]),
                           "gold_n_hist": dict(sorted(Counter(t["meta"]["gold_n_actions"] for t in acc).items())),
                           "n_segments": dict(Counter(len(t["segments"]) for t in acc)),
                           "templates": dict(Counter(x for t in acc for x in t["meta"]["segmented"]["templates"])),
                           "n_tools": _dist([t["meta"]["segmented"].get("n_tools") or 0 for t in acc]),
                           "n_apps": _dist([len(t["meta"]["segmented"]["apps"]) for t in acc]),
                           "n_cross_checks": sum(1 for t in acc for x in t["expect"][0].get("xchecks") or []
                                                 if x.get("type") == JX.CROSS_TYPE)},
           "models": {}}
    all_ok: dict[str, dict[str, bool]] = {}
    for p in sorted(out_root.glob("solve_*.jsonl")):
        tag = p.stem[6:]
        rows = {}
        for r in read_jsonl(p):
            rows[(r["task_id"], r["k"])] = r
        rows = [r for r in rows.values() if r["task_id"] in tmap]
        good = [r for r in rows if not r.get("error")]
        fails = [r for r in good if not r["success"]]
        by_task: dict[str, list] = {}
        for r in good:
            by_task.setdefault(r["task_id"], []).append(r["success"])
        all_ok[tag] = {t: all(v) for t, v in by_task.items()}
        cl = [classify_failure(r, tmap[r["task_id"]]) for r in fails]
        rep["models"][tag] = {
            "runs": len(rows), "errors": len(rows) - len(good),
            "pass@1": round(sum(r["success"] for r in good) / max(1, len(good)), 3),
            "pass@k": round(sum(any(v) for v in by_task.values()) / max(1, len(by_task)), 3),
            "final_only_pass@1": round(sum(r.get("final_success", False) for r in good) / max(1, len(good)), 3),
            "seg1_checkpoint_pass": round(sum(bool(r.get("checkpoints")) and r["checkpoints"][0]["success"]
                                              for r in good) / max(1, len(good)), 3),
            "by_n_segments": {n: f"{sum(r['success'] for r in good if r['n_segments'] == n)}/"
                                 f"{sum(1 for r in good if r['n_segments'] == n)}" for n in sorted({r['n_segments'] for r in good})},
            "first_fail_seg": dict(Counter(str(r.get("first_fail_seg")) for r in fails)),
            "any_fail_seg": dict(Counter(str(s) for r in fails for s in r.get("fail_segs") or [])),
            "cross_failed": sum(any("cross_" in f for f in r["failed"]) for r in fails),
            "failures_primary": {FAIL_ZH[k]: v for k, v in Counter(c["primary"] for c in cl).most_common()},
            "failures_any": {FAIL_ZH[k]: v for k, v in Counter(x for c in cl for x in c["labels"]).most_common()},
            "calls": _dist([r["n_calls"] for r in good]),
            "all_k_correct_tasks": sum(all(v) for v in by_task.values()),
        }
    rep["too_easy"] = {tag: sorted(t for t, v in d.items() if v) for tag, d in all_ok.items()}
    rep["too_easy_n"] = {tag: len(v) for tag, v in rep["too_easy"].items()}
    (out_root / f"report{'' if not a.tasks else '_' + Path(a.tasks).stem}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    return 0


def main(argv=None) -> int:
    from .llm import add_llm_args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("gen", "solve", "report", "rejudge"))
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--min-steps", type=int, default=15)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    add_llm_args(ap)
    a = ap.parse_args(argv)
    return {"gen": cmd_gen, "solve": cmd_solve, "report": cmd_report, "rejudge": cmd_rejudge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
