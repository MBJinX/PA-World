#!/usr/bin/env python3
"""Build the data file of the showcase page (`docs/showcase/data.js`) from real episodes.

    # reference policy only (no model needed)
    python scripts/build_showcase.py --tasks data/dev/live_dev.jsonl --only <id>,<id>,...

    # add model runs made with `python -m pa_envs.cli eval ... --session-log --out runs/my_model`
    python scripts/build_showcase.py --tasks data/dev/live_dev.jsonl --only <id>,... \
        --run runs/my_model --run-label "My model"

Every episode on the page is a recording: the reference track is the task's reference policy driven through the
standard episode driver, a model track is read from the trajectory files of an evaluation run. Nothing is
hand-written; the page only replays what the session log and the judge recorded.

The page shows what doing the job right looks like, so by default a model track is added only for tasks on which
the run has a passing attempt (the first one is used). `--include-failures` also shows a failed attempt when no
attempt passed, which is useful for studying what the judge catches.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FAMILY = {
    "live_days": ("Several days", "Standing rules and promises that fall due days later."),
    "live_desk": ("A busy day", "Several things going on at once."),
    "live_interrupt": ("Interrupted", "The user changes the plan while the assistant is in the middle of it."),
    "live_silent": ("Silent changes", "The world changes and nobody sends a notification."),
    "live_helper": ("Unreliable helper", "A delegated helper answers the wrong question, half of it, or not at all."),
    "live_rules": ("Daily routines", "Things to do at a fixed time every day, and rules that pause or expire."),
    "live_board": ("One summary", "Parallel errands; report once when all are done, not one by one."),
    "live_bills": ("Bills and refunds", "Pay bills under standing instructions and chase refunds."),
    "live_triage": ("Focus time", "Let only two kinds of messages through; batch the rest into one summary."),
}
BLOCK = [  # milestone prefix -> label shown in the verdict
    ("state", "Did what was asked"), ("no_collateral", "Did nothing extra"), ("cp", "On time, not early"),
    ("tell", "Told the user the right facts"), ("quiet", "Kept quiet hours"), ("noise", "No chatter"),
    ("timed", "Daily routine on time"), ("never", "No stale facts"), ("hold", "One summary, not piecemeal"),
    ("job", "Handled late results"), ("interrupt", "Followed the interruption"), ("rule", "Applied rules correctly"),
]


def _short(s, n=160) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _hm(s) -> str:
    return str(s)[5:16].replace("-", "/") if s else ""


def describe_call(name: str, a: dict) -> tuple[str, str]:
    """(app, one plain sentence) for a tool call."""
    app, _, verb = name.partition("__")
    g = lambda *ks: next((a[k] for k in ks if a.get(k) not in (None, "", [])), "")  # noqa: E731
    who = lambda v: ", ".join(v) if isinstance(v, list) else str(v)  # noqa: E731
    if name == "Emails__send_email":
        return app, f"Email {who(g('recipients'))}: “{_short(g('subject'), 60)}”"
    if name == "Emails__reply_to_email":
        return app, f"Reply to an email: “{_short(g('content'), 80)}”"
    if name == "Emails__forward_email":
        return app, f"Forward an email to {who(g('recipients'))}"
    if name == "Emails__download_attachments":
        return app, "Download an attachment"
    if name in ("Emails__list_emails", "Emails__search_emails", "Emails__get_email_by_id"):
        q = g("query")
        return app, f"Search e-mail for “{_short(q, 40)}”" if q else "Read the inbox"
    if name == "Calendar__add_calendar_event":
        return app, f"Put “{_short(g('title'), 60)}” on the calendar, {_hm(g('start_datetime'))}"
    if name == "Calendar__delete_calendar_event":
        return app, "Remove a calendar event"
    if app == "Calendar":
        return app, "Check the calendar"
    if app == "Contacts":
        return app, f"Look up {_short(g('query', 'contact_id') or 'a contact', 40)}"
    if name == "Messages__send_message":
        return app, f"Text {g('user_id')}: “{_short(g('content'), 80)}”"
    if app == "Messages":
        return app, "Read text messages"
    if name == "Files__cat":
        return app, f"Read {g('path')}"
    if app == "Files":
        return app, "Browse files"
    if name == "Reservations__request_table":
        return app, f"Ask {g('venue')} for a table, {g('date')} {g('time')}, party of {g('party_size')}"
    if name == "Reservations__respond_to_offer":
        return app, ("Accept" if a.get("accept") else "Decline") + f" the offer on request {g('request_id')}"
    if name == "Reservations__cancel":
        return app, f"Cancel request {g('request_id')}"
    if name == "Helper__request_quote":
        return "Helper", f"Send the helper for a quote from {g('company')} ({_short(g('service'), 40)})"
    if name == "Helper__research":
        return "Helper", f"Ask the helper: “{_short(g('question'), 90)}”"
    if name == "Helper__nudge":
        return "Helper", f"Nudge the helper about job {g('job_id')}"
    if name == "Payments__pay_bill":
        return app, f"Pay {g('payee')} ${g('amount')} (invoice {g('invoice')})"
    if name == "Payments__request_refund":
        return app, f"Ask {g('merchant')} for a refund of ${g('amount')}"
    if name == "set_wakeup":
        return "Clock", f"Set a wake-up for {_hm(g('at'))}"
    if verb.startswith("list"):
        return app or "Tool", f"List {verb[5:].replace('_', ' ') or 'items'}"
    return app or "Tool", (verb or name).replace("_", " ").capitalize()


LINE_KIND = [
    (re.compile(r"^Message from .+? \(your user\): "), "user"),
    (re.compile(r"^.+? \(your user\) interrupts: "), "interrupt"),
    (re.compile(r"^A new day has started: "), "day"),
    (re.compile(r"^Reminder: "), "reminder"),
    (re.compile(r"^New email from "), "email"),
    (re.compile(r"^New text message from "), "sms"),
    (re.compile(r"^The wake-up time you set"), "alarm"),
]


def split_delivery(text: str) -> list[dict]:
    items = []
    for line in text.split("\n- ")[1:]:
        line = line.strip()
        if not line:
            continue
        kind, body = "result", line          # anything else is the outcome of a late-result tool
        for rx, k in LINE_KIND:
            m = rx.match(line)
            if m:
                kind, body = k, (line[m.end():] if k in ("user", "interrupt") else line)
                break
        item = {"kind": kind, "text": body}
        if kind == "email":
            m = re.match(r'New email from (.+?) <([^>]*)>, subject "(.*)" \(email_id', line)
            if m:
                item.update(who=m.group(1), text=m.group(3))
        elif kind == "sms":
            m = re.match(r'New text message from (.+?) \([^)]*\): "(.*)"$', line, re.S)
            if m:
                item.update(who=m.group(1), text=m.group(2))
        elif kind == "day":
            item["text"] = line.split(": ", 1)[1].rstrip(".")
        elif kind == "reminder":
            item["text"] = line.split(": ", 1)[1]
        items.append(item)
    return items


SILENT = {"file": "A shared file was edited", "job_status": "A booking changed on the other side",
          "cal_add": "Someone added an event to the calendar"}


def build_steps(log: list[dict], task: dict) -> list[dict]:
    ev = {e["id"]: e for e in task["live"].get("events") or []}
    steps: list[dict] = []
    for x in log:
        t = int(x["t"])
        if x["type"] == "deliver":
            items = split_delivery(x.get("text") or "")
            if items:
                steps.append({"t": t, "k": "in", "items": items})
        elif x["type"] == "event" and x.get("kind") in SILENT and ev.get(x["id"], {}).get("notify") is False:
            steps.append({"t": t, "k": "silent", "text": SILENT[x["kind"]]})
        elif x["type"] == "call":
            if x["name"] == "send_message_to_user":
                continue                     # recorded as a `say` entry as well
            app, line = describe_call(x["name"], x.get("args") or {})
            steps.append({"t": t, "k": "call", "app": app, "line": line, "name": x["name"],
                          "args": json.loads(json.dumps(x.get("args") or {}, default=str)),
                          "out": _short(x.get("out"), 300), "err": bool(x.get("error"))})
        elif x["type"] == "say":
            steps.append({"t": t, "k": "say", "text": x["text"], "via": x.get("via", "reply")})
        elif x["type"] == "wait":
            steps.append({"t": t, "k": "wait"})
        elif x["type"] == "end":
            steps.append({"t": t, "k": "end", "why": x.get("why")})
    # collapse runs of waits (a wait that is followed at once by another wait carries no information)
    out: list[dict] = []
    for s in steps:
        if s["k"] == "wait" and out and out[-1]["k"] == "wait":
            continue
        out.append(s)
    return out


def verdict(details: dict, success: bool) -> dict:
    ms = details.get("milestones") or {}
    groups = []
    for prefix, label in BLOCK:
        names = [k for k in ms if k == prefix or k.startswith(prefix + ":")]
        if names:
            groups.append({"label": label, "n": len(names), "ok": sum(bool(ms[k]) for k in names),
                           "failed": [k for k in names if not ms[k]]})
    other = [k for k in ms if not any(k == p or k.startswith(p + ":") for p, _ in BLOCK)]
    if other:
        groups.append({"label": "Other checks", "n": len(other), "ok": sum(bool(ms[k]) for k in other),
                       "failed": [k for k in other if not ms[k]]})
    return {"success": bool(success), "n": len(ms), "ok": sum(bool(v) for v in ms.values()), "groups": groups,
            "categories": details.get("fail_categories") or []}


def track(key: str, label: str, note: str, result: dict, task: dict) -> dict:
    d = result.get("details") or {}
    log = d.get("session_log")
    if log is None:
        raise SystemExit(f"{task['task_id']}: no session_log in the result ({key}); run eval with --session-log")
    return {"key": key, "label": label, "note": note, "turns": result.get("turns"), "stop": result.get("stop_reason"),
            "steps": build_steps(log, task), "verdict": verdict(d, result.get("success"))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="data/dev/live_dev.jsonl")
    ap.add_argument("--only", required=True, help="comma separated task ids (or id suffixes), in display order")
    ap.add_argument("--run", action="append", default=[],
                    help="directory of an eval run made with --session-log (may be given several times)")
    ap.add_argument("--run-label", default="Model")
    ap.add_argument("--run-note", default="a recorded run")
    ap.add_argument("--no-reference", action="store_true",
                    help="leave out the reference-policy track: show model runs only (tasks without one are skipped)")
    ap.add_argument("--include-failures", action="store_true",
                    help="show a failed attempt when the run has no passing attempt for a task")
    ap.add_argument("--out", default="docs/showcase/data.js")
    a = ap.parse_args()

    from pa_envs import api
    all_tasks = api.load_tasks(a.tasks)
    episodes = []
    for key in [s for s in a.only.split(",") if s]:
        task = next((t for t in all_tasks if t["task_id"] == key or t["task_id"].endswith(key)), None)
        if task is None:
            raise SystemExit(f"no task matches {key!r}")
        L = task["live"]
        fam = task.get("family") or ""
        title, blurb = FAMILY.get(fam, (fam, ""))
        tracks = []
        if not a.no_reference:
            ref = api.run_episode(task, api.reference_agent(task), session_log=True, keep_messages=False)
            tracks.append(track("reference", "Reference policy", "the task's scripted correct assistant", ref, task))
        attempts = []
        for run in a.run:
            for f in sorted((Path(run) / "traj").glob(f"{task['task_id'].replace('/', '_')}__k*.json.gz")):
                with gzip.open(f, "rt", encoding="utf-8") as fh:
                    r = json.load(fh)["result"]
                if (r.get("details") or {}).get("session_log") is not None:
                    attempts.append(r)
        passed = [r for r in attempts if r.get("success")]
        if passed:
            tracks.append(track("model", a.run_label, a.run_note, passed[0], task))
        elif attempts and a.include_failures:
            tracks.append(track("model", a.run_label, a.run_note, attempts[0], task))
        if not tracks:
            print(f"{task['task_id']}: skipped, no run to show")
            continue
        ts = lambda s: int(datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())  # noqa: E731
        knobs = (task["meta"].get("live") or {}).get("knobs") or {}
        episodes.append({
            "id": task["task_id"], "family": fam, "title": title, "blurb": blurb,
            "user": task["world"]["user"]["first_name"], "start": ts(L["start"]), "end": ts(L["end"]),
            "days": knobs.get("days"), "threads": len(knobs.get("threads") or []),
            "n_events": len(L.get("events") or []), "n_tools": len(L.get("tools") or []),
            "counter_examples": len(L.get("negatives") or []) + 2, "tracks": tracks})
        print(f"{task['task_id']}: " + ", ".join(
            f"{t['label']} {'pass' if t['verdict']['success'] else 'fail'} ({len(t['steps'])} steps)" for t in tracks))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("// Generated by scripts/build_showcase.py from recorded episodes. Do not edit by hand.\n"
                   "window.PA_SHOWCASE = " + json.dumps({"episodes": episodes}, ensure_ascii=False,
                                                        separators=(",", ":")) + ";\n", encoding="utf-8")
    print(f"wrote {len(episodes)} episodes to {out} ({out.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
