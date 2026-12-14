"""Polling counts: `pa_common.count_wait_polling` and its wiring into the rollout / dump.

Terms: empty wake-up = the assistant wakes up on a timer and the environment says "nothing new has come in";
strict consecutive empty wait = after an empty wake-up it does nothing, waits again and gets another empty wake-up;
list-then-wait = only read-only queries in between. The five counts: wait_calls / wait_minutes_calls /
empty_wakeup_calls / empty_wakeup_wait_loops / empty_wakeup_poll_loops.

Covered:
- the pure function: how each count is counted; the streak rule (length 2 -> 1, length 5 -> 4, length 1 -> 0, two
  streaks separated by a real message are counted separately); the list-then-wait variant (written in two turns /
  in parallel in one turn / mixed with strict steps, each step in its own count); a legitimate wait(until=deadline)
  is not counted; the edge cases (parallel calls, until together with minutes, a block that cannot be parsed
  between two empty wake-ups, a failed wait followed by another wait, an episode that ends in the middle of a
  streak, an unknown tool)
- identical, on random episodes, to a second implementation that literally "cuts the streaks first, then adds
  streak - 1"
- which tools count as read-only; the wording of the empty wake-up notice is still in the environment source
- conversation record -> episode summary (both notations: the trace of a training dump and the messages of an
  evaluation)
- rollout wiring (in-process fake environment, no ARE package needed): the five counts; agreement with a recount
  from the dump trace; when the turn limit is hit, the last empty wake-up, which is not added to the conversation,
  is not counted; episodes with perturbed tool names are counted by the real names; an environment without a wait
  tool and a placeholder sample that could not be opened have all five counts at 0
- the change does not touch the token stream: the same episodes are identical to the pa_rollout before the change
  (the reference is git HEAD, or the file EW_HEAD_ROLLOUT points to)
- event-driven tasks on a real pool_server (needs the ARE package): the training rollout, a recount from the dump
  trace and a recount from the conversation of the evaluation driver agree
- a dump record always carries the five counts and empty_wait_penalty (checked on the syntax tree of
  pa_agent_loop.py; the verl-level check is in test_empty_wait_penalty.py)
"""

from __future__ import annotations

import ast
import asyncio
import dataclasses
import importlib.util
import json
import os
import random
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from conftest import RECIPES_DIR, PA_WORLD_DIR, tool_call_text

from pa_mix.pa_common import (  # noqa: E402
    EMPTY_WAKEUP_MARK,
    PARSE_ERROR_MSG,
    WAIT_POLL_KEYS,
    WAIT_POLL_MIN_KEYS,
    PAMixConfig,
    count_wait_polling,
    count_wait_polling_minutes,
    is_read_only_tool,
    wait_kind,
    wait_turns_from_messages,
)
from pa_mix.pa_rollout import run_episode  # noqa: E402

EXEC = ThreadPoolExecutor(max_workers=4)
E, M = "empty", "msg"
W30 = ("wait", {"minutes": 30})
W0 = ("wait", {})
WU = ("wait", {"until": "2026-01-05 17:00:00"})
LIST = ("Helper__list_jobs", {})
READ = ("Emails__get_email_by_id", {"email_id": "e1"})
SEND = ("Emails__send_email", {"recipients": ["a@x.com"], "subject": "s", "content": "c"})
SAY = ("send_message_to_user", {"text": "done"})
ALARM = ("set_wakeup", {"at": "2026-01-05 17:00:00"})


def t(*calls, wake="", other=False):
    return {"calls": list(calls), "other": other, "wake": wake}


def text(wake=""):
    """Plain-text reply (in an event-driven task = a message to the user)."""
    return {"calls": [], "other": True, "wake": wake}


def n(turns):
    c = count_wait_polling(turns)
    assert tuple(c) == WAIT_POLL_KEYS and all(isinstance(v, int) for v in c.values())
    return (c["wait_calls"], c["wait_minutes_calls"], c["empty_wakeup_calls"], c["empty_wakeup_wait_loops"],
            c["empty_wakeup_poll_loops"])


# ============================================================================== pure function: each count

def test_empty_trajectory_all_zero():
    assert n([]) == (0, 0, 0, 0, 0)
    assert n([text()]) == (0, 0, 0, 0, 0)
    assert n([t(SEND), t(READ), text()]) == (0, 0, 0, 0, 0)


def test_wait_calls_and_minutes_forms():
    # all three forms count as wait_calls; only the one with minutes counts as wait_minutes_calls
    assert n([t(W0, wake=M), t(WU, wake=M), t(W30, wake=M)]) == (3, 1, 0, 0, 0)
    assert wait_kind({}) == "bare" and wait_kind({"until": "2026-01-05 17:00:00"}) == "until"
    assert wait_kind({"minutes": 30}) == "minutes" and wait_kind('{"minutes": 30}') == "minutes"
    assert wait_kind("") == "bare" and wait_kind(None) == "" and wait_kind("[1]") == "" and wait_kind("not json") == ""
    # same rule as LiveSession._wait in the environment: a non-empty until wins; minutes equal to 0 or wrongly given
    # as a string still counts as "with minutes"; None / an empty string does not
    assert wait_kind({"until": "2026-01-05 17:00:00", "minutes": 30}) == "until"
    assert wait_kind({"until": "", "minutes": 30}) == "minutes" and wait_kind({"until": None, "minutes": 5}) == "minutes"
    assert wait_kind({"minutes": 0}) == "minutes" and wait_kind({"minutes": "soon"}) == "minutes"
    assert wait_kind({"minutes": None}) == "bare" and wait_kind({"minutes": ""}) == "bare"
    both = ("wait", {"until": "2026-01-05 17:00:00", "minutes": 30})
    assert n([t(both, wake=E), t(both, wake=E)]) == (2, 0, 2, 1, 0)       # both given: not minutes, still a streak
    # arguments that are not a JSON object: a wait call, but none of the three forms
    assert n([t(("wait", "[1, 2]")), t(("wait", None))]) == (2, 0, 0, 0, 0)
    # two parallel waits in one turn: two calls, one empty wake-up
    assert n([t(W30, W30, wake=E)]) == (2, 2, 1, 0, 0)


def test_empty_wakeups_counted_whatever_came_before():
    # an empty wake-up can follow wait(minutes) / wait(until) / a bare wait (an earlier wake-up time arrives) /
    # a plain-text reply
    assert n([t(W30, wake=E), t(SEND), t(WU, wake=E), t(SEND), t(W0, wake=E), t(SEND), text(wake=E)]) == (3, 1, 4, 0, 0)


# ============================================================================== pure function: the streak rule

@pytest.mark.parametrize("length,want", [(1, 0), (2, 1), (3, 2), (5, 4), (40, 39)])
def test_streak_length_adds_length_minus_one(length, want):
    turns = [t(SEND)] + [t(W30, wake=E)] * length + [t(SEND), text()]
    assert n(turns) == (length, length, length, want, 0)


def test_two_streaks_split_by_real_message():
    one = [t(W30, wake=E)] * 7
    assert n(one) == (7, 7, 7, 6, 0)
    # the wait after the 3rd empty wake-up brings a real e-mail: a streak of 3, then a streak of 4, counted
    # separately as 2 + 3, not 6
    split = [t(W30, wake=E)] * 3 + [t(W30, wake=M)] + [t(W30, wake=E)] * 4
    assert n(split) == (8, 8, 7, 2 + 3, 0)
    # after the real message the model does some work and then polls again: two streaks as well
    split2 = [t(W30, wake=E)] * 3 + [t(W30, wake=M), t(READ), t(SEND)] + [t(W30, wake=E)] * 4
    assert n(split2) == (8, 8, 7, 2 + 3, 0)


def test_work_between_empty_wakeups_breaks_streak():
    for mid in ([t(SEND)], [t(SAY)], [t(ALARM)], [text()], [t(READ), t(SEND)], [t(("Helper__research", {"topic": "x"}))],
                [t(("Shopping__checkout", {}))], [t(SEND, W30)]):
        if mid[-1]["calls"] and mid[-1]["calls"][-1] == W30:      # a write and a wait in the same turn
            turns = [t(W30, wake=E)] + [dict(mid[0], wake=E)]
        else:
            turns = [t(W30, wake=E)] + mid + [t(W30, wake=E)]
        c = count_wait_polling(turns)
        assert c["empty_wakeup_calls"] == 2 and c["empty_wakeup_wait_loops"] == 0 and c["empty_wakeup_poll_loops"] == 0, mid
    # set_wakeup + a bare wait in the same turn: neither "wait only" nor read-only, so not counted
    assert n([t(W30, wake=E), t(ALARM, W0, wake=E)]) == (2, 1, 2, 0, 0)


def test_legit_wait_until_deadline_not_counted():
    # a legitimate wait(until=deadline) in a successful episode: one empty wake-up at the deadline, then work
    # -> both loop counts are 0
    ok = [t(READ), t(SEND), t(WU, wake=E), t(READ), t(SEND), t(SAY), t(W0, wake=M), t(SEND), text()]
    assert n(ok) == (2, 0, 1, 0, 0)
    # one wait for each of two deadlines, with work in between: still 0
    assert n([t(WU, wake=E), t(SEND), t(WU, wake=E), t(SEND), text()]) == (2, 0, 2, 0, 0)
    # only real consecutive empty waits count (wake up, do nothing, wait(until) again, another empty wake-up),
    # whatever the form of the wait
    assert n([t(WU, wake=E), t(WU, wake=E), t(SEND)]) == (2, 0, 2, 1, 0)
    assert n([t(W0, wake=E), t(W0, wake=E), t(W0, wake=E)]) == (3, 0, 3, 2, 0)


# ============================================================================== pure function: list-then-wait

def test_poll_variant_separate_from_strict():
    # wait(30) -> list_jobs -> wait(30), written in two turns
    assert n([t(W30, wake=E), t(LIST), t(W30, wake=E)]) == (2, 2, 2, 0, 1)
    # written in parallel in one turn (in either order)
    assert n([t(W30, wake=E), t(LIST, W30, wake=E)]) == (2, 2, 2, 0, 1)
    assert n([t(W30, wake=E), t(W30, LIST, wake=E)]) == (2, 2, 2, 0, 1)
    # several queries, then wait
    assert n([t(W30, wake=E), t(LIST), t(READ, LIST), t(W30, wake=E)]) == (2, 2, 2, 0, 1)
    # mixed streak: strict, list-then-wait, strict; each step goes into exactly one count, and together they are
    # streak - 1 of these 4 empty wake-ups
    mixed = [t(W30, wake=E), t(W30, wake=E), t(LIST), t(W30, wake=E), t(W30, wake=E)]
    assert n(mixed) == (4, 4, 4, 2, 1)
    # list-then-wait polling with 5 empty wake-ups -> 4
    assert n([t(W30, wake=E)] + [t(LIST), t(W30, wake=E)] * 4) == (5, 5, 5, 0, 4)
    # a real message arrives after the query: not counted
    assert n([t(W30, wake=E), t(LIST, wake=M), t(W30, wake=E)]) == (2, 2, 2, 0, 0)
    assert n([t(W30, wake=E), t(LIST), t(W30, wake=M), t(W30, wake=E)]) == (3, 3, 2, 0, 0)
    # a write follows the query: not counted
    assert n([t(W30, wake=E), t(LIST), t(SEND), t(W30, wake=E)]) == (2, 2, 2, 0, 0)
    assert n([t(W30, wake=E), t(LIST, SEND, W30, wake=E)]) == (2, 2, 2, 0, 0)


def test_read_only_rule():
    for name in ("Helper__list_jobs", "Emails__list_emails", "Emails__get_email_by_id", "Calendar__search_events",
                 "Messages__read_conversation", "Files__cat", "Files__ls", "Shopping__view_cart", "Payments__find_bill",
                 "Messages__lookup_user_id", "Reservations__list_requests", "Payments__LIST_payments"):
        assert is_read_only_tool(name), name
    for name in ("wait", "set_wakeup", "send_message_to_user", "list_jobs", "", "__list", "Helper__research",
                 "Helper__nudge", "Helper__request_quote", "Shopping__checkout", "Travel__check_in", "Emails__send_email",
                 "Emails__download_attachments", "Files__mkdir", "Reminders__set_remind_before", "Photos__getaway",
                 "Calendar__listing_create", "Reservations__cancel", "Payments__pay_bill"):
        assert not is_read_only_tool(name), name
    # the ARE write tools declared by the package itself: none of them may be taken for read-only
    from pa_envs.scenarios.are_pa.families import WRITE_TOOLS
    assert not [w for w in WRITE_TOOLS if is_read_only_tool(w)]


# ============================================================================== pure function: edge cases

def test_parse_error_between_waits_breaks():
    bad = {"calls": [], "other": True, "wake": ""}                 # only a block that cannot be parsed
    assert n([t(W30, wake=E), bad, t(W30, wake=E)]) == (2, 2, 2, 0, 0)
    # the wait is parsed but another block of the same turn is not: the streak breaks as well
    assert n([t(W30, wake=E), t(W30, wake=E, other=True)]) == (2, 2, 2, 0, 0)
    assert n([t(W30, wake=E), t(LIST, other=True), t(W30, wake=E)]) == (2, 2, 2, 0, 0)
    # a new streak starts after the break
    assert n([t(W30, wake=E), bad, t(W30, wake=E), t(W30, wake=E)]) == (3, 3, 3, 1, 0)


def test_failed_wait_then_wait_still_strict():
    # a wait with a bad argument is rejected by the environment: no waiting and no wake-up message; the wait of the
    # next turn gets the empty wake-up. Both turns hold only a wait, so this is a strict consecutive empty wait
    bad_wait = ("wait", {"minutes": "soon"})
    assert n([t(W30, wake=E), t(bad_wait), t(W30, wake=E)]) == (3, 3, 2, 1, 0)


def test_episode_ends_mid_streak():
    # the turn limit is hit: no wake-up message enters the conversation after the wait of the last turn -> what is
    # there is counted, nothing is added or removed
    assert n([t(W30, wake=E), t(W30, wake=E), t(W30)]) == (3, 3, 2, 1, 0)
    assert n([t(W30, wake=E), t(W30)]) == (2, 2, 1, 0, 0)
    assert n([t(W30, wake=E), t(LIST), t(W30)]) == (2, 2, 1, 0, 0)


def test_unknown_tool_is_not_wait():
    # the rollout records a call outside the tool list with an empty name: it is not a wait call, and it breaks a
    # streak when it sits between two empty wake-ups
    assert n([t(("", {"minutes": 30}))]) == (0, 0, 0, 0, 0)
    assert n([t(W30, wake=E), t(("", {})), t(W30, wake=E)]) == (2, 2, 2, 0, 0)


# ============================================================================== check against a literal implementation

def _literal(turns):
    """Reference implementation written literally from the definition: join the empty wake-ups into streaks when
    only turns with wait (or wait + read-only queries) lie between them, then add streak - 1 for each streak."""
    def cls(tn):
        names = [c[0] for c in tn["calls"]]
        if tn["other"] or not names:
            return "other"
        if all(x == "wait" for x in names):
            return "wait"
        if all(x == "wait" or is_read_only_tool(x) for x in names):
            return "poll"
        return "other"

    wakes = []                      # [(is it an empty wake-up, classes of the turns since the previous wake-up)]
    between: list[str] = []
    for tn in turns:
        between.append(cls(tn))
        if tn["wake"]:
            wakes.append((tn["wake"] == E, between))
            between = []

    def streak_sum(ok):
        total, length = 0, 0
        for i, (is_empty, mids) in enumerate(wakes):
            joins = i > 0 and wakes[i - 1][0] and is_empty and ok(mids)
            if is_empty and joins:
                length += 1
            else:
                total += max(0, length - 1)
                length = 1 if is_empty else 0
        return total + max(0, length - 1)

    strict = streak_sum(lambda mids: all(x == "wait" for x in mids))
    either = streak_sum(lambda mids: all(x in ("wait", "poll") for x in mids))
    calls = [c for tn in turns for c in tn["calls"] if c[0] == "wait"]
    return {"wait_calls": len(calls), "wait_minutes_calls": sum(wait_kind(a) == "minutes" for _, a in calls),
            "empty_wakeup_calls": sum(e for e, _ in wakes), "empty_wakeup_wait_loops": strict,
            "empty_wakeup_poll_loops": either - strict}


def test_matches_literal_streak_reference_on_random_trajectories():
    rng = random.Random(20261201)
    pool = [W30, W30, W30, W0, WU, LIST, READ, SEND, SAY, ALARM, ("", {})]
    seen = {k: 0 for k in WAIT_POLL_KEYS}
    for _ in range(4000):
        turns = []
        for _ in range(rng.randint(0, 30)):
            r = rng.random()
            if r < 0.08:
                tn = text()
            elif r < 0.55:
                tn = t(W30)
            else:
                tn = t(*[rng.choice(pool) for _ in range(rng.randint(1, 3))], other=rng.random() < 0.05)
            has_wait = any(c[0] == "wait" for c in tn["calls"]) or not tn["calls"]
            tn["wake"] = rng.choice([E, E, E, M, ""]) if has_wait else rng.choice([M, "", "", ""])
            turns.append(tn)
        got = count_wait_polling(turns)
        assert got == _literal(turns), turns
        for k in seen:
            seen[k] += got[k]
    assert all(v > 500 for v in seen.values()), seen            # all five counts are really exercised


def test_empty_wakeup_mark_still_in_env_source():
    """An empty wake-up can only be recognized by its text: if the environment changes the notice, this fails first."""
    import pa_envs
    src = (Path(pa_envs.__file__).resolve().parent / "live" / "runtime.py").read_text(encoding="utf-8")
    assert src.count(EMPTY_WAKEUP_MARK) == 1 and EMPTY_WAKEUP_MARK == "nothing new has come in"


# ============================================================================== conversation record -> episode summary

EMPTY_TEXT = "[2026-01-05 09:30 UTC]\n- The wake-up time you set has arrived; nothing new has come in."
MAIL_TEXT = "[2026-01-05 09:40 UTC]\n- New email from Ana Ruiz: \"Quote\""


def _train_msgs():
    a = lambda *calls, **kw: {"role": "assistant", "content": "x", "turn": 0,  # noqa: E731
                              "tool_calls": [{"name": c, "arguments": json.dumps(args)} for c, args in calls], **kw}
    tool = {"role": "tool", "content": "ok"}
    wake = lambda s: {"role": "user", "content": s, "kind": "live_wake"}  # noqa: E731
    return [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "[t0]\n- hi " + EMPTY_WAKEUP_MARK},  # opening: not a wake-up
        a(W30), tool, wake(EMPTY_TEXT),
        a(W30), tool, wake(EMPTY_TEXT),
        a(LIST), tool,
        a(W30), tool, wake(EMPTY_TEXT),
        a(("Foo__list_x", {})), tool,                                   # not in the tool list
        a(W30), tool, wake(MAIL_TEXT),
        a(), {"role": "tool", "content": PARSE_ERROR_MSG},              # a block that cannot be parsed
        {"role": "assistant", "content": "On it.", "turn": 0}, {"role": "user", "content": "Yes, go ahead.", "kind": "consent"},
        a(("wait", {"until": "2026-01-05 17:00:00", "minutes": 5})), tool,
    ]


def test_turns_from_train_trace_and_eval_messages():
    tools = ["wait", "Helper__list_jobs", "Emails__send_email"]
    msgs = _train_msgs()
    turns = wait_turns_from_messages(msgs, tools)
    assert [x["wake"] for x in turns] == [E, E, "", E, "", M, "", "", ""]
    assert [x["other"] for x in turns] == [False, False, False, False, False, False, True, True, False]
    assert turns[4]["calls"][0][0] == ""                                 # a call outside the tool list gets an empty name
    assert count_wait_polling(turns) == {"wait_calls": 5, "wait_minutes_calls": 4, "empty_wakeup_calls": 3,
                                         "empty_wakeup_wait_loops": 1, "empty_wakeup_poll_loops": 1}
    # without a tool list a read-only-looking name is taken by its name (no extra list-then-wait: a real message
    # follows it)
    assert wait_turns_from_messages(msgs)[4]["calls"][0][0] == "Foo__list_x"
    # notation of the evaluation loop run_episode_v3: tool_calls wrapped in a function layer, user messages without
    # kind, the parse-error notice has tool_call_id=parse_error
    ev = []
    for m in msgs:
        m = dict(m)
        if m.get("kind") == "consent":
            continue
        m.pop("kind", None)
        m.pop("turn", None)
        if m["role"] == "assistant" and m.get("tool_calls"):
            m["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": c} for i, c in enumerate(m["tool_calls"])]
        if m["role"] == "tool" and m["content"] == PARSE_ERROR_MSG:
            m = {"role": "tool", "tool_call_id": "parse_error", "content": "(cleared)"}
        ev.append(m)
    assert count_wait_polling(wait_turns_from_messages(ev, tools)) == count_wait_polling(turns)
    assert wait_turns_from_messages([]) == [] and wait_turns_from_messages(None) == []


# ============================================================================== rollout wiring: in-process fake environment

TOOLS = [
    {"name": "Helper__list_jobs", "description": "List jobs.", "parameters": {"type": "object", "properties": {}}},
    {"name": "Emails__send_email", "description": "Send.", "parameters": {"type": "object", "properties": {
        "recipients": {"type": "array", "items": {"type": "string"}}, "subject": {"type": "string"},
        "content": {"type": "string"}}}},
    {"name": "send_message_to_user", "description": "Say.", "parameters": {"type": "object", "properties": {
        "text": {"type": "string"}}}},
    {"name": "set_wakeup", "description": "Alarm.", "parameters": {"type": "object", "properties": {
        "at": {"type": "string"}}}},
    {"name": "wait", "description": "Wait.", "parameters": {"type": "object", "properties": {
        "minutes": {"type": "integer"}, "until": {"type": "string"}}}},
]


class FakeHandle:
    """Stand-in for an event-driven session: live_poll answers from a given sequence ("E" empty wake-up / "M" real
    message / "" no message / "D" the event list is exhausted)."""
    base = "fake"

    def __init__(self, polls, live=True):
        self.observation = {"task": {"instruction": "[2026-01-05 09:00 UTC]\n- Dana: keep an eye on the quote.", "meta": {}},
                            "tools": TOOLS, "system_prompt": "You are Dana's assistant."}
        if live:
            self.observation["live"] = {"n_wake": 3, "text_with_wait": "drop"}
        self.polls = list(polls)
        self.calls: list[tuple] = []

    def call(self, name, args):
        self.calls.append((name, args))
        if name == "wait" and not isinstance(args.get("minutes", 1), int):
            return {"output": "Error: until must look like YYYY-MM-DD HH:MM:SS, minutes must be an integer", "error": True}
        return {"output": "Waiting." if name == "wait" else "ok", "error": False}

    def live_say(self, text):
        return None

    def live_poll(self):
        p = self.polls.pop(0) if self.polls else "D"
        msgs = {"E": [{"role": "user", "content": EMPTY_TEXT}], "M": [{"role": "user", "content": MAIL_TEXT}]}.get(p, [])
        return {"messages": msgs, "done": p == "D"}

    def verify(self, final_answer):
        return {"reward": 1.0, "success": True, "details": {}}

    def close(self):
        return None


class FakePool:
    env = "are_evolve"

    def __init__(self, polls, live=True):
        self.handle = FakeHandle(polls, live)

    def open(self, task_id, tries, **kw):
        self.open_kw = kw
        return self.handle


def live_cfg(**kw) -> PAMixConfig:
    return PAMixConfig.load({"live_text_with_wait": "drop", "live_turns_rule": "fixed", "max_turns": 40,
                             "open_fail_mode": "raise", **kw})


def roll(turns, polls, cfg=None, mod=None, script=None, live=True):
    Script = pytest.importorskip("scripted").Script
    s = script or Script(turns)
    pool = FakePool(polls, live)
    res = asyncio.run((mod or sys.modules["pa_mix.pa_rollout"]).run_episode(
        cfg=cfg or live_cfg(), pool=pool, task_id="are_evolve/fake", hooks=s.hooks(), prompt_length=10 ** 7,
        response_length=10 ** 7, executor=EXEC, fallback_messages=[{"role": "user", "content": "x"}]))
    return res, s, pool


def five(stats):
    return tuple(getattr(stats, k) for k in WAIT_POLL_KEYS)


def c(*calls):
    return {"calls": list(calls)}


def test_rollout_strict_polling_and_real_message_split():
    # 3 empty wake-ups (a streak of 3) -> a real e-mail -> handling it -> 4 empty wake-ups (a streak of 4) -> the
    # event list is exhausted
    turns = [c(W30)] * 4 + [c(SEND), c(SAY)] + [c(W30)] * 5
    polls = ["E", "E", "E", "M", "", ""] + ["E"] * 4 + ["D"]
    res, s, pool = roll(turns, polls)
    st = res.stats
    assert st.live and st.stop_reason == "answered" and st.live_done and st.assistant_turns == 11
    assert five(st) == (9, 9, 7, 2 + 3, 0)
    assert sum(EMPTY_WAKEUP_MARK in m["content"] for m in s.fb_train if m["role"] == "user") == 7
    assert [name for name, _ in pool.handle.calls].count("wait") == 9


def test_rollout_poll_variant_parallel_and_parse_error():
    garbled = {"calls": [], "text": "<tool_call>wait 30</tool_call>"}          # a block that cannot be parsed
    turns = [c(W30), c(LIST), c(W30), c(LIST, W30), c(W30), garbled, c(W30), c(("wait", {"minutes": "soon"})), c(W30),
             c(ALARM, W0), {"say": "Still nothing."}, c(WU), c(("wait", {"until": "2026-01-05 18:00:00", "minutes": 5}))]
    # what the environment answers after each turn (E empty wake-up / "" no message):
    polls = ["E", "", "E", "E", "E", "", "E", "", "E", "E", "E", "E", "D"]
    res, s, pool = roll(turns, polls)
    st = res.stats
    # 9 empty wake-ups; pair by pair: 1->2 list-then-wait (two turns), 2->3 list-then-wait (parallel in one turn),
    # 3->4 strict, 4->5 broken (a block that cannot be parsed), 5->6 strict (a bad wait that did not wait, then a
    # wait in the next turn), 6->7 broken (set_wakeup + wait), 7->8 broken (plain-text reply), 8->9 strict (only
    # wait(until)).
    # 10 wait calls; 7 with minutes (the one wrongly given as "soon" counts as with minutes; the bare one, the one
    # with only until and the one with both until and minutes do not).
    assert st.parse_errors == 1 and st.tool_errors == 1
    assert five(st) == (10, 7, 9, 3, 2)
    assert st.empty_wakeup_wait_loops + st.empty_wakeup_poll_loops <= st.empty_wakeup_calls - 1


def test_rollout_matches_recount_from_dump_trace():
    turns = [c(W30), c(LIST), c(W30), c(W30), c(SEND), c(W0), c(W30), c(("Foo__list_x", {})), c(W30), c(W0)]
    polls = ["E", "", "E", "E", "", "M", "E", "", "E", "D"]
    res, _, _ = roll(turns, polls, live_cfg(dump_trace=True))
    tr = res.dump_trace
    recount = count_wait_polling(wait_turns_from_messages(tr["messages"], tr["tools"]))
    assert recount == {k: getattr(res.stats, k) for k in WAIT_POLL_KEYS}
    # 5 empty wake-ups: 1->2 list-then-wait, 2->3 strict, 3-> broken (an e-mail is sent, a real e-mail arrives),
    # 4->5 broken (a call outside the tool list is not accepted, however read-only its name looks)
    assert five(res.stats) == (7, 5, 5, 1, 1) and res.stats.unknown_tool_calls == 1


def test_rollout_max_turns_last_wakeup_not_injected_not_counted():
    # turn limit 4: all four turns only wait and the environment answers with an empty wake-up four times; the last
    # one is not added to the conversation (nothing is generated after it) -> 3 empty wake-ups and 2 pairs counted
    res, s, pool = roll([c(W30)] * 10, ["E"] * 10, live_cfg(max_turns=4))
    st = res.stats
    assert st.stop_reason == "max_turns" and st.assistant_turns == 4 and len(pool.handle.polls) == 6
    assert five(st) == (4, 4, 3, 2, 0)
    assert sum(EMPTY_WAKEUP_MARK in m["content"] for m in s.fb_train if m["role"] == "user") == 3


def test_rollout_legit_wait_until_in_successful_episode():
    turns = [c(SEND), c(WU), c(LIST), c(SEND), c(SAY), c(W0)]
    res, _, _ = roll(turns, ["", "E", "", "", "", "D"])
    assert res.stats.success and res.stats.stop_reason == "answered"
    assert five(res.stats) == (2, 0, 1, 0, 0)


def test_rollout_tool_alias_counts_by_real_name():
    """Episode with perturbed tool / parameter names: the model uses the aliases (wait and minutes are both
    renamed); the counts go by the real names."""
    Script = pytest.importorskip("scripted").Script
    from test_tool_alias import AliasScript
    cfg = live_cfg(tool_alias_p=1.0, tool_alias_param_p=1.0, tool_alias_seed=7)
    script = AliasScript(Script([c(W30), c(W30), c(LIST), c(W30), c(WU)]), TOOLS, cfg, "are_evolve/fake")
    assert script.plan is not None and script.plan.real2alias["wait"] != "wait"
    res, _, pool = roll(None, ["E", "E", "", "E", "D"], cfg, script=script)
    assert res.tool_alias["on"] and [name for name, _ in pool.handle.calls] == ["wait", "wait", "Helper__list_jobs", "wait", "wait"]
    assert five(res.stats) == (4, 3, 3, 1, 1)


def test_rollout_no_wait_tool_and_placeholder_all_zero(toy_server, fault_server):
    """An environment without a wait tool (not an event-driven task): all five counts are 0, and a wait the model
    makes up does not count either; a placeholder sample that could not be opened is 0 as well."""
    from test_rollout import Script as XmlScript, pool_of, run
    res = run(pool_of(toy_server), "toy_kv/0", XmlScript([tool_call_text("set", key="color", value="blue"), "done"]))
    assert res.stats.success and not res.stats.live and five(res.stats) == (0, 0, 0, 0, 0)
    res = run(pool_of(toy_server), "toy_kv/0",
              XmlScript([tool_call_text("wait", minutes=30), tool_call_text("wait", minutes=30), "done"]))
    assert res.stats.unknown_tool_calls == 2 and five(res.stats) == (0, 0, 0, 0, 0)
    res = run(pool_of(fault_server), "fault/reset_crash", XmlScript(["done"]), open_tries=1)
    assert res.stats.invalid and res.stats.stop_reason == "infra" and five(res.stats) == (0, 0, 0, 0, 0)
    res = run(pool_of(toy_server), "toy_kv/0", XmlScript(["done"]), prompt_length=5)
    assert res.stats.invalid_reason == "prompt_overflow" and five(res.stats) == (0, 0, 0, 0, 0)
    # fake environment without event-driven turns: the old path, a plain-text reply ends the episode
    res, _, pool = roll([c(W30), {"say": "done"}], [], PAMixConfig.load({"max_turns": 5, "open_fail_mode": "raise"}), live=False)
    assert not res.stats.live and five(res.stats) == (1, 1, 0, 0, 0) and "live" not in pool.open_kw


# ============================================================================== token stream same as before the change

def _head_rollout():
    """Load the pa_rollout from before the change as the reference module: the file EW_HEAD_ROLLOUT points to,
    otherwise the git HEAD version."""
    if os.environ.get("EW_HEAD_ROLLOUT"):
        src = Path(os.environ["EW_HEAD_ROLLOUT"]).read_text()
    else:
        try:
            src = subprocess.run(["git", "show", "HEAD:training/recipes/pa_mix/pa_rollout.py"], cwd=str(PA_WORLD_DIR),
                                 capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            pytest.skip("no git HEAD version of pa_rollout.py (no .git here); point EW_HEAD_ROLLOUT at a reference file")
    if "count_wait_polling" in src:
        pytest.skip("the reference file already counts polling, nothing to compare; point EW_HEAD_ROLLOUT at an older file")
    p = Path(tempfile.mkdtemp(prefix="ew_head_")) / "pa_rollout_head_ew.py"
    p.write_text(src)
    spec = importlib.util.spec_from_file_location("pa_rollout_head_ew", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["pa_rollout_head_ew"] = m
    spec.loader.exec_module(m)
    return m


_IDENT_CASES = [
    ([c(W30)] * 4 + [c(SEND), c(SAY)] + [c(W30)] * 5, ["E", "E", "E", "M", "", ""] + ["E"] * 4 + ["D"], {}),
    ([c(W30), c(LIST), c(W30), c(LIST, W30), {"calls": [], "text": "<tool_call>wait 30</tool_call>"}, c(W30),
      {"say": "Still nothing."}, c(WU)], ["E", "", "E", "E", "", "E", "E", "D"], {}),
    ([c(W30)] * 10, ["E"] * 10, {"max_turns": 4}),
    ([c(SEND), c(WU), c(LIST), c(SEND), c(SAY), c(W0)], ["", "E", "", "", "", "D"], {"dump_trace": True}),
    ([c(W30), c(("Foo__list_x", {})), c(SEND, LIST, W30, SAY), c(W30)], ["E", "", "M", "D"], {"max_parallel_calls": 2}),
]


@pytest.mark.parametrize("case", range(len(_IDENT_CASES)))
def test_token_stream_identical_to_before(case):
    Script = pytest.importorskip("scripted").Script
    head = _head_rollout()
    turns, polls, kw = _IDENT_CASES[case]
    s_old, s_new = Script(turns), Script(turns)
    r_old, _, p_old = roll(None, polls, live_cfg(**kw), mod=head, script=s_old)
    r_new, _, p_new = roll(None, polls, live_cfg(**kw), script=s_new)
    assert s_old.prompt_train == s_new.prompt_train and s_old.tools_train == s_new.tools_train
    assert s_old.fb_train == s_new.fb_train and p_old.handle.calls == p_new.handle.calls
    assert (r_old.prompt_ids, r_old.response_ids, r_old.response_mask, r_old.response_logprobs, r_old.turn_end_pos) == \
           (r_new.prompt_ids, r_new.response_ids, r_new.response_mask, r_new.response_logprobs, r_new.turn_end_pos)
    assert r_old.dump_trace == r_new.dump_trace and r_old.tool_alias == r_new.tool_alias
    a, b = dataclasses.asdict(r_old.stats), dataclasses.asdict(r_new.stats)
    for d in (a, b):
        d.pop("wall_s")
    all_wp = WAIT_POLL_KEYS + WAIT_POLL_MIN_KEYS
    assert all(a[k] == 0 for k in all_wp)                                  # the old rollout does not fill these counts
    assert {k: v for k, v in a.items() if k not in all_wp} == {k: v for k, v in b.items() if k not in all_wp}


def test_token_stream_identical_to_before_non_live(toy_server, fault_server):
    from test_rollout import Script as XmlScript, pool_of, run
    import test_rollout as TR
    head = _head_rollout()
    ping = tool_call_text("ping", n=3)
    cases = [(toy_server, "toy_kv/0", [tool_call_text("set", key="color", value="blue"), "done"], {}),
             (toy_server, "toy_kv/1", [tool_call_text("get", key="color")] * 6, {"max_turns": 3}),
             (toy_server, "toy_kv/0", ["<tool_call>oops</tool_call>", tool_call_text("wait", minutes=5), "done"], {}),
             (fault_server, "fault/tool_error", [ping, ping, "done"], {})]
    for srv, tid, turns, kw in cases:
        out = []
        for mod in (head, sys.modules["pa_mix.pa_rollout"]):
            old = TR.run_episode
            TR.run_episode = mod.run_episode
            try:
                out.append(run(pool_of(srv), tid, XmlScript(turns), **kw))
            finally:
                TR.run_episode = old
        r_old, r_new = out
        assert (r_old.prompt_ids, r_old.response_ids, r_old.response_mask, r_old.response_logprobs, r_old.turn_end_pos) == \
               (r_new.prompt_ids, r_new.response_ids, r_new.response_mask, r_new.response_logprobs, r_new.turn_end_pos)
        a, b = dataclasses.asdict(r_old.stats), dataclasses.asdict(r_new.stats)
        for d in (a, b):
            d.pop("wall_s")
            d.pop("base")
            (d["verify_details"].get("footprint") or {}).pop("ms", None)   # server time for judging the footprint; varies
        assert a == b and all(b[k] == 0 for k in WAIT_POLL_KEYS)


# ============================================================================== dump record always carries these keys

def test_dump_record_always_carries_fields():
    """pa_agent_loop cannot be imported without verl, so the source is checked instead: in the record dict of
    append_dump the five count keys and empty_wait_penalty are plain keys of the dict itself (not inside a **
    expansion that adds an entry only when a switch is on). The check that really runs under verl is in
    test_empty_wait_penalty.py."""
    tree = ast.parse((RECIPES_DIR / "pa_mix" / "pa_agent_loop.py").read_text(encoding="utf-8"))
    dumps = [x for x in ast.walk(tree) if isinstance(x, ast.Call) and getattr(x.func, "id", "") == "append_dump"]
    assert len(dumps) == 1 and isinstance(dumps[0].args[1], ast.Dict)
    keys = [k.value for k in dumps[0].args[1].keys if isinstance(k, ast.Constant)]
    for k in WAIT_POLL_KEYS + WAIT_POLL_MIN_KEYS + ("empty_wait_penalty",):
        assert keys.count(k) == 1, k
    vals = {k.value: v for k, v in zip(dumps[0].args[1].keys, dumps[0].args[1].values) if isinstance(k, ast.Constant)}
    for k in WAIT_POLL_KEYS + WAIT_POLL_MIN_KEYS:
        assert ast.unparse(vals[k]) == f"stats.{k}"


# ============================================================================== event-driven tasks on a real pool_server

from test_rollout_live import LIVE_OK, LIVE_SKIP_REASON, evaluate, live_env, train, v3_cfg  # noqa: E402,F401  fixtures

live_mark = pytest.mark.skipif(not LIVE_OK, reason=LIVE_SKIP_REASON)


@live_mark
def test_real_env_three_way_agreement(live_env):
    """Keep calling wait(minutes=1) against the real environment (with a read-only query in between): the five
    counts of the training rollout = a recount from the dump trace = a recount from the conversation of the
    evaluation driver, and the real environment does produce empty wake-ups and consecutive empty waits (the notice
    text is recognized)."""
    Script = pytest.importorskip("scripted").Script
    srv, built = live_env
    seen = {k: 0 for k in WAIT_POLL_KEYS}
    for task in built["tasks"]:
        tid = task["task_id"]
        turns = [c(("wait", {"minutes": 1}))] * 6 + [c(("Emails__list_emails", {})), c(("wait", {"minutes": 1}))] * 3
        tail = c(("wait", {"minutes": 1}))
        res = train(srv, tid, Script(turns, tail=tail), v3_cfg(dump_trace=True))
        st = res.stats
        got = {k: getattr(st, k) for k in WAIT_POLL_KEYS}
        ev = evaluate(srv, tid, Script(turns, tail=tail))
        assert st.invalid_reason == "" and ev["error"] is None
        tools = [x["name"] for x in _obs_tools(srv, tid)]
        assert sorted(tools) == res.dump_trace["tools"] and "wait" in tools
        assert count_wait_polling(wait_turns_from_messages(res.dump_trace["messages"], tools)) == got, tid
        assert count_wait_polling(wait_turns_from_messages(ev["messages"], tools)) == got, tid
        for k in seen:
            seen[k] += got[k]
        assert got["wait_calls"] == got["wait_minutes_calls"] >= 6
        assert got["empty_wakeup_wait_loops"] + got["empty_wakeup_poll_loops"] <= max(0, got["empty_wakeup_calls"] - 1)
    assert seen["empty_wakeup_calls"] >= 2 and seen["empty_wakeup_wait_loops"] >= 1, seen


def _obs_tools(srv, tid):
    from pa_envs.client import EnvClient
    ep = EnvClient(srv.url).open(tid, segments=True, live={"text_with_wait": "drop", "out_clip": 0})
    tools = ep.observation["tools"]
    ep.close()
    return tools
