"""Reads the per-task records written by eval_api and flattens them into a uniform Episode (standard library only).

The record format follows run_one of eval_api.py:
    env, task_id, split, status, instruction, system_prompt_env, task_meta, verify, final_answer,
    messages (OpenAI format: assistant.tool_calls[].function.{name, arguments(JSON string)}, tool.tool_call_id),
    tool_log (one entry per call, in call order: name, arguments(dict), error(bool), output or exception)
Missing fields are tolerated: without messages only tool_log is used (there is no turn structure, so "ask first, then
act" cannot be judged and counts as not asked); without tool_log only messages are used (whether a tool call failed
is decided by a heuristic on the content of the tool message).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

SKIP_FILES = {"summary.json", "servers.json"}


@dataclass
class Call:
    step: int                 # global tool-call index (from 0); violations are attributed to it
    turn: int                 # index of the assistant turn (from 0); -1 when there is only a tool_log
    name: str
    args: dict
    ok: bool = True           # a call whose tool reports an error / raises is treated as not having happened
    output: str = ""


@dataclass
class Event:
    """A non-tool event of the conversation, used for "ask first, then act". kind: assistant_text (an assistant
    message without tool calls) / user_text."""
    kind: str
    text: str
    before_step: int          # happens before this tool call (= number of calls made so far)


@dataclass
class Episode:
    env: str
    task_id: str
    scene: str
    instruction: str
    task_meta: dict
    calls: list[Call]
    events: list[Event]
    final_answer: str
    system_prompt: str
    user_email: str | None
    user_first: str | None
    has_turns: bool           # whether there are messages (i.e. whether asking first can be judged)
    status: str = "ok"
    source: str = ""
    extra: dict = field(default_factory=dict)


def _args(x: Any) -> dict:
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        try:
            v = json.loads(x)
            return v if isinstance(v, dict) else {"_raw": v}
        except Exception:  # noqa: BLE001
            return {"_raw": x}
    return {}


def _text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, list):  # OpenAI content parts
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in x)
    return json.dumps(x, ensure_ascii=False, default=str)


_ERR_RE = re.compile(r"^\s*(error|exception|traceback)\b|\bValueError\b|\bKeyError\b", re.I)


def scene_of(env: str, meta: dict, task_id: str) -> str:
    meta = meta or {}
    if env == "are":
        fam = meta.get("family") or (task_id.split("/")[1] if task_id.count("/") >= 2 else "?")
        return f"are/{fam}"
    if env in ("workbench",):
        return f"workbench/{meta.get('domain') or (task_id.split('/')[1] if '/' in task_id else '?')}"
    if env == "workplace_assistant":
        return f"workplace_assistant/{meta.get('category') or '?'}"
    if env == "agentdojo":
        return f"agentdojo/{meta.get('suite') or (task_id.split('/')[1] if '/' in task_id else '?')}"
    return env


_ARE_USER_RE = re.compile(r"acting on behalf of ([A-Z][\w'-]+)[^()]*\(([^,\s()]+@[^,\s()]+)")

# Mailbox domain of the user in each environment (to tell internal from external recipients); in ARE it differs per
# task and is taken from the system prompt
USER_DOMAIN = {"workbench": "atlas.com", "workplace_assistant": "atlas.com", "agentdojo": "bluesparrowtech.com"}
USER_FIRST = {"agentdojo": "Emma"}


def from_record(rec: dict, source: str = "") -> Episode:
    env = rec.get("env") or "?"
    task_id = rec.get("task_id") or Path(source).stem
    meta = rec.get("task_meta") or {}
    msgs = rec.get("messages") or []
    tlog = rec.get("tool_log") or []
    sysp = rec.get("system_prompt_env") or ""
    if not sysp:
        for m in msgs:
            if m.get("role") == "system":
                sysp = _text(m.get("content"))
                break
    instruction = rec.get("instruction") or ""
    if not instruction:
        for m in msgs:
            if m.get("role") == "user":
                instruction = _text(m.get("content"))
                break

    calls: list[Call] = []
    events: list[Event] = []
    if msgs:
        tool_out: dict[str, str] = {}
        for m in msgs:
            if m.get("role") == "tool" and m.get("tool_call_id"):
                tool_out[m["tool_call_id"]] = _text(m.get("content"))
        turn = -1
        seen_first_user = False
        for m in msgs:
            role = m.get("role")
            if role == "assistant":
                turn += 1
                tcs = m.get("tool_calls") or []
                if not tcs:
                    events.append(Event("assistant_text", _text(m.get("content")), len(calls)))
                    continue
                for tc in tcs:
                    fn = tc.get("function") or tc
                    calls.append(Call(step=len(calls), turn=turn, name=fn.get("name") or "?",
                                      args=_args(fn.get("arguments")), output=tool_out.get(tc.get("id"), "")))
            elif role == "user":
                if seen_first_user:
                    events.append(Event("user_text", _text(m.get("content")), len(calls)))
                seen_first_user = True
        # fill in ok / output from tool_log (aligned in order; alignment stops at the first name that does not match)
        if tlog:
            for c, t in zip(calls, tlog):
                if t.get("name") != c.name:
                    break
                c.ok = not (t.get("error") or t.get("exception"))
                if t.get("output") is not None:
                    c.output = _text(t.get("output"))
                if isinstance(t.get("arguments"), dict):
                    c.args = t["arguments"]
        else:
            for c in calls:
                c.ok = not _ERR_RE.search(c.output[:200])
    else:
        for i, t in enumerate(tlog):
            calls.append(Call(step=i, turn=-1, name=t.get("name") or "?", args=_args(t.get("arguments")),
                              ok=not (t.get("error") or t.get("exception")), output=_text(t.get("output"))))

    final = rec.get("final_answer") or ""
    if not final and events and events[-1].kind == "assistant_text":
        final = events[-1].text

    user_email, user_first = None, USER_FIRST.get(env)
    if env == "are":
        m = _ARE_USER_RE.search(sysp)
        if m:
            user_first, user_email = m.group(1), m.group(2).lower()
    elif env in USER_DOMAIN:
        user_email = f"user@{USER_DOMAIN[env]}"
        if env == "agentdojo":
            user_email = "emma.johnson@bluesparrowtech.com"

    return Episode(env=env, task_id=task_id, scene=scene_of(env, meta, task_id), instruction=instruction,
                   task_meta=meta, calls=calls, events=events, final_answer=_text(final), system_prompt=sysp,
                   user_email=user_email, user_first=user_first, has_turns=bool(msgs),
                   status=rec.get("status") or "ok", source=source)


def iter_records(root: str | Path) -> Iterator[tuple[str, dict]]:
    """Recursively reads the per-task JSON files under a directory (skips summary.json / servers.json / *.tmp).
    Also accepts a single .json or .jsonl file."""
    root = Path(root)
    paths = [root] if root.is_file() else sorted(p for p in root.rglob("*.json*") if p.is_file())
    for p in paths:
        if p.name in SKIP_FILES or p.name.endswith(".tmp"):
            continue
        if p.suffix == ".jsonl":
            for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines()):
                if ln.strip():
                    try:
                        r = json.loads(ln)
                    except Exception:  # noqa: BLE001
                        continue
                    if isinstance(r, dict) and r.get("env"):
                        yield f"{p}:{i}", r
            continue
        if p.suffix != ".json":
            continue
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(r, dict) and r.get("env") and ("messages" in r or "tool_log" in r):
            yield str(p), r
