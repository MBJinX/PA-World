"""A scripted model that calls no model: it plays a given list of moves, one move per turn.

The same `Script` has two shells:
- `hooks()`: the token-level hooks of the training rollout (`pa_mix.pa_rollout.run_episode`), with a fake
  character-level encoding; a tool-call block is written as `<tool_call>#k.j</tool_call>` and parsing looks the
  original arguments up by these numbers (no XML parsing, so a string argument is never read as a number)
- `chat(messages, tools)`: the "send a request, get a reply" function of the evaluation driver
  (`pa_envs.protocol.run_episode_v3`)

Each side records the non-assistant messages appended to its conversation (`fb_train` / `eval_feedback(res)`), to
check that training and evaluation see the same messages one by one.
A turn is {"say": text} for a plain-text reply, or {"calls": [(tool name, arguments)...], "text": optional text} for
tool calls. Once the script is used up, every turn is a wait.
"""
from __future__ import annotations

import json
import re
from typing import Any

_MARK = re.compile(r"<tool_call>#(\d+)\.(\d+)</tool_call>")


def enc(s: str) -> list[int]:
    return [ord(c) for c in s]


def dec(ids: list[int]) -> str:
    return "".join(chr(i) for i in ids)


class Script:
    def __init__(self, turns: list[dict], tail: dict | None = None):
        self.turns = list(turns)
        self.tail = tail or {"calls": [("wait", {})]}
        self.i_train = 0
        self.i_eval = 0
        self.prompt_train: list[dict] | None = None
        self.tools_train: list[dict] | None = None
        self.prompt_eval: list[dict] | None = None
        self.tools_eval: list[dict] | None = None
        self.fb_train: list[dict] = []

    def turn(self, i: int) -> dict:
        return self.turns[i] if i < len(self.turns) else self.tail

    # ---- training side ----
    def hooks(self):
        from pa_mix.pa_common import ToolCall
        from pa_mix.pa_rollout import GenOutput, RolloutHooks

        async def render_prompt(messages, tools):
            self.prompt_train = [dict(m) for m in messages]
            self.tools_train = tools
            return enc("P")

        async def render_feedback(msgs):
            self.fb_train += [{"role": m["role"], "content": m["content"]} for m in msgs]
            return enc("F")

        async def render_user(text):
            self.fb_train.append({"role": "user", "content": text})
            return enc("U")

        async def generate(ids, max_tokens):
            k = self.i_train
            t = self.turn(k)
            self.i_train += 1
            if "say" in t:
                text = t["say"]
            else:
                text = (t.get("text") or "") + "".join(f"<tool_call>#{k}.{j}</tool_call>" for j in range(len(t["calls"])))
            return GenOutput(enc(text), [-0.1] * len(text))

        async def parse(ids, tools):
            out = []
            for m in _MARK.finditer(dec(ids)):
                name, args = self.turn(int(m.group(1)))["calls"][int(m.group(2))]
                out.append(ToolCall(name, json.dumps(args, ensure_ascii=False)))
            return out

        return RolloutHooks(render_prompt, render_feedback, generate, parse, dec, render_user)

    # ---- evaluation side ----
    def chat(self, messages: list[dict], tools: list[dict] | None) -> dict:
        if self.i_eval == 0:
            self.prompt_eval = [dict(m) for m in messages]
            self.tools_eval = tools
        k = self.i_eval
        t = self.turn(k)
        self.i_eval += 1
        if "say" in t:
            return {"role": "assistant", "content": t["say"]}
        return {"role": "assistant", "content": t.get("text") or "", "tool_calls": [
            {"id": f"c{k}.{j}", "type": "function",
             "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}}
            for j, (n, a) in enumerate(t["calls"])]}


def eval_feedback(res: dict, n_prompt: int) -> list[dict]:
    """Non-assistant messages appended after the opening prompt in a run_episode_v3(keep_messages=True) conversation."""
    return [{"role": m["role"], "content": m["content"]} for m in res["messages"][n_prompt:] if m["role"] != "assistant"]


def live_turns(log: list[dict]) -> list[dict]:
    """LiveSession.log -> script. The log is cut into moves at the polls: the calls between two polls form one turn
    (in quiet hours the reference policy does set_wakeup + wait / speak in one move); a plain-text reply is a turn of
    its own (one reply cannot both carry calls and count as a plain-text reply)."""
    from pa_envs.scenarios.are_pa.timeutil import fmt_utc
    out: list[dict] = []
    calls: list = []
    for x in log:
        if x["type"] == "call":
            calls.append((x["name"], x["args"]))
        elif x["type"] == "wait":
            calls.append(("wait", {"until": fmt_utc(x["until"])} if x.get("until") else {}))
        elif x["type"] == "say" and x.get("via") == "reply":
            if calls:
                out.append({"calls": calls})
                calls = []
            out.append({"say": x["text"]})
        elif x["type"] == "poll" and calls:
            out.append({"calls": calls})
            calls = []
    if calls:
        out.append({"calls": calls})
    return out


def live_scripts(env, task: dict) -> dict[str, list[dict]]:
    """Three scripts: reference policy / no-op / an unrequested extra action (the action logs come from running
    live.reference on an instance of the are environment)."""
    from pa_envs.live import reference as R
    return {"reference": live_turns(R.run_policy(env, task).log),
            "noop": live_turns(R.run_policy(env, task, []).log),
            "extra": live_turns(R.run_policy(env, task, R.extra_action_negative(task)).log)}


def gold_turns(actions: list[dict] | None, answer: str | None) -> list[dict]:
    """Reference solution of an external task (/gold) -> script: one call per step, closed with the reference answer
    ("Done." if there is none)."""
    out = [{"calls": [(a["name"], a.get("arguments") or {})]} for a in actions or []]
    return out + [{"say": answer or "Done."}]


def extra_turns(actions: list[dict] | None, answer: str | None, extra: tuple[str, dict]) -> list[dict]:
    """The reference solution with one unrequested extra action in front."""
    return [{"calls": [extra]}] + gold_turns(actions, answer)


def summarize(stats: Any) -> dict:
    keys = ("reward", "success", "stop_reason", "invalid_reason", "assistant_turns", "tool_calls", "tool_errors",
            "unknown_tool_calls", "turn_budget", "live_says", "live_polls", "live_injected", "live_done")
    return {k: getattr(stats, k, None) for k in keys}
