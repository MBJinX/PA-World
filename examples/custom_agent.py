"""Plug your own agent into PA-World.

    python examples/custom_agent.py                                   # no model: a scripted agent
    python examples/custom_agent.py --base-url http://127.0.0.1:8000/v1 --model my-model

An agent is a function `agent(messages, tools) -> message` in OpenAI chat format:

    messages   the conversation so far: system, user, assistant (with optional tool_calls) and tool messages
    tools      [{"type": "function", "function": {"name", "description", "parameters"}}, ...]
    returns    {"content": str, "tool_calls": [{"id", "type": "function",
                                                "function": {"name", "arguments"}}, ...] or None}

The environment keeps no agent state: everything the agent needs is in `messages`. Memory, planning, sub-agents
or retrieval all go inside the function.
"""
from __future__ import annotations

import argparse
import json
import urllib.request

from pa_envs import api


def patient_agent(messages: list[dict], tools: list[dict]) -> dict:
    """A scripted agent with no model: it reads nothing and waits for whatever comes next.

    It never does what the user asks, so every task fails; the point is to see the loop run and to read which
    checks failed.
    """
    return {"content": "", "tool_calls": [{"id": "w", "type": "function",
                                           "function": {"name": "wait", "arguments": "{}"}}]}


def make_http_agent(base_url: str, model: str, api_key: str = ""):
    """An agent that calls an OpenAI-compatible endpoint. `api.openai_agent` does the same with the protocol's
    sampling settings; this version is written out so you can see every field and change anything."""

    def agent(messages: list[dict], tools: list[dict]) -> dict:
        body = {"model": model, "messages": messages, "tools": tools, "temperature": 0.7, "max_tokens": 2048}
        req = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
        with urllib.request.urlopen(req, timeout=600) as r:
            m = json.load(r)["choices"][0]["message"]
        return {"content": m.get("content") or "", "tool_calls": m.get("tool_calls") or None}

    return agent


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="data/dev/live_dev.jsonl")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--limit", type=int, default=2)
    a = ap.parse_args()
    agent = make_http_agent(a.base_url, a.model) if a.base_url else patient_agent
    for task in api.load_tasks(a.tasks, limit=a.limit):
        r = api.run_episode(task, agent)
        print(f"{task['task_id']}: success={r['success']} stop={r['stop_reason']} turns={r['turns']}/{r['max_turns']} "
              f"tool_calls={r['tool_calls']} error={r['error']}")
        for name in (r.get("details") or {}).get("failed") or []:
            print("   failed check:", name)
        print("   failure categories:", (r.get("details") or {}).get("fail_categories"))


if __name__ == "__main__":
    main()
