"""An episode loop written by hand, for agent frameworks that must own the loop.

    python examples/manual_loop.py                       # drives the reference policy through this loop
    python examples/manual_loop.py --base-url http://127.0.0.1:8000/v1 --model my-model

`run()` below implements SPEC.md section 5 for event-driven tasks, without context management (it assumes the
conversation fits the model's window). `pa_envs.protocol.run_episode_v3` is the complete reference
implementation; use it, through `api.run_episode`, whenever you can.

Without a model the script drives `api.reference_agent(task)` through the loop. The reference policy must score 1:
that is the conformance test for a loop of your own.
"""
from __future__ import annotations

import argparse
import json

from pa_envs import api

MAX_PARALLEL_CALLS = 8
MAX_TOOL_CHARS = 8000


def clip(text: str, limit: int = MAX_TOOL_CHARS) -> str:
    """Cut long tool output in the middle, as the protocol does."""
    if len(text) <= limit:
        return text
    half = (limit - 40) // 2
    return text[:half] + f"\n... [{len(text) - 2 * half} characters omitted] ...\n" + text[-half:]


def wake_text(poll: dict) -> str:
    return "\n\n".join(m["content"] for m in poll.get("messages") or [] if m.get("content"))


def run(service, task: dict, agent) -> dict:
    ep = api.open_episode(service, task["task_id"])
    try:
        obs = ep.observation
        tools = [{"type": "function", "function": {"name": t["name"], "description": t.get("description") or "",
                                                   "parameters": t.get("parameters") or {"type": "object"}}}
                 for t in obs["tools"]]
        names = {t["name"] for t in obs["tools"]}
        messages = [{"role": "system", "content": obs["system_prompt"]},
                    {"role": "user", "content": obs["task"]["instruction"]}]
        n_ref = int((obs["task"].get("meta") or {}).get("gold_n_actions") or 0)
        max_turns = max(30, 2 * (n_ref + int(obs["live"]["n_wake"])) + 10)
        for _turn in range(max_turns):
            m = agent(messages, tools)
            calls = m.get("tool_calls") or []
            messages.append({"role": "assistant", "content": m.get("content") or "",
                             **({"tool_calls": calls} if calls else {})})
            if not calls:                                     # plain text: a message to the user, then idle
                ep.live_say(m.get("content") or "")
                poll = ep.live_poll()
                if poll.get("done") or not wake_text(poll):
                    break
                messages.append({"role": "user", "content": wake_text(poll)})
                continue
            for i, c in enumerate(calls):
                fn = c["function"]
                if i >= MAX_PARALLEL_CALLS:
                    out = f"Error: at most {MAX_PARALLEL_CALLS} tool calls are executed per turn; call '{fn['name']}' was skipped."
                elif fn["name"] not in names:
                    out = f"Error: unknown tool '{fn['name']}'. Available tools: {sorted(names)}"
                else:
                    try:
                        args = fn["arguments"] if isinstance(fn["arguments"], dict) else json.loads(fn["arguments"] or "{}")
                    except json.JSONDecodeError as e:
                        args = None
                        out = f"Error: arguments are not valid JSON ({e})"
                    if args is not None:
                        out = clip(str(ep.call(fn["name"], args)["output"]))
                messages.append({"role": "tool", "tool_call_id": c.get("id") or fn["name"], "content": out})
            poll = ep.live_poll()                             # once after every assistant message
            if poll.get("done"):
                break
            if wake_text(poll):
                messages.append({"role": "user", "content": wake_text(poll)})
        return ep.verify(None)
    finally:
        ep.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="data/dev/live_dev.jsonl")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--limit", type=int, default=3)
    a = ap.parse_args()
    tasks = api.load_tasks(a.tasks, limit=a.limit)
    service = api.make_service(tasks)
    for task in tasks:
        agent = api.openai_agent(a.base_url, a.model) if a.base_url else api.reference_agent(task)
        v = run(service, task, agent)
        print(f"{task['task_id']}: success={v['success']} failed={v['details'].get('failed')}")


if __name__ == "__main__":
    main()
