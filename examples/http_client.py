"""Talk to the environment over HTTP, as a trainer or an agent in another process would.

    python -m pa_envs.cli serve --tasks data/dev/live_dev.jsonl --port 9100      # terminal 1
    python examples/http_client.py --url http://127.0.0.1:9100                   # terminal 2

`pa_envs.client` uses only the standard library, so the client side needs none of the environment's dependencies.
The raw HTTP operations are listed in SPEC.md section 3.3; any language can speak them. This script opens one
episode by hand to show the calls, then runs whole episodes through `api.run_episode`, which accepts the service
URL in place of an in-process service.
"""
from __future__ import annotations

import argparse

from pa_envs import api
from pa_envs.client import EnvClient


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:9100")
    ap.add_argument("--tasks", default="data/dev/live_dev.jsonl", help="the same file the server was started with")
    ap.add_argument("--limit", type=int, default=2)
    a = ap.parse_args()

    client = EnvClient(a.url)
    print("health:", client.health())
    tasks = api.load_tasks(a.tasks, limit=a.limit)

    # --- one episode by hand: open, look around, wait once, judge
    ep = client.open(tasks[0]["task_id"], live={"text_with_wait": "drop", "out_clip": 0})
    obs = ep.observation
    print("tools:", len(obs["tools"]), "| first wake-up:", obs["task"]["instruction"][:80].replace("\n", " "))
    print("call:", ep.call("Calendar__get_calendar_events_from_to",
                           {"start_datetime": "2020-01-01 00:00:00", "end_datetime": "2020-01-02 00:00:00"}))
    print("call:", ep.call("wait", {}))
    poll = ep.live_poll()
    print("poll:", (poll["messages"][0]["content"][:100] if poll["messages"] else None), "| done:", poll["done"])
    verdict = ep.verify()
    print("verdict:", verdict["success"], "| failed checks:", len(verdict["details"]["failed"]))
    ep.close()

    # --- whole episodes through the standard driver, with the service URL
    for task in tasks:
        r = api.run_episode(task, api.reference_agent(task), service=a.url)
        print(f"{task['task_id']}: success={r['success']} turns={r['turns']} error={r['error']}")


if __name__ == "__main__":
    main()
