"""PA-World Python API: the small, stable surface for plugging a model or an agent into the environments.

    from pa_envs import api

    tasks = api.load_tasks("data/dev/live_dev.jsonl")
    api.selfcheck(tasks[:3])                                    # the tasks judge correctly (no model needed)

    agent = api.openai_agent("http://127.0.0.1:8000/v1", "my-model")
    result = api.run_episode(tasks[0], agent)                   # one episode under protocol v3
    print(result["success"], result["details"].get("failed"))

    rows = api.evaluate(tasks, agent, k=1, workers=8, out="runs/my_model")

An *agent* is anything that maps a conversation to the next assistant message:

    def agent(messages: list[dict], tools: list[dict]) -> dict:
        '''messages and tools are in OpenAI chat format; return {"content": str, "tool_calls": [...] or None}.'''

`openai_agent` builds one from any OpenAI-compatible endpoint. To drive an episode yourself (your own loop, your
own agent framework), use `open_episode` and the methods of the object it returns; SPEC.md section 3 defines them.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

__all__ = ["load_tasks", "selfcheck", "selfcheck_one", "openai_agent", "reference_agent", "make_service",
           "open_episode", "run_episode", "evaluate", "serve", "protocol"]

Agent = Callable[[list[dict], list[dict]], dict]


# ---------------------------------------------------------------------------------------------- tasks
def load_tasks(path: str | Path, only: str = "", limit: int = 0) -> list[dict]:
    """Read a tasks file (one JSON object per line). `only`: comma-separated task ids or id suffixes."""
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    if only:
        keys = [s for s in only.split(",") if s]
        rows = [t for t in rows if any(t["task_id"] == k or t["task_id"].endswith(k) for k in keys)]
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"no task selected from {path}")
    return rows


def _env(tasks: list[dict]):
    from pa_envs.evolve.registry import make_env
    return make_env(tasks=tasks, include_pool=False)


def selfcheck_one(task: dict) -> dict:
    """Judge-correctness check of one task without a model.

    Event-driven task: the reference policy must score 1; doing nothing, one unrequested extra action, and every
    counter-example shipped with the task must score 0. Static / multi-segment task: the reference actions must
    score 1 and doing nothing must score 0. Returns a row with `ok` and the details.
    """
    t = task
    if not isinstance(t.get("live"), dict):
        from pa_envs.evolve.seg_session import is_segmented
        from pa_envs.gates.gate_harden import replay, replay_by_seg, replay_gold
        env = _env([t])
        g = replay_gold(env, t)
        n = (replay_by_seg(env, t, [[] for _ in t["segments"]], None) if is_segmented(t)
             else replay(env, t, [], None))
        return {"task_id": t["task_id"], "ok": bool(g["success"]) and not n["success"], "reference": g["success"],
                "noop": n["success"], "reference_failed": g.get("failed", [])[:5], "n_counter_examples": 0}
    from pa_envs.live.reference import validate
    v = validate(_env([t]), t)
    r = v["results"]
    return {"task_id": t["task_id"], "ok": v["ok"], "reference": r["reference"]["success"],
            "noop": r["noop"]["success"], "extra_action": r["extra_action"]["success"],
            "n_counter_examples": v["n_negatives"],
            "counter_examples_passing": [k for k, x in r.items() if k != "reference" and x["success"]],
            "problems": v["problems"]}


def selfcheck(tasks: list[dict]) -> list[dict]:
    """`selfcheck_one` for every task; a task is sound only if its row has `ok == True`."""
    return [selfcheck_one(t) for t in tasks]


# ---------------------------------------------------------------------------------------------- protocol, agents
def protocol(name: str = "v3", *, window: int = 0, temperature: float | None = None):
    """The evaluation protocol (frozen values in `pa_envs/protocol_v3.env`). `window` / `temperature` override the
    context window in tokens and the sampling temperature; report any override together with your numbers."""
    from pa_envs.protocol import load_protocol
    proto = load_protocol(name)
    if window:
        proto = dataclasses.replace(proto, eval_window=window)
    if temperature is not None:
        proto = dataclasses.replace(proto, eval_temperature=temperature)
    return proto


def openai_agent(base_url: str, model: str, *, api_key_env: str = "", proto=None, timeout: float = 600,
                 template_kwargs: bool = True):
    """An agent backed by an OpenAI-compatible chat endpoint with tool calling (vLLM, SGLang, a hosted API).

    `api_key_env` is the NAME of the environment variable that holds the key. `template_kwargs=False` stops sending
    `chat_template_kwargs` (needed for endpoints other than vLLM / SGLang).
    """
    from pa_envs.evolve.llm import OpenAICompatLLM

    class OpenAIAgent(OpenAICompatLLM):
        """The endpoint as an agent function. The episode driver also uses the object's `base_url` to count prompt
        tokens exactly when the server offers a tokenizer route."""

        def __call__(self, messages: list[dict], tools: list[dict]) -> dict:
            return self.chat_full(messages, kind="episode", tools=tools)

    proto = proto or protocol()
    extra = {"chat_template_kwargs": {"enable_thinking": proto.thinking == "on"}} if template_kwargs else {}
    return OpenAIAgent(base_url, model, api_key_env=api_key_env or "", temperature=proto.eval_temperature,
                       max_tokens=proto.per_turn_tokens, timeout_s=timeout, extra_body=extra)


def reference_agent(task: dict) -> Agent:
    """A scripted agent that plays the reference policy of one event-driven task. No model is involved.

    The reference policy is first run against a private copy of the environment; the returned agent then replays
    the same assistant moves (one tool call, one wait or one message to the user per turn) through whatever driver
    calls it. Because the world is deterministic, a conforming driver ends in the same world and the episode
    scores 1. Use it to see a complete episode without a model, and to test an episode driver of your own.
    The agent is bound to this task and to one episode: build a new one for every episode.
    """
    if not isinstance(task.get("live"), dict):
        raise ValueError("reference_agent needs an event-driven task (one with a `live` object)")
    from pa_envs.live import reference as R
    from pa_envs.scenarios.are_pa.timeutil import fmt_utc
    env = _env([task])
    try:
        log = R.run_policy(env, task).st["log"]
    finally:
        env.close()
    script: list[dict] = []

    def call(name: str, args: dict) -> dict:
        return {"content": "", "tool_calls": [{"id": f"ref_{len(script)}", "type": "function",
                                               "function": {"name": name, "arguments": json.dumps(args)}}]}

    for x in log:
        if x["type"] == "call":
            script.append(call(x["name"], x["args"]))
        elif x["type"] == "wait":
            script.append(call("wait", {"until": fmt_utc(x["until"])} if x.get("until") else {}))
        elif x["type"] == "say" and x.get("via", "reply") == "reply":
            script.append({"content": x["text"], "tool_calls": None})
    pos = [0]

    def agent(messages: list[dict], tools: list[dict]) -> dict:
        i = pos[0]
        pos[0] += 1
        return script[i] if i < len(script) else call("wait", {})

    return agent


# ---------------------------------------------------------------------------------------------- episodes
def _install_session_log() -> None:
    """Make the verdict of an event-driven episode carry the session's action log (idempotent, process-wide)."""
    import copy
    from pa_envs import server
    if getattr(server.live_verify, "_pa_session_log", False):
        return
    inner = server.live_verify

    def live_verify(sess):
        out = inner(sess)
        out["details"]["session_log"] = copy.deepcopy(sess.log)
        return out

    live_verify._pa_session_log = True
    server.live_verify = live_verify


def make_service(tasks: list[dict], max_sessions: int = 16, session_log: bool = False):
    """An in-process environment service holding `tasks` (the same object the HTTP server wraps).

    With `session_log`, the verdict of every event-driven episode gets `details["session_log"]`: the timestamped
    record of what happened in simulated time (events fired, notifications delivered, tool calls with their
    outputs, messages to the user, waits). The showcase page and trajectory viewers are built from it.
    """
    os.environ.setdefault("PA_POOL_TOOLS", "task")
    import pa_envs.evolve.pool_server  # noqa: F401  registers the environment factory
    from pa_envs.server import EnvService
    if session_log:
        _install_session_log()
    return EnvService("are_evolve", {"tasks": tasks, "capabilities": []}, max_sessions=max_sessions,
                      idle_timeout=3600, footprint=False, gold_footprint_dir=None)


def serve(tasks: list[dict], host: str = "127.0.0.1", port: int = 9100, max_sessions: int = 64,
          session_log: bool = False) -> None:
    """Serve `tasks` over HTTP (SPEC.md section 3.3) until interrupted. Blocks."""
    import threading
    from http.server import ThreadingHTTPServer
    from pa_envs import server
    svc = make_service(tasks, max_sessions=max_sessions, session_log=session_log)
    threading.Thread(target=svc.reap_idle, daemon=True).start()
    httpd = ThreadingHTTPServer((host, port), server._make_handler(svc))
    httpd.daemon_threads = True
    print(f"PA_ENV_SERVER_READY env=are_evolve http://{host}:{port} tasks={len(tasks)}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def open_episode(service, task_id: str, proto=None):
    """Open one episode for manual driving. The returned object has `.observation` (task, tools, system prompt,
    and for event-driven tasks `live` with the first messages), `.call(name, arguments)`, `.live_say(text)`,
    `.live_poll()`, `.verify(final_answer)` and `.close()`."""
    from pa_envs.protocol import open_episode as _open
    return _open(service, task_id, proto or protocol())


def run_episode(task: dict, agent: Agent | Any, *, proto=None, service=None, keep_messages: bool = True,
                session_log: bool = False) -> dict:
    """Run one episode of `task` with `agent` under the protocol and judge it.

    `service` may be an in-process service (`make_service`), or the URL of an HTTP service (`serve`, or
    `python -m pa_envs.cli serve`); by default a private in-process service is created for the task.

    Returns the result row: `success`, `reward`, `stop_reason` (answered | max_turns | over_ctx | error), `turns`,
    `tool_calls`, `tool_errors`, `details` (failed checks and their categories), and `messages` (the full
    conversation) when `keep_messages` is set. An exception raised by the environment or the agent is reported in
    `error` and counts as a failure.
    """
    from pa_envs.protocol import run_episode_v3
    svc = service or make_service([task], max_sessions=4, session_log=session_log)
    return run_episode_v3(svc, task["task_id"], agent, proto or protocol(), keep_messages=keep_messages)


def evaluate(tasks: list[dict], agent: Agent | Any, *, k: int = 1, workers: int = 4, out: str | Path | None = None,
             proto=None, agent_factory: Callable[[dict], Any] | None = None, verbose: bool = False,
             session_log: bool = False) -> list[dict]:
    """Run every task `k` times and return one result row per episode.

    With `out`, each episode also writes its conversation to `<out>/traj/<task>__k<i>.json.gz` and one line to
    `<out>/results.jsonl`; a rerun skips episodes that already have a line without `error`. Agents are called from
    `workers` threads. If one agent object must not be shared between threads or episodes, pass
    `agent_factory(task) -> agent` instead of `agent`; it is called once per episode.
    `session_log` stores the simulated-time action log of each episode in its trajectory file.
    """
    from pa_envs.protocol import run_episode_v3
    proto = proto or protocol()
    svc = make_service(tasks, max_sessions=max(8, 2 * workers), session_log=session_log)
    done: set = set()
    res_path = None
    if out is not None:
        out = Path(out)
        (out / "traj").mkdir(parents=True, exist_ok=True)
        res_path = out / "results.jsonl"
        if res_path.exists():
            for x in open(res_path, encoding="utf-8"):
                r = json.loads(x)
                if not r.get("error"):
                    done.add((r["task_id"], r["k"]))
    by_id = {t["task_id"]: t for t in tasks}
    jobs = [(t["task_id"], i) for t in tasks for i in range(k) if (t["task_id"], i) not in done]
    lock = threading.Lock()

    def one(job):
        tid, i = job
        try:
            a = agent_factory(by_id[tid]) if agent_factory else agent
            r = run_episode_v3(svc, tid, a, proto, keep_messages=out is not None)
        except Exception as e:  # noqa: BLE001
            r = {"task_id": tid, "success": False, "error": f"{type(e).__name__}: {e}"[:500], "messages": None}
        r["k"] = i
        msgs = r.pop("messages", None)
        det = r.get("details") or {}
        keep = {x: r.get(x) for x in ("task_id", "k", "success", "reward", "progress", "stop_reason", "error",
                                      "turns", "max_turns", "n_tools", "tool_calls", "tool_errors",
                                      "unknown_tool_calls", "over_ctx", "wall_s")}
        keep["failed"] = det.get("failed")
        keep["fail_categories"] = det.get("fail_categories")
        if out is not None:
            with gzip.open(out / "traj" / f"{tid.replace('/', '_')}__k{i}.json.gz", "wt", encoding="utf-8") as f:
                json.dump({"result": r, "messages": msgs}, f, ensure_ascii=False, default=str)
            with lock, open(res_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(keep, ensure_ascii=False, default=str) + "\n")
        if verbose:
            print(json.dumps({x: keep[x] for x in ("task_id", "k", "success", "stop_reason", "turns", "error")},
                             ensure_ascii=False), flush=True)
        return keep

    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(one, jobs))
    if verbose:
        n_ok = sum(1 for r in rows if r.get("success"))
        n_err = sum(1 for r in rows if r.get("error"))
        print(f"eval: {len(rows)} episodes in {time.time() - t0:.0f}s, pass {n_ok}/{len(rows)}, errors {n_err} "
              f"(errors count as failures under protocol v3)" + (f"; results in {res_path}" if res_path else ""))
    return rows
