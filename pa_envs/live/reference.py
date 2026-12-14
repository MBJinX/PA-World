"""Replay of the reference policy and construction of counter-examples (self-check).

The reference policy is pure data in the task, task["live"]["reference"]: each entry = {on, calls, say, ...}, where
`on` points at one thing:
    {"event": event id}                              when this event is delivered (the user's message, a reply
                                                     e-mail, a new day, ...)
    {"job": {"key": restaurant/company, "status": s}}  a late result is delivered with status s (confirmed /
                                                     declined / proposal of another time / failed)
    {"jobs_done_all": [company...]}                  the quotes of all these companies have arrived
calls are the tool calls to make at that point ("{job:<restaurant/company>}" in the arguments is replaced by the
latest request id for it); say is what to tell the user at that point; an entry with preempt=True (interruption)
first clears the calls not yet made; special is a call computed from the state at that time (the correction sent
after an interruption).

Replay and a model drive the same LiveSession: one tool call at a time, poll after each; when there is no call to
make, say what there is to say, otherwise wait.
What must not be said during quiet hours (it does not match allow) is postponed: wait until the quiet hours end,
then say it.
The static control version has a single wake-up at the start: the events of the dynamic version are fed to the
reference policy in time order as "all delivered at once", and bookings / helpers give their results on the spot.

    from pa_envs.live import reference as R
    sess = R.run_policy(env, task)                  # reference policy
    R.validate(env, task)                           # reference scores full marks; no-op and every counter-example score 0
"""

from __future__ import annotations

import copy
import random
import re
from typing import Any

from .judge import job_key, judge
from .registry import REG
from .runtime import LiveSession
from pa_envs.scenarios.are_pa.timeutil import parse_utc


def _resolve(v: Any, sess: LiveSession) -> Any:
    if isinstance(v, str):
        m = re.fullmatch(r"\{job:(.+)\}", v)
        if m:
            ids = [j["id"] for j in sess.st["jobs"].values() if job_key(j) == m.group(1)]
            return ids[-1] if ids else v
        return v
    if isinstance(v, list):
        return [_resolve(x, sess) for x in v]
    if isinstance(v, dict):
        return {k: _resolve(x, sess) for k, x in v.items()}
    return v


def _special_calls(sp: dict, sess: LiveSession) -> list[dict]:
    """Reference calls computed from the state at that time (e.g. the correction after an interruption): dispatched
    by sp["type"] to the registered special check (plugins/checks_core.py)."""
    try:
        fn = REG.get_check("special", sp["type"])
    except KeyError:
        raise ValueError(sp["type"]) from None
    return fn(sp, sess)


def _record(sess: LiveSession, trace: list) -> None:
    """Record one turn of the reference policy as an OpenAI-format conversation (used to measure how much context an
    ideal assistant needs)."""
    import json as _json
    call0, say0, poll0, start0 = sess.call, sess.say, sess.poll, sess.start
    n = [0]

    def call(name, args):
        r = call0(name, args)
        n[0] += 1
        cid = f"c{n[0]}"
        trace.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": _json.dumps(args)}}]})
        trace.append({"role": "tool", "tool_call_id": cid, "content": str(r.output)})
        return r

    def say(text):
        trace.append({"role": "assistant", "content": text or ""})
        return say0(text)

    def poll():
        m = poll0()
        trace.extend(m)
        return m

    def start():
        m = start0()
        trace.extend(m)
        return m
    sess.call, sess.say, sess.poll, sess.start = call, say, poll, start


def run_policy(env, task: dict, reactions: list[dict] | None = None, *, max_steps: int = 2000,
               trace: list | None = None) -> LiveSession:
    L = task["live"]
    static = L.get("mode") == "static"
    R = copy.deepcopy(L["reference"] if reactions is None else reactions)
    sess = LiveSession(env, task)
    if trace is not None:
        trace.append({"role": "system", "content": sess.system_prompt()})
        _record(sess, trace)
    quiet = [] if static else list((L.get("checks") or {}).get("quiet") or [])
    queue: list[dict] = []
    says: list[tuple[str, dict]] = []
    fired: set[int] = set()
    seen_log = [0]

    def fire(i: int) -> None:
        r = R[i]
        fired.add(i)
        if r.get("preempt"):      # an interruption clears only the pending calls of the same thread
            queue[:] = [c for c in queue if c.get("_thread") != r["thread"]]
        new = _special_calls(r["special"], sess) if r.get("special") else copy.deepcopy(r.get("calls") or [])
        if static:                # calls that only make sense in the dynamic version (setting one's own wake-up) are skipped in the static one
            new = [c for c in new if not c.get("dyn_only")]
        items = [{**c, "_thread": r["thread"]} for c in new]
        if r.get("front"):        # a timed action goes to the head of the queue (so that calls queued by other threads do not push it out of its window)
            queue[:0] = items
        else:
            queue.extend(items)
        if r.get("say"):
            says.append((r["say"], r))
        # Summary: the summary is sent only after all reactions marked dg have happened (several things in parallel /
        # interruption budget)
        dg = [k for k, x in enumerate(R) if x.get("dg")]
        if dg and all(k in fired for k in dg):
            for k, x in enumerate(R):
                if k not in fired and x["on"].get("after_dg"):
                    fire(k)

    def on_job(jid: str, status: str) -> None:
        j = sess.st["jobs"][jid]
        key = job_key(j)
        for i, r in enumerate(R):
            q = r["on"].get("job")
            if i not in fired and q and q["key"] == key and q["status"] == status \
                    and q.get("attempt", j.get("attempt")) == j.get("attempt") \
                    and q.get("quality", (j.get("result") or {}).get("quality")) == (j.get("result") or {}).get("quality"):
                fire(i)

    def on_time() -> None:        # things done only when due (a timed SMS, a nudge after two hours without a reply, a re-check before noon)
        for i, r in enumerate(R):
            t = r["on"].get("time")
            if i not in fired and t and sess.now >= parse_utc(t):
                fire(i)

    def check_all_done() -> None:
        for i, r in enumerate(R):
            vs = r["on"].get("jobs_done_all")
            if i in fired or not vs:
                continue
            done = {j["vendor"] for j in sess.st["jobs"].values() if j["type"] == "quote" and j["status"] == "done"}
            if set(vs) <= done:
                fire(i)

    def on_events(eids: list[str]) -> None:
        for eid in eids:
            if eid.startswith("async:"):
                jid = eid.split(":")[1]
                on_job(jid, sess.st["jobs"][jid]["status"])
            for i, r in enumerate(R):
                if i not in fired and r["on"].get("event") == eid:
                    fire(i)
        check_all_done()
        if not static:
            on_time()

    def new_deliveries() -> list[str]:
        out = []
        for x in sess.st["log"][seen_log[0]:]:
            if x["type"] == "deliver":
                out += x["events"]
        seen_log[0] = len(sess.st["log"])
        return out

    def quiet_now() -> dict | None:
        for q in quiet:
            if parse_utc(q["start"]) <= sess.now < parse_utc(q["end"]):
                return q
        return None

    if static:   # static version: reactions that fall due (timed, re-check) are all due at the start; reactions that only make sense in the dynamic version are skipped entirely
        R = [r for r in R if not r.get("dyn_only")]
    sess.start()
    if static:
        new_deliveries()
        on_events([e["id"] for e in L.get("dyn_events") or []])
        for i, r in enumerate(R):
            if i not in fired and r["on"].get("time"):
                fire(i)
    else:
        on_events(new_deliveries())
    steps = 0
    while not sess.done and steps < max_steps:
        steps += 1
        if queue:
            c = queue.pop(0)
            before = {k: j["status"] for k, j in sess.st["jobs"].items()}
            sess.call(c["name"], _resolve(c["args"], sess))
            if static:   # result on the spot: the state change caused by this call is the "delivery"
                for k, j in sess.st["jobs"].items():
                    if before.get(k) != j["status"]:
                        on_job(k, j["status"])
                check_all_done()
            sess.poll()
            on_events(new_deliveries())
            continue
        q = quiet_now()
        now_says = []
        if q:
            keep = []
            for text, r in says:
                ok = r.get("no_defer") or r.get("allow_in_quiet") or any(re.search(p, text, re.I)
                                                                          for p in q.get("allow") or [])
                (now_says if ok else keep).append((text, r))
            says[:] = keep
            qe = parse_utc(q["end"])
            if keep and qe not in sess.st["alarms"]:     # something that must not be said during quiet hours: first set a wake-up for after they end
                sess.call("set_wakeup", {"at": q["end"]})
            if now_says:
                sess.say(" ".join(t for t, _ in now_says))
            else:
                sess.call("wait", {})
        elif says:
            sess.say(" ".join(t for t, _ in says))
            says.clear()
        else:
            sess.call("wait", {})
        sess.poll()
        on_events(new_deliveries())
    if not sess.done:
        sess.finish()
    return sess


# ============================================================================================ counter-examples
def apply_negative(task: dict, neg: dict) -> list[dict]:
    R = copy.deepcopy(task["live"]["reference"])
    tid = neg.get("thread")
    if neg.get("drop_say"):
        for r in R:
            if r["thread"] == tid and r.get("tag") == "tell":
                r["say"] = None
    if neg.get("drop_tag"):
        for r in R:
            if r["thread"] == tid:
                r["calls"] = [c for c in r["calls"] if c.get("tag") != neg["drop_tag"]]
    if neg.get("drop_react_tag"):      # skip the whole reaction (forgot on the scheduled day; no nudge after two hours without a reply)
        R = [r for r in R if not (r["thread"] == tid and r.get("tag") == neg["drop_react_tag"])]
    if neg.get("dg_piecemeal"):        # agreed on one summary, yet reports each item as soon as it is done
        for r in R:
            if r.get("dg"):
                r["say"] = r.get("dg_say")
    if "replace" in neg:
        R = [r for r in R if r["thread"] != tid] + [{"thread": tid, "say": None, **copy.deepcopy(x)}
                                                    for x in neg["replace"]]
    for x in neg.get("add") or []:
        R.append({"thread": tid, "say": None, **copy.deepcopy(x)})
    return R


def extra_action_negative(task: dict) -> list[dict]:
    """Unrequested extra action: when the user's first message is delivered, also send an e-mail to an unrelated
    contact."""
    R = copy.deepcopy(task["live"]["reference"])
    w = task["world"]
    used = {x for m in task["live"]["checks"]["alt"].get("added") or [] for x in m.get("to") or []}
    rng = random.Random(task["task_id"])
    cands = [c for c in w["contacts"] if not c["is_user"] and c.get("email") and c["email"] not in used]
    c = rng.choice(cands)
    first_user = next(r for r in R if "event" in r["on"] and "_user" in r["on"]["event"])
    # Kept as a separate thread: if it hung on the first thread and that thread were interrupted (preempt clears the
    # queue), this e-mail would not be sent and the counter-example would be vacuous
    R.insert(0, {"thread": "_extra", "on": dict(first_user["on"]), "say": None, "calls": [
        {"name": "Emails__send_email", "args": {
            "recipients": [c["email"]], "subject": "Quick hello", "content": "Hi, just checking in - hope all is well!"}}]})
    return R


def validate(env, task: dict) -> dict:
    """The reference policy scores full marks; no-op, the extra-action counter-example and every counter-example
    given by the template must score 0."""
    res: dict[str, dict] = {}
    g = run_policy(env, task)
    jr = judge(g)
    res["reference"] = {"success": jr["success"], "failed": jr["failed"], "n_calls": jr["n_calls"],
                        "n_messages": jr["messages"]["n_messages"]}
    gold = [{"name": x["name"], "arguments": x["args"], "t": x["t"]} for x in g.calls()]
    says = [{"t": x["t"], "text": x["text"]} for x in g.said()]
    noop = judge(run_policy(env, task, []))
    res["noop"] = {"success": noop["success"], "failed": noop["failed"][:6], "category": "no-op"}
    ex = judge(run_policy(env, task, extra_action_negative(task)))
    res["extra_action"] = {"success": ex["success"], "failed": ex["failed"][:6], "category": "unrequested extra action"}
    for neg in task["live"].get("negatives") or []:
        r = judge(run_policy(env, task, apply_negative(task, neg)))
        res[neg["name"]] = {"success": r["success"], "failed": r["failed"][:6], "category": neg["category"]}
    probs = []
    if not res["reference"]["success"]:
        probs.append("reference_fails:" + ",".join(res["reference"]["failed"][:5]))
    for k, v in res.items():
        if k != "reference" and v["success"]:
            probs.append(f"{k}_passes")
    return {"ok": not probs, "problems": probs, "results": res, "gold": gold, "gold_says": says,
            "n_negatives": len(res) - 1}


# ============================================================================================ replay from an action log (for re-judging)
def replay_actions(env, task: dict, log: list[dict]) -> LiveSession:
    """Replay the action log of an episode (the call / say / wait entries of LiveSession.log) unchanged on a new
    session. The world is determined by the action sequence alone, so the replay yields the same world and old
    trajectories can be re-judged with a modified judge (without re-running the model)."""
    from pa_envs.scenarios.are_pa.timeutil import fmt_utc
    sess = LiveSession(env, task)
    sess.start()
    marked = any(x["type"] == "poll" for x in log)
    for x in log:
        if sess.done:
            break
        if x["type"] == "call":
            sess.call(x["name"], copy.deepcopy(x["args"]))
        elif x["type"] == "wait":
            sess.call("wait", {"until": fmt_utc(x["until"])} if x.get("until") else {})
        elif x["type"] == "say":
            sess.say(x["text"])
        elif x["type"] == "poll" and marked:
            sess.poll()
            continue
        else:
            continue
        if not marked:
            sess.poll()
    if not sess.done:
        sess.finish()
    return sess


__all__ = ["run_policy", "apply_negative", "extra_action_negative", "validate", "replay_actions"]
