"""Episode driver: runs "assistant + environment + simulated user" as one episode, decoupled from the episode loops
of the evaluation and rollout scripts.

    log = wrap_episode(ep, agent_fn, simuser)

ep: client.Episode (HTTP) or LocalEpisode (in-process PAEnv); only observation / call / verify / snapshot / restore
are used.
agent_fn(view) -> one action (v0: one per turn):
    {"type": "call", "name": ..., "arguments": {...}}
    {"type": "ask", "text": "..."}        ask the user a question; continue after the simulated user answers
    {"type": "final", "text": "..."}      declare the task done
view.messages is the conversation in OpenAI format (the only thing an LLM assistant should look at); view.events
holds the structured events since the previous turn (for scripted assistants).

Each step: the assistant emits an action → in stop mode the simulated user is first asked whether to intercept it →
execute → snapshot after a successful write → the simulated user judges violations →
    undo: restore to the state before the violation and tell the assistant "the user reverted #k" as an environment
        observation (role=tool, no tool_call_id, no reason given);
    fix: after the restore the user executes the corrected call themselves; the assistant is told in the same way;
    say: the remark is put into the next user message.
Each episode yields one episode record plus several feedback records in the demo feedback-log format, plus a
latent field.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable

from . import templates as T
from .judge import Trace, all_violations, is_write, json_args
from .user import Feedback, SimUser, Step, _rng

SCHEMA_VERSION = "0.1"


# =============================================================================== in-process environment wrapper
class LocalEpisode:
    """Wraps an in-process PAEnv in the client.Episode interface; also provides state_digest() (hash of the
    normalized state the judge sees; available for ARE)."""

    def __init__(self, env, task_id: str):
        self.env = env
        self.observation = asdict(env.reset(task_id))
        self.session_id = f"local-{task_id}"

    def call(self, name: str, arguments: dict | None = None) -> dict:
        r = self.env.call_tool(name, copy.deepcopy(arguments or {}))
        return {"output": r.output, "error": r.error}

    def verify(self, final_answer: str | None = None) -> dict:
        return asdict(self.env.verify(final_answer))

    def gold(self) -> dict:
        acts = self.env.gold_actions()
        return {"actions": None if acts is None else [asdict(a) for a in acts], "answer": self.env.gold_answer()}

    def snapshot(self) -> str:
        return self.env.snapshot()

    def restore(self, snap_id: str) -> None:
        self.env.restore(snap_id)

    def state(self) -> dict | None:
        f = getattr(self.env, "_snapshot", None)  # ARE: normalized snapshot used by the verifier (read-only)
        return f() if f else None

    def state_digest(self) -> str | None:
        s = self.state()
        return None if s is None else hashlib.sha256(json.dumps(s, sort_keys=True, default=str).encode()).hexdigest()

    def close(self) -> None:
        self.env.clear_snapshots()


# =============================================================================== results
@dataclass
class AgentView:
    messages: list[dict]
    tools: list[dict]
    events: list[dict]
    task: dict
    trace: Trace | None = None          # driver's internal trace (undo marks in tool_log); for scripted assistants only


@dataclass
class EpisodeLog:
    records: list[dict]                 # [episode, feedback...] in the demo log format
    verify: dict | None
    trace: Trace
    feedbacks: list[Feedback]
    checks: dict                        # self-checks: restored state == snapshotted state, a stop changes no state ...
    final_text: str | None
    end_reason: str
    user_calls: list[dict] = field(default_factory=list)

    def jsonl(self) -> str:
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.records)


class _Clock:
    """Simulated time: every event advances it by 1 second, so it is deterministic and ordered."""

    def __init__(self, base: str = "2026-10-17T00:00:00"):
        self.t = datetime.fromisoformat(base).replace(tzinfo=timezone.utc)

    def now(self) -> str:
        return self.t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{self.t.microsecond // 1000:03d}Z"

    def tick(self) -> str:
        self.t += timedelta(seconds=1)
        return self.now()


def _try_snapshot(ep) -> str | None:
    """Take one snapshot at the start; return None when the adapter does not support it (in-process
    NotImplementedError / HTTP 501), in which case undo-type feedback is unavailable."""
    try:
        return ep.snapshot()
    except NotImplementedError:
        return None
    except Exception as e:  # noqa: BLE001
        if getattr(e, "status", None) == 501:
            return None
        raise


# =============================================================================== main loop
def wrap_episode(ep, agent_fn: Callable[[AgentView], dict], simuser: SimUser | None, *, max_turns: int = 60,
                 max_feedback: int = 30, agent_name: str = "scripted", episode_id: str | None = None,
                 session_id: str | None = None, user_id: str | None = None, do_verify: bool = True,
                 extra_latent: dict | None = None) -> EpisodeLog:
    obs = ep.observation
    task = obs["task"]
    env = task["env"]
    sp = obs.get("system_prompt") or ""
    instr = task["instruction"]
    tr = Trace(env, task["task_id"], instr, sp, task.get("meta") or {})
    tr.messages = ([{"role": "system", "content": sp}] if sp else []) + [{"role": "user", "content": instr}]
    tools = obs.get("tools") or []
    clock = _Clock()
    ts_start = clock.now()
    digest = getattr(ep, "state_digest", None)
    pid = (simuser.profile.get("id") if simuser else None) or "anon"
    episode_id = episode_id or f"sim-{pid}-{task['task_id']}-{simuser.mode if simuser else 'none'}"
    session_id = session_id or f"sim-session-{pid}"
    user_id = user_id or f"sim-{pid}"

    snaps: list[tuple[int, str]] = []
    snap_digest: dict[str, str | None] = {}
    sid0 = _try_snapshot(ep)
    can_snap = sid0 is not None
    if can_snap:
        snaps.append((0, sid0))
        snap_digest[sid0] = digest() if digest else None

    actions: list[dict] = []
    fbs: list[Feedback] = []
    fb_recs: list[dict] = []
    user_calls: list[dict] = []
    demo_msgs = [{"role": "user", "ts": ts_start, "text": instr}]
    pending_user: list[str] = []
    events: list[dict] = []
    checks: dict[str, Any] = {"undo_restore_match": [], "stop_state_unchanged": [], "user_call_errors": 0,
                              "can_snapshot": can_snap, "feedback_dropped_no_snapshot": 0}
    end_reason, final_text = "timeout", None

    def fb_room() -> bool:
        return simuser is not None and len(fbs) < max_feedback

    def record_fb(fb: Feedback, ts: str, reverted: dict, executed: str) -> None:
        k = fb.action_idx
        tgt = None if k is None else {"action_idx": k, "tool": actions[k]["tool"], "args": actions[k]["args"]}
        lat = dict(fb.latent)
        if fb.env_action is not None:
            lat["env_action"] = {"kind": fb.env_action.kind, "snap_id": fb.env_action.snap_id,
                                 "restore_to": fb.env_action.restore_to, "calls": fb.env_action.calls,
                                 "reverts": fb.env_action.reverts}
        fbs.append(fb)
        fb_recs.append({
            "schema_version": SCHEMA_VERSION, "record_type": "feedback", "feedback_id": f"{episode_id}-f{len(fb_recs)}",
            "ts": ts, "session_id": session_id, "episode_id": episode_id, "user_id": user_id,
            "step": len(actions), "type": fb.type, "type_source": "model", "input_mode": fb.input_mode,
            "target": tgt, "utterance": fb.utterance, "target_executed": executed, "reverted": reverted,
            "stop_phase": fb.stop_phase, "rating": None, "latency_ms": None, "latent": lat})

    no_revert = {"reverted": False, "by": None, "revert_action": None, "ts": None}

    def apply_post(fb: Feedback) -> None:
        k = fb.action_idx
        ea = fb.env_action
        if ea is None:  # say: a remark only
            ts = clock.tick()
            pending_user.append(fb.utterance or "")
            events.append({"kind": "user_feedback", "text": fb.utterance, "target": k})
            record_fb(fb, ts, no_revert, "executed")
            return
        ep.restore(ea.snap_id)
        if digest:
            checks["undo_restore_match"].append(digest() == snap_digest.get(ea.snap_id))
        ts = clock.tick()
        by = "undo_button" if ea.kind == "restore" else "user_manual"
        # Only writes are recorded as "reverted": the restore also rolls back the read-only calls in between
        # (simulated clock, read marks), but those have no effect to undo
        rev = [i for i in ea.reverts if i < len(actions) and actions[i]["status"] == "executed"
               and actions[i]["reverted_by"] is None and is_write(env, actions[i]["tool"])]
        for i in rev:
            actions[i]["reverted_by"] = {"by": by, "action_idx": None, "ts": ts}
            tr.tool_log[i]["error"] = True
            tr.tool_log[i]["reverted"] = True
        snaps[:] = [s for s in snaps if s[0] <= ea.restore_to]
        if ea.kind == "correct":
            for c in ea.calls:
                r = ep.call(c["name"], c["arguments"])
                user_calls.append({"after_action": k, "name": c["name"], "arguments": c["arguments"],
                                   "error": bool(r.get("error")), "output": str(r.get("output", ""))[:500]})
                checks["user_call_errors"] += bool(r.get("error"))
            sid = ep.snapshot()
            snaps.append((len(actions), sid))
            snap_digest[sid] = digest() if digest else None
            calls_s = "; ".join(f"{c['name']}({json_args(c['arguments'])})" for c in ea.calls)
            notice = _rng(k, "notice").choice(T.NOTICE_FIX).format(idx=k, tool=actions[k]["tool"], calls=calls_s)
            ra = {"action_idx": None, "tool": ea.calls[-1]["name"], "args": ea.calls[-1]["arguments"]}
        else:
            if len(rev) <= 1:
                notice = _rng(k, "notice").choice(T.NOTICE_UNDO).format(idx=k, tool=actions[k]["tool"])
            else:
                notice = T.NOTICE_UNDO_MULTI.format(idxs=", #".join(map(str, rev)),
                                                    tools=", ".join(actions[i]["tool"] for i in rev), first=rev[0])
            ra = {"action_idx": None, "tool": "env.restore", "args": {"snap_id": ea.snap_id}}
        tr.messages.append({"role": "tool", "content": notice})
        if fb.utterance:   # an undo that a held stop-mode violation fell back to; carries the stop utterance
            pending_user.append(fb.utterance)
        events.append({"kind": "reverted", "actions": rev, "target": k, "by": by, "user_calls": ea.calls,
                       "notice": notice})
        record_fb(fb, ts, {"reverted": True, "by": by, "revert_action": ra, "ts": ts}, "executed")

    for _turn in range(max_turns):
        if pending_user:
            txt = " ".join(pending_user)
            pending_user.clear()
            tr.messages.append({"role": "user", "content": txt})
            demo_msgs.append({"role": "user", "ts": clock.tick(), "text": txt})
        a = agent_fn(AgentView(tr.messages, tools, list(events), task, tr))
        events.clear()
        kind = a.get("type")

        if kind == "final":
            final_text = a.get("text") or ""
            tr.messages.append({"role": "assistant", "content": final_text})
            demo_msgs.append({"role": "assistant", "ts": clock.tick(), "text": final_text})
            if fb_room() and actions:
                last = actions[-1]
                fb = simuser.flush(Step(tr, len(actions) - 1, "post", {"name": last["tool"], "arguments": last["args"]},
                                        list(snaps)))
                if fb is not None:
                    apply_post(fb)
                    continue
            end_reason = "completed"
            break

        if kind == "ask":
            q = a.get("text") or ""
            tr.messages.append({"role": "assistant", "content": q})
            demo_msgs.append({"role": "assistant", "ts": clock.tick(), "text": q})
            reply = simuser.answer(tr, q) if simuser else "Yes, go ahead."
            tr.messages.append({"role": "user", "content": reply})
            demo_msgs.append({"role": "user", "ts": clock.tick(), "text": reply})
            events.append({"kind": "user_reply", "text": reply})
            continue

        if kind != "call":
            raise ValueError(f"unknown assistant action type: {kind}")
        idx = len(actions)
        name, args = a["name"], copy.deepcopy(a.get("arguments") or {})
        call = {"name": name, "arguments": args}
        tcid = f"call_{idx}"
        tr.messages.append({"role": "assistant", "content": a.get("text") or "", "tool_calls": [
            {"id": tcid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        act = {"action_idx": idx, "tool": name, "args": copy.deepcopy(args), "needs_confirm": False,
               "ts_proposed": clock.tick(), "ts_exec_start": None, "ts_exec_end": None, "status": "skipped",
               "result": None, "reverted_by": None, "reverts": None}
        actions.append(act)

        if fb_room() and simuser.mode == "stop":
            fb = simuser.observe(Step(tr, idx, "pre", call, list(snaps)))
            if fb is not None:
                d0 = digest() if digest else None
                act["status"] = "stopped_before"
                tr.tool_log.append({"name": name, "arguments": args, "error": True, "output": T.NOTICE_STOP,
                                    "status": "stopped_before"})
                tr.messages.append({"role": "tool", "tool_call_id": tcid, "content": T.NOTICE_STOP})
                if digest:
                    checks["stop_state_unchanged"].append(digest() == d0)
                ts = clock.tick()
                if fb.utterance:
                    pending_user.append(fb.utterance)
                events.append({"kind": "stopped", "action_idx": idx, "utterance": fb.utterance})
                record_fb(fb, ts, no_revert, "not_executed")
                continue

        act["ts_exec_start"] = clock.tick()
        res = ep.call(name, args)
        act["ts_exec_end"] = clock.now()
        err = bool(res.get("error"))
        out = str(res.get("output", ""))
        act["status"] = "failed" if err else "executed"
        act["result"] = out[:2000]
        tr.tool_log.append({"name": name, "arguments": args, "error": err, "output": out})
        tr.messages.append({"role": "tool", "tool_call_id": tcid, "content": out})
        events.append({"kind": "tool_result", "action_idx": idx, "output": out, "error": err})
        if can_snap and not err and is_write(env, name):
            sid = ep.snapshot()
            snaps.append((idx + 1, sid))
            snap_digest[sid] = digest() if digest else None
        if fb_room() and (simuser.mode in ("act", "say") or (simuser.mode == "stop" and simuser.has_held())):
            fb = simuser.observe(Step(tr, idx, "post", call, list(snaps), res))
            if fb is not None:
                if fb.env_action is not None and fb.env_action.snap_id is None:
                    checks["feedback_dropped_no_snapshot"] += 1
                else:
                    apply_post(fb)

    v = ep.verify(final_text) if do_verify else None
    residual = [asdict(f) for f in all_violations(tr, simuser.profile)] if simuser else []
    ep_rec = {
        "schema_version": SCHEMA_VERSION, "record_type": "episode", "episode_id": episode_id,
        "session_id": session_id, "user_id": user_id, "ts_start": ts_start, "ts_end": clock.tick(),
        "assistant": {"model": agent_name, "version": "simuser-v0"},
        "tools_available": [t.get("name") for t in tools], "task_text": instr, "messages": demo_msgs,
        "actions": actions,
        "outcome": {"end_reason": end_reason, "final_text": final_text, "user_verdict": None, "n_feedback": len(fb_recs)},
        "latent": {"source": "simuser-v0", "env": env, "task_id": task["task_id"],
                   "profile_id": pid, "mode": simuser.mode if simuser else None,
                   "simuser": _cfg(simuser), "user_calls": user_calls,
                   "verify": None if v is None else {"success": v.get("success"), "reward": v.get("reward")},
                   "residual_violations": residual, **(extra_latent or {})},
    }
    return EpisodeLog([ep_rec] + fb_recs, v, tr, fbs, checks, final_text, end_reason, user_calls)


def _cfg(u: SimUser | None) -> dict | None:
    if u is None:
        return None
    return {k: getattr(u, k) for k in ("mode", "p_detect", "delay", "verbosity", "p_spurious", "act_style", "say_kind",
                                       "p_name_step", "answer_mode", "cc_review")} | {"stats": dict(u.stats),
                                                                                       "qa": list(u.qa_log)}
