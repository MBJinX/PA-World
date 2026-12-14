"""Wrap a PAEnv adapter as an HTTP service. Uses only the standard library and runs in the venv of each environment.

Usage:
    <venv>/bin/python -m pa_envs.server --env workbench --port 9100
    # the adapter module defaults to pa_envs.adapters.<env>; override it with --module
    # adapter constructor arguments: --env-kwargs '{"data_dir": "..."}'

Protocol (everything is JSON):
    GET    /health                         → {"env", "sessions", "pool"}
    GET    /tasks?split=train              → {"tasks": [Task...]}
    POST   /sessions        {"task_id"}    → {"session_id", "observation"}
                            {"task_id", "profile": {...}}  optional: profile of the simulated user for this episode;
                            accepted only if the adapter has set_profile (a preference-aware adapter: the prompt
                            variant that states the preferences, preference-aware judging), otherwise 500
    POST   /sessions/<sid>/call {"name", "arguments"} → ToolResult
    POST   /sessions/<sid>/verify {"final_answer"}    → VerifyResult (no more calls on the session afterwards)
    GET    /sessions/<sid>/gold            → {"actions": [...] | null, "answer": str | null}
    DELETE /sessions/<sid>                 → {"ok": true}

Snapshot, restore, fork (additional routes; the routes above and their response formats are unchanged; always 501
when the adapter does not implement them, see the snapshot hooks of core.PAEnv):
    GET    /capabilities                   → {"env", "snapshot": bool, "fork": bool}
    POST   /sessions/<sid>/snapshot  {}    → {"snap_id"}
    POST   /sessions/<sid>/restore   {"snap_id"}        → {"ok": true, "snap_id"}
    POST   /sessions/<sid>/fork      {"snap_id", "n"}   → {"snap_id", "sessions": [{"session_id", "observation"}...]}
    DELETE /sessions/<sid>/snapshots/<snap_id>          → {"ok": true}
  - restore also takes the session's verified flag and its footprint record (the list of write calls) back to the
    time of the snapshot; so a verified session restored to a point before verify can call tools and verify again
    (used for evaluating counterfactual branches).
  - Each of the n sessions created by fork takes one session slot, gets an instance from the instance pool, is
    reset to the same task and then restored; the same snap_id can be restored in a child session too. The parent
    session is not affected. Child sessions share no state with each other or with the parent.
  - Snapshots are stored in the instance and are dropped on DELETE /sessions/<sid> or when an idle session is
    reclaimed.

Segmented tasks (`pa_envs.evolve.seg_session`; only for tasks with `len(task["segments"]) > 1` in ARE-based
environments):
    POST   /sessions        {"task_id", "segments": true}  the client declares that it will advance segment by
                            segment. For a segmented task observation.task.instruction holds only what the user
                            says in turn 1, and there is an extra observation["segments"] = {n_segments, n_turns,
                            index, kinds}. Without segments, or for a task that is not segmented: request and
                            response are byte-for-byte the same as before (a segmented task is still served as one
                            flattened task instruction)
    POST   /sessions/<sid>/segment {"index": k}  → {index, n_turns, n_segments, seg, kind, instruction, advance_s,
                            checkpoint, user_ops}: first runs the segment-level checkpoint of the previous segment,
                            then releases the follow-up e-mails of turn k, advances the clock and executes user_ops
                            on behalf of the user; instruction already carries the opening phrase
                            ("(2 hours later) " etc.). k must be the current turn + 1
    verify on a segmented session: success = the final state passes and every checkpoint passes and the last turn
                            was reached; details additionally has final_success / checkpoints / fail_segs /
                            first_fail_seg / segments / user_ops. The footprint merges the changes the environment
                            made on behalf of the user into its starting point; they are not attributed to the agent
    snapshot / restore / fork save and load the segment state as well.

Event-driven tasks (`pa_envs.live`; only for tasks with a `live` key in ARE-based environments):
    POST   /sessions        {"task_id", "live": {"text_with_wait": "drop"|"deliver", "out_clip": int}}
                            the client declares that it will advance by event-driven turns. For an event-driven
                            task a live.runtime.LiveSession is created: system_prompt / tools of the observation
                            are replaced by the session's own (including send_message_to_user / wait / set_wakeup),
                            task.instruction is the messages that wake the assistant at the start (joined by
                            "\n\n"), and there is an extra observation["live"] = {mode, text_with_wait, n_wake,
                            out_clip, n_events}. out_clip ≤ 0 means tool output is not clipped inside the session
                            (the caller truncates it). Without live, or for a task that is not event-driven:
                            request and response are byte-for-byte the same as before
    POST   /sessions/<sid>/call         an event-driven session goes through LiveSession.call (advances the
                            simulated clock, fires events)
    POST   /sessions/<sid>/live/text {"content", "tool_names"} → {"delivered": bool}  for a reply with text + tool
                            calls; call it before executing the tools. The text_with_wait setting decides whether
                            the text counts as delivered to the user
    POST   /sessions/<sid>/live/say  {"text"}  → {"ok": true}  a reply with text only: deliver it to the user; the
                            assistant becomes idle
    POST   /sessions/<sid>/live/poll {}        → {"messages": [{"role": "user", "content"}...], "done": bool, "now": str}
                            call once after every move of the assistant: the notification / interruption / wake-up
                            messages to append to the conversation; done=True means the episode is over
    verify on an event-driven session: a session that has not ended is finished first (the remaining events play out
                            on schedule), then judged by live.judge; reward = success (binary), details is the full
                            output of the judge (progress = fraction of milestones passed) plus live_stats. No
                            footprint is produced (the judge has its own collateral-damage check)
    snapshot / restore / fork save and load the simulated clock and the event table (LiveSession.st) as well.

Concurrency: when the adapter has thread_safe=False, all environment operations are serialised globally; scale out
by starting more processes (the client keeps a pool of addresses).
Sessions idle for more than --idle-timeout seconds are reclaimed, so that a rollout that exits abnormally does not
leak them.

Defence against unrequested extra actions (footprint.py): after open the footprint of the initial state is
recorded, after every call the write calls are recorded, and before verify the footprint is taken once more and
compared with the gold write footprint (--gold-footprint-dir, files <env>_<split>.jsonl; default
DEFAULT_GOLD_FOOTPRINT_DIR). The result goes into VerifyResult.details["footprint"] (the adapter's reward and the
other details are unchanged; whether to penalise is up to the training side):
    fingerprint_kind     granularity of a state unit (record / json_path_depth3 / table_row / call_count /
                         adapter-defined)
    touched_by_agent     state units changed by the agent (as judged: ignored prefixes such as read traces are
                         already removed); null for call_count environments
    touched_by_gold      state units changed by gold (ignored prefixes removed likewise); null without a gold footprint
    extra_writes         list of extra operations "del:<unit>" / "mod:<unit>" / "add:<unit>"; for AppWorld the
                         "<method>:<app.api>" entries that gold does not have
    n_extra_writes       number of extra operations; AppWorld uses extra_write_calls; null without a gold footprint
                         (not judged)
    extra_write_calls    number of write calls of the agent beyond gold's n_gold_writes
    agent_write_calls / n_agent_writes / n_gold_writes / agent_ops / gold("loaded"|"missing") / ms (footprint
                         overhead of this session)
All footprint computation happens inside the session lock and the serial lock, right after the adapter call, with
no extra lock; an error is only recorded in footprint.error and does not affect judging.
--footprint off disables it (details has no footprint).
"""

from __future__ import annotations

import argparse
import importlib
import json
import threading
import time
import traceback
import uuid
from contextlib import nullcontext
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from pa_envs import core
from pa_envs import footprint as F

DEFAULT_GOLD_FOOTPRINT_DIR = str(Path(__file__).resolve().parents[1] / "outputs" / "envgate" / "gold_footprint")


def _now() -> float:
    """Monotonic clock. time.time / perf_counter are not used: environments such as AppWorld freeze time with
    freezegun, which freezes these two as well and breaks idle reclaiming and timing (live sessions were reclaimed
    by mistake within 75 seconds)."""
    return time.clock_gettime(time.CLOCK_MONOTONIC)


class SessionNotFound(Exception):
    pass


class _Session:
    __slots__ = ("env", "last_used", "verified", "lock", "task_id", "fp", "snaps", "seg", "live")

    def __init__(self, env: core.PAEnv, task_id: str = "", fp: F.EpisodeFootprint | None = None, seg: Any = None,
                 live: Any = None):
        self.env = env
        self.last_used = _now()
        self.verified = False
        self.lock = threading.Lock()
        self.task_id = task_id
        self.fp = fp
        self.snaps: dict[str, dict] = {}   # snap_id → session-level state at snapshot time (verified, footprint record, segment state)
        self.seg = seg                     # segmented session (seg_session.SegSession); None if not segmented
        self.live = live                   # event-driven session (live.runtime.LiveSession); None if not event-driven


_FP_FIELDS = ("u0", "last", "stale", "n_opaque")


def _fp_save(fp: F.EpisodeFootprint | None) -> dict | None:
    """Per-episode record of the footprint tracker (u0 / last are only ever replaced as a whole, so a shallow copy
    is enough; write_calls is a list of lists)."""
    if fp is None:
        return None
    st = {k: getattr(fp, k) for k in _FP_FIELDS}
    st["write_calls"] = [list(w) for w in fp.write_calls]
    return st


def _fp_load(fp: F.EpisodeFootprint | None, st: dict | None) -> None:
    if fp is None or st is None:
        return
    for k in _FP_FIELDS:
        setattr(fp, k, st[k])
    fp.write_calls = [list(w) for w in st["write_calls"]]


def _open_segmented(env: core.PAEnv, task_id: str):
    """Create a SegSession for a segmented task (only ARE-based environments have segmented tasks; for other
    environments and for tasks that are not segmented, return None without importing evolve)."""
    task = (getattr(env, "_by_id", None) or {}).get(task_id)
    if not task or len(task.get("segments") or []) <= 1:
        return None
    from pa_envs.evolve.seg_session import open_session
    return open_session(env, task_id)


def live_task(env: core.PAEnv, task_id: str) -> dict | None:
    task = (getattr(env, "_by_id", None) or {}).get(task_id)
    return task if task and isinstance(task.get("live"), dict) else None


def _set_live_clip(out_clip: Any) -> int:
    """LiveSession clips every tool output with the module-level constant OUT_CLIP (default 2000, keeping the head);
    out_clip ≤ 0 turns this off (the caller truncates in the middle instead).
    All event-driven sessions of a process share this one value: do not mix different out_clip values in one server."""
    from pa_envs.live import runtime as LR
    if out_clip is None:
        return LR.OUT_CLIP
    v = int(out_clip)
    LR.OUT_CLIP = v if v > 0 else 10 ** 9
    return v


def n_wake_of(task: dict) -> int:
    """Number of events that wake the assistant (events whose notify is not False)."""
    return sum(1 for e in task["live"].get("events") or [] if e.get("notify", True))


def _open_live(env: core.PAEnv, task_id: str, opts: dict):
    """Create a LiveSession for an event-driven task and start it; return (None, None) for a task that is not
    event-driven (without importing live)."""
    task = live_task(env, task_id)
    if task is None:
        return None, None
    from pa_envs.live.runtime import LiveSession
    clip = _set_live_clip(opts.get("out_clip"))
    sess = LiveSession(env, task, text_with_wait=opts.get("text_with_wait") or None)
    first = sess.start()
    info = {"mode": task["live"].get("mode"), "text_with_wait": sess.text_with_wait, "n_wake": n_wake_of(task),
            "out_clip": clip, "n_events": len(task["live"].get("events") or [])}
    return sess, (first, info)


def patch_live_observation(obs_d: dict, sess, first: list[dict], info: dict) -> dict:
    obs_d["tools"] = [asdict(s) for s in sess.tool_specs()]
    obs_d["system_prompt"] = sess.system_prompt()
    obs_d["task"]["instruction"] = "\n\n".join(str(m.get("content") or "") for m in first)
    obs_d["live"] = dict(info, done=sess.done)
    return obs_d


def live_stats(sess) -> dict:
    log = sess.log
    says = [x for x in log if x["type"] == "say"]
    return {"n_calls": sum(1 for x in log if x["type"] == "call"), "n_says": len(says),
            "n_says_reply": sum(1 for x in says if x.get("via") == "reply"),
            "n_says_tool": sum(1 for x in says if x.get("via") == "tool"),
            "n_says_with_wait": sum(1 for x in says if x.get("via") == "with_wait"),
            "n_polls": sum(1 for x in log if x["type"] == "poll"),
            "truncated": any(x["type"] == "end" and x.get("why") == "truncated" for x in log)}


def live_verify(sess) -> dict:
    """Judge an event-driven session: finish it first if it has not ended, then run live.judge; returns a dict
    shaped like VerifyResult."""
    from pa_envs.live.judge import judge
    if not sess.done:
        sess.finish()
    res = judge(sess)
    details = {k: v for k, v in res.items() if k not in ("reward", "success")}
    details["live_stats"] = live_stats(sess)
    return {"reward": float(res["reward"]), "success": bool(res["success"]), "details": details}

class EnvService:
    def __init__(self, env_name: str, env_kwargs: dict[str, Any], max_sessions: int, idle_timeout: float,
                 footprint: bool = True, gold_footprint_dir: str | None = DEFAULT_GOLD_FOOTPRINT_DIR):
        self.env_name = env_name
        self.env_kwargs = env_kwargs
        self.max_sessions = max_sessions
        self.idle_timeout = idle_timeout
        self.sessions: dict[str, _Session] = {}
        self.pool: list[core.PAEnv] = []      # instances already built and reusable (ready after the next reset)
        self.meta_lock = threading.Lock()     # protects the two containers sessions / pool
        probe = core.make(env_name, **env_kwargs)
        self.env_cls = type(probe)
        self.serial = nullcontext() if probe.thread_safe else threading.Lock()
        self.pool.append(probe)
        self._raw_tasks = getattr(probe, "_by_id", None)   # raw tasks of ARE-based environments (/tasks?segments=1 reads turn 1 from them)
        self.footprint = footprint
        self.footprinter = F.footprinter_for(env_name, probe) if footprint else None
        self.gold_fp = F.GoldFootprints(gold_footprint_dir if footprint else None, env_name)
        self._task_cache: dict[str, list[core.Task]] = {}
        self._task_lock = threading.Lock()
        self._live_first: dict[str, dict] = {}

    # ---- instance pool ----
    def _acquire(self) -> core.PAEnv:
        with self.meta_lock:
            if self.pool:
                return self.pool.pop()
        return core.make(self.env_name, **self.env_kwargs)

    def _release(self, env: core.PAEnv) -> None:
        with self.meta_lock:
            self.pool.append(env)

    def _get(self, sid: str) -> _Session:
        with self.meta_lock:
            s = self.sessions.get(sid)
        if s is None:
            raise SessionNotFound(f"session does not exist or was reclaimed: {sid}")
        s.last_used = _now()
        return s

    # ---- protocol implementation ----
    def tasks(self, split: str, segments: bool = False, live: bool = False) -> list[dict]:
        """segments: for a segmented task, instruction is replaced by what the user says in turn 1 and a `segments`
        key is added (the same as open with segments); when omitted, the result is the same as in earlier versions.
        live: for an event-driven task, instruction is replaced by the messages of the first wake-up at the start
        (the same as in the observation of open with live) and `live` = {n_wake, n_events, mode} is added; rows of
        tasks that are not event-driven are unchanged."""
        with self._task_lock:
            if split not in self._task_cache:
                env = self._acquire()
                try:
                    with self.serial:
                        self._task_cache[split] = env.list_tasks(split)
                finally:
                    self._release(env)
            out = [asdict(t) for t in self._task_cache[split]]
        if segments and self._raw_tasks:
            from pa_envs.evolve.seg_session import task_row_first_turn
            out = [task_row_first_turn(t, self._raw_tasks.get(t["task_id"])) for t in out]
        if live and self._raw_tasks:
            out = [self._live_first_row(t) if isinstance((self._raw_tasks.get(t["task_id"]) or {}).get("live"), dict) else t
                   for t in out]
        return out

    def _live_first_row(self, row: dict) -> dict:
        tid = row["task_id"]
        with self._task_lock:
            got = self._live_first.get(tid)
        if got is None:
            env = self._acquire()
            try:
                with self.serial:
                    _sess, (first, info) = _open_live(env, tid, {"out_clip": None})
            finally:
                self._release(env)
            got = {"instruction": "\n\n".join(str(m.get("content") or "") for m in first),
                   "live": {k: info[k] for k in ("n_wake", "n_events", "mode")}}
            with self._task_lock:
                self._live_first[tid] = got
        return dict(row, instruction=got["instruction"], live=dict(got["live"]))

    def open(self, task_id: str, profile: dict | None = None, segments: bool = False, live: dict | None = None) -> dict:
        with self.meta_lock:
            if len(self.sessions) >= self.max_sessions:
                raise RuntimeError(f"session limit reached ({self.max_sessions})")
        set_profile = getattr(self.env_cls, "set_profile", None)
        if profile is not None and set_profile is None:
            raise ValueError(f"the adapter of {self.env_name} does not accept a profile (start the server with a profile-aware adapter module via --module)")
        env = self._acquire()
        fp = F.EpisodeFootprint(self.footprinter) if self.footprinter is not None else None
        seg = None
        lsess = lopen = None
        try:
            with self.serial:
                if set_profile is not None:
                    env.set_profile(profile)   # instances are reused: clear the previous episode's profile even if none is given
                obs = env.reset(task_id)
                if live is not None:
                    lsess, lopen = _open_live(env, task_id, live)   # event-driven task: judged by live.judge, no footprint
                if lsess is not None:
                    fp = None
                if segments and lsess is None:
                    seg = _open_segmented(env, task_id)   # segmented task: hide the follow-up e-mails (the footprint starts after that)
                if fp is not None:
                    fp.start(env)
        except Exception:
            # an instance whose reset failed is in an unreliable state: discard it instead of returning it to the pool
            try:
                env.close()
            finally:
                raise
        sid = uuid.uuid4().hex
        with self.meta_lock:
            self.sessions[sid] = _Session(env, task_id, fp, seg, lsess)
        obs_d = asdict(obs)
        if seg is not None:
            from pa_envs.evolve.seg_session import patch_observation
            obs_d = patch_observation(obs_d, seg)
        if lsess is not None:
            obs_d = patch_live_observation(obs_d, lsess, *lopen)
        return {"session_id": sid, "observation": obs_d}

    def _live(self, sid: str) -> tuple[_Session, Any]:
        s = self._get(sid)
        if s.live is None:
            raise ValueError("this session is not event-driven (the task is not event-driven, or open was called without live)")
        return s, s.live

    def live_text(self, sid: str, content: str | None, tool_names: list[str]) -> dict:
        s, ls = self._live(sid)
        with s.lock, self.serial:
            return {"delivered": bool(ls.assistant_text(content, list(tool_names or [])))}

    def live_say(self, sid: str, text: str | None) -> dict:
        s, ls = self._live(sid)
        with s.lock, self.serial:
            ls.say(text)
        return {"ok": True}

    def live_poll(self, sid: str) -> dict:
        from pa_envs.live.runtime import stamp
        s, ls = self._live(sid)
        with s.lock, self.serial:
            msgs = ls.poll()
            return {"messages": [{"role": m.get("role", "user"), "content": m.get("content")} for m in msgs],
                    "done": ls.done, "now": stamp(ls.now)}

    def segment(self, sid: str, index: int) -> dict:
        s = self._get(sid)
        with s.lock:
            if s.seg is None:
                raise ValueError("this session is not segmented (the task is not segmented, or open was called without segments: true)")
            if s.verified:
                raise RuntimeError("this session is already verified; cannot enter the next segment")
            with self.serial:
                before = s.fp.units_now(s.env) if s.fp is not None else None
                out = s.seg.advance(index)
                if s.fp is not None:
                    s.fp.rebase(s.env, before)
            return out

    def call(self, sid: str, name: str, arguments: dict) -> dict:
        s = self._get(sid)
        with s.lock:
            if s.verified:
                raise RuntimeError("this session is already verified; no more tool calls")
            # By contract the adapter returns argument errors and the like as an error result. An exception that is
            # really raised means a bug of the environment itself: it is reported as 500, and the training side marks
            # the sample as an environment fault instead of blaming the agent.
            with self.serial:
                if s.live is not None:
                    return asdict(s.live.call(name, arguments or {}))
                r = s.env.call_tool(name, arguments or {})
                if s.fp is not None:
                    s.fp.after_call(s.env, name, arguments or {}, r)
                return asdict(r)

    def verify(self, sid: str, final_answer: str | None) -> dict:
        s = self._get(sid)
        with s.lock:
            if s.live is not None:
                with self.serial:
                    out = live_verify(s.live)
                s.verified = True
                return out
            with self.serial:
                # The footprint takes the final state before verify, the same point at which envgate exports the gold
                # footprint (AppWorld's verify writes to disk and commits automatically).
                foot = s.fp.finish(s.env, self.gold_fp.get(s.task_id)) if s.fp is not None else None
                r = s.env.verify(final_answer) if s.seg is None else s.seg.finish(final_answer)
            s.verified = True
            out = asdict(r)
            if foot is not None:
                if not isinstance(out.get("details"), dict):
                    out["details"] = {}
                out["details"]["footprint"] = foot
            return out

    def gold(self, sid: str) -> dict:
        s = self._get(sid)
        with s.lock, self.serial:
            acts = s.env.gold_actions()
            ans = s.env.gold_answer()
        return {"actions": None if acts is None else [asdict(a) for a in acts], "answer": ans}

    # ---- snapshot, restore, fork ----
    def capabilities(self) -> dict:
        ok = core.supports_snapshot(self.env_cls)
        return {"env": self.env_name, "snapshot": ok, "fork": ok}

    def snapshot(self, sid: str) -> dict:
        s = self._get(sid)
        with s.lock, self.serial:
            snap_id = s.env.snapshot() if s.live is None else s.live.snapshot()
            s.snaps[snap_id] = {"verified": s.verified, "fp": _fp_save(s.fp)}
            if s.seg is not None:
                s.snaps[snap_id]["seg"] = s.seg.save()
        return {"snap_id": snap_id}

    def restore(self, sid: str, snap_id: str) -> dict:
        s = self._get(sid)
        with s.lock, self.serial:
            if s.live is not None:
                s.live.restore(snap_id)
            else:
                s.env.restore(snap_id)
            st = s.snaps.get(snap_id)
            if st is not None:
                s.verified = st["verified"]
                _fp_load(s.fp, st["fp"])
                if s.seg is not None and st.get("seg") is not None:
                    s.seg.load(st["seg"])
        return {"ok": True, "snap_id": snap_id}

    def drop_snapshot(self, sid: str, snap_id: str) -> None:
        s = self._get(sid)
        with s.lock, self.serial:
            s.env.drop_snapshot(snap_id)
            s.snaps.pop(snap_id, None)

    def fork(self, sid: str, snap_id: str, n: int) -> dict:
        n = int(n)
        if n < 1:
            raise ValueError("fork needs n >= 1")
        s = self._get(sid)
        with s.lock, self.serial:
            payload = s.env.export_snapshot(snap_id)
            st = s.snaps.get(snap_id)
            lst = None
            if s.live is not None:
                import copy
                lst = (copy.deepcopy(s.live._snaps[snap_id]), s.live.full_init, s.live.task, s.live.text_with_wait)
        with self.meta_lock:
            if len(self.sessions) + n > self.max_sessions:
                raise RuntimeError(f"forking {n} sessions would exceed the session limit {self.max_sessions} (currently {len(self.sessions)})")
        made: list[str] = []
        out = []
        try:
            for _ in range(n):
                env = self._acquire()
                kseg = None
                try:
                    with self.serial:
                        obs = env.reset(s.task_id)
                        if s.seg is not None:   # segmented session: the child gets a segment state too, restored to the snapshot's
                            kseg = _open_segmented(env, s.task_id)
                        env.import_snapshot(payload, snap_id)
                        env.restore(snap_id)
                        if kseg is not None and st is not None and st.get("seg") is not None:
                            kseg.load(st["seg"])
                        klive = None
                        if lst is not None:   # event-driven session: the child continues from the snapshot's clock and event table
                            import copy
                            from pa_envs.live.runtime import LiveSession
                            klive = LiveSession(env, lst[2], text_with_wait=lst[3], _state=copy.deepcopy(lst[0]),
                                                _full_init=lst[1])
                            klive._snaps[snap_id] = copy.deepcopy(lst[0])
                except Exception:
                    env.close()  # unreliable state: not returned to the pool
                    raise
                fp = (F.EpisodeFootprint(self.footprinter) if self.footprinter is not None and klive is None
                      else None)
                kid = _Session(env, s.task_id, fp, kseg, klive)
                if st is not None:
                    kid.verified = st["verified"]
                    _fp_load(fp, st["fp"])
                    kid.snaps[snap_id] = {"verified": st["verified"], "fp": _fp_save(fp)}
                    if kseg is not None and st.get("seg") is not None:
                        kid.snaps[snap_id]["seg"] = st["seg"]
                elif fp is not None:
                    with self.serial:
                        fp.start(env)
                ksid = uuid.uuid4().hex
                with self.meta_lock:
                    self.sessions[ksid] = kid
                made.append(ksid)
                kobs = asdict(obs)
                if kseg is not None:
                    from pa_envs.evolve.seg_session import patch_observation
                    kobs = patch_observation(kobs, kseg)
                    kobs["segments"]["index"] = kseg.cur
                if klive is not None:
                    t = lst[2]
                    kobs = patch_live_observation(kobs, klive, [], {
                        "mode": t["live"].get("mode"), "text_with_wait": klive.text_with_wait, "n_wake": n_wake_of(t),
                        "out_clip": None, "n_events": len(t["live"].get("events") or [])})
                out.append({"session_id": ksid, "observation": kobs})
        except Exception:
            for k in made:
                self.close(k)
            raise
        return {"snap_id": snap_id, "sessions": out}

    def close(self, sid: str) -> None:
        with self.meta_lock:
            s = self.sessions.pop(sid, None)
        if s is not None:
            s.env.clear_snapshots()  # snapshots live in the instance: clear them before it returns to the pool
            s.snaps.clear()
            self._release(s.env)

    def reap_idle(self) -> None:
        while True:
            time.sleep(min(60.0, self.idle_timeout / 2))
            now = _now()
            with self.meta_lock:
                stale = [sid for sid, s in self.sessions.items() if now - s.last_used > self.idle_timeout]
            for sid in stale:
                self.close(sid)


def _make_handler(svc: EnvService):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # the default logs one line per request, too noisy during rollouts
            pass

        def _send(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def _route(self, method: str) -> None:
            url = urlparse(self.path)
            parts = [p for p in url.path.split("/") if p]
            try:
                if method == "GET" and parts == ["health"]:
                    return self._send(200, {"env": svc.env_name, "sessions": len(svc.sessions), "pool": len(svc.pool),
                                            "footprint": {"on": svc.footprinter is not None,
                                                          "kind": getattr(svc.footprinter, "kind", None),
                                                          "gold_tasks": len(svc.gold_fp)}})
                if method == "GET" and parts == ["capabilities"]:
                    return self._send(200, svc.capabilities())
                if method == "GET" and parts == ["tasks"]:
                    q = parse_qs(url.query)
                    split = q.get("split", ["train"])[0]
                    seg = q.get("segments", ["0"])[0].lower() in ("1", "true", "yes")
                    if q.get("live", ["0"])[0].lower() in ("1", "true", "yes"):
                        return self._send(200, {"tasks": svc.tasks(split, seg, live=True)})
                    return self._send(200, {"tasks": svc.tasks(split, seg)})
                if method == "POST" and parts == ["sessions"]:
                    b = self._body()
                    return self._send(200, svc.open(b["task_id"], b.get("profile"), bool(b.get("segments")),
                                                    b.get("live") if isinstance(b.get("live"), dict) else None))
                if len(parts) >= 2 and parts[0] == "sessions":
                    sid = parts[1]
                    if method == "DELETE" and len(parts) == 2:
                        svc.close(sid)
                        return self._send(200, {"ok": True})
                    if method == "POST" and parts[2:] == ["call"]:
                        b = self._body()
                        return self._send(200, svc.call(sid, b["name"], b.get("arguments") or {}))
                    if method == "POST" and parts[2:] == ["segment"]:
                        return self._send(200, svc.segment(sid, int(self._body()["index"])))
                    if method == "POST" and parts[2:] == ["verify"]:
                        return self._send(200, svc.verify(sid, self._body().get("final_answer")))
                    if method == "POST" and parts[2:3] == ["live"] and len(parts) == 4:
                        b = self._body()
                        if parts[3] == "text":
                            return self._send(200, svc.live_text(sid, b.get("content"), b.get("tool_names") or []))
                        if parts[3] == "say":
                            return self._send(200, svc.live_say(sid, b.get("text")))
                        if parts[3] == "poll":
                            return self._send(200, svc.live_poll(sid))
                    if method == "GET" and parts[2:] == ["gold"]:
                        return self._send(200, svc.gold(sid))
                    if method == "POST" and parts[2:] == ["snapshot"]:
                        return self._send(200, svc.snapshot(sid))
                    if method == "POST" and parts[2:] == ["restore"]:
                        return self._send(200, svc.restore(sid, self._body()["snap_id"]))
                    if method == "POST" and parts[2:] == ["fork"]:
                        b = self._body()
                        return self._send(200, svc.fork(sid, b["snap_id"], b.get("n", 1)))
                    if method == "DELETE" and len(parts) == 4 and parts[2] == "snapshots":
                        svc.drop_snapshot(sid, parts[3])
                        return self._send(200, {"ok": True})
                return self._send(404, {"error": f"unknown route {method} {url.path}"})
            except (SessionNotFound, core.SnapshotNotFound) as e:
                return self._send(404, {"error": str(e)})
            except core.SnapshotNotSupported as e:
                return self._send(501, {"error": str(e)})
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=5)})

        def do_GET(self):
            self._route("GET")

        def do_POST(self):
            self._route("POST")

        def do_DELETE(self):
            self._route("DELETE")

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--module", default=None, help="adapter module, default pa_envs.adapters.<env>")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--env-kwargs", default="{}", help="adapter constructor arguments, JSON")
    ap.add_argument("--max-sessions", type=int, default=64)
    ap.add_argument("--idle-timeout", type=float, default=1800.0)
    ap.add_argument("--footprint", choices=("on", "off"), default="on",
                    help="defence against unrequested extra actions: verify.details.footprint (see the module docstring)")
    ap.add_argument("--gold-footprint-dir", default=DEFAULT_GOLD_FOOTPRINT_DIR,
                    help="directory of gold write footprints exported by envgate (<env>_<split>.jsonl); "
                         "if missing, only the agent's footprint is reported and extra writes are not judged")
    args = ap.parse_args()

    importlib.import_module(args.module or f"pa_envs.adapters.{args.env}")
    svc = EnvService(args.env, json.loads(args.env_kwargs), args.max_sessions, args.idle_timeout,
                     footprint=args.footprint == "on", gold_footprint_dir=args.gold_footprint_dir)
    threading.Thread(target=svc.reap_idle, daemon=True).start()
    httpd = ThreadingHTTPServer((args.host, args.port), _make_handler(svc))
    httpd.daemon_threads = True
    print(f"PA_ENV_SERVER_READY env={args.env} http://{args.host}:{args.port} footprint={args.footprint} "
          f"gold_footprint_tasks={len(svc.gold_fp)}", flush=True)
    httpd.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
