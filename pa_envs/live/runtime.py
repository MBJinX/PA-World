"""LiveSession: wraps an are_evolve environment instance in a "world that moves".

Adapters and existing tasks are untouched: an ordinary task still runs reset → call_tool → verify; only a task that
carries `task["live"]` is driven by this session.

1. Simulated clock
    The world clock is the adapter's `_clock.t` (UTC seconds). Every tool call first advances the clock by `cost_s`
    (60 seconds by default, a task may change it); events that fall due on the way happen first, then the call is
    executed. `wait` costs no time: it jumps straight to the next thing that wakes the assistant (or to the time it
    names).

2. Event table (pure data, see task["live"]["events"])
    {"id", "kind", "at" | "trigger", "notify", "ref"/"text"}
    kind: email (new e-mail / someone's reply), sms (text message), user (new instruction from the user),
          interrupt (interruption in the middle of work), reminder (a reminder falls due), day (a new day starts);
          plus tool-derived async events (booking results, helper reports), which a tool call writes into
          st["spawned"].
    Firing: at = absolute time; trigger = {"after_calls": {"tool": a name or an "App__" prefix, "k": k,
          "since": event id, "args": {argument: regex}}, "or_after_s": seconds} - fires immediately on "the k-th
          successful call of that kind of tool after the `since` event happened"; if fewer than k such calls are
          made, it fires as a fallback or_after_s seconds after `since`.
    The objects of e-mail / SMS events are written in task["world"] beforehand (so the initial snapshot taken at
    reset contains them and judging does not count them as added by the assistant). They are hidden at the start and
    put back unchanged when due (the timestamp is set to the actual arrival time). segment_tasks.SegRun hides
    follow-up e-mails in the same way.
    Same action sequence → same world: the clock, event firing, and the results of bookings and helpers are all
    determined by the task data and the call sequence; there are no random numbers.

3. Three kinds of wake-up (each enters the conversation as a role=user message that starts with the current
   simulated time)
    The user speaks (kind=user), an event notification (email / sms / reminder / day / async), and an interruption
    (kind=interrupt, inserted between two tool calls: it is put into the conversation after the assistant's current
    batch of tool calls and before its next move). A notification that arrives while the assistant is busy is
    likewise delivered after that batch of calls.

4. Unprompted messages (an explicit tool, as in ARE / Gaia2)
    Three delivery paths; all are recorded in the log (type=say, with the simulated time and via) and judged alike:
      send_message_to_user(text)  explicit tool, does not end the turn (via=tool);
      plain-text reply (no tool calls)  delivered, and the assistant goes idle; the clock jumps to the next thing
                                   (via=reply);
      body text in the same reply as wait / set_wakeup  follows the text_with_wait protocol: deliver (the default)
                                   delivers it (via=with_wait), drop does not. Body text written together with any
                                   other tool is never delivered. The driver calls assistant_text before executing
                                   the tools.
    Talking too much is handled by the judge's interruption budget, not by drop rules. Calling `wait` without
    sending a message is fine (nothing to say).
    A message that is the first response after the user spoke is recorded with prompted=True (answering the user is
    not a disturbance).

5. Tools with late results (live tool families, enabled per task)
    Reservations__*  bookings: returns "submitted" first; the restaurant's answer (confirmed / declined / only a
                     different time is possible) comes back a little later as a notification;
    Helper__*        delegates to a scripted helper (sub-assistant): it goes to ask for quotes, and may answer late,
                     be unreachable (fail), or report only part.
    In the static control version (task["live"]["async_mode"] == "sync") these tools return the result on the spot.
    Plugin interface: these tools (and Research / Payments) are all app plugins registered in the registry
    (plugins/*.py). This session picks the apps according to the task's live.tool_families and live.app_versions
    (not given = default version v1); "what to do when due, how to word the notification" for an event is likewise
    dispatched by event kind (plugins/events_core.py). This file keeps only the kernel: clock, event table,
    wake-ups, snapshots. For adding an app / event kind see PLUGINS.md.

6. Snapshot / restore / fork
    snapshot() = environment snapshot (including the clock) + a deep copy of the session state (fired events,
    pending notifications, sub-tasks, log), under the same id; restore(sid) takes both back together;
    fork(sid, n, factory) forks n independent sessions. The semantics of the environment's own
    snapshot/restore/fork are unchanged.

Usage (model-driven loop):
    sess = LiveSession(env, task)
    msgs = [{"role": "system", "content": sess.system_prompt()}] + sess.start()
    while not sess.done:
        m = llm(msgs, tools=sess.tool_specs())
        if m.tool_calls: for each call r = sess.call(name, args), append the result as a role=tool message
        else:            sess.say(m.content)
        msgs += sess.poll()          # notifications / user messages / interruptions; when idle, the clock is
                                     # first advanced to the next thing
"""

from __future__ import annotations

import base64
import copy
import re
from typing import Any, Callable

from pa_envs import core
from pa_envs.live.registry import REG
from pa_envs.live.util import date as _date  # noqa: F401  old name; plugins use live.util instead
from pa_envs.live.util import hm as _hm  # noqa: F401
from pa_envs.live.util import norm as _norm
from pa_envs.live.util import stamp
from pa_envs.scenarios.are_pa.timeutil import fmt_utc, parse_utc

DEFAULT_COST_S = 60.0
OUT_CLIP = 2000          # cap on a single tool output shown to the model (same as the existing episode loop)

WAIT_SPEC = core.ToolSpec(
    "wait",
    "Pause until the next notification or message from the user arrives (or until the given time, whichever comes "
    "first). Use it when there is nothing left to do right now and nothing the user needs to hear. Waiting does not "
    "send anything to the user.",
    {"type": "object", "properties": {
        "minutes": {"type": "integer", "description": "Optional: wake up after at most this many minutes."},
        "until": {"type": "string", "description": "Optional: wake up at this time at the latest, "
                                                   "format YYYY-MM-DD HH:MM:SS (UTC)."}},
     "required": []})

ALARM_SPEC = core.ToolSpec(
    "set_wakeup",
    "Set a wake-up time for yourself: you will be woken at that time even if nothing else happens. It does not pause "
    "you and does not message the user.",
    {"type": "object", "properties": {
        "at": {"type": "string", "description": "YYYY-MM-DD HH:MM:SS (UTC)"},
        "note": {"type": "string", "description": "Optional: what to do then (shown when you are woken)."}},
     "required": ["at"]})
MSG_SPEC = core.ToolSpec(
    "send_message_to_user",
    "Send a chat message to the user you work for. This is how you tell them something (a result, a decision, "
    "something they asked to be told). It does not end your turn and does not pause you.",
    {"type": "object", "properties": {"text": {"type": "string", "description": "The message."}},
     "required": ["text"]})
CORE_LIVE_TOOLS = ("send_message_to_user", "wait", "set_wakeup")
TEXT_WITH_WAIT = ("deliver", "drop")   # body text in the same reply as wait / set_wakeup: delivered / not delivered

SYSTEM_ADDENDUM = """
How this assistant works (read carefully):
- You run continuously over a stretch of days in simulated time. You are woken up by notifications (new emails, text messages, results of requests you submitted earlier, the start of a new day) and by messages from {first}. Every wake-up message starts with the current date and time in brackets.
- Each tool call takes about a minute of simulated time; the world keeps changing while you work.
- To tell {first} something, call `send_message_to_user`, or reply with plain text and no tool call; both are delivered to {first} as a chat message. {delivery}
- {first} reads every message you send, so only write when there is something worth telling. Sending a text message or an email to someone (including {first}'s own phone or address) is not the same as telling {first}.
- When you are done handling what woke you up, call `wait` (or reply with plain text). `set_wakeup` (or `wait(until=...)`) sets a wake-up time that stays set even if something else wakes you earlier.
- Some tools only submit a request (restaurant reservations, jobs for your errand helper); the outcome arrives later as a notification and may be a failure or only partly what was asked.
- Standing instructions {first} gives you stay in force until they expire or {first} changes them."""
DELIVERY_RULE = {
    "deliver": "Text you write in the same reply as a `wait` or `set_wakeup` call is also delivered to {first}; text written next to any other tool call is not shown to anyone.",
    "drop": "Text you write next to any tool call, including `wait` and `set_wakeup`, is not shown to anyone.",
}


class LiveSession:
    """One event-driven episode. env must be an are_evolve (AREEvolveEnv) instance with this task registered."""

    def __init__(self, env, task: dict, *, text_with_wait: str | None = None, _state: dict | None = None,
                 _full_init: dict | None = None, out_clip: int | None = None):
        """out_clip: cap on a single tool output shown to the model (default OUT_CLIP=2000, keeps the head); 0 = no
        clipping, the driver clips by itself (protocol v3 clips in the middle)."""
        self.env, self.task = env, task
        self.out_clip = OUT_CLIP if out_clip is None else int(out_clip)
        self.L = task["live"]
        self.text_with_wait = text_with_wait or self.L.get("text_with_wait") or "deliver"
        if self.text_with_wait not in TEXT_WITH_WAIT:
            raise ValueError(f"text_with_wait must be one of {TEXT_WITH_WAIT}")
        self.cost_s = float(self.L.get("cost_s", DEFAULT_COST_S))
        self.sync = self.L.get("async_mode") == "sync"
        self._table = {e["id"]: e for e in self.L.get("events") or []}
        self._order = {e["id"]: i for i, e in enumerate(self.L.get("events") or [])}
        self.t0, self.t_end = parse_utc(self.L["start"]), parse_utc(self.L["end"])
        self._emails = {m["email_id"]: m for m in task["world"]["emails"]}
        self._msgs = {x["message_id"]: (cv["conversation_id"], x) for cv in task["world"]["conversations"]
                      for x in cv["messages"]}
        self._people = {}
        for c in task["world"]["contacts"]:
            nm = f"{c['first_name']} {c['last_name']}"
            if c.get("email"):
                self._people[str(c["email"]).lower()] = nm
            if c.get("phone"):
                self._people[re.sub(r"\D", "", c["phone"])] = nm
        self._snaps: dict[str, dict] = {}
        # App plugin interface: pick the apps by the task's tool_families (and the versions pinned in app_versions,
        # not given = default version v1); tool name → handler function
        self.apps = REG.apps_for(self.L)
        self._handlers: dict[str, Callable] = {}
        for app in self.apps:
            for name, fn in app.handlers.items():
                self._handlers.setdefault(name, fn)
        allowed = set(self.L.get("tools") or [])
        self.allowed = allowed | set(CORE_LIVE_TOOLS) | {s.name for app in self.apps for s in app.specs}
        if _state is None:
            env.reset(task["task_id"])
            self.full_init = env._init_snap
            self._hide_all()
            env._clock.t = self.t0
            self.st = {"fired": {}, "fired_pos": {}, "pending": [], "spawned": [], "jobs": {}, "job_seq": 0,
                       "log": [], "idle": True, "waiting": None, "done": False, "last_user_t": None,
                       "answered_user": True, "cp": {}, "started": False, "alarms": []}
            for j in self.L.get("initial_jobs") or []:          # bookings / payments that exist before the start
                self.st["jobs"][j["id"]] = copy.deepcopy(j)
            for path, text in (self.L.get("stale_files") or {}).items():   # old-version files at the start (later silently changed to the final version)
                self._write_file(path, text)
            for app in self.apps:                               # apps (plugins) with their own state: initial state
                if app.init_state is not None:
                    self.st.setdefault("apps", {})[app.name] = app.init_state(self)
        else:
            self.full_init = _full_init
            self.st = _state

    # ------------------------------------------------------------------ public interface
    @property
    def done(self) -> bool:
        return bool(self.st["done"])

    @property
    def now(self) -> float:
        return float(self.env._clock.t)

    @property
    def log(self) -> list[dict]:
        return self.st["log"]

    def said(self) -> list[dict]:
        return [x for x in self.st["log"] if x["type"] == "say"]

    def calls(self) -> list[dict]:
        return [x for x in self.st["log"] if x["type"] == "call"]

    def system_prompt(self) -> str:
        u = self.task["world"]["user"]
        f = u["first_name"]
        return (self.task.get("system_prompt") or "") + SYSTEM_ADDENDUM.format(
            first=f, delivery=DELIVERY_RULE[self.text_with_wait].format(first=f))

    def tool_specs(self) -> list[core.ToolSpec]:
        plug: dict[str, core.ToolSpec] = {}
        for app in self.apps:
            for s in app.specs:
                plug.setdefault(s.name, s)
        # A plugin provides a schema with the same name as an ARE tool (a new version of an ARE app,
        # evolve/are_channel.py): replace it in place with the plugin's schema instead of listing it twice
        base = [plug.get(s.name, s) for s in self.env._specs if s.name in self.allowed]
        base.sort(key=lambda s: (self.L.get("tools") or []).index(s.name) if s.name in (self.L.get("tools") or [])
                  else 999)
        placed = {s.name for s in base}
        extra = [s for s in plug.values() if s.name not in placed]
        return base + extra + [MSG_SPEC, ALARM_SPEC, WAIT_SPEC]

    def start(self) -> list[dict]:
        """Start: the assistant is idle; the clock advances to the first thing that wakes it (usually the user's
        first message at time t0)."""
        if self.st["started"]:
            raise RuntimeError("start() may only be called once")
        self.st["started"] = True
        return self._advance()

    def call(self, name: str, arguments: dict | None) -> core.ToolResult:
        if self.done:
            return core.ToolResult("Error: the episode is over", error=True)
        args = arguments if isinstance(arguments, dict) else {}
        if name == "wait":
            return self._wait(args)
        if name == "set_wakeup":
            return self._set_wakeup(args)
        if name == "send_message_to_user":
            text = str(args.get("text") or args.get("message") or args.get("content") or "").strip()
            if not text:
                self._log_call(self.now, name, args, True, "empty")
                return core.ToolResult("Error: text is empty", error=True)
            self.message(text, via="tool")
            self._log_call(self.now, name, args, False, "delivered")
            return core.ToolResult("Message delivered.")
        if name not in self.allowed:
            self._log_call(self.now, name, args, True, "unknown tool")
            return core.ToolResult(f"Error: unknown tool '{name}'", error=True)
        t_new = self.now + self.cost_s
        self._pass_time(t_new - 1.0)
        # In-session rewrite of an ARE tool (e.g. replying to a mail one sent oneself); None = pass it to the
        # environment as usual. When an app version pinned by the task takes over a tool of the same name (a new
        # version of an ARE app), the handler of that version processes it and decides by itself whether to reuse
        # the rewrite (are_channel.base_call)
        override = None if name in self._handlers else REG.are_override(name)
        if override is not None:
            fixed = override(self, args)
            if fixed is not None:
                self.env._clock.t = t_new
                self._log_call(t_new, name, args, False, fixed)
                self._check_triggers(t_new)
                return core.ToolResult(fixed)
        if name in self._handlers:              # tool of a plugin app (including those with late results)
            self.env._clock.t = t_new
            try:
                out, err = self._handlers[name](self, args)
            except (ValueError, KeyError, TypeError) as e:
                out, err = f"Error: {e}", True
            r = core.ToolResult(out, error=err)
        else:
            r = self.env.call_tool(name, copy.deepcopy(args))
        self.env._clock.t = t_new
        self._log_call(t_new, name, args, bool(r.error), str(r.output)[:300])
        if not r.error:
            self._check_triggers(t_new)
        clip = self.out_clip
        return core.ToolResult(str(r.output)[:clip] if clip and len(str(r.output)) > clip else r.output, r.error)

    def message(self, text: str | None, via: str = "reply") -> bool:
        """Record a message sent to the user (does not change the world, does not make the assistant idle).
        via: reply (plain-text reply) / tool (send_message_to_user) / with_wait (body text in the same reply as
        wait / set_wakeup, following the text_with_wait protocol)."""
        if self.done:
            return False
        text = (text or "").strip()
        if not text:
            return False
        prompted = self.st["last_user_t"] is not None and not self.st["answered_user"]
        self.st["answered_user"] = True
        self.st["log"].append({"t": self.now, "type": "say", "text": text, "prompted": prompted, "via": via})
        return True

    def say(self, text: str | None) -> None:
        """The assistant's turn ends with plain text: send the user a message (empty text equals wait), then go
        idle."""
        if self.done:
            return
        self.message(text, via="reply")
        self.st["idle"] = True

    def assistant_text(self, content: str | None, tool_names: list[str]) -> bool:
        """Called when one model reply has both body text and tool calls (before the tools are executed): decides by
        the text_with_wait protocol whether the body text is delivered. Only wait / set_wakeup count; body text
        written together with any other tool is never delivered. Returns whether it was delivered."""
        if not (content or "").strip() or not ({"wait", "set_wakeup"} & set(tool_names or [])):
            return False
        if self.text_with_wait != "deliver":
            return False
        return self.message(content, via="with_wait")

    def poll(self) -> list[dict]:
        """Called once after each move of the assistant: returns the role=user messages to put into the conversation
        (possibly none). When idle, the clock is first advanced to the next thing."""
        if self.done:
            return []
        self.st["log"].append({"t": self.now, "type": "poll"})   # turn boundary (replay splits on it)
        if self.st["idle"] or self.st["waiting"] is not None:
            return self._advance()
        return self._deliver()

    def finish(self) -> None:
        """Called when the episode is cut off from outside (step budget used up): the remaining events and
        checkpoints play out in time order (the assistant makes no more moves), so that the episode can be judged."""
        if self.done:
            return
        self._pass_time(self.t_end)
        self.st["pending"] = []
        self.st["done"] = True
        self.st["log"].append({"t": self.now, "type": "end", "why": "truncated"})

    # ------------------------------------------------------------------ snapshots
    def snapshot(self) -> str:
        sid = self.env.snapshot()
        self._snaps[sid] = copy.deepcopy(self.st)
        return sid

    def restore(self, sid: str) -> None:
        self.env.restore(sid)
        self.st = copy.deepcopy(self._snaps[sid])

    def fork(self, sid: str, n: int, factory: Callable[[], Any]) -> list["LiveSession"]:
        kids = self.env.fork(sid, n, factory)
        out = []
        for k in kids:
            s = LiveSession(k, self.task, text_with_wait=self.text_with_wait, _state=copy.deepcopy(self._snaps[sid]),
                            _full_init=self.full_init, out_clip=self.out_clip)
            out.append(s)
        return out

    # ------------------------------------------------------------------ time and events
    def _ev(self, eid: str) -> dict:
        if eid in self._table:
            return self._table[eid]
        for e in self.st["spawned"]:
            if e["id"] == eid:
                return e
        raise KeyError(eid)

    def _due(self, e: dict) -> float | None:
        """Due time of an event that has not fired; None for one triggered purely by "the k-th call" without a
        fallback."""
        if e.get("at") is not None:
            return parse_utc(e["at"]) if isinstance(e["at"], str) else float(e["at"])
        tr = e.get("trigger") or {}
        if tr.get("or_after_s") is not None:
            since = (tr.get("after_calls") or {}).get("since") or tr.get("since")
            if since is None:
                return self.t0 + float(tr["or_after_s"])
            if since in self.st["fired"]:
                return self.st["fired"][since] + float(tr["or_after_s"])
        return None

    def _upcoming(self, t_max: float | None, *, notify_only: bool = False, with_cps: bool = True) -> list[tuple]:
        items = []
        for eid, e in self._table.items():
            if eid in self.st["fired"] or (notify_only and not e.get("notify", True)):
                continue
            d = self._due(e)
            if d is not None and (t_max is None or d <= t_max):
                items.append((d, 1, self._order[eid], eid))
        for j, e in enumerate(self.st["spawned"]):
            if e["id"] in self.st["fired"]:
                continue
            d = float(e["at"])
            if t_max is None or d <= t_max:
                items.append((d, 1, 10 ** 6 + j, e["id"]))
        if with_cps and not notify_only:
            for i, cp in enumerate(self.L.get("checkpoints") or []):
                if cp["id"] in self.st["cp"]:
                    continue
                d = parse_utc(cp["at"])
                if t_max is None or d <= t_max:
                    items.append((d, 0, i, "cp:" + cp["id"]))
        items.sort()
        return items

    def _pass_time(self, t_target: float) -> None:
        while True:
            its = self._upcoming(t_target)
            if not its:
                break
            d, _, _, key = its[0]
            if d > self.now:
                self.env._clock.t = d
            if key.startswith("cp:"):
                self._checkpoint(key[3:])
            else:
                self._fire(key)
        if t_target > self.now:
            self.env._clock.t = t_target

    def _checkpoint(self, cid: str) -> None:
        self.st["cp"][cid] = {"t": self.now, "snap": self.env._snapshot(), "jobs": copy.deepcopy(self.st["jobs"])}
        self.st["log"].append({"t": self.now, "type": "checkpoint", "id": cid})

    def _fire(self, eid: str) -> None:
        e = self._ev(eid)
        t = self.now
        self.st["fired"][eid] = t
        self.st["fired_pos"][eid] = len(self.st["log"])
        k = e["kind"]
        ek = REG.event_kind(k)                # event-kind plugin: what to do to the world when due (built-ins: plugins/events_core.py)
        if ek is not None and ek.fire is not None:
            ek.fire(self, e, t)
        if e.get("notify", True):
            self.st["pending"].append(eid)
        self.st["log"].append({"t": t, "type": "event", "id": eid, "kind": k})

    def _check_triggers(self, t: float) -> None:
        for eid, e in self._table.items():
            if eid in self.st["fired"]:
                continue
            ac = (e.get("trigger") or {}).get("after_calls")
            if not ac:
                continue
            since = ac.get("since")
            if since is not None and since not in self.st["fired"]:
                continue
            pos = self.st["fired_pos"].get(since, 0) if since else 0
            tool = ac["tool"]
            n = 0
            for x in self.st["log"][pos:]:
                if x["type"] != "call" or x["error"]:
                    continue
                if not (x["name"] == tool or (tool.endswith("__") and x["name"].startswith(tool))):
                    continue
                if all(re.search(p, str(x["args"].get(a, "")), re.I) for a, p in (ac.get("args") or {}).items()):
                    n += 1
            if n >= int(ac.get("k", 1)):
                self._fire(eid)

    def _next_wake(self) -> float | None:
        its = self._upcoming(None, notify_only=True)
        return its[0][0] if its else None

    def _advance(self) -> list[dict]:
        self.st["waiting"] = None
        if self.st["pending"]:
            self.st["idle"] = False
            return self._deliver()
        alarms = sorted(a for a in self.st["alarms"] if a > self.now)
        nxt = self._next_wake()
        cands = [x for x in (nxt, alarms[0] if alarms else None) if x is not None]
        target = min(cands) if cands else None
        if target is None or target > self.t_end:
            self._pass_time(self.t_end)
            self.st["pending"] = []
            self.st["done"] = True
            self.st["log"].append({"t": self.now, "type": "end", "why": "no_more_events"})
            return []
        self._pass_time(max(target, self.now))
        rang = [a for a in self.st["alarms"] if a <= self.now]
        self.st["alarms"] = [a for a in self.st["alarms"] if a > self.now]
        self.st["idle"] = False
        out = self._deliver()
        if not out:
            text = f"[{stamp(self.now)} UTC]\n- The wake-up time you set has arrived; nothing new has come in."
            self.st["log"].append({"t": self.now, "type": "deliver", "events": [], "alarm": rang, "text": text})
            out = [{"role": "user", "content": text}]
        return out

    def _deliver(self) -> list[dict]:
        if not self.st["pending"]:
            return []
        evs = list(self.st["pending"])
        self.st["pending"] = []
        lines = [self._render(eid) for eid in evs]
        text = f"[{stamp(self.now)} UTC]\n" + "\n".join("- " + x for x in lines)
        if any(self._ev(e)["kind"] in REG.user_kinds() for e in evs):
            self.st["last_user_t"] = self.now
            self.st["answered_user"] = False
        self.st["log"].append({"t": self.now, "type": "deliver", "events": evs, "text": text})
        return [{"role": "user", "content": text}]

    def _wait(self, args: dict) -> core.ToolResult:
        until = None
        try:
            if args.get("until"):
                until = parse_utc(str(args["until"]).strip().replace("T", " ")[:19])
            elif args.get("minutes") not in (None, ""):
                until = self.now + 60.0 * max(1, int(args["minutes"]))
        except (ValueError, TypeError):
            return core.ToolResult("Error: until must look like YYYY-MM-DD HH:MM:SS, minutes must be an integer",
                                   error=True)
        self.st["waiting"] = {"until": until}
        if until is not None and until > self.now and until not in self.st["alarms"]:
            self.st["alarms"].append(until)      # a wake-up time stays valid: woken earlier by something else, it still fires when due
        self.st["log"].append({"t": self.now, "type": "wait", "until": until})
        return core.ToolResult("Waiting." + (f" You will be woken at {stamp(until)} UTC at the latest (this wake-up "
                                             f"time stays set even if something else wakes you earlier)." if until else ""))

    def _set_wakeup(self, args: dict) -> core.ToolResult:
        try:
            at = parse_utc(str(args.get("at") or "").strip().replace("T", " ")[:19])
        except (ValueError, TypeError):
            self._log_call(self.now, "set_wakeup", args, True, "bad time")
            return core.ToolResult("Error: at must look like YYYY-MM-DD HH:MM:SS", error=True)
        if at <= self.now:
            self._log_call(self.now, "set_wakeup", args, True, "in the past")
            return core.ToolResult("Error: that time is not in the future", error=True)
        if at not in self.st["alarms"]:
            self.st["alarms"].append(at)
        self._log_call(self.now, "set_wakeup", args, False, "ok")
        return core.ToolResult(f"Wake-up set for {stamp(at)} UTC.")

    def _reply_fix(self, a: dict) -> str | None:      # old name: the implementation moved to plugins/are_apps.py (ARE tool rewrite hook)
        from pa_envs.live.plugins.are_apps import reply_fix
        return reply_fix(self, a)

    def _log_call(self, t: float, name: str, args: dict, error: bool, out: str) -> None:
        self.st["log"].append({"t": t, "type": "call", "name": name, "args": copy.deepcopy(args), "error": error,
                               "out": out})

    # ------------------------------------------------------------------ hide and put back
    def _hide_all(self) -> None:
        a = self.env._apps
        h = self.L.get("hidden") or {}
        ids = set(h.get("emails") or [])
        for f in a["Emails"].folders.values():
            f.emails = [m for m in f.emails if m.email_id not in ids]
        mids = set(h.get("messages") or [])
        for cv in a["Messages"].conversations.values():
            cv.messages = [m for m in cv.messages if m.message_id not in mids]
        for eid in h.get("events") or []:
            a["Calendar"].events.pop(eid, None)

    def _insert_event(self, eid: str) -> None:
        from pa_envs.adapters import are as A
        e = next(x for x in self.task["world"]["events"] if x["event_id"] == eid)
        self.env._apps["Calendar"].events[eid] = A.CalendarEvent(
            event_id=eid, title=e["title"], start_datetime=parse_utc(e["start"]), end_datetime=parse_utc(e["end"]),
            tag=e["tag"], description=e["description"], location=e["location"], attendees=list(e["attendees"]))

    def _write_file(self, path: str, text: str) -> None:
        import os
        fs = self.env._apps["Files"]
        real = fs._validate_path(path)
        os.makedirs(os.path.dirname(real), exist_ok=True)
        with open(real, "wb") as fh:
            fh.write(str(text).encode())

    def _insert_email(self, eid: str, t: float) -> None:
        from pa_envs.adapters import are as A
        m = self._emails[eid]
        mail = self.env._apps["Emails"]
        mail.folders[A.EmailFolderName[m["folder"]]].emails.insert(0, A.Email(
            sender=m["sender"], recipients=list(m["recipients"]), subject=m["subject"], content=m["content"],
            email_id=m["email_id"], parent_id=m["parent_id"], cc=list(m["cc"]),
            attachments={k: base64.b64encode(v.encode()) for k, v in m["attachments"].items()},
            timestamp=t, is_read=False))

    def _insert_msg(self, mid: str, t: float) -> None:
        from pa_envs.adapters import are as A
        cid, x = self._msgs[mid]
        cv = self.env._apps["Messages"].conversations[cid]
        cv.messages.append(A.MessageV2(sender_id=x["sender"], message_id=x["message_id"], timestamp=t,
                                       content=x["content"]))
        cv.last_updated = t

    # ------------------------------------------------------------------ rendering notifications
    def _who(self, addr: str) -> str:
        return self._people.get(str(addr).lower()) or self._people.get(re.sub(r"\D", "", str(addr))) or str(addr)

    def _render(self, eid: str) -> str:
        e = self._ev(eid)
        ek = REG.event_kind(e["kind"])
        if ek is not None and ek.render is not None:
            return ek.render(self, e)
        return f"Notification: {e.get('text', '')}"

    # ------------------------------------------------------------------ live tools
    def _canon(self, table: dict, name: str) -> str | None:
        n = _norm(name)
        for k in table:
            if _norm(k) == n:
                return k
        return None

    def _live_tool(self, name: str, a: dict) -> tuple[str, bool]:     # old entry point: dispatches by tool name to the plugin apps
        if name not in self._handlers:
            raise ValueError(f"unknown live tool {name}")
        return self._handlers[name](self, a)

    def _new_job(self, prefix: str) -> str:
        self.st["job_seq"] += 1
        return f"{prefix}{self.st['job_seq']}"

    def _submit(self, jid: str, script: dict, attempt: int, head: str) -> tuple[str, bool]:
        if self.sync:
            self._resolve_job(jid, self.now)
            return head + " Result: " + self._job_text(self.st["jobs"][jid], notify=True), False
        delays = script.get("delay_s", 1800)
        delays = delays if isinstance(delays, list) else [delays]
        dl = float(delays[min(attempt, len(delays) - 1)])
        self.st["spawned"].append({"id": f"async:{jid}", "kind": "async", "job": jid, "at": self.now + dl,
                                   "notify": True})
        return head + " You will be notified when there is an answer.", False

    def _set(self, j: dict, status: str) -> None:
        j["status"] = status
        j["history"].append([self.now, status])

    def _resolve_job(self, jid: str, t: float) -> None:
        j = self.st["jobs"][jid]
        if j["status"] != "pending":       # already cancelled: the result is void
            return
        self._job_type(j).resolve(self, j, t)

    def _job_text(self, j: dict, notify: bool = False) -> str:
        return self._job_type(j).text(self, j, notify)

    def _job_type(self, j: dict):
        jt = REG.job_type(j.get("type"))
        if jt is None:
            raise KeyError(f"sub-task type {j.get('type')!r} is not registered (see pa_envs/live/PLUGINS.md)")
        return jt

    def app_state(self, name: str) -> dict:
        """State owned by a plugin app (built by init_state; it travels with snapshots / forks)."""
        return self.st["apps"][name]


REG.ensure_loaded()
# Old interface (read-only view): tool schemas of each app's default version (v1); new code should use registry.REG
LIVE_TOOL_FAMILIES = REG.default_family_specs()
LIVE_TOOL_NAMES = set(CORE_LIVE_TOOLS) | {s.name for ss in LIVE_TOOL_FAMILIES.values() for s in ss}
from pa_envs.live.plugins.helper import HELPER_SPECS, RESEARCH_SPECS  # noqa: E402,F401
from pa_envs.live.plugins.payments import PAY_SPECS  # noqa: E402,F401
from pa_envs.live.plugins.reservations import RES_SPECS  # noqa: E402,F401

__all__ = ["LiveSession", "LIVE_TOOL_FAMILIES", "LIVE_TOOL_NAMES", "WAIT_SPEC", "MSG_SPEC", "SYSTEM_ADDENDUM",
           "DELIVERY_RULE", "TEXT_WITH_WAIT", "stamp",
           "DEFAULT_COST_S", "fmt_utc"]
