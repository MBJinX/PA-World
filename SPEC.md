# PA-World specification

Version 0.1. This document is normative: it states what an environment, a task, a plugin and an agent integration
must do to be compatible with PA-World. `AGENTS.md` tells a coding agent how to do the common jobs step by step;
`pa_envs/live/PLUGINS.md` is the detailed reference for the plugin interfaces.

The words MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119.

Contents: [1 Concepts](#1-concepts) · [2 Task format](#2-task-format) · [3 Environment interface](#3-environment-interface) ·
[4 Event-driven sessions](#4-event-driven-sessions) · [5 Episode protocol](#5-episode-protocol-v3) ·
[6 Plugins](#6-plugins) · [7 Judging](#7-judging) · [8 Quality gates](#8-quality-gates) ·
[9 Determinism](#9-determinism-and-state) · [10 Reporting results](#10-reporting-results) ·
[11 Conformance checklists](#11-conformance-checklists)

---

## 1 Concepts

| Term | Meaning |
|---|---|
| **World** | The state the assistant acts on: the user's contacts, e-mails, calendar, text messages, files, plus the state of plugin apps (bookings, payments, ...). It lives in code. No language model is involved in holding or changing state. |
| **App** | A named group of tools over one part of the world, e.g. `Emails`, `Calendar`, `Reservations`. |
| **Tool** | One function the assistant can call. Named `<App>__<verb>` (two underscores). Described by a JSON Schema in the OpenAI function-calling shape. |
| **Late-result tool** | A tool that only submits a request. Its outcome arrives later, in simulated time, as a notification, and may be a failure or only part of what was asked. |
| **Simulated clock** | World time in UTC seconds. It moves when the assistant acts (each tool call costs simulated time) and when the assistant waits. It never depends on wall-clock time. |
| **Event** | Something that happens at a simulated time without the assistant acting: the user says something, an e-mail arrives, a file is edited silently, a new day starts. |
| **Wake-up** | A message that starts a new assistant turn: a user message, a notification, an interruption, or a wake-up time the assistant set for itself. |
| **Episode** | One run of one task: reset the world, let the assistant act until the task's time span ends or its turn budget is used up, then judge. |
| **Task** | A JSON object: an initial world, an event table, the tools on offer, checks, a reference policy and counter-examples. |
| **Check** | One rule the judge evaluates. A check produces one or more named **milestones** (booleans). |
| **Reference policy** | A scripted correct assistant, stored in the task as reactions to events. It exists to prove the task is solvable and the judge accepts a correct solution. |
| **Counter-example** | A scripted wrong behaviour derived from the reference policy (skip a step, act before a late result arrives, message during quiet hours, ...). It must score 0. |
| **Plugin** | A Python module that registers apps, event kinds and checks without changing the core. |
| **Protocol** | The fixed interaction settings under which episodes are run and scores are reported (tool list, truncation, turn budget, context handling, sampling). Current: v3. |

Two kinds of task exist. **Event-driven tasks** (the main kind; `task["live"]` is present) run over one to five
simulated days with a clock and an event table. **Static tasks** (`task["live"]` absent) give one instruction, or a
few instructions in segments, against a world that only changes through the assistant's own tool calls.

---

## 2 Task format

A tasks file is JSON Lines: one task per line, UTF-8.

### 2.1 Common fields

| Field | Type | Meaning |
|---|---|---|
| `task_id` | string | Globally unique. Conventionally `<set>/<family>_<tier>_<seed>`. |
| `env` | string | Registered environment name. `are_evolve` for everything in this repository. |
| `split` | string | `train`, `dev` or `test`. |
| `family` | string | Task family, e.g. `live_interrupt`. |
| `category` | string | `live` for event-driven tasks. |
| `instruction` | string | The first thing the user says. |
| `system_prompt` | string | Identity of the user and the current simulated time. The session appends its operating instructions (section 4.5). |
| `world` | object | Initial world: `user`, `contacts`, `emails`, `events` (calendar), `conversations` (text messages), `files`, `known_users`, `now`. Objects that arrive later in the episode are already present here and are hidden until their event fires (section 4.2). |
| `expect` | array | Final-state expectation used by static tasks; event-driven tasks keep theirs in `live.checks.alt`. |
| `gold_actions`, `gold_answer` | array, string or null | Reference solution of a static task. |
| `meta` | object | Provenance, family, tier, generator version, difficulty knobs. Not interpreted by the judge. `meta.gold_n_actions`, the number of tool calls of the reference solution, MUST be set: the turn budget is computed from it (section 5). |

All times are strings `YYYY-MM-DD HH:MM:SS` in UTC.

### 2.2 The `live` object (event-driven tasks)

| Field | Meaning |
|---|---|
| `mode` | `dynamic` (events unfold over time) or `static` (the control version: everything has already happened and is handed over in one message). |
| `start`, `end` | Time span of the episode. |
| `cost_s` | Simulated seconds each tool call takes (default 60). |
| `tools` | Names of the base-app tools offered. |
| `tool_families` | Plugin apps offered, by app name. |
| `app_versions` | Optional `{app: version}` for apps the task needs in a non-default version. Absent means default version for every app. |
| `apps` | Optional `{app: config}`: per-task configuration of plugin apps (what "the other side" will answer, and when). |
| `events` | The event table (section 4.2). |
| `hidden` | Ids of world objects that are invisible until their event fires. |
| `checks` | What the judge evaluates (section 7). |
| `checkpoints` | Predicates evaluated at fixed simulated times. |
| `reference` | The reference policy: a list of reactions `{thread, on, calls, say, tag}`. |
| `negatives` | Counter-examples: edits of the reference policy, each with `name` and `category`. |
| `timeline` | Event ids in firing order (informative). |

A task MUST NOT rely on any state that is not in the task object. Two processes that load the same task and
apply the same actions MUST end in the same world and the same verdict.

---

## 3 Environment interface

There are three equivalent ways in. They are layers of the same thing: the Python API wraps the service object,
and the HTTP server wraps the same service object.

### 3.1 Python API (`pa_envs.api`)

```python
from pa_envs import api

tasks  = api.load_tasks("data/dev/live_dev.jsonl")
rows   = api.selfcheck(tasks)                       # judge-correctness check, no model
agent  = api.openai_agent("http://127.0.0.1:8000/v1", "my-model")
result = api.run_episode(tasks[0], agent)           # one episode under protocol v3
rows   = api.evaluate(tasks, agent, k=1, workers=8, out="runs/my_model")
```

`api.reference_agent(task)` returns a scripted agent that plays the task's reference policy; it needs no model
and passes every task, which makes it the way to see a full episode and to test a driver.

An **agent** is a callable `agent(messages, tools) -> message`:

* `messages`: the conversation so far, OpenAI chat format (`system`, `user`, `assistant` with optional
  `tool_calls`, `tool`).
* `tools`: `[{"type": "function", "function": {"name", "description", "parameters"}}, ...]`.
* return value: `{"content": str, "tool_calls": [{"id", "type": "function", "function": {"name", "arguments"}}] or None}`,
  where `arguments` is a JSON string or an object.

The agent is stateless from the environment's point of view: everything it needs is in `messages`. An agent that
keeps its own memory, planner or sub-agents MAY do so, as long as it answers with one assistant message per call.

`run_episode` returns a result row:

| Key | Meaning |
|---|---|
| `success`, `reward` | `True` / `1.0` only if every milestone passed. |
| `progress` | Fraction of milestones passed (diagnostic; not the score). |
| `stop_reason` | `answered` (the episode ran to its end), `max_turns`, `over_ctx`, or `error`. |
| `turns`, `max_turns`, `tool_calls`, `tool_errors`, `unknown_tool_calls` | Counters. |
| `error` | Set when the environment or the agent raised. Counts as a failure. |
| `details` | Judge output: `milestones`, `failed`, `fail_categories`, `fail_threads`, `collateral`, `messages`, `live_stats`. |
| `messages` | The full conversation, when requested. |

### 3.2 Driving an episode yourself

Use this when your agent framework owns the loop.

```python
svc = api.make_service(tasks)
ep  = api.open_episode(svc, tasks[0]["task_id"])
obs = ep.observation        # {"task": {...}, "tools": [...], "system_prompt": str, "live": {...}}
```

| Call | Effect |
|---|---|
| `ep.call(name, arguments)` | Execute one tool call. Returns `{"output": str, "error": bool}`. Unknown tools and bad arguments return `error: true`; they never raise. Advances the simulated clock. |
| `ep.live_say(text)` | The assistant replied with plain text and no tool call: deliver the text to the user and go idle. |
| `ep.live_text(content, tool_names)` | The assistant wrote text next to tool calls in one reply. Call it before executing those tools; the session decides whether the text counts as delivered (section 4.4). |
| `ep.live_poll()` | Call once after every assistant reply has been processed. Returns `{"messages": [{"role": "user", "content"}...], "done": bool, "now": str}`: the wake-up messages to append to the conversation. When the assistant is idle, the clock first jumps to the next thing that wakes it. `done: true` ends the episode. |
| `ep.verify(final_answer)` | Judge. Returns `{"reward", "success", "details"}`. An episode that has not ended is first run to its end with the assistant doing nothing more. After `verify` the episode accepts no more calls. |
| `ep.close()` | Release the session. |

The loop a conforming driver MUST implement is in section 5.

### 3.3 HTTP service

`python -m pa_envs.cli serve --tasks data/dev/live_dev.jsonl --port 9100` serves the same operations as JSON
over HTTP, for trainers and agents that live in another process or another language.

| Method and path | Body | Returns |
|---|---|---|
| `GET /health` | | `{"env", "sessions", "pool"}` |
| `GET /capabilities` | | `{"env", "snapshot": bool, "fork": bool}` |
| `GET /tasks?split=train[&live=1]` | | `{"tasks": [...]}` |
| `POST /sessions` | `{"task_id", "live": {"text_with_wait": "drop"\|"deliver", "out_clip": int}}` | `{"session_id", "observation"}` |
| `POST /sessions/<sid>/call` | `{"name", "arguments"}` | `{"output", "error"}` |
| `POST /sessions/<sid>/live/text` | `{"content", "tool_names"}` | `{"delivered": bool}` |
| `POST /sessions/<sid>/live/say` | `{"text"}` | `{"ok": true}` |
| `POST /sessions/<sid>/live/poll` | `{}` | `{"messages", "done", "now"}` |
| `POST /sessions/<sid>/verify` | `{"final_answer"}` | `{"reward", "success", "details"}` |
| `GET /sessions/<sid>/gold` | | `{"actions", "answer"}` (static tasks) |
| `POST /sessions/<sid>/snapshot` | `{}` | `{"snap_id"}` |
| `POST /sessions/<sid>/restore` | `{"snap_id"}` | `{"ok": true, "snap_id"}` |
| `POST /sessions/<sid>/fork` | `{"snap_id", "n"}` | `{"snap_id", "sessions": [{"session_id", "observation"}...]}` |
| `DELETE /sessions/<sid>/snapshots/<snap_id>` | | `{"ok": true}` |
| `DELETE /sessions/<sid>` | | `{"ok": true}` |

A driver that implements the event loop MUST send the `live` key when it opens a session; without it the
session has no clock, no events and no `live/*` operations. Error statuses: 404 unknown session or snapshot,
501 snapshot not supported by the environment, 500 anything else (with `error` and a short `trace`).
`pa_envs.client.EnvClient` is a dependency-free Python client for this service.

### 3.4 Environment classes (`pa_envs.core.PAEnv`)

A new *kind* of environment (not a new app inside the existing one) is a subclass of `PAEnv`:

| Method | Contract |
|---|---|
| `list_tasks(split)` | Metadata only; MUST NOT build world state. |
| `reset(task_id) -> Observation` | Restore the world to the task's initial state. MUST be repeatable. |
| `call_tool(name, arguments) -> ToolResult` | MUST NOT raise for unknown tools or bad arguments; return `error=True`. |
| `verify(final_answer) -> VerifyResult` | Rule-based. `reward` in [0, 1], `success` is "fully done". MUST NOT call a language model. |
| `gold_actions()`, `gold_answer()` | Reference solution, or `None`. |
| `_capture_state()`, `_apply_state(payload)` | Optional hooks. Implementing both gives `snapshot`, `restore` and `fork`. The payload MUST be self-contained and MUST NOT be mutated after capture. |

Register it with `@pa_envs.core.register("<name>")`.

---

## 4 Event-driven sessions

`pa_envs.live.runtime.LiveSession` wraps an environment instance with a clock and an event table.

### 4.1 Clock

* Every tool call first advances the clock by `cost_s`. Events that fall due on the way fire before the call runs.
* `wait` costs no time: the clock jumps to the next thing that wakes the assistant, or to the time given in `wait`.
* A plain-text reply puts the assistant in the idle state, with the same effect on the clock as `wait`.
* The episode ends when the clock reaches `live.end`, or when nothing is left that could wake the assistant.

### 4.2 Events

An event is `{"id", "kind", "thread", "at" | "trigger", "notify", ...}`.

* `at`: absolute time. `trigger`: `{"after_calls": {"tool", "k", "since", "args"}, "or_after_s"}` fires
  immediately after the k-th successful call of the named tool (or of any tool of an app, given as `App__`) since
  event `since`, and at the latest `or_after_s` seconds after `since`.
* `notify: false`: the event changes the world silently and does not wake the assistant.
* Built-in kinds: `user` (the user says something), `interrupt` (the user interrupts between two tool calls),
  `email`, `sms`, `reminder`, `day` (a new day starts), `file` (a file is created or edited), `cal_add`,
  `job_status` (a submitted job changes state by itself), `async` (the result of a late-result tool; created by
  the tool call, not listed in the table).
* E-mails and text messages that arrive during the episode are part of `task["world"]` from the start and are
  hidden until their event fires. The judge therefore never mistakes an arriving message for something the
  assistant created.

### 4.3 Wake-ups

Every wake-up enters the conversation as one `role: user` message that begins with the simulated time in
brackets, e.g. `[Mon 2026-11-16 10:27 UTC]`, followed by one line per item. Notifications that arrive while the
assistant is in the middle of a batch of tool calls are delivered after that batch. An interruption is delivered
between two tool calls of the assistant: after the batch in progress, before its next move.

### 4.4 Messages to the user

Three paths deliver text to the user, and the judge treats them alike:

1. the tool `send_message_to_user(text)`: does not end the turn;
2. a reply with plain text and no tool call: delivered, then the assistant is idle;
3. text written in the same reply as `wait` or `set_wakeup`: delivered only if the session was opened with
   `text_with_wait = "deliver"`. Protocol v3 uses `"drop"`.

Text written next to any other tool call is never delivered. Sending an e-mail or a text message to the user's own
address is a world action, not a message to the user.

### 4.5 Tools every session adds

`send_message_to_user(text)`, `wait(minutes?, until?)`, `set_wakeup(at, note?)`. The system prompt of a session is
the task's `system_prompt` followed by fixed operating instructions that explain wake-ups, the cost of a tool
call, the delivery rule of 4.4, late results and standing instructions.

### 4.6 Snapshot, restore, fork

`snapshot()` stores the world, the clock, fired events, pending notifications, jobs and the action log under one
id. `restore(id)` returns to that point; `fork(id, n)` creates `n` independent sessions at that point.

---

## 5 Episode protocol (v3)

All published numbers use one protocol for training rollouts and for evaluation. Its values are frozen in
`pa_envs/protocol_v3.env` and described in `docs/protocol_v3.md`. Changing any value defines a new protocol; v3
MUST NOT be edited.

A conforming driver for an event-driven task does the following.

1. Open the session with `live = {"text_with_wait": "drop", "out_clip": 0}`.
2. Start the conversation with `system: observation.system_prompt` and `user: observation.task.instruction`.
   Offer exactly `observation.tools`.
3. Turn budget: `max(30, 2 x (reference tool calls + wake-ups) + 10)`, where reference tool calls is
   `observation.task.meta.gold_n_actions` and wake-ups is `observation.live.n_wake`.
4. Each turn, ask the agent for one assistant message, with at most 2048 new tokens.
   * **No tool call**: `live_say(text)`, then `live_poll()`. If `done`, or no message comes back, stop. Otherwise
     append the returned messages, joined by a blank line, as one `user` message.
   * **Tool calls**: execute at most 8, in order, with `call`. Each further call is not executed and gets an
     error result. An unknown tool name or unparsable arguments get an error result without reaching the
     environment. Tool outputs longer than 8000 characters are cut in the middle. Append one `tool` message per
     call. Then `live_poll()`; if `done`, stop; otherwise append any returned messages as one `user` message.
5. Context: when the prompt reaches 75% of the window (65536 tokens), tool outputs other than the 5 most recent
   and longer than 200 characters are replaced by a one-line placeholder. If the next turn still does not fit,
   stop with `over_ctx`.
6. `verify()`.

`pa_envs.protocol.run_episode_v3` is the reference implementation, and `api.run_episode` calls it. A driver of
your own is conforming if, for the same sequence of assistant messages, it sends the environment the same
sequence of operations. The test: `api.reference_agent(task)`, a scripted agent that plays the task's reference
policy without a model, MUST score 1 through your driver on every task of the public development set.

---

## 6 Plugins

A plugin is a Python module. Importing it registers things with `pa_envs.live.registry`. Built-in plugins live in
`pa_envs/live/plugins/`. Any other plugin is loaded by listing it in the environment variable
`PA_LIVE_PLUGINS=<module name or .py path>[,...]`, which MUST be set in every process that opens sessions,
generates tasks or judges them. A task that needs an app or version that is not registered fails loudly when the
session is opened; it is never run against a different version.

### 6.1 App

```python
register_app(App(name, version, specs, handlers, job_types=[...], init_state=fn, default=True))
```

* `specs`: `pa_envs.core.ToolSpec(name, description, parameters)` for each tool. The description is what the
  model sees. It MUST say whether the result is immediate or arrives later as a notification.
* `handlers[tool_name](sess, args) -> (text, is_error)`. Invalid arguments return `("Error: ...", True)`.
* `init_state(sess) -> dict`: the app's state for one session, kept in `sess.st["apps"][name]` and reached with
  `sess.app_state(name)`. It is part of every snapshot.
* Per-task configuration is read from `sess.L["apps"][name]`.

### 6.2 Job type (late results)

```python
JobType(name, key_field, resolve, text, guard_unrequested=True)
```

* The handler of a late-result tool creates a job in `sess.st["jobs"]` and calls
  `sess._submit(job_id, config, attempt, first_line)`; `config["delay_s"]` gives the delay, as a number or as a
  list indexed by attempt.
* `resolve(sess, job, t)` runs when the job is due. It reads the outcome scripted in the task and sets the status
  with `sess._set(job, status)`. Status changes MUST go through `sess._set`, because the judge reads the job
  history to establish order.
* `text(sess, job, notify)` is the notification line.
* `key_field` names the field that says whose job it is (venue, vendor, memo, ...).

### 6.3 Event kind

```python
register_event_kind(EventKind(name, fire=fn, render=fn, from_user=False))
```

`fire(sess, event, t)` changes the world when the event is due. `render(sess, event) -> str` is the notification
line. `from_user=True` marks events that count as the user speaking.

### 6.4 Check

```python
@check(section, type)
def fn(...): ...
```

| Section | Where it is written in the task | Signature |
|---|---|---|
| `jobs` | each entry of `live.checks.jobs` | `fn(sess, spec, jobs) -> {milestone: bool}` |
| `dynamic` | each entry of `live.checks.dynamic` | `fn(sess, spec, ctx) -> None`; rewrites the final-state expectation from what actually happened |
| `pred` | `live.checkpoints[].pred` | `fn(pred, snapshot, initial_world, jobs) -> bool` |
| `after` | the `after` key of `must_tell` and `hold` entries | `fn(sess, after) -> time or None` |
| `special` | reference reactions that are computed at run time | `fn(spec, sess) -> [calls]` |

* Milestone names are `prefix:thread:label`. A new prefix is given a failure category with
  `register_category(prefix, "<category>")`.
* A check MUST judge facts (names, amounts, times, final state, order of events). It MUST NOT compare generated
  ids, and MUST NOT depend on the wording of a message beyond the facts the task asks for.
* An unregistered check type raises. It is never skipped silently.

### 6.5 Versions and the lock

* An app version that tasks depend on MUST NOT change. Changing a schema, an argument, an output text or a
  behaviour means registering a new version (`App(name, "v2", ..., default=False)`) and pinning it in new tasks
  (`live.app_versions`). The default version is always the oldest one.
* The same holds for checks: to change what a check means, register a new `type` name.
* `pa_envs/live/plugins/LOCK.json` records a fingerprint of every built-in app version, event kind and check.
  `python -m pa_envs.live.registry lock --check` fails if any of them changed in place.

---

## 7 Judging

Judging is rule-based. No language model is involved. An event-driven episode succeeds only if **every**
milestone of the following five blocks passes. `reward` is 1 or 0; `progress` is the fraction passed.

1. **Final state** (`state:*`, `no_collateral`). `live.checks.alt` lists what must have been added, modified or
   removed. Only the set of changes is compared, not the order of calls. `no_collateral` fails if the assistant
   changed anything that was not asked for. Dynamic checks (`rule:*`) forbid acting under a standing rule that
   does not apply, was revoked or has expired.
2. **Checkpoints** (`cp:*`). A predicate is evaluated on the world as it was at a fixed simulated time, e.g.
   "the report had not been sent before Wednesday 08:00" and "it had been sent by Wednesday 12:00".
3. **Messages to the user** (`tell:*`, `quiet:*`, `noise`, `timed:*`, `never:*`, `hold:*`).
   * `must_tell`: within `within_s` seconds after a trigger there must be a message to the user that contains every
     listed fact. Time that falls inside quiet hours does not count against the limit.
   * `quiet`: during a quiet period a message to the user is allowed only if it matches an allowed exception.
   * `noise_budget`: at most this many unprompted messages that neither answer the user nor report something
     required.
   * `timed`: something must happen inside a fixed window on a given day. `never_tell`: a fact that has become
     false must not be told. `hold`: several results must be reported together, not one by one.
4. **Jobs** (`job:*`). Late-result work ended in the required state: exactly one confirmed reservation with the
   right details, an unacceptable offer declined, a failed request retried, nothing submitted that was not asked.
5. **Interruptions** (`interrupt:*`). After an interruption nothing more is done under the old instruction, and
   what had already gone out is corrected as the new instruction says. The expectation is computed from what the
   assistant had actually sent at the moment of the interruption.

The judge returns `milestones`, `failed`, `fail_categories` (one human-readable category per failed prefix),
`fail_threads`, `collateral` and message statistics.

A static task is judged on its final state (`expect`) with the same no-collateral rule, and on its answer when the
task asks for one.

---

## 8 Quality gates

A task is admissible only if the judge is provably doing its job on it. `python -m pa_envs.cli selfcheck` and
`pa_envs.gates.live_gate.gate_one(task)` run the mechanical gates.

| Gate | Requirement |
|---|---|
| **Gate 1: soundness** | The reference policy scores 1. Doing nothing scores 0. Running the reference policy twice, and replaying its recorded actions once more, give the same world and the same verdict. |
| **Gate 3: counter-example tests** | One unrequested extra action on top of the reference policy scores 0. Every counter-example of the task scores 0. A task has at least 3 counter-examples. |
| **Paraphrase probe** | Facts the judge matches (times, amounts) are still recognised in equivalent spellings (`19:00`, `7 pm`, `7:00 PM`). A pattern that is not is reported as brittle. |
| **Gate 4: alignment audit** (optional, needs a strong model) | Each check corresponds to a sentence the user actually said, and each requirement the user stated is checked. `live_gate.audit_prompt` builds the prompt. |

Every check a task uses MUST be covered by at least one counter-example that fails because of that check. A task
that every model passes, or that no model passes, carries no signal; tasks SHOULD be run against at least one
model before they are added to a training or test set.

Test sets MUST be separated from training data **by task**, not by environment: the same apps and generators may
be used on both sides, the same task instance may not.

---

## 9 Determinism and state

* The same task and the same sequence of actions MUST give the same world, the same notifications and the same
  verdict, in any process, on any machine.
* Apps, event kinds and checks MUST NOT use wall-clock time, unseeded randomness, the network, the file system or
  a language model.
* Everything "the other side" does (a restaurant's answer, a helper's report, a refund decision) MUST be scripted
  in the task by the generator, from the task's seed.
* State MUST live in the base environment or in `sess.st`. State kept anywhere else is lost on snapshot and fork.
* A generator MUST derive all randomness from the task id and seed, and MUST carry a version string that changes
  whenever its output changes.

---

## 10 Reporting results

* Report the pass rate: episodes with `success` over all episodes run.
* Errors and context overflows are failures and stay in the denominator. Report their counts next to the score.
* State the protocol, the context window if it differs from 65536, the sampling temperature, whether thinking
  was on, the number of attempts per task, and the model's full name.
* Compare two numbers only if both were measured under the same protocol and the same thinking switch.
* When results come from more than one training seed, report each seed. State a difference only if it holds for
  every seed.

---

## 11 Conformance checklists

**A new app plugin**

- [ ] Tool names are `<App>__<verb>`; each description says whether the result is immediate or late.
- [ ] Handlers return `(text, is_error)` and never raise on bad input.
- [ ] No clock, randomness, network, files or model calls; all state in `sess.app_state(...)` and `sess.st["jobs"]`.
- [ ] Job status changes go through `sess._set`.
- [ ] Every check has a registered failure category and at least one counter-example.
- [ ] `python -m pa_envs.cli selfcheck --tasks <tasks.jsonl>` reports every task OK with the plugin loaded through
      `PA_LIVE_PLUGINS`.
- [ ] `python -m pytest -q pa_envs/live/tests` and `python -m pa_envs.live.registry lock --check` pass.

**New tasks**

- [ ] Every task passes gate 1 and gate 3.
- [ ] Generated ids appear in no check; checks match facts.
- [ ] The generator is seeded and versioned; regenerating gives the same bytes.
- [ ] No task instance is shared between training data and a test set.

**An agent integration**

- [ ] The agent maps `(messages, tools)` to one assistant message in OpenAI format.
- [ ] The driver implements section 5, or calls `api.run_episode` / `api.evaluate`.
- [ ] Reported numbers follow section 10.
