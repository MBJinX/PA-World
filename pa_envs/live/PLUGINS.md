# Plugins for the event-driven layer: adding apps, event kinds and checks

This document is for two kinds of readers: people who write the operators that let a strong model add an app or a
check, and open-source users who want to add functionality to this environment. The code is in `pa_envs/live/`.

A few terms used below:

- **Event-driven task**: a task is a number of things that happen to one person over a continuous stretch of days.
  The simulated clock advances; e-mails, text messages and late results arrive on time; the assistant works between
  two wake-ups (`runtime.LiveSession`).
- **Tool with a late result**: the call only returns "submitted"; the actual result comes back as a notification
  after some simulated time (reservations, jobs for the helper (sub-assistant), voice-memo transcription).
- **Gate 1**: the replay of the reference solution must get the full score, the no-op must get zero, and replaying
  the same sequence of actions twice must give the same world and the same judging result.
- **Counter-example tests** (formerly called gate 3): code builds trajectories that deliberately do something wrong
  or leave something out; every one of them must be judged zero. They prove that the judge really checks that thing.

## 1. Overview: three registration points plus a version number

| Registration point | Registration function (`pa_envs.live.registry`) | Built-in implementation | In one sentence |
|---|---|---|---|
| (1) Apps / tools | `register_app(App(...))`; apps that ship with ARE use `register_are_app(AreApp(...))` | `plugins/reservations.py`, `helper.py`, `payments.py`, `are_apps.py` | An app consists of a name, a version, the schemas shown to the model and one handler per tool; a tool with a late result also registers a job type `JobType` |
| (2) Event kinds | `register_event_kind(EventKind(...))` | `plugins/events_core.py` (10 kinds) | Each event kind registers three things: what happens to the world when the event is due (`fire`), how the notification line is worded (`render`), and whether it counts as the user speaking (`from_user`) |
| (3) Checks | `register_check(section, type, fn)` or the decorator `@check(section, type)`; failure categories use `register_category(prefix, label)` | `plugins/checks_core.py` (20 checks) | Checks are written in the task's `live.checks`; the judge dispatches them by `type` |
| Versions | `App.version` + `App.default`; the task states `live.app_versions` | `plugins/LOCK.json` | The default version is always the oldest one, v1. To change a tool, open a new version; the old version stays exactly as it is |

The core files only dispatch: `runtime.py` (clock, event table, wake-ups, snapshots), `judge.py` (the backbone of the
five parts of judging), `reference.py` (reference-policy replay and counter-examples), `tasks.py` (the `Builder` of
the task generator). **Adding functionality does not require changing these four files**; create a new plugin file
and register it.

Plugin discovery: the built-in plugin package `pa_envs.live.plugins` is imported automatically the first time the
registry is used. All other plugins are loaded through the environment variable
`PA_LIVE_PLUGINS=<module name or .py path>,...` (set it for the environment server process, the task-generation
process and the judging process), or imported directly in the process. When an app or version that a task depends on
is not registered, opening the session raises an error whose message points to this variable; the session never
silently runs with a different version.

Complete development examples are in `dev/` (**for development only; not used for training or in the sealed test
sets**): `dev/notes_app.py` is a toy "Notes" app that has all four pieces; `dev/reservations_v2.py` demonstrates
versions; `dev/gen_dev.py` generates tasks and runs them through the gates.

## 2. Adding an app

### 2.1 What to write

Create `plugins/<app>.py` (meant for training) or `dev/<app>.py` (experimental) and write four things:

1. **Tool schemas**: a list of `core.ToolSpec(name, description, parameters)`. Tool names have the form
   `AppName__verb` (two underscores). The description is written for the model and must state whether the result is
   returned immediately or arrives later as a notification.
2. **Handlers**: one per tool, with the signature `fn(sess, args: dict) -> (output text, is_error)`. For invalid
   arguments return `("Error: ...", True)`; a raised `ValueError`, `KeyError` or `TypeError` is also turned into an
   error result by the session. Session interfaces you can use:

   | Interface | Purpose |
   |---|---|
   | `sess.L` | The task's `live` section; the app's per-task configuration is in `sess.L["apps"][app name]` |
   | `sess.now`, `sess.t0`, `sess.sync` | Simulated time, start time, whether this is the static-control version (there, late results are produced immediately) |
   | `sess.st["jobs"]`, `sess._new_job(prefix)`, `sess._submit(jid, config, attempt, head sentence)` | Late results: create a job and register "how long until the result". `config["delay_s"]` is a number of seconds or a list indexed by the attempt number |
   | `sess._set(job, status)` | Changes the job status and appends to `history`. The judge decides what came first from `history`, so every status change must go through it |
   | `sess._canon(table, name)` | Lenient name matching (case, whitespace) |
   | `sess.app_state(app name)` | The app's own state, built by `init_state`; it is carried along by snapshot, restore and fork |
   | `sess._job_text(job)` | The listing / notification line written by the job type |

3. **Job type** (only for tools with a late result): `JobType(name, key_field, resolve, text, guard_unrequested=True)`.
   - `resolve(sess, job, t)`: produces the result when it is due; it usually reads `script[min(attempt, last index)]`
     and then calls `sess._set(job, ...)`;
   - `text(sess, job, notify)`: the line shown in notifications and listings;
   - `key_field`: "whose job this is"; the judge and the reference policy both identify a job by it (`venue` for a
     reservation, `memo` for a transcription);
   - `guard_unrequested`: whether the built-in check `no_other_jobs` counts "submitted although nobody asked" as an
     unrequested extra action.
4. **Registration**:

```python
APP = register_app(App("Notes", "v1", NOTES_SPECS,
                       {"Notes__create_note": create_note, ...},
                       job_types=[TRANSCRIPTION], init_state=init_state, default=True))
```

### 2.2 Hard constraints (if violated, gate 1 fails or training gets rewards that cannot be reproduced)

- **Determinism**: the same sequence of actions must give the same world. No random numbers, wall clock, network,
  file I/O or language models. Everything about "how the other side answers" is written in the task's configuration
  (`script`) and is produced by the task generator from the seed.
- **State lives in two places only**: the ARE environment (e-mail, calendar etc., through `sess.env`) or `sess.st`
  (jobs in `st["jobs"]`, the app's own state in `st["apps"][name]`). State kept anywhere else is not carried along by
  snapshots and forks.
- **Add only, never change existing keys**: the per-task configuration of a new app goes in `live.apps.<name>`,
  hidden objects go in `live.hidden.<your own key>` (in the static-control version `hidden` is empty and everything
  is visible from the start). `tasks.assemble` writes `live.apps` and `live.app_versions` only when they are used, so
  existing tasks stay byte-identical.
- **Keep held-out families held out**: if you train on tasks from this repository and report results on its
  held-out task families (`live_bills`, `live_triage`), do not add training apps or tasks that cover the same
  functions (paying bills and chasing refunds, focus-time triage). Otherwise "never trained on" no longer holds.

### 2.3 Task generation (thread templates)

A task is assembled from several threads. A thread template is written in the app's file with the signature used in
`families.py`: `th_xxx(b: Builder, tid, day, case, ...)`. It has to do the following:

- `b.use_app("Notes")` enables the app; for a non-default version write `b.use_app("Reservations", "v2")`, and
  `live.app_versions` is written into the task automatically;
- the per-task configuration goes into `b.app_cfg[app name]`;
- events: `b.user_msg(...)` is the user speaking, `b._ev(tid, "<event kind>", time, **fields)` is any other event;
- checks: write them into `b.jobs`, `b.must_tell`, `b.checkpoints`, `b.dynamic`, `b.alt["added"]`;
- reference reactions: `b.react(tid, on={"event"|"job"|"time"|...}, calls=[C(tool, **args)], say=..., tag=...)`;
- counter-examples: `b.negs.append({...})`, see section 4 for the format.

To make the template available to the task generator used for training, register `_k_xxx(b, tid, idx, j, kn)` in
`families.THREADS` and configure the ladder in `families.LEVELS`. This step does touch `families.py`, because task
families and difficulty ladders are the tables defined there. The dev examples are not registered; `dev/gen_dev.py`
calls them directly.

## 3. Adding an event kind

```python
def _fire(sess, e, t):            # changes the world when due; e = the event-table entry (any fields), t = firing time
    sess.app_state("Notes")["memos"][e["memo"]]["visible"] = True

def _render(sess, e) -> str:      # the line delivered to the assistant (the session prepends "[<time> UTC]\n- ")
    return f"New voice memo recorded on your phone (memo_id: {e['memo']})."

register_event_kind(EventKind("memo_recorded", fire=_fire, render=_render, from_user=False))
```

- An entry of the event table is `{"id", "kind", "at" | "trigger", "notify", ...}`. How it is triggered (at a given
  time, or "at the k-th call to some kind of tool after some event") is handled by the core; an event kind only
  defines "what happens when it fires" and "how it is worded".
- An event with `notify=False` happens silently and does not wake the assistant, e.g. somebody edited a shared
  document.
- `from_user=True` means the event counts as the user speaking: the assistant's first reply after it does not count
  against the disturbance budget, and the static-control version merges it into the opening message.
- Without `render`, the notification defaults to `Notification: <text>`.

## 4. Adding a check

### 4.1 The five tables and their signatures

| section | Where it is written in the task | Signature | Built-in examples |
|---|---|---|---|
| `jobs` | each entry of `live.checks.jobs` | `fn(sess, spec, jobs) -> {milestone: bool}` | `reservation_final`, `payment`, `no_other_jobs`; final-state checks of a new app also go here, e.g. `note_saved` |
| `dynamic` | each entry of `live.checks.dynamic` | `fn(sess, spec, ctx) -> None`, `ctx = {"alt", "ms", "allowed_msgs"}` | `interrupt_slots`: rewrites the expected final state according to what was actually sent; `no_send` |
| `pred` | `live.checkpoints[].pred` | `fn(pred, snap, full_init, jobs) -> bool` | `sent_email`, `job_submitted` |
| `after` | `must_tell[].after`, the starting point of `hold` | `fn(sess, after) -> time or None` (matched by key name; the registration order is the order in which keys are tried) | `event`, `job_where`, `all` |
| `special` | `special` of a reference reaction | `fn(spec, sess) -> [calls]` | `interrupt_slots`: sends the corrections after an interruption |

### 4.2 Rules

- Milestone names have the form `prefix:thread id:label`, e.g. `note:t1:transcript_saved`. A new prefix registers
  its failure-category label with `register_category("note", "note not recorded correctly")`; the failure analysis
  uses it.
- An unregistered `type` raises an error (`KeyError`); it is never skipped silently.
- **Once a check is registered and has been used in training tasks or in a sealed test set, its semantics do not
  change.** To judge differently, register a new `type` name (e.g. `reservation_final_v2`); new tasks use the new
  name, existing tasks keep the old one. The source fingerprint of every check is in `LOCK.json`, so an in-place edit
  is caught.
- Every new check needs at least one counter-example that makes this check fail on its own, and you must confirm
  that the no-op does not pass it.

### 4.3 How to write counter-examples (`b.negs`, applied to the reference policy by `reference.apply_negative`)

| Form | Meaning |
|---|---|
| `{"drop_say": True}` | Do not say what this thread has to tell the user |
| `{"drop_tag": "retry"}` | Remove the reference calls marked with this tag, e.g. no retry after a failure |
| `{"drop_react_tag": "check"}` | Remove the whole reference reaction marked with the tag |
| `{"replace": [reactions...]}` | Replace all reference reactions of this thread (by a wrong way of doing it) |
| `{"add": [reactions...]}` | Do one more thing on top of the reference policy |
| `"dynamic_only": True` | Use it in the dynamic version only, because the static version cannot tell what came first |

Every counter-example needs a `name` and a `category` (the failure-category label). The gate requires at least 3
counter-examples per task, all of them judged zero.

## 5. Versions: changing an existing tool

**Rule: a version that is registered and locked is never changed, not by a single character.** Any change to a
tool's schema, parameters, returned text or behaviour needs a new version:

1. Create a new file (e.g. `plugins/reservations_v2.py`; the example is `dev/reservations_v2.py`) with
   `App("Reservations", "v2", ..., default=False)`. Tools and job types that did not change reuse the function
   objects of v1. Job types are looked up globally by `job["type"]`: **to change how a result is produced or how a
   notification is worded, use a new job type name** (e.g. `reservation_v2`); otherwise the v1 tasks change too.
2. New tasks call `b.use_app("Reservations", "v2")` in the task generator, which writes
   `live.app_versions = {"Reservations": "v2"}` into the task.
3. Tasks without `app_versions`, i.e. all existing tasks and the sealed test sets, get their tool list and their
   judging from the default version v1. There can be only one default version and it must be the oldest one; the
   registry rejects a second `default=True`.
4. A new version that goes into the built-in package must be added to the lock:
   `python -m pa_envs.live.registry lock --write`. This command only appends new entries; as soon as an existing
   entry has changed it refuses to write.

`LOCK.json` records, one by one, the fingerprints of the built-in app versions (schemas, handlers, job types, the
source of `init_state`), of the ARE tool-name lists, of the event kinds and of the checks. An in-place edit is caught
in three places: `registry lock --check`, the unit test `tests/test_plugins.py`, and at registration, where "same
name and version with different content" raises an error. The lock only looks at the source of the function itself;
when a shared helper it calls (e.g. in `util.py`) changes, the lock cannot see it, and the replay check of section 6
has to catch it.

## 6. How to test your plugin

```bash
# 1) generate tasks + gate 1 and counter-example tests for each task (reference solution gets full score; no-op /
#    unrequested extra actions / every counter-example get zero; two replays agree);
#    for your own plugin write a script like dev/gen_dev.py - the core is calling
#    pa_envs.gates.live_gate.gate_one(task) for every task
python -W ignore -m pa_envs.live.dev.gen_dev --out runs/plugin_dev
# 2) unit tests: registration points and version lock, the existing live unit tests
python -m pytest -q pa_envs/live/tests
python -W ignore -m pa_envs.live.registry lock --check
# 3) end to end: let a model solve a few tasks under protocol v3
python -m pa_envs.cli eval --tasks <tasks.jsonl> --base-url <url> --model <name> --out runs/plugin_e2e
```

A few common pitfalls:

- The environment server, task generation and judging are separate processes, and **every one of them must be able
  to load the plugin** (set `PA_LIVE_PLUGINS`, or put the plugin in the built-in package).
- In the static-control version late results are produced immediately; checks and counter-examples about "what came
  first" must be marked `dyn_only` or `dynamic_only`.
- A checkpoint currently stores only the environment snapshot and the jobs, not `st["apps"]`. To check an app's
  state at a given time you first have to add the app state to `_checkpoint`, and that requires changing the core.
