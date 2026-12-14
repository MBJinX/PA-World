# PA-World: instructions for coding agents

PA-World is a set of resettable, event-driven personal-agent environments: simulated e-mail, calendar, text
messages, contacts, files, bookings and payments, a simulated clock with scheduled events, and a rule-based judge.
People use this repository to evaluate or train a personal agent, to extend the world with their own apps and
tasks, and to let a model write tasks for them. You will usually be asked to do one of the jobs below. Find the job, follow its steps, and stop only when
its **done when** line holds.

## Where to read

| Read | When |
|---|---|
| `SPEC.md` | Before writing an episode driver, a plugin or a task generator, and before reporting a number. It is the contract; this file is the route. |
| `pa_envs/live/PLUGINS.md` | While implementing a handler, a late-result job type, an event kind, a check or a counter-example: it lists every session method and every table. |
| `docs/protocol_v3.md` | When a score has to be compared with a published one. |
| `docs/authoring.md` | Before letting a model write tasks or apps, and before running a round of "train, look at what failed, write new tasks". |
| `training/README.md` | Before launching, resuming or watching a training run. |
| `examples/` | For a working agent function, a hand-written episode loop and an HTTP client to copy from. |

## Setup

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
```

## Green

**Green** means all three of these pass. Reach green before you start, and return to green before you finish.

```bash
python -m pa_envs.cli selfcheck --tasks data/dev/live_dev.jsonl    # every task: reference 1, no-op 0, counter-examples 0
python -m pytest -q pa_envs/live/tests pa_envs/scenarios/are_pa/tests tests
python -W ignore -m pa_envs.live.registry lock --check             # no built-in app, event kind or check changed in place
```

## Three rules behind every job

1. **Scripted.** Whatever the world does is written in the task: every event, and every answer of "the other
   side" (a restaurant, a helper, a bank). App code reads that script. It takes its time from `sess.now`, its
   randomness from the generator's seeded `b.rng`, and its state from `sess.app_state(...)` and `sess.st["jobs"]`.
2. **Facts.** A check judges facts: names, amounts, times, final state, order of events. Ids are generated at run
   time, so a check reaches an object through its facts.
3. **Frozen.** A registered app version, a registered check type and `pa_envs/protocol_v3.env` keep their meaning
   forever, because published tasks and scores depend on them. A change is a new version, a new type name or a
   new protocol file, next to the old one.

## Job: evaluate a model

1. Serve the model behind an OpenAI-compatible endpoint with tool calling.
2. Run and summarise:
   ```bash
   python -m pa_envs.cli eval --tasks data/dev/live_dev.jsonl --base-url <url>/v1 --model <name> \
       --k 1 --workers 8 --out runs/<name>
   python -m pa_envs.cli report runs/<name>
   ```
   Hosted endpoint: add `--api-key-env <ENV_VAR_NAME>` and `--no-template-kwargs`. Context shorter than 65536
   tokens: add `--window <tokens>`.
3. Report as `SPEC.md` section 10 requires.

**Done when** `runs/<name>/results.jsonl` has one line per episode, the report shows 0 errors (or each error is
explained), and the numbers are stated with protocol, window, temperature, thinking switch and attempts per task.

## Job: connect an agent or an agent framework

1. Wrap the agent as `agent(messages, tools) -> {"content", "tool_calls"}` (`SPEC.md` 3.1). Start from
   `examples/custom_agent.py`.
2. Run `api.run_episode(task, agent)` on one task and read `result["details"]["failed"]`.
3. If the framework must own the loop, implement `SPEC.md` section 5 on top of `api.open_episode`; start from
   `examples/manual_loop.py`. For another process or language, use the HTTP service
   (`python -m pa_envs.cli serve --tasks <file>`, `examples/http_client.py`).
4. Evaluate with `api.evaluate(tasks, agent, out="runs/<name>")`.

**Done when** a full run over `data/dev/live_dev.jsonl` finishes with 0 errors, and for a loop of your own,
`api.reference_agent(task)` driven through it scores 1 on every task of that file (the reference policy needs no
model, so this isolates the loop from the agent).

## Job: add an app

1. Scaffold. The result is green as generated:
   ```bash
   python -m pa_envs.cli new-app <Name> --out plugins
   python plugins/<name>/gen_<name>.py --out runs/<name>_tasks
   ```
2. Work through `plugins/<name>/CHECKLIST.md` in order: tools, handlers, late results, events, checks, thread
   template, generator. Rerun the generator after each item; it runs the quality gate on every task and exits
   non-zero when one fails.
3. Give every check at least one counter-example that fails because of that check, and every task at least three.
4. Run a model on the tasks (`PA_LIVE_PLUGINS=$PWD/plugins/<name>/<name>_app.py python -m pa_envs.cli eval ...`)
   and read a few trajectories in `runs/.../traj/`. Tune difficulty with more threads, noise, conflicts and
   failures until the tasks separate strong behaviour from weak.

**Done when** the generator exits 0, `selfcheck` reports every generated task OK with the plugin loaded through
`PA_LIVE_PLUGINS`, the repository is green, and at least one model run shows the tasks are neither all passed nor
all failed.

## Job: add tasks for existing apps

1. Pick the family in `pa_envs/live/families.py` and its difficulty knobs (days, threads, noise, conflicts,
   traps), or compose threads yourself as `scripts/make_dev_set.py` and `pa_envs/live/dev/gen_dev.py` do.
2. Generate with a new seed range and a new `task_id` prefix.
3. Gate every task: `python -m pa_envs.cli selfcheck --tasks <file>`.
4. Keep test tasks apart from training tasks by task: no instance in both.

**Done when** every task is OK in `selfcheck`, regenerating gives byte-identical output, and no `task_id` or user
message is shared with a set the new tasks must stay apart from.

## Job: change an existing tool or check

1. Leave the registered version as it is. Add `App("<Name>", "v2", ..., default=False)` in a new module, reusing
   the unchanged handlers; give a late-result job whose outcome or text changes a new job type name. For a check,
   register a new `type` name. Model: `pa_envs/live/dev/reservations_v2.py`.
2. Pin the version in new tasks with `b.use_app("<Name>", "v2")`.
3. For a built-in plugin, record the new entries: `python -m pa_envs.live.registry lock --write` (it appends and
   refuses to overwrite).

**Done when** the repository is green, tasks without a pin still get v1, and tasks with the pin pass `selfcheck`.

## Job: let a model write tasks

Read `docs/authoring.md` first. The authoring model writes blueprints only. The environment executes the reference
chain, derives the grader and gates the result. Your part is to run the commands, read what was rejected and why,
and adjust what the model is told. You do not write graders, and you do not edit a task by hand to make it pass.

1. Dry run without a model, to see what a batch produces:
   ```bash
   python -m pa_envs.cli author tasks --goal "<what the tasks should exercise>" --n 4 --min-writes 2 --mock \
       --out runs/author_demo
   ```
2. Look at the prompt before you spend tokens: the same command with `--print-prompt`. Choose rule packs with
   `--rules`, `--focus` and `--harder`; `python -m pa_envs.cli author rules` lists them.
3. Run batches of 10 to 20 with the real model (`--base-url`, `--model`, `--api-key-env <NAME>`). The key stays in
   the environment variable: never write it into a file, a command line or your report.
4. After each batch read `rejected/` and `blind/blind_rows.json`. When one reason dominates, a rule is missing or
   unclear: copy `pa_envs/authoring/rules` to a directory of your own, change one sentence, show the diff to the
   person you work for, and rerun with `--rules-dir`. The same goes for the numbers: copy
   `pa_envs/authoring/strategy.json` and pass `--strategy`. Leave the packaged files as they are.
5. Gate the whole result once more: `python -m pa_envs.cli selfcheck --tasks <accepted.jsonl>`.
6. For a round of the training loop (statistics, plan, domains, apps, tasks, probe, select, mix) follow "Closing
   the loop with training" in `docs/authoring.md`, one command at a time, and report after each.

Limits that hold whatever the prompt says: authoring reads training rollouts only. Never give `author plan`,
`author domains` or `author select` a file that comes from a test set, never open a path the person named as test
data, and pass the file of reserved terms to every `author domains` call.

**Done when** the requested number of tasks is in `accepted.jsonl` files and `selfcheck` reports every one OK, no
task id or user message is shared with a set the tasks must stay apart from, and every change to a rule pack or to
the strategy is a file of its own outside `pa_envs/`.

Hand back, per batch: blueprints, compiled, accepted; the reject reasons with their counts; the blind-solve
verdicts, naming the tasks marked `model_too_weak`; the diff of every rule pack you changed and the batch that
motivated it.

## Job: watch a training run

Read `training/README.md` first. Training needs GPUs and runs for hours. Your part is to launch it as documented,
read its health, and report. You do not change the reward code, the protocol file or a hyper-parameter on your
own to make a number look better: say what you would change and why, and wait.

1. Before the launch: the task file passes `selfcheck`, a smoke run of two steps finishes, and the parameters the
   launch script printed (`launch_params.txt` in the run directory) are the ones that were asked for.
2. While it runs, at the interval you were given, run the health check from `training/README.md`. Exit code 1
   means at least one `ALARM` line: the learning rate actually used differs from the configured one, tool calls
   that cannot be parsed, episodes that run out of turns, groups that are all solved, masked episodes.
3. After each round, summarise what failed with `training/tools/train_stats.py`. Its output is the only training
   signal the authoring commands accept.
4. Compare checkpoints on a development set only, under protocol v3, with the same settings for each.

**Done when** the run reached the requested step or was stopped for a stated reason, every alarm is reported
with the line that raised it, and no test set was read.

Hand back: the steps completed, the pass rate by step from the rollout dumps, the alarms, the commands you ran,
and anything you changed.

## Before you hand back

State what you ran and what it printed: the `selfcheck` summary line, the pytest summary line, the lock check, and
for model runs the pass rate with its error and over-context counts. Say what you did not verify.
