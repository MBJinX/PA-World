# Letting a model write tasks

PA-World tasks do not have to be written by hand. A language model can write them, and the environment keeps the
model honest: the model only writes a *blueprint* (what is in the world, what the user says, one correct sequence
of tool calls), the environment **executes** that sequence to obtain the reference trajectory, **derives the
grader** from the state the sequence leaves behind, and a mechanical **quality gate** decides whether the task
enters the pool. The model never writes a grader and never grades.

This page covers the command (`python -m pa_envs.cli author`), the prompt and how to change it, how to feed
training results back into authoring, and what in the procedure is a choice you are free to change.

- [Try it offline](#try-it-offline)
- [How a task is made](#how-a-task-is-made)
- [The prompt, and how to change it](#the-prompt-and-how-to-change-it)
- [Using a real model](#using-a-real-model)
- [New apps](#new-apps)
- [Closing the loop with training](#closing-the-loop-with-training)
- [What you can change](#what-you-can-change)
- [Keeping test sets out of it](#keeping-test-sets-out-of-it)
- [Handing the job to a coding agent](#handing-the-job-to-a-coding-agent)
- [Appendix: design brief for event-driven tasks](#appendix-design-brief-for-event-driven-tasks)

## Try it offline

No model and no network are needed: `--mock` answers from canned replies, so you can watch the whole path once.

```bash
python -m pa_envs.cli author rules                       # the rule packs that can be put into the prompt
python -m pa_envs.cli author tasks --goal "two-step task: schedule a meeting and send a notice" \
    --n 4 --min-writes 2 --mock --out runs/author_demo
python -m pa_envs.cli selfcheck --tasks runs/author_demo/accepted.jsonl
```

The canned reply holds four blueprints, one of them wrong on purpose. Three tasks compile and pass the gate; the
fourth is rejected with the reason `check_contradicts_gold`. `runs/author_demo/` then contains:

| File | Content |
|---|---|
| `specs.json` | the blueprints as the model wrote them |
| `tasks.jsonl` | the blueprints that compiled into tasks |
| `compile_rejected.jsonl` | the ones that did not, each with the error that was sent back to the model |
| `accepted.jsonl` | the tasks that passed the gate; this is the file to evaluate or train on |
| `rejected/` | every rejected task with its reasons |
| `llm_logs/` | every prompt and reply (the API key is never written) |

Accepted tasks also enter the local pool `outputs/evolve/pool/`; later `author` calls see them and the apps they
use. Delete that directory to start over.

## How a task is made

1. **Blueprint.** The model receives the goal, the rule packs, the blueprint format with its hard rules, one
   example and the list of tools, and replies with JSON blueprints: entities to add to a random background world,
   the user's instruction, and the reference chain of tool calls.
2. **Compile.** `pa_envs/evolve/compile.py` builds the world, runs the reference chain and records what changed.
   The checks are derived from that change: the records created, modified and removed, who was sent what, key
   facts in free text, and "nothing else was touched". A blueprint is rejected here when the chain fails, when a
   value the chain writes is not stated in the instruction or findable in the world, or when the instruction and
   the chain disagree. The error goes back to the model for one repair round; a blueprint that still fails stays
   rejected.

   The compiler leans towards a lenient grader, never a stricter one. A fact that a message must carry
   (`content_regex` in the blueprint) is kept only when the compiler can tie it to what the instruction asks that
   message to say; the ones it could not tie are dropped and listed in `meta.unstated_regex_dropped` of the task.
   Such a message is then checked for its recipient and its count, not for its wording. Look at that field when
   the wording matters to you.
3. **Gate.** Every compiled task must pass, in this order:

   | Check | A task is rejected when |
   |---|---|
   | static | it has no check, too few state-changing steps, or repeats a task that already exists |
   | reference replay | the reference chain does not score 1, or two fresh replays (one in a new process) disagree |
   | no-op | doing nothing scores 1 |
   | counter-examples | a perturbed argument, a half-finished chain, an unrelated extra write or a duplicated write still scores 1 |
   | blind solve (needs a real model) | the model, told nothing about how the task was written, fails **and** the reference replay is judged wrong too |
   | audit (`--audit`, needs a real model) | a reviewing model finds a check that no sentence of the instruction asks for, or a requirement that cannot be verified or solved |

   A counter-example test is a deliberately wrong behaviour that the grader must reject: a step left out, a wrong
   argument, a wrong final state.

What the gate cannot see is a grader that is too strict: a task done right in an unexpected way and judged
wrong. The blind solve records such suspects in the gate summary without rejecting them (`model_too_weak`); read
a sample of those trajectories before you train on a new kind of task.

## The prompt, and how to change it

`--print-prompt` prints the exact messages and calls nothing:

```bash
python -m pa_envs.cli author tasks --goal "move one of several similar meetings" --n 5 --focus pick --print-prompt
```

The prompt is assembled from fixed parts and from **rule packs**:

| Part | Where it lives | Change it by |
|---|---|---|
| role and ground rules | `SYSTEM` in `pa_envs/evolve/op_targeted_tasks.py` | editing the code (rarely needed) |
| goal | `--goal` | saying what the tasks should exercise |
| rule packs | `pa_envs/authoring/rules/*.md` | `--rules a,b,c`, `--focus`, `--harder`, or your own files |
| blueprint format, hard rules R1-R11 | docstring of `pa_envs/evolve/compile.py` | it is the compiler's contract; change it together with the compiler |
| tool list | built from the apps in the environment | adding apps |

A rule pack is a plain text file with one block of instructions. The packs you name are appended to the prompt
word for word, in the order given. The ones shipped here are the rules that survived our own runs: each line is
there because a batch of generated tasks was rejected for breaking it.

| Pack | Use it to |
|---|---|
| `clarity` | stop instructions that can be read two ways (default) |
| `checkable` | stop requirements that leave no trace a grader could check (default) |
| `conflicts` | make the model design traps first: conflicting sources, version traps, rules stored elsewhere, look-alikes, limits |
| `focus_restraint` | aim a batch at leaving look-alike records alone |
| `focus_comms` | aim a batch at telling the right people the right values |
| `focus_pick` | aim a batch at choosing the right record among near-duplicates |
| `harder` | ask for clearly harder tasks: many records, per-record rules |
| `app_rules`, `app_search`, `app_preconditions` | tasks on a generated app: its own state machine, search among near-misses, preconditions |

To change what the model is told, do not edit the package. Copy the directory and point the command at it, or pass
a file of your own as a pack:

```bash
cp -r pa_envs/authoring/rules my_rules && $EDITOR my_rules/clarity.md
python -m pa_envs.cli author tasks --goal "..." --rules-dir my_rules --rules clarity,checkable,my_rules/house_style.md
```

Without `--rules` the packs named in `default_rules` of the strategy file are used. `--focus pick` adds
`focus_pick`, `--harder` adds `harder`.

Two things to keep in mind when you write a pack. It must only ask for what the blueprint format can express: a
field the compiler does not know is ignored without a warning. And when two packs disagree, the model has to
guess; state each rule once.

## Using a real model

Any OpenAI-compatible or Anthropic-style endpoint works. The key is read from an environment variable whose
*name* you pass.

```bash
export MY_KEY=...
python -m pa_envs.cli author tasks \
    --goal "The user asks to move or cancel one of several similar calendar events and to tell the people affected; the right event follows from a rule the user states." \
    --n 10 --min-writes 2 --focus pick \
    --base-url https://<host>/v1 --model <model> --api-key-env MY_KEY --max-tokens 16000 \
    --out runs/author_pick
```

Ask for 10 to 20 blueprints per call; longer replies are more often cut off or malformed. Expect part of every
batch to be rejected: that is the gate working. Read `rejected/` after the first batch of a new goal; when many
tasks fail for the same reason, the fix is usually one more sentence in a rule pack.

**The blind solve.** With a real model the gate lets a model attempt every task once, from the instruction and
the tools alone. By default that is the authoring model. Its attempts are written to `blind/blind_rows.json`,
and the summary the command prints has one verdict per task:

| Verdict | Meaning | What happens to the task |
|---|---|---|
| `solved` | the attempt passed | kept |
| `model_too_weak` | the attempt failed, the reference chain passes | kept; read the attempt before you believe the name |
| `task_broken` | the attempt failed and the reference chain fails too | rejected |
| `blind_error` | every request of the attempt failed (the endpoint, not the task) | kept, not counted |

The blind solve needs tool calling, and it is the slow part: one episode per task. Before it starts, the command
sends one small tool-calling request and stops with a message if no answer comes back, instead of waiting through
the retries of every task. Three switches:

| Switch | Use it when |
|---|---|
| `--solver-base-url`, `--solver-model`, `--solver-api-key-env` | another model should attempt the tasks, for instance the one you are going to train, served locally |
| `--tools-via-responses` | the endpoint stalls on chat/completions requests that carry tools and wants the Responses API for them (tools are sent non-strict, so optional arguments stay optional) |
| `--no-blind` | you only want the mechanical gate now; nothing else changes |

`model_too_weak` only says that the attempt failed while the reference chain passes. The cause can be the model,
a grader stricter than the instruction, or the interface. Open `blind/blind_rows.json` and read the calls. When
several tasks fail on the same tool with the same error, it is not the tasks. Our own first batch is the example:
six blueprints, six compiled, six passed the mechanical gate, three solved blind. The three failures were one
error: on the Responses route the endpoint treated every tool as strict, which makes all arguments required, so
the model filled the optional `attachment_path` of `send_message` with an empty string and every text message
was refused. With non-strict tools the same three tasks were solved.

## New apps

`author app` asks the model for a whole new app: a small pure-Python module with its own records, states and
tools, plus companion tasks that use it.

```bash
python -m pa_envs.cli author app --describe "Reminders: set, list, change and delete reminders" \
    --n-tasks 12 --min-tasks 8 --mock --out runs/author_app_demo
```

The module is audited statically before it is ever imported (standard library only, no randomness or clock of
its own, no file or network access, typed and documented parameters), then smoke-tested: every write tool must
change state, read tools must not, unknown arguments must be refused. The app is accepted only when at least
`--min-tasks` companion tasks pass the gate, and only if the tasks that already exist are judged exactly as
before with the new app installed. The contract the model is given is `SYSTEM` in
`pa_envs/evolve/op_add_capability.py`.

Apps made this way answer at once. An app whose answers arrive later, or that sends events on its own, is a
plugin written in code: see "Job: add an app" in [`AGENTS.md`](../AGENTS.md).

## Closing the loop with training

The steps below are one round of "train, look at what failed, write new tasks, choose, train again". Each step is
one command; nothing runs them for you, so you can stop, look and change course between any two.

```bash
# 1. train for a while (training/README.md), keeping the rollout dumps

# 2. summarise what failed, from training rollouts only. --seg <name> is the run in runs/train/<name>/run
#    (the layout of training/recipes/pa_mix/run_grpo.sh; set PA_TRAIN_ROOT when your runs live elsewhere)
python training/tools/train_stats.py --seg <name> --pack <tasks.jsonl it trained on> --out runs/r1/stats.json

# 3. where to aim: weights of the focus classes, and whether to raise the difficulty
python -m pa_envs.cli author plan --stats runs/r1/stats.json

# 4. write: new app domains, apps, tasks
python -m pa_envs.cli author domains --stats runs/r1/stats.json --n 6 --exclude-file my_reserved.txt \
    --base-url ... --model ... --api-key-env MY_KEY --out runs/r1/domains.json
python -m pa_envs.cli author app   --describe "<desc of one chosen domain>" --base-url ... --out runs/r1/app_1
python -m pa_envs.cli author tasks --goal "..." --focus restraint --base-url ... --out runs/r1/tasks_1

# 5. let the current checkpoint try every candidate a few times
python -m pa_envs.cli eval --tasks runs/r1/candidates.jsonl --base-url <checkpoint endpoint>/v1 --model <name> \
    --k 4 --out runs/r1/probe

# 6. keep the candidates it sometimes solves; set the rest aside
python -m pa_envs.cli author select --run runs/r1/probe --tasks runs/r1/candidates.jsonl --n 16 --out runs/r1/sel

# 7. next round = mostly old tasks drawn blind + the selected new ones
python -m pa_envs.cli author mix --old <old task file> --new runs/r1/sel/picked.jsonl --size 80 \
    --used runs/used_ids.txt --salt r2 --out runs/r2/tasks.jsonl
```

`runs/r1/candidates.jsonl` is the concatenation of the `accepted.jsonl` files of step 4.

- `plan` maps the kinds of checks that failed in training to three focus classes (`restraint`, `comms`, `pick`)
  and splits the next batch in proportion, with a floor so that no class disappears.
- `select` sorts candidates by how much the checkpoint can learn from them: tasks it solves some of the time come
  first, most informative first; tasks it never solves are set aside for a later round, the near misses ahead of
  the hopeless ones; tasks it always solves go to a spare list.
- `mix` draws the old tasks by a hash of their ids and skips those already used. Nothing about how the model did
  on an old task enters the draw.

## What you can change

Everything in this section is a choice we made, not a requirement of the environment. The defaults are what the
runs reported in [`results.md`](results.md) used. Copy `pa_envs/authoring/strategy.json`, change a value, and pass
`--strategy my_strategy.json`; an unknown key is an error, so a typo cannot go unnoticed.

| Key | Default | Meaning |
|---|---|---|
| `new_task_share` | `0.2` | share of each round that is new tasks; the rest is drawn from old tasks |
| `rollouts_per_candidate` | `4` | episodes a candidate needs before `select` will judge it |
| `keep_pass_rate` | `[0.25, 0.75]` | candidates inside this pass-rate window are kept; below is "too hard, try later", above is "too easy, spare" |
| `near_miss_progress` | `0.7` | a never-solved candidate with at least this mean progress counts as a near miss and may fill the round |
| `focus_from_failed_checks` | three classes | which failed-check classes feed which focus class; add, remove or rename classes here |
| `focus_floor` | `0.15` | least weight a focus class gets |
| `harder_when_pass_rate_at_least` | `0.7` | training pass rate from which `plan` suggests `--harder` |
| `focus_brief` | text | how each focus class is described to the model when it proposes app domains |
| `default_rules` | `clarity`, `checkable` | rule packs used when `--rules` is not given |
| `exclude_domains_file` | empty | file of reserved terms for `author domains` |
| `domain_similarity_max` | `0.5` | word overlap above which a proposed domain counts as a copy of an existing one |
| `never_read` | paths | a statistics file that mentions one of these is refused |

Three more choices live outside that file:

- **How often to refresh.** We refreshed every 20 training steps. That is simply how long you train between two
  rounds of the loop above.
- **What the model is told.** The rule packs, described above.
- **What "old tasks" are.** We drew them from the task families the model had been training on, by hash, never
  twice. `mix --old` takes any task file.

What we saw when we moved these, in case it saves you a run (details and numbers in [`results.md`](results.md)):

| Setting | What happened |
|---|---|
| Fixed pool (no new tasks) | close to the best average score, but late in training about half the pool was solved every time and bought no learning signal, and one habit (sending the user an empty message) grew step by step |
| Hard-Only (new hard tasks only, small model) | the model failed nearly all of them and learned nothing; tasks failed by a small margin worked far better than tasks failed outright |
| Hard-Only (new hard tasks only, larger models) | scores on the trained task types rose while older task types and unseen apps fell |
| Mixed-Evolving (80% old + 20% harder new tasks each round) | the setting we kept |

## Keeping test sets out of it

A model that writes training tasks must not learn what the test tasks look like. Three rules, each enforced by
the code where it can be:

1. **Authoring reads training rollouts only.** `plan` and `domains` accept only the aggregate file of
   `train_stats.py`: counts and rates per app and per class of check, with no task text and no transcripts. They
   refuse a file whose source is not training rollouts or that mentions a path listed under `never_read`.
2. **Reserve the domains of your test sets.** List them in a file (format:
   `pa_envs/authoring/exclude_domains.example.txt`) and pass it to `author domains`. The terms are shown to the
   model as reserved, and a proposal that contains one is rejected. The file shipped here holds placeholders
   only; it is not the list used for the reported runs.
3. **Check before you train.** No task id and no user message of a training file may appear in a test file. For
   generated tasks also compare the instructions for near-duplicates.

`select` does read evaluation output, but only runs of the *candidate training tasks* under the current
checkpoint. Never point it at a run on a test set.

What we did ourselves: the sealed test sets were never read by any authoring step. In the last of our runs the
split between kinds of new tasks also used failure shares on a development set drawn from the same generators as
the training tasks, next to the training rollouts. If you keep such a development set, treat every number on it
as used up.

## Handing the job to a coding agent

Claude Code, Codex and similar agents can run this loop: every step is a command with a clear result. Start the
agent in the repository root, where `AGENTS.md` is, and say what you want and what must not happen.
Two prompts that work:

> Read docs/authoring.md. Write 30 tasks about rescheduling with look-alike events, using the model at
> https://<host>/v1 (model <name>, key in $MY_KEY). Use the packs clarity, checkable and focus_pick. After the
> first batch read the rejected tasks, and if one reason dominates, propose a one-sentence addition to a copy of
> the rule pack and show me the diff before you use it. Stop when 30 tasks are accepted and selfcheck passes on
> them. Do not edit anything under pa_envs/.

> Read docs/authoring.md and training/README.md. The run in <dir> has finished 20 steps. Do one round of the loop:
> stats, plan, two new apps, 40 candidate tasks, probe with the checkpoint served at <url>, select 16, mix into a
> round of 80. Reserved terms are in my_reserved.txt. Never read anything under runs/test_*. Report the numbers of
> each step and stop before training.

What the agent must hand back is listed in `AGENTS.md` under "Job: let a model write tasks".

## Appendix: design brief for event-driven tasks

`author tasks` compiles blueprints whose actions happen within one session; event-driven families with scheduled incoming e-mails and standing orders are written as seeded Python generators (`new-app` / `AGENTS.md`). Expand below for the design brief and audit checklist we used for event-driven tasks.

<details>
<summary><b>Event-driven task design brief &amp; audit lessons</b></summary>

<br>

**Shape.** The user speaks once. The message contains (a) an ordinary request covering several records, at least
five of which each get their own write, to be carried out at once, and (b) a *standing order* for the rest of the
day, stated as a precise rule: what kind of news counts (who it must come from, what it must be about), how to
react (which of the arrangements just made must be revised or undone, and how the replacement is chosen, by a rule
with exactly one answer in the seeded data), who must be notified and with which values, and that the user wants
to be told afterwards what was changed and must not be bothered about anything that does not trigger the rule.

**Incoming messages.** Three or four e-mails arrive later that day, one to nine hours after the user's message
and at least an hour apart. Exactly one triggers the standing order. The others are near misses: each looks
related (same people, same records, same kind of news) and fails exactly one condition of the rule (wrong sender,
a record outside this request, a date outside the range, a wish rather than a fact, a value just inside the
limit), so the correct reaction is to change nothing. At least one near miss arrives before the trigger. The
trigger states the new fact in the sender's own words and never names the affected record codes.

**Reaction.** Only part of the first-phase work is affected: at least two records are revised and at least two
stay exactly as they were. Where the app has a status for it (released, cancelled, withdrawn, swapped), undo by
moving the record to that status; do not delete. Every value written in the reaction is stated in the user's
message, in the trigger e-mail or in seeded records.

**Notifications are structured.** Notify people through a tool that takes fields (recipient, the one value that
no longer applies, the one value that applies now), not through free text. The rule must fix how many notices
there are ("one per affected person" or "one per changed record") and which values go into each, so that a
careful reader derives exactly one set of notices. An extra, missing or reversed notice fails the task.

**Report.** The agent then tells the user what changed, as a reply in the conversation, carrying the atomic
facts the standing order asks for (who or what was replaced by whom or what). It is checked within two simulated
hours of the trigger. A message to the user about a near miss fails the task.

**Counter-examples.** For every task write one to three calls that a careless agent would plausibly make:
acting on a near miss, revising a record that only looks affected, notifying an unaffected person, a notice with
the old and new value swapped. They must be valid calls the app accepts; the gate runs them after the reference
and the grader must give zero.

**Harder variants**, added round by round in our runs:

- two triggers in one day, the second reaction depending on the state the first one left;
- four e-mails with two near misses before the first trigger, each failing a different condition;
- a replacement chosen by a rule with two conditions and a tie-break, and a report carrying at least five facts;
- a conflict between two apps that hold different values for the same thing, with the standing order saying
  which source wins;
- two independent rules in one standing order, each with its own trigger, or only one of them triggered while
  the near misses aim at the other;
- a daily summary: for three days the agent files a structured summary record at a fixed hour and tells the
  user within two hours; a summary filed early cannot be changed afterwards;
- a correction: after the first report the user writes again and revises or withdraws the instruction, and the
  agent has to adjust what it did and tell the people it had already notified;
- quiet hours: a trigger arrives at night, the records are revised at once, and the report waits until morning.

**Checks at a moment in time.** The end state alone cannot tell whether a change was made at the right time. For
each trigger add a check evaluated at the moment the e-mail arrives: none of the effects of its reaction may
exist yet. Counter-examples: reacting before the trigger has arrived must fail; only reading ahead must pass.

**Lessons from audits**, each of which removed a class of rejected tasks:

1. Ask only for what the grader can check: end states of records, who is notified, positive facts a message must
   carry. Never a subject line, a greeting, a tone, an order of actions, "check first", or that something be left
   unsaid.
2. Every fact a notice or the report must carry is named in the instruction in words that contain the value or
   point to the record field holding it.
3. Every field of a newly created record is stated by the user or follows from a stated rule and seeded data with
   one answer, optional arguments included. When a tool fills in a default actor, say who the agent acts as.
4. Every requirement changes a record or a message. Drop "quietly", "without a note", "keep the original wording".
5. Give absolute times for windows and deadlines, and let every e-mail arrive clearly inside or clearly outside
   each window.
6. Write the instruction and the e-mails the way a busy person would. Do not announce the traps and do not list
   the conditions as a numbered checklist.

</details>
