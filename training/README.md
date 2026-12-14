# Training

The code behind the numbers in [`docs/results.md`](../docs/results.md): GRPO on episodes that run under protocol v3
against the environment servers of this repository.

| Path | What it is |
|---|---|
| `recipes/pa_mix/run_grpo.sh` | Reference launch script. One node, one run. Every setting is an environment variable. |
| `recipes/pa_mix/launch_env_servers.py` | Starts and stops the environment servers and writes their address table. |
| `recipes/pa_mix/prepare_data.py` | Turns the tasks the servers offer into the parquet file the trainer reads. |
| `recipes/pa_mix/pa_agent_loop.py`, `pa_rollout.py` | The episode loop inside the trainer: opens a session, lets the model call tools turn by turn, asks the server for the verdict. |
| `recipes/pa_mix/pa_reward.py` | Reward, penalties, and the advantage estimator `pa_grpo` (GRPO that keeps invalid episodes out of the group statistics). |
| `recipes/pa_mix/configs/` | Agent-loop registration and an example server spec. |
| `recipes/pa_mix/tests/` | Unit tests of the recipe. Most run without a GPU. |
| `tools/health_check.py` | Reads a run's log and episode records and prints `ALARM` lines. Exit code 1 when there is one. |
| `tools/train_stats.py` | Summarises what failed in training, as counts per app and per class of check. The only training signal that task authoring may read. |
| `verl/` | A copy of [verl](https://github.com/volcengine/verl) at commit `e9618406`. Our 12 changed files are listed in [`verl/PA_WORLD_CHANGES.md`](verl/PA_WORLD_CHANGES.md). |

## What you need

- One node with GPUs. We used 8 GPUs with about 80 GB each. The script's defaults are for a 4B model on 4 GPUs.
- A Python environment for the trainer. Ours had Python 3.12, torch 2.11.0 (CUDA 13.0), vLLM 0.24.0,
  transformers 5.10.2 and ray 2.55.1. Install verl's own requirements from `verl/`; the launch script puts
  `training/verl`, `training/recipes` and the repository root on `PYTHONPATH`, so nothing here needs `pip install -e`.
- The environment from the quick start (`.venv`, with the ARE package) for the environment servers. The servers run
  on CPU.
- A local copy of the model. The script sets Hugging Face and W&B to offline.
- Disk and time. With Qwen3.8-27B on 8 GPUs, a step of 128 episodes took 10 to 15 minutes, and one checkpoint
  (weights plus optimizer state) is about 306 GB.

## From tasks to a run

Commands are run from the repository root. `$TRAIN_PY` is the trainer's interpreter.

**1. Put the training tasks in a pool directory.** A pool is a directory with `tasks/*.jsonl` (and `capabilities/`
when the tasks use added apps). It has to be under `outputs/evolve/` of this repository: the pool server refuses
any other place with a `[seal check]` error, so that tasks kept for evaluation cannot be served for training by
accident. Tasks accepted by `pa_envs.cli author` are already in such a pool, `outputs/evolve/pool/are_pa`
([`docs/authoring.md`](../docs/authoring.md)). Event-driven tasks come from the generator:

```bash
. .venv/bin/activate
python scripts/make_dev_set.py --per-cell 20 --out outputs/evolve/train_pool/tasks/live_train.jsonl \
  --families live_board,live_days,live_desk,live_helper,live_interrupt,live_rules,live_silent
```

The generator numbers its instances from the same start as the public development set, so the first two instances
of each cell are the tasks in `data/dev/live_dev.jsonl`. Keep them out of training (step 3) if you want to score on
the development set afterwards.

**2. Start the environment servers.** Copy `recipes/pa_mix/configs/env_servers.example.yaml`, uncomment the
`are_evolve` block and set the interpreter and the pool directory (an absolute path; several pools are separated
by `:`).

```bash
python training/recipes/pa_mix/launch_env_servers.py start --spec runs/servers.yaml \
  --out runs/servers.json --log-dir runs/env_logs
```

`runs/servers.json` is the address table. Stop the servers with
`launch_env_servers.py stop --out runs/servers.json`. One server process holds up to `max_sessions` sessions, and
`procs` x `max_sessions` must cover the `BATCH` x `ROLLOUT_N` episodes of a step. We ran one process per task of
the batch (at least 16) with 8 sessions each. An episode that finds every server full fails and is masked; with
`PA_OPEN_FULL_WAIT_S=<seconds>` it queues for a free session instead.

**3. Write the parquet file.**

```bash
python -c "import json; print('\n'.join(json.loads(l)['task_id'] for l in open('data/dev/live_dev.jsonl')))" > runs/dev_ids.txt
python training/recipes/pa_mix/prepare_data.py --servers runs/servers.json --split train \
  --exclude-task-ids runs/dev_ids.txt --out runs/train.parquet
```

Each row names an environment and a task; the opening prompt and the tool list are fetched from the server when the
episode starts. `--tasks-file are_evolve=<jsonl>` builds the file without contacting a server.

**4. Load protocol v3 and launch.** The launch script passes on the `PA_*` variables it finds in the environment and
uses its own defaults for the rest, so load the protocol file first. Without it the run falls back to older
defaults (static tasks get a fixed turn limit, old tool outputs are never cleared), which is not the setting our
numbers were measured under.

```bash
set -a; . pa_envs/protocol_v3.env; set +a
export MAX_TURNS=$PA_MAX_TURNS CTX_BUDGET=$PA_TRAIN_CTX_BUDGET_LONG      # 40 turns when unknown, 65536 tokens
export PYTHON=$TRAIN_PY MODEL=/path/to/Qwen3.8-27B GPUS=0,1,2,3,4,5,6,7 NEED_GPUS=8
export SERVERS_FILE=runs/servers.json TRAIN_FILES=runs/train.parquet
# ... the per-model settings from the table below ...

DRY_RUN=1 RUN_KIND=smoke bash training/recipes/pa_mix/run_grpo.sh       # checks only: paths, budgets, servers
RUN_KIND=smoke bash training/recipes/pa_mix/run_grpo.sh                 # 2 steps of 4 tasks x 4 rollouts, no checkpoint
RUN_KIND=formal bash training/recipes/pa_mix/run_grpo.sh
```

The script refuses to start when a budget does not add up (for example `PPO_MAX_TOKEN x SP` below the window), when
the imported `verl` or `pa_mix` is not the one in this tree, or when a server in the address table does not answer.
Its header lists every variable.

If the trainer exits within a few minutes and `train.log` shows `DistNetworkError ... EADDRINUSE`, a vLLM worker
lost a race for a random port while the inference engines were starting (one engine per `TP` GPUs, all started at
once). Nothing is wrong with the setup; launch again.

A run writes to `runs/train/<RUN_KIND>_think_<THINKING>_seed<SEED>/run/` (set `OUT` to choose another directory;
the tools below expect `runs/train/<name>/run`):

```
launch_params.txt        every setting of this launch
train.log                trainer output: one line of metrics per step
pa_rollout_dump/attempt_<n>/*.jsonl   one record per episode: task, reward, verdict details, counters
checkpoints/global_step_<k>/actor     saved weights and optimizer state
```

## Settings we used

All on 8 GPUs with about 80 GB each and a 65536-token window (`CTX_BUDGET=65536 MAX_PROMPT=4096 MAX_RESP=61440`).

| Variable | Qwen3.8-27B | Qwen3.5-35B-A3B | Qwen3.5-4B |
|---|---|---|---|
| `FSDP_STRATEGY` | `fsdp` | `fsdp2` | `fsdp` |
| `FUSED_KERNELS` | `True` | `False` | `True` |
| `OFFLOAD` | `True` | `False`, with `OFFLOAD_POLICY=True` | `False` |
| `VERL_LAZY_OPTIMIZER_LOAD` | `1` | `0` | `0` |
| `TP` (vLLM tensor parallel) | 4 | 4 | 1 |
| `PPO_MAX_TOKEN` = `LOGP_MAX_TOKEN` | 8192 | 8192 | 16384 |
| `SP` (window / tokens per GPU) | 8 | 8 | 4 |
| `VLLM_UTIL` | 0.55 | 0.45 | 0.55 |
| `VLLM_MAX_NUM_SEQS` | 64 | 64 | 32 |

Why they differ:

- **Qwen3.8-27B** does not fit without offloading. With `VERL_LAZY_OPTIMIZER_LOAD=1` the optimizer state is on the
  GPU only around the optimizer step; without it the second step runs out of memory. Peak during the update was
  63.8 GB allocated and 72.2 GB reserved per GPU.
- **Qwen3.5-35B-A3B** (mixture of experts) runs out of memory at the first optimizer step under `fsdp`. `fsdp2` with
  the CPU offload policy works; it keeps the output layer on the CPU, which rules out the fused kernels, so logits
  are materialised and the token budget per GPU stays at 8192.
- **Qwen3.5-4B** is what the script's defaults were first written for (4 GPUs, 32768 window). We used it for quick
  checks and report no results for it.

**Stage 1** (both large models): `RUN_KIND=formal STEPS=80 BATCH=16 ROLLOUT_N=8 SAVE_FREQ=20 SAVE_GATE=0 LR=1e-6
PA_REPEAT_ERR_PENALTY=0.05 PA_REPEAT_ERR_CAP=0.3`, no KL term.

**Stage 2** (Qwen3.8-27B, four rounds of 20 steps, each continued from the last):

```bash
export BATCH=20 ROLLOUT_N=8 SAVE_FREQ=4 SAVE_GATE=0 LR_SCHEDULER_TYPE=constant
export LR=1e-6                      # rounds 1 to 4: 1e-6, 8e-7, 4e-7, 3e-7
export USE_KL_LOSS=True KL_LOSS_COEF=0.005 KL_LOSS_TYPE=low_var_kl LOSS_AGG_MODE=token-mean
export DYNAMIC_SAMPLING=True DYNAMIC_SAMPLING_METRIC=pa_task_success DYNAMIC_SAMPLING_MAX_GEN_BATCHES=4
export PA_GRPO_STD_FLOOR=0.25
export PA_PARSE_ERR_PENALTY=0.05 PA_PARSE_ERR_CAP=0.3 PA_REPEAT_ERR_PENALTY=0.05 PA_REPEAT_ERR_CAP=0.3
export PA_MAX_TURNS_ZERO_REWARD=1 PA_MAX_TURNS_PENALTY=0.35
export PA_EMPTY_WAIT_PENALTY=0.05 PA_EMPTY_WAIT_CAP=0.30 PA_EMPTY_WAIT_POLL=0 PA_EMPTY_WAIT_MINUTES_ONLY=1
```

What the less obvious ones do:

- `DYNAMIC_SAMPLING`: a group of rollouts whose results all agree carries no gradient. Such groups are dropped and
  new tasks are drawn, for up to four generation batches per step, until the batch is full.
- `PA_GRPO_STD_FLOOR`: lower bound on the group standard deviation that advantages are divided by, so that a group
  with one odd rollout does not get an oversized update.
- `PA_MAX_TURNS_*`: an episode that runs out of turns gets reward 0 and a penalty, whatever the judge says.
- `PA_EMPTY_WAIT_*`: a small penalty for waiting again right after waking up to nothing, which is how a model
  idles its turns away in event-driven tasks.
- `PA_PARSE_ERR_*`, `PA_REPEAT_ERR_*`: small penalties for tool calls that cannot be parsed and for repeating a call
  that has just failed with the same arguments.

The scored model of stage 2 is the plain average of the weights saved at steps 72, 76 and 80. The averaging script
is not included; `python -m verl.model_merger merge --backend fsdp --local_dir <checkpoint>/actor --target_dir <dir>`
(upstream verl) turns a checkpoint into a Hugging Face model directory.

## Continuing from a checkpoint

verl resumes from the newest checkpoint in the run's `checkpoints/` directory. To start a new run from step `k` of
an old one, link the old weights into the new run before launching, and set `STEPS` to the step to stop at:

```bash
NEW=runs/train/round2/run; OLD=runs/train/round1/run/checkpoints/global_step_20
mkdir -p $NEW/checkpoints/global_step_20
ln -s "$(readlink -f $OLD/actor)" $NEW/checkpoints/global_step_20/actor
echo 20 > $NEW/checkpoints/latest_checkpointed_iteration.txt
OUT=$NEW STEPS=40 LR=8e-7 TRAIN_FILES=runs/round2.parquet bash training/recipes/pa_mix/run_grpo.sh
```

The learning rate of the new launch wins over the one stored in the checkpoint, and the log says so in a line that
starts with `[RESUME_LR_RECONCILED]` (`VERL_RESUME_KEEP_CKPT_LR=1` keeps the stored one). This is how our four
rounds were chained, by a wrapper script that is not included.

## Watching a run

```bash
python training/tools/health_check.py --seg <name>            # <name> as in runs/train/<name>/run
python training/tools/health_check.py --seg <name>=8e-7       # also check the learning rate against this value
```

It prints one `ALARM` line per problem and exits with 1 if there is any:

| Alarm | Default threshold |
|---|---|
| learning rate in the log differs from the configured one | any difference (`--lr-range lo:hi` for a decaying schedule) |
| episodes with unparseable tool calls | 5% over the last 3 steps, 10% in one step |
| episodes that ran out of turns | 3% over the last 3 steps, 8% in one step |
| ran out of turns and still got a reward above 0.5 | any |
| invalid or masked episodes | 15% |
| groups in which every rollout passed | 90% over the last 3 steps: the pool is too easy |
| waiting in minutes, or waiting again after an empty wake-up | off unless `--waitmin-frac` / `--waitloop-frac` are given |

After a round, summarise what failed:

```bash
python training/tools/train_stats.py --seg <name> --pack outputs/evolve/train_pool/tasks/live_train.jsonl --out runs/r1/stats.json
python -m pa_envs.cli author plan --stats runs/r1/stats.json
```

The summary holds counts and rates only: no task text, no transcripts, no per-task detail. `by_app` is filled for
tasks whose metadata names their apps (tasks written with `author` do; event-driven tasks do not). The script
refuses to read or write under `runs/eval`; add your own held-out directories with `PA_FORBID_DIRS=a,b`.
`PA_TRAIN_ROOT` and `PA_EVAL_ROOT` move the directories both tools look in.

## Tests

```bash
python -m pytest -q training/recipes/pa_mix/tests                 # quick-start environment: 324 pass, the rest skip
PYTHONPATH=training/verl:training/recipes:. PA_TEST_MODEL=/path/to/Qwen3.5-4B \
  $TRAIN_PY -m pytest -q training/recipes/pa_mix/tests training/verl/tests/utils/test_reconcile_resume_lr_on_cpu.py
```

The second line adds the tests that need torch, verl and a tokenizer (371 pass). `PA_ARE_PYTHON` names the
interpreter with the ARE package when the trainer's interpreter does not have it.

## Notes

- `prepare_data.py --target-model` expects a user-supplied `--target-rules` module defining `eligible_for` and `learn_class`.
- Checkpoint merging uses upstream verl: `python -m verl.model_merger merge --backend fsdp --local_dir <ckpt>/actor --target_dir <dir>`.
