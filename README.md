<p align="center">
  <img src="docs/assets/hero.svg" alt="PA-World: a personal agent living through simulated days" width="100%">
</p>

<h1 align="center"><img src="docs/assets/logo.svg" alt="" height="27">&nbsp;PA-World</h1>

<p align="center">
  <b>Resettable, event-driven worlds for training and evaluating personal agents.</b><br>
  Simulated clock, stateful apps, rule-only judging, model-written tasks, and the GRPO recipe in one repo.
</p>

<p align="center">
  <a href="https://mbjinx.github.io/PA-World/">Overview page</a> ·
  <a href="https://mbjinx.github.io/blog/pa-world/">Blog</a> ·
  <a href="https://mbjinx.github.io/PA-World/showcase/">Live showcase</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#extend-the-world">Extend it</a> ·
  <a href="docs/authoring.md">Model-written tasks</a> ·
  <a href="training/README.md">Training</a> ·
  <a href="docs/results.md">Results</a> ·
  <a href="#citation">Cite</a>
</p>

---

Most tool-use benchmarks assume a world that holds still: the user says everything up front and every tool answers at once. A personal agent lives in a world that keeps moving — replies arrive hours later, plans change mid-task, and bookings are cancelled without notice.

PA-World provides **resettable, deterministic, event-driven environments** built on Meta's [ARE](https://github.com/facebookresearch/meta-agents-research-environments) (`Emails`, `Calendar`, `Messages`, `Contacts`, `Files`) plus event-driven plugins (`Reservations`, `Payments`, `Helper`, `Research`), evaluated strictly by rules under a frozen protocol ([`docs/protocol_v3.md`](docs/protocol_v3.md)). To see it before installing anything, open the [live showcase](https://mbjinx.github.io/PA-World/showcase/) (9 recorded episodes of a trained Qwen3.8-27B; static HTML, also opens directly from disk).

<p align="center">
  <img src="docs/assets/architecture.svg" alt="PA-World architecture: event-driven living world, protocol v3 agent loop, deterministic rule judge and quality gates, and optional closed-loop authoring with GRPO" width="100%">
</p>

<details>
<summary><b>Task families &amp; comparison with related benchmarks</b></summary>

<br>

**9 event-driven task families** in [`data/dev/live_dev.jsonl`](data/dev/README.md) (54 public dev tasks = 9 families × 3 tiers × 2): `live_days` (multi-day rules), `live_desk` (busy day + noise), `live_interrupt` (mid-task cancel/change), `live_silent` (unannounced edits), `live_helper` (unreliable sub-agent), `live_rules` (self-scheduled routines), `live_board` (single batched summary), plus two held-out families `live_bills` (bill rules & refunds) and `live_triage` (focus-time triage).

| Benchmark / Env | World dynamics | Judging | Extensibility | RL training code |
|---|---|---|---|---|
| **PA-World** | Simulated clock, late results, interruptions, silent edits, quiet hours | 100% deterministic rules + 8–29 counter-example tests per task | Plugin SDK, `AGENTS.md`, LLM task & app authoring | Full GRPO recipe (`training/`, verl) |
| [**Meta ARE / Gaia2**](https://github.com/facebookresearch/meta-agents-research-environments) | Asynchronous events on personal apps | Event verifier + LLM judge on free text | Code-defined ARE scenarios | Eval suite (PA-World builds on ARE) |
| [**AppWorld**](https://github.com/StonyBrookNLP/appworld) | Multi-app stateful APIs, static prompt | Deterministic state-diff assertions | Code-defined tasks | Eval suite |
| [**BFCL**](https://gorilla.cs.berkeley.edu/leaderboard.html) | Single- and multi-turn function calling | AST / execution checks | Static splits | Eval suite |

</details>

## Quick start

About 10 minutes on a laptop, most of it `pip install`. Python 3.12. No GPU.

```bash
git clone https://github.com/MBJinX/PA-World pa-world && cd pa-world
python3.12 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"

# 1) verify every task grades properly (no model needed): reference = 1, no-op = 0, counter-examples = 0
python -m pa_envs.cli selfcheck --tasks data/dev/live_dev.jsonl

# 2) watch a full episode without a model using the scripted reference policy
python -m pa_envs.cli eval --tasks data/dev/live_dev.jsonl --agent reference --limit 3 --out runs/reference

# 3) evaluate an OpenAI-compatible model on the 54 public dev tasks
python -m pa_envs.cli eval --tasks data/dev/live_dev.jsonl \
    --base-url http://127.0.0.1:8000/v1 --model <served-model-name> --k 1 --workers 8 --out runs/my_model
python -m pa_envs.cli report runs/my_model
```

For hosted APIs pass `--api-key-env OPENAI_API_KEY` and `--no-template-kwargs`; for contexts shorter than 65536 tokens pass `--window <tokens>` and report it. Quick local server example:
`vllm serve Qwen/Qwen3.5-4B --enable-auto-tool-choice --tool-call-parser qwen3_coder --max-model-len 32768`.

## Plug in your own agent

An agent is a function from a conversation to the next assistant message, in OpenAI chat format.

```python
from pa_envs import api

def my_agent(messages, tools):
    ...                                   # call your model, planner, or framework
    return {"content": text, "tool_calls": tool_calls}

tasks  = api.load_tasks("data/dev/live_dev.jsonl")
result = api.run_episode(tasks[0], my_agent)
print(result["success"], result["details"]["failed"])        # failed checks by name

rows = api.evaluate(tasks, my_agent, k=1, workers=8, out="runs/my_agent")
```

To drive the loop yourself (`api.open_episode`, [`SPEC.md`](SPEC.md) §5) or call the HTTP server from any language (`python -m pa_envs.cli serve`), see [`examples/`](examples).

## Extend the world

- **Scaffold a plugin app:**
  ```bash
  python -m pa_envs.cli new-app Pharmacy --out plugins
  python plugins/pharmacy/gen_pharmacy.py --out runs/pharmacy_tasks
  ```
  Generates a passing app, late-result job, event, check, and task generator (`plugins/pharmacy/CHECKLIST.md`).
- **Hand it to Claude Code or Codex:** [`AGENTS.md`](AGENTS.md) defines each job's steps and **done-when** verification commands (`selfcheck`, `pytest`, `registry lock --check`), with [`SPEC.md`](SPEC.md) as the contract. Start your coding agent in the repo root and ask, for example:
  > *Add a pharmacy app where refills are approved a few hours later and sometimes rejected, with ten tasks. Follow "Job: add an app" in AGENTS.md and stop when its done-when line holds.*
- **Let a model write tasks & small apps:** A model writes blueprints only; the environment runs the reference chain, derives the grader, and gates the result ([`docs/authoring.md`](docs/authoring.md)). Offline dry run:
  ```bash
  python -m pa_envs.cli author tasks --mock --n 4 --min-writes 2 --out runs/author_demo \
      --goal "two-step task: schedule a meeting and send a notice"
  python -m pa_envs.cli selfcheck --tasks runs/author_demo/accepted.jsonl
  ```

## Train on it

[`training/`](training/README.md) contains the GRPO recipe on a copy of [verl](https://github.com/volcengine/verl) (our 12 changes: [`training/verl/PA_WORLD_CHANGES.md`](training/verl/PA_WORLD_CHANGES.md)), the launch script, health checks, and rollout stats.

## Repository layout

```
AGENTS.md, SPEC.md          coding-agent instructions; normative specification
pa_envs/                    Python API, CLI, protocol v3, HTTP service/client
  live/                     clock, events, rule judge, reference policy, 9 families, plugins
  scaffold/, authoring/     `new-app` templates; editable rule packs & strategy for `author`
  adapters/, scenarios/     resettable ARE adapter; static multi-app task generator
  gates/, judges/, evolve/  quality gates, judge extensions, task pool & blueprint compiler
data/dev/, data/starter/    54 event-driven dev tasks (9 families x 3 tiers); 7 static starter tasks
examples/                   custom agent, manual loop, HTTP client
training/                   GRPO recipe, health/stats tools, verl with our changes
docs/                       overview page, live showcase, protocol v3, results, authoring guide
```

## Results

Pass rates (%) on test sets sealed before training. The sealed sets are not part of this release; the public development set is [`data/dev/`](data/dev/README.md). Full setups, per-seed tables, external benchmarks (BFCL, tau2-bench, PA-Bench, Gaia2), and negative findings are in [`docs/results.md`](docs/results.md).

**Stage 1** (80 GRPO steps on 7 of 9 event-driven families + external long-horizon tasks; base -> seed 1 / seed 2):

| Test set | Qwen3.8-27B | Qwen3.5-35B-A3B |
|---|---|---|
| Event-driven + external long-horizon (139 × 5) | 37.3 -> **77.0 / 77.4** | 17.5 -> **50.8 / 46.9** |
| Two task families never trained on (48 × 5) | 42.5 -> **85.8 / 82.9** | 5.8 -> **75.8 / 66.7** |

AppWorld rises from 53.5 -> 68.2 (`Qwen3.8-27B`) and 38.5 -> 45.5 (`Qwen3.5-35B-A3B`); BFCL stays flat (85.6 -> 85.8 / 85.9 and 87.3 -> 88.0 / 87.4).

**Stage 2** (`Qwen3.8-27B`, 80 steps on a model-authored pool, no external training tasks; two-seed means on 5 sealed sets):

| Test set | Base | Fixed | Mixed-Evolving |
|---|---|---|---|
| In-domain APPs (100 × 3) | 12.2 | 65.7 | 65.5 |
| Unseen APPs (100 × 3) | 13.4 | 67.7 | 65.8 |
| Unseen mini-APPs (60 × 3) | 46.7 | 85.6 | 88.3 |
| Long-horizon Multi-APPs Task (82 × 3) | 12.6 | 66.5 | 69.7 |
| AppWorld (585 × 1) | 49.1 | 57.9 | 56.3 |
| **Mean of the five** | **26.8** | **68.7** | **69.1** |

Both recipes lift every set and tie on the mean (+0.5 ± 0.9 SE). On the public dev set in this repo, Stage-1 trained `Qwen3.8-27B` (seed 1) passes **145 / 162 (89.5%)**.

## Citation

If you use PA-World in your research, please cite the [blog post](https://mbjinx.github.io/blog/pa-world/).

```bibtex
@misc{ma2026paworld,
  title        = {{PA-World}: Training Personal Agents in Living Worlds},
  author       = {Ma, Ming},
  year         = {2026},
  month        = dec,
  howpublished = {mbjinx.github.io},
  url          = {https://mbjinx.github.io/blog/pa-world/}
}
```

## License & acknowledgements

- **License:** [Apache-2.0](LICENSE) ([NOTICE](NOTICE)).
- **Built on:** Meta's [ARE](https://github.com/facebookresearch/meta-agents-research-environments) (MIT) and [verl](https://github.com/volcengine/verl) (Apache-2.0; changes in [`training/verl/PA_WORLD_CHANGES.md`](training/verl/PA_WORLD_CHANGES.md)).
- **Acknowledgements:** Event checks and gating draw on ARE / Gaia2, PARE, InterruptBench, and Skill2Env; external evaluations include AppWorld, BFCL, tau2-bench, PAST-Bench, and [PA-Bench](https://tongyi-mai.github.io/MobilePA-Bench/).
