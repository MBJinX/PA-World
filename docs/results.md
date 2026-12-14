# Results

All scores are task pass rates (%) on held-out test sets sealed before training, evaluated under [protocol v3](protocol_v3.md). The sealed sets are not part of this release; the public development set is [`data/dev/`](../data/dev/README.md). Every Stage-1 and Stage-2 recipe is run with two random seeds.

## Key findings

1. **Static training does not fix dynamic habits — event-driven RL does.**
   Before training in PA-World, strong function-calling models fail in opposite ways: `Qwen3.8-27B` is too quiet (fails to report required facts **40.0%** of the time), while `Qwen3.5-35B-A3B` is too chatty (**18.0** user messages per episode). Training 80 GRPO steps on static tasks barely moves either habit (`40.2%` and `16.6` messages). Training 80 steps in PA-World fixes both: silent failures drop **40.0% → 5.3%** and chatter drops **18.0 → 3.3** messages per episode.
2. **Gains transfer across unseen apps, unseen task families, and external suites.**
   On Stage 2 (`Qwen3.8-27B`, zero external training tasks), the five-set mean climbs **26.8% → 69.1%** (+42.3 pts), including **+52.4 pts** on unseen everyday apps, **+57.1 pts** on long cross-app workflows, and **+7–9 pts** zero-shot on AppWorld. General skills stay intact on BFCL, tau2-bench, and PA-Bench.
3. **Fixed pool and Mixed-Evolving tie on headline score, but differ sharply in training dynamics.**
   Both reach ~69% on the five-set mean (`68.7` vs `69.1`, difference `0.5 ± 0.9` SE). Yet in the last two rounds of seed 2, Fixed pool needed **18,880** rollouts vs **13,920** for Mixed-Evolving (about half of fixed groups all-passed and yielded zero gradient), had wider seed spread (`8.0` vs `5.5` pts), and one fixed seed developed a habit of sending **280** empty user messages on Unseen APPs (Mixed-Evolving: **0**, and **0** turn-limit truncations on long flows vs `42` base / `7` fixed).
4. **Hard-Only training makes the model lopsided.**
   In a separate 60-step run, training from step 20 only on tasks the model has not yet mastered drops Unseen APPs by **14.0 points** against its control while lifting Long-horizon by **7.7** ([Hard-Only ablation](#hard-only-ablation)). On its own training tasks, the share of episodes that hit a tool error and still pass falls from **77%** (steps 16–20) to **52%** (steps 51–55).

---

## Stage 2: Main results (`Qwen3.8-27B`, model-authored pool)

**Setup.** 80 GRPO steps (4 rounds × 20), 20 tasks × 8 rollouts/step, constant LR per round (`1e-6 → 8e-7 → 4e-7 → 3e-7`), zero external training tasks, dynamic group resampling (up to 4 batches/step). Evaluated checkpoints are the weight average of steps 72, 76, and 80. Full launch settings are in [`training/README.md`](../training/README.md).

Both recipes start from a 610-task pool (120 multi-day event-driven tasks + 490 gated single-day/conflict tasks on model-written mini-apps), drawing 80 tasks per round:
- **Fixed:** all 80 tasks drawn from the initial pool.
- **Mixed-Evolving:** 64 tasks from the initial pool + 16 new harder tasks written each round from aggregate training failures and filtered to the `0.25–0.75` pass-rate window ([`docs/authoring.md`](authoring.md)).

### Five sealed test sets

| Test set (tasks × attempts) | Base | Fixed (s1 / s2 = mean) | Mixed-Evolving (s1 / s2 = mean) | Diff ± SE |
|---|---:|---:|---:|---:|
| In-domain APPs (100 × 3) | 12.2 | 58.0 / 73.3 = **65.7** | 60.7 / 70.3 = **65.5** | -0.2 ± 2.4 |
| Unseen APPs (100 × 3) | 13.4 | 58.3 / 77.0 = **67.7** | 63.0 / 68.7 = **65.8** | -1.8 ± 2.3 |
| Unseen mini-APPs (60 × 3) | 46.7 | 84.4 / 86.7 = **85.6** | 87.2 / 89.4 = **88.3** | +2.8 ± 1.8 |
| Long-horizon Multi-APPs Task (82 × 3) | 12.6 | 65.4 / 67.5 = **66.5** | 64.2 / 75.2 = **69.7** | +3.3 ± 2.6 |
| AppWorld (585 × 1) | 49.1 | 57.1 / 58.8 = **57.9** | 56.8 / 55.9 = **56.3** | -1.6 ± 1.1 |
| **Mean of the five** | **26.8** | 64.7 / 72.7 = **68.7** | 66.4 / 71.9 = **69.1** | **+0.5 ± 0.9** |

Every Stage-2 run finished with 0 infrastructure errors and 0 context overflows. AppWorld peaks around step 40 (`56–58%`) and plateaus thereafter while internal scores keep climbing.

### External benchmarks (zero-shot, two-seed means)

| Benchmark | Base | Fixed | Mixed-Evolving |
|---|---:|---:|---:|
| BFCL, 7 categories (1350) | 85.6 | 86.3 | 85.7 |
| tau2-bench verified (278) | 68.7 | 70.9 | 70.3 |
| [PA-Bench](https://tongyi-mai.github.io/MobilePA-Bench/), weighted total (1905) | 66.9 | 66.9 | 67.5 |
| Gaia2, 5 configs (200) | 7.5 | 6.8 | 7.0 |

Each external benchmark uses its own standard evaluation settings, identical across all models in a row (BFCL: thinking on, `T=0.001`; tau2-bench: thinking off, `T=0.7`, `gpt-4.1` user; PA-Bench: thinking on, `T=1.0`, two LLM judges; Gaia2: thinking off, `T=0.7`, `gpt-4.1` judge).

### Hard-Only ablation

**Setup.** A separate 60-step run, two seeds, scored on the weight average of steps 52, 56, and 60. From step 20, Hard-Only trains on a 40-task pool refreshed every 10 steps: tasks the model has mastered (training pass rate of 75% or more) are dropped, unmastered ones stay, and the gaps are filled with newly written harder tasks and ones set aside earlier. Its control keeps 20-step rounds with the same new apps and the same number of new tasks, drawn without probing the model or reading its training failures. This control is not the Fixed column above.

| Test set (tasks × attempts) | Control (s1 / s2 = mean) | Hard-Only (s1 / s2 = mean) | Diff ± SE |
|---|---:|---:|---:|
| Unseen APPs (100 × 3) | 70.0 / 67.3 = **68.7** | 52.7 / 56.7 = **54.7** | -14.0 ± 2.8 |
| Long-horizon Multi-APPs Task (82 × 3) | 57.7 / 61.8 = **59.8** | 67.1 / 67.9 = **67.5** | +7.7 ± 3.0 |
| **Mean of the five** | 64.9 / 68.0 = **66.4** | 64.1 / 66.6 = **65.3** | **-1.1** |

---

## Stage 1: Two-model baseline (rule-based refresh)

**Setup.** 80 GRPO steps, 16 tasks × 8 rollouts/step, `LR=1e-6`, no KL term, protocol v3. Pool mix: ~120 event-driven tasks (7 of 9 families), ~80 external long-horizon tasks (LegoEnv, Automation-Pro, and the AppWorld train split; not redistributed here), and 74 function-calling samples. Every 20 steps a fixed rule adjusted task difficulty and added 8 tasks to the weakest family.

Columns show Base → Trained (seed 1 / seed 2):

| Test set (tasks × attempts) | Qwen3.8-27B | Qwen3.5-35B-A3B |
|---|---:|---:|
| Event-driven + external long-horizon (139 × 5) | 37.3 → **77.0 / 77.4** | 17.5 → **50.8 / 46.9** |
| Two held-out event-driven families (48 × 5) | 42.5 → **85.8 / 82.9** | 5.8 → **75.8 / 66.7** |
| AppWorld test, 256K rerun on overflows (288 × 1) | 53.5 → **68.2** (mean) | 38.5 → **45.5** (s1) |
| AppWorld test_challenge subset (120 × 1) | 39.2 → **51.2** (mean) | — |
| BFCL, 7 categories (1350 × 1) | 85.6 → 85.8 / 85.9 | 87.3 → 88.0 / 87.4 |
| tau2-bench / PAST-Bench (s1) | 68.7 / 75.1 → 69.1 / 76.0 | 87.1 / 65.9 → 88.1 / 66.9 |
| Earlier static multi-app tasks (36 × 5) | 83.9 → 85.6 / 81.1 | 76.1 → 67.2 / 59.4 |

Notes:
- **Static-only ablation (1 seed):** training the same recipe without event-driven tasks reaches only `50.6` (`Qwen3.8-27B`) and `20.6` (`Qwen3.5-35B-A3B`) on row 1.
- **Pool refresh gain:** on the two held-out event-driven families, rule-based refresh outperforms a fixed Stage-1 pool by **+5.8 pts** (`Qwen3.8-27B`) and **+13.5 pts** (`Qwen3.5-35B-A3B`).
- **65K window strict AppWorld count:** counting >65K episodes as failed gives `52.1 → 66.3 / 68.4` (`27B`), `38.5 → 45.1 / 42.0` (`35B`), and `35.8 → 49.2 / 49.2` (`27B` challenge).
- **`Qwen3.5-35B-A3B` static drop:** the trained model carries over proactive user-reporting into static tools that lack `send_message_to_user` (triggering extra emails). Mixing ~20% static tasks back restores it to `74.4` (1 seed).

---

## Public development set (`data/dev/live_dev.jsonl`)

Stage-1 trained `Qwen3.8-27B` (seed 1, step 80) on the 54 public dev tasks × 3 attempts (0 errors, 0 context overflows): **145 / 162 = 89.5%** (53 of 54 tasks passed at least once; 91.3% on the 7 train families, 83.3% on the 2 held-out families). The episodes in [`docs/showcase/`](showcase/index.html) come from this run.

| Family | Passed | | Family | Passed |
|---|---:|---|---|---:|
| `live_days` | 17 / 18 | | `live_rules` | 18 / 18 |
| `live_desk` | 13 / 18 | | `live_board` | 18 / 18 |
| `live_interrupt` | 15 / 18 | | `live_bills` (held-out) | 18 / 18 |
| `live_silent` | 17 / 18 | | `live_triage` (held-out) | 12 / 18 |
| `live_helper` | 17 / 18 | | | |

```bash
python -m pa_envs.cli eval --tasks data/dev/live_dev.jsonl --base-url <url>/v1 --model <served-name> \
    --k 3 --workers 12 --session-log --out runs/trained
```
