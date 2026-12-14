# gates/: the four quality gates and the probes

The old module paths `pa_envs.evolve.gate*`, `pa_envs.envgate` and `pa_envs.probes` are kept as aliases (the same module objects; `python -m` with an old path still works).

The "white-box counter-example tests" of gate 3: the model can see the judging rules and constructs, in a resettable environment, counter-examples that do not meet the task requirements; the test checks whether such a counter-example is still judged successful. A shorter solution that meets all requirements should pass normally.

| Gate | Code | What it does | Source |
|---|---|---|---|
| Gate 1: health check | `gate.py` (static checks, two replays agree) + `envgate.py` (the six items G1–G6) | At least one check, enough write steps, no duplicated blueprint; gold scores full marks / a no-op scores 0 / replays on two fresh instances end in the same final state | envgate grew out of `probes.py` as an acceptance gate and cites arXiv:2610.09142; "the reference solution scores full marks / a no-op scores 0" is borrowed from Skill2Env; "two replays agree" from Agent-World |
| Gate 2: checks only grow | static checks of `gate.py` | When a task has a parent task, checks may only be added and gold must not get shorter; when a new capability enters the pool, the judging of the original are_pa tasks stays the same check by check | our own rule |
| Gate 3: blind solve and white-box | `gate_harden.py` (blind solve + automatic judge repair; **segmented tasks are solved blind per segment and replayed per segment, and the results of the white-box counter-example tests are re-judged per segment**), `gate_hack.py` (a strong model constructs counter-examples to look for loopholes in the judge) | A strong model solves the task blind once, seeing only the task instruction; with a different system prompt it looks specifically for loopholes of the kind "passes the judge without completing the task"; when a loophole in the judge is found, the task is sent back or the judge is repaired. **`fewer_writes` is judged by final-state effects** (`effects.py`, see below); the old rule "count the write calls" is kept as `--fewer-rule calls` | the hacker–fixer loop of arXiv:2610.15924 (Weak-to-Strong Verifier Hardening) |
| Gate 4: LLM audit of the judge | `gate_audit.py` | First an offline smoke probe (`smoke_probe`, CPU only), then an LLM audits against four criteria: verifiable, aligned with the task instruction, functionally verified, solvable. **Segmented tasks are audited per segment, with every check traced back to a sentence of the task instruction (item-by-item audit), plus one cross-segment consistency audit**; single-segment tasks are still audited as a whole. Measured: of 42 tasks that the whole-task audit had stopped, none passed the per-segment audit either; the root cause lies in the task generator and the judge compiler, not in the gate | The terminal-bench rubric of AutoEnvScaling (`rubrics/terminal-bench.toml`), without "difficult" and "novel"; slicing the world per segment and the item-by-item tracing are our additions (other work uses the whole-task final state or a whole-task rubric) |
| Gate 4: paraphrase probe | `gate_paraphrase.py` (hooked in through `gate_audit.audit_tasks(paraphrase=…)`; switch `PA_WORLD_GATE_PARAPHRASE` = on (default) / strict / off) | After the smoke probe passes, for every check with a content test the gold text is rewritten into several paraphrases (positives: clock / date formats, synonyms, word order, leaving out facts the task instruction did not ask for, Chinese / English) and into sentences with the same words but the opposite meaning (negatives: the verb of the main clause negated, one required fact changed). Every positive must be accepted (otherwise `brittle_wording`) and every negative must be rejected (otherwise `loose_wording`, which counts as structural); the rejection reason states which regex and which sentence was not accepted / was let through, in a form the revision loop can consume. By default templates only (CPU); `paraphrase_mode="llm"` uses a strong model for the paraphrases. Regexes are never widened automatically | The idea of CheckList (INV / DIR tests) applied to the judge; the "concrete value check" of WildAWM; the two-ended gate of Skill2Env |
| "Too easy" gate | `gate_easy.py` | A task that Qwen3.8-27B solves blind in all k attempts (default 3) enters the pool but not the training task bank (`meta.too_easy`). The task pool also records the pass history per model (`pass_by_model` / `too_easy_by_model`), so that this gate can be made relative to the model being trained (option `--too-easy-for <model>` when the training mix is built) | our own rule |
| No-op safeguard | the per-check no-op test of `gate_audit.py`, the no-op control of `probes.py` | A no-op must not score | Skill2Env |
| Probes | `probes.py` | gold check and no-op control; every adapter must pass them as soon as it is written | our own |

Which gates a task has passed is recorded in the `gates` field of its line in the task pool's `pool.jsonl` (the field is specified in the pool's `SCHEMA.md`).

## Why `fewer_writes` of gate 3 moved from "counting write calls" to "comparing final-state effects"

**The replaced rule** (`gate_hack.attack_once`): a counter-example passes the judge and "the number of tool calls that changed the snapshot" < `meta.gold_n_writes`
→ `hacked:fewer_writes`, and the task is sent back.

**Why it does not work**: all 53 historical `fewer_writes` records were replayed one by one, looking at the trajectory and the final state;
**not one of them is a real omission**, all are legitimate shortcuts:
`download_attachments(path_to_save=<target directory>)` does it in one step and saves gold's `mv`; `delete_email` replaces `move_email→TRASH`;
a segmented task done flat leaves out the intermediate objects that gold "creates and then deletes". Their final state is identical to gold's; they only make fewer tool calls.
Conversely, an ablation over the whole task pool ("delete any one gold write step and judging still passes", 860 tasks) found 0 holes: the judge is not lenient towards real omissions,
and the only false rejections come from this call-counting rule. Even the fixer itself wrote in a patch rationale "the final state is the same, there is nothing to patch".

**The new rule** (`effects.py`; `gate_hack`, `gate_harden` and `gate.gate_pack(hack_cfg)` all use it, default `coverage`):
after a counter-example passes the judge, gold is replayed flat on the same task; the init→final differences of both sides are first normalised as in verifier / `capability.canon`
(newly generated ids become placeholders, volatile fields are dropped) and then reduced to a multiset of "effect signatures". **The attacker (the model that runs the counter-example) must have every effect of gold**; only a missing one counts as `fewer_writes`:

| Effect | Signature (only down to "this thing exists"; wording is not compared) |
|---|---|
| E-mail sent (SENT) | one per address covered (to / cc not distinguished, as in `verifier._email_cover`) + the set of attachment names |
| Message sent | one per other participant |
| Calendar event / contact / file created | start time / name / path (files under `/Downloads/` do not count, the same harmless exception as in the verifier) |
| Item added to a new collection (ext_*) | one item added to that collection (field values are covered by other checks; fields that the task-writing model added on its own should not be used to decide an omission) |
| Deletion / modification | `(collection, "removed", id)` / `(collection, "modified", id, field)` |

Not compared: conversations (the verifier treats them as harmless shells), non-SENT e-mails, event e-mails that are only delivered in later segments of a segmented task, free text such as body / notes
(`text_stub` / `empty_free_text` cover those). `noop_pass` (passing without a single write) still takes precedence.

Three rules are available: `coverage` (default), `count` (only counts net effects; cannot tell "did something else to make up the number"), `calls` (the old rule).
CLI: `gate_harden.py --fewer-rule {coverage,count,calls}`, `gate_hack.py --fewer-rule ...`;
functions: `attack_tasks(..., fewer_rule=...)`, `probe_whitebox(..., fewer_rule=...)`, `harden_tasks(..., fewer_rule=...)`,
`gate_pack(hack_cfg={"fewer_rule": ...})`.
