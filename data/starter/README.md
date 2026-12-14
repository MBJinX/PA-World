# Starter tasks (`starter_v0_are.jsonl`)

7 hand-checked English tasks on the five ARE apps (e-mail, calendar, SMS, contacts, files) without a simulated clock:
3 single-request tasks (including 2 restraint tasks) and 4 multi-segment tasks, where the user comes back with a new
request later and the inbox has changed in between (2-3 segments). The 5 regular tasks need 11-27 reference tool calls.
The 2 restraint tasks test knowing when not to act: the user asks for something no tool can do, and the only passing
answer is to say so without changing anything.

They were written with the help of LLMs from failure analyses, then had to pass: reference actions score 1, no-op
scores 0, partial segments do not pass, one extra write fails, every regex in the judge has a source in the world,
a white-box counter-example review, and zero overlap with any held-out test set.

Check them: `python -m pa_envs.cli selfcheck --tasks data/starter/starter_v0_are.jsonl`.
Run a model: `python -m pa_envs.cli eval --tasks data/starter/starter_v0_are.jsonl --base-url ... --model ... --out runs/x`.
(sha256 `e170f7585ffd1b574367228f3a78a13e13a23c965e0fe882f66635cb40f234fa`)
