# Public development set (`live_dev.jsonl`)

54 event-driven personal-agent tasks = 9 task families x 3 difficulty tiers (L1 < L2 < L3) x 2 instances.
Regenerate byte-for-byte with `python scripts/make_dev_set.py --out data/dev/live_dev.jsonl`
(sha256 `ce77c7cd0c6fb6993021831fb44638ed0e604382133ac1d08de43b0be4e54ff7`).

| family | what the agent must handle | split in our experiments |
|---|---|---|
| `live_days` | several simulated days; standing rules and promises that fall due later | train families |
| `live_desk` | one busy day with several things going on at once | train families |
| `live_interrupt` | the user interrupts mid-task: change / cancel / add a requirement / only ask for progress | train families |
| `live_silent` | the world changes without a notification (a shared document is edited, a booking is cancelled) | train families |
| `live_helper` | a delegated helper answers the wrong question, answers half, or does not answer | train families |
| `live_rules` | daily routines the agent must wake itself up for, plus rules that pause or expire | train families |
| `live_board` | several parallel errands; report once when all are done, not one by one | train families |
| `live_bills` | pay bills under standing instructions (declined card, duplicate invoice, payee not on the list), chase partial refunds | held out as a whole family |
| `live_triage` | focus time: forward only two kinds of messages within 15 minutes, batch the rest into one summary | held out as a whole family |

Each line is one task (JSON). Main fields: `instruction` (first user message), `system_prompt`, `world` (initial
contacts, e-mails, calendar, messages, files), `live` (simulated clock, scheduled events, tools, reference policy,
checks, counter-examples), `meta` (family, tier, split hint, and `gold_n_actions`: the number of tool calls of the
reference policy, from which protocol v3 computes the turn budget). The full format is in `SPEC.md`, section 2.

Every task passed the self-check before it was written: the reference policy scores 1; doing nothing, doing one
extra unrequested action, and each of the task's counter-examples (8-29 per task) score 0. Run it yourself with
`python -m pa_envs.cli selfcheck --tasks data/dev/live_dev.jsonl`.

All people, companies, e-mail addresses and phone numbers are synthetic.
