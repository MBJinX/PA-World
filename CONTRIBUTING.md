# Contributing

Contributions of apps, task families, checks, agent integrations and fixes are welcome.

1. Read `SPEC.md`. It is the contract a contribution has to meet; section 11 has the checklists.
2. Start from green and end on green (the three commands under "Green" in `AGENTS.md`).
3. A new app starts with `python -m pa_envs.cli new-app <Name>`; keep its generator exiting 0 as you edit.
4. Leave registered app versions, registered check types and `pa_envs/protocol_v3.env` as they are; add a new
   version, a new type name or a new protocol file next to them.
5. New tasks come with their generator (seeded and versioned) and pass `python -m pa_envs.cli selfcheck`.
6. In the pull request, paste the summary lines of `selfcheck`, `pytest` and the lock check, and for anything
   that reports a score, the numbers in the form `SPEC.md` section 10 asks for.

Coding agents work from `AGENTS.md`.
