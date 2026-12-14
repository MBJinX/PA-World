# judges/: judging

The old module paths `pa_envs.evolve.{judge_ext,order_free}` are kept as aliases.

| Code | What it does |
|---|---|
| the `expect` judge of `scenarios/are_pa/` | State-diff rules: `added` / `modified` / `removed`, `exact_count`, `no_collateral` (doing more than asked also loses the point) |
| `judge_ext.py` | Judge extensions: checks for new apps and new collections (`xchecks`); an extension enters the pool only after passing the gate of `op_extend_judge` (`<pool root>/judges/*.json`) |
| `order_free.py` | Key intermediate states must be correct; an order that the task does not require is not enforced |
