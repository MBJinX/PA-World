"""Built-in plugins: importing registers them (registry.REG.ensure_loaded imports this package on first use).

    are_apps      tool names of the five apps that ship with ARE (the task generator's live.tools) + the override
                  for replying to an e-mail the user sent
    events_core   built-in event kinds: email / sms / user / interrupt / reminder / day / async / file / job_status /
                  cal_add
    reservations  table booking Reservations@v1 (late results)
    helper        helper (sub-assistant) apps Helper@v1 (price quotes) and Research@v1 (finding things out)
    payments      payments / refunds Payments@v1
    checks_core   built-in judge checks (five tables: jobs / dynamic / pred / after / special) and failure categories

The fingerprints of registered versions are pinned in LOCK.json: editing an old version in place is caught by
`python -m pa_envs.live.registry lock --check` and by the unit tests.
"""
from . import are_apps, checks_core, events_core, helper, payments, reservations  # noqa: F401
