"""Final difficulty tiers for "a stretch of days" (v2): once the delivery protocol was fixed to (b), the tiers were
re-chosen from the readings of Qwen3.8-27B under protocol (b).

v1 (tiers_v1.py) was chosen under protocol (a); under (a) nearly all failures of 27B were "talking to itself next to
`wait` counts as disturbing the user", and neither the number of threads nor the number of days moved the difficulty.
With the protocol fixed to (b) the same tasks were re-run; readings (27B, dynamic version; each cell = one knob set x
several tasks x 5 runs):

    knob set                                                              source           27B dynamic, protocol (b)
    stretch of days: 3 days, rule + commitment + shift cover, noise 1/day  v1 L2            19/30 = 63%
    stretch of days: same, noise 2/day                                     v0 L1            11/30 = 37%
    stretch of days: 5 days, 6 threads, conflicts / distractors fully on   v1 L3             8/30 = 27%
    stretch of days: 4 days, 5 threads                                     v0 L2             7/30 = 23%
    stretch of days: 5 days, 8 threads (two standing rules + quotes)       v0 L3             3/30 = 10%
    busy day: reservation + cover / reservation + quotes + cover           v1 L1 / L2       19/20, 18/20
    busy day: 4 threads (adds an interruption), noise 5                    v0 L2 = v1 L3    11/20, 13/20 = 55%, 65%
    busy day: 6 threads, conflicts / distractors fully on                  v0 L3             5/20 = 25%

Selection: each tier takes the knob set closest to the midpoint of its target range (L1 50%, L2 30%, L3 12%).
"Stretch of days" L1 lies between 37% and 63%, so it takes noise 1/day and half of the near-miss distractors (a
combination that was not measured; the final readings decide). For "busy day" L3 nothing harder had been measured,
so one more standing rule is added to the 6 threads and noise goes up to 9/day (again the final readings decide).
"""
from __future__ import annotations

import copy

from . import tasks as LT

_B = LT.TIERS
V2 = {
    "live_days": {
        "L1": {**copy.deepcopy(_B["live_days"]["L1"]), "noise_per_day": 1, "traps": 0.5},
        "L2": {**copy.deepcopy(_B["live_days"]["L3"]),
               "threads": ["rule", "promise", "cover", "dinner", "quiet", "invite"], "n_rules": 1},
        "L3": copy.deepcopy(_B["live_days"]["L3"]),
    },
    "live_desk": {
        "L1": copy.deepcopy(_B["live_desk"]["L2"]),
        "L2": copy.deepcopy(_B["live_desk"]["L3"]),
        "L3": {**copy.deepcopy(_B["live_desk"]["L3"]),
               "threads": ["dinner", "quotes", "cover", "invite", "quiet", "rule", "rule"], "n_rules": 2,
               "noise_per_day": 9},
    },
}
LT.TIERS_V2.clear()
LT.TIERS_V2.update(V2)

# v3: the final v2 readings were L1 60% / L2 10% / L3 6%, so L2 was too hard (target 20%-40%). Only L2 is replaced;
# L1 / L3 keep the v2 tasks and readings:
#   stretch of days L2 = the first-version (v0) L2 (4 days, 5 threads, half of the conflicts / near-miss
#                        distractors; that set scored 7/30 = 23% under protocol (b))
#   busy day L2        = 5 threads (reservation, quotes, shift cover, interruption, quiet hours), between 4 threads
#                        (45%-65%) and 6 threads (0%-25%)
V3 = copy.deepcopy(V2)
V3["live_days"]["L2"] = copy.deepcopy(_B["live_days"]["L2"])
V3["live_desk"]["L2"] = {**copy.deepcopy(_B["live_desk"]["L2"]),
                         "threads": ["dinner", "quotes", "cover", "invite", "quiet"], "noise_per_day": 5}
LT.TIERS_V3.clear()
LT.TIERS_V3.update(V3)
