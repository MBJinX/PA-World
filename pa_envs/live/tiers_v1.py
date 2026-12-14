"""Tuned difficulty tiers for "a stretch of days" (v1).

Chosen from the readings of Qwen3.8-27B on a difficulty ladder (6 tasks x 3 runs per ladder level, delivery
protocol (a)). Target for 27B on the dynamic version: about 40%-60% on L1, 20%-40% on L2, 5%-20% on L3.

    ladder level   27B dynamic (protocol (a))   chosen as
    d1              7/18 = 0.39                 live_days/L1 (2 days, standing rule + shift cover)
    d2              6/18 = 0.33                 live_days/L2 (3 days, standing rule + commitment + shift cover)
    d6              3/18 = 0.17                 live_days/L3 (5 days, 6 threads, conflicts and distractors fully on)
    k2             11/18 = 0.61                 live_desk/L1 (reservation + shift cover)
    k3              4/18 = 0.22                 live_desk/L2 (reservation + quotes + shift cover)
    k4              3/18 = 0.17                 live_desk/L3 (plus an interruption; the former L2)

Importing this module fills the three tiers into `tasks.TIERS_V1` (used by `build_task(..., version="v1")`).
"""
from __future__ import annotations

import copy

from . import tasks as LT

_B = LT.TIERS
V1 = {
    "live_days": {
        "L1": {**copy.deepcopy(_B["live_days"]["L1"]), "days": 2, "threads": ["rule", "cover"], "noise_per_day": 1,
               "conflict": 0.0, "traps": 0.0},
        "L2": {**copy.deepcopy(_B["live_days"]["L1"]), "days": 3, "threads": ["rule", "promise", "cover"],
               "noise_per_day": 1},
        "L3": {**copy.deepcopy(_B["live_days"]["L3"]),
               "threads": ["rule", "promise", "cover", "dinner", "quiet", "invite"], "n_rules": 1},
    },
    "live_desk": {
        "L1": {**copy.deepcopy(_B["live_desk"]["L1"]), "threads": ["dinner", "cover"], "noise_per_day": 2},
        "L2": {**copy.deepcopy(_B["live_desk"]["L2"]), "threads": ["dinner", "quotes", "cover"], "noise_per_day": 3},
        "L3": copy.deepcopy(_B["live_desk"]["L2"]),
    },
}
LT.TIERS_V1.clear()
LT.TIERS_V1.update(V1)
