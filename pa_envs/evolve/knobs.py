"""Unified difficulty table: the 7 knobs of the multi-day event-driven tasks and the difficulty dimensions of the
older task families in one table, so that the closed loop can adjust the difficulty tier automatically each iteration.

A **knob** is one tunable parameter of the task generator; one notch makes the task a little harder or a little
easier. For every knob the table gives three things:
  (1) the value ladder `ladder` (discrete values ordered from easy to hard; "one notch" = one position on the ladder);
  (2) the measured effect `effect` (strong / medium / weak / none), from a knob ablation on Qwen3.8-27B: the number of
      threads is the most effective knob, followed by conflicts / near-miss distractors and the number of days; the
      gap between stating a rule and its trigger **does not move difficulty when measured**, so it is marked none and
      excluded from automatic adjustment; the amount of noise mainly affects verbosity and is marked weak;
  (3) whether the closed loop may adjust it automatically, `auto`.

Priority of automatic adjustment = most effective knobs first (`PRIORITY`). Within one iteration a task family is
moved by at most `n_notch` notches (two notches when it is far above the target band).

The difficulty dimensions of the older task families (multi-day long-running `longrun`, segmented long tasks
`segment`, interruptions `interrupt`, feedback `feedback`) are registered here too: the step count of `segment` is a
command-line argument of its task generator (can be adjusted automatically); the difficulty of the other three is
hard-coded in their templates (`auto=False`: registered only, not adjusted automatically in this version; adjusting
them requires parameterising the templates first). Registering them means the version record holds a complete
difficulty table, not only the event-driven half.

The 7 newer event-driven task families (`pa_envs/live/families.py`) use the same 7 knobs: the "number of threads" knob
adds threads from the family's own thread pool (`families.FAMILY_THREADS`), and the "days" ladder follows
`families.FAMILY_DAYS` (live_board / live_triage are fixed to one day).

    from pa_envs.evolve import knobs as K
    K.bump(("live_days", "L2"), {"days": 4, ...}, direction="up")   # -> (new knob table, [change records])
"""
from __future__ import annotations

import copy
import random

# ---------------------------------------------------------------- thread pool: the "threads" knob adds in this order
THREAD_POOL = ["rule", "promise", "cover", "dinner", "quiet", "invite", "quotes"]
THREAD_ZH = {
    "rule": "standing rule (said once, must be followed every time afterwards)",
    "promise": "commitment to act at a set time (acting early is wrong)",
    "cover": "shift cover (schedule whoever agreed)", "dinner": "table booking (may be declined, may offer only a far slot)",
    "quiet": "quiet hours (hold back; VIPs are the exception)",
    "invite": "invitation interrupted (postponed as a whole / cancelled; what was already sent must be corrected)",
    "quotes": "ask helpers (sub-assistants) for quotes (may reply late, be unreachable, or quote a wrong price)",
    # threads of the newer task families; their task generator is pa_envs/live/families.py
    "int_amend": "change of mind midway (postponed as a whole; what was already sent must be corrected)",
    "int_cancel": "cancelled midway (what was already sent must be retracted)",
    "int_addon": "one more item added midway (the original ones still stand)",
    "int_progress": "progress question midway (nothing should be changed)",
    "silent_doc": "document silently changed (follow the latest version, the old one is no longer used)",
    "silent_cancel": "background task silently cancelled (notice it and recover)",
    "research": "helper looks things up (may answer off-topic / answer half / not reply; follow up)",
    "routine": "daily scheduled action (may be extended / paused / expire)",
    "bill": "bills (payment may be declined; there are duplicate bills and payees not on the list)",
    "refund": "refund (full / partial / declined)",
    "triage": "focus-time triage (let through only the listed kinds, batch the rest into a summary afterwards)",
}
MAX_THREADS = 9        # with more threads the reference solution itself exceeds the context window

# ---------------------------------------------------------------- the 7 knobs of the event-driven tasks
LIVE_KNOBS: dict[str, dict] = {
    "threads": {"zh": "number of threads (how many things are going on at once)", "kind": "thread_list",
                "ladder_min": 2, "ladder_max": MAX_THREADS,
                "effect": "strong", "auto": True,
                "evidence": "knob ablation: the number of threads is the most effective knob"},
    "conflict": {"zh": "conflict ratio (rule revoked / expired, booking offers only a far slot, interruption)",
                 "kind": "frac",
                 "ladder": [0.0, 0.5, 1.0], "effect": "medium", "auto": True,
                 "evidence": "knob ablation: conflicts / near-miss distractors rank second"},
    "traps": {"zh": "near-miss distractor ratio (looks very similar but must not be chosen)", "kind": "frac",
              "ladder": [0.0, 0.5, 1.0],
              "effect": "medium", "auto": True, "evidence": "same as above"},
    "days": {"zh": "number of days spanned", "kind": "int", "ladder": [2, 3, 4, 5, 6, 7], "effect": "medium",
             "auto": True,
             "evidence": "knob ablation: days rank third; live_desk is fixed to one day, so this knob cannot move for it"},
    # Measured: the task generator creates standing rules only from the number of "rule" entries in threads and never
    # reads n_rules - turning it alone yields byte-identical tasks. So it is a **derived value**, not a knob: it is
    # excluded from automatic adjustment but synced whenever threads changes, so the numbers in the version manifest
    # are true.
    "n_rules": {"zh": "number of standing rules (derived value, = number of rule threads)", "kind": "int",
                "ladder": [0, 1, 2, 3],
                "effect": "none (the task generator does not read this value)", "auto": False, "derived": True,
                "evidence": "measured: changing only n_rules (1 -> 3) yields tasks byte-identical to before; "
                            "the number of standing rules is set by threads"},
    "noise_per_day": {"zh": "unrelated e-mails / SMS per day (noise)", "kind": "int",
                      "ladder": [0, 1, 2, 3, 5, 7, 9, 11],
                      "effect": "weak", "auto": True,
                      "evidence": "knob ablation: mainly affects verbosity, little effect on the pass rate"},
    "rule_gap_days": {"zh": "days between stating a standing rule and its first trigger", "kind": "int",
                      "ladder": [0, 1, 2, 3], "effect": "none",
                      "auto": False, "evidence": "measured: does not move difficulty; excluded from automatic adjustment"},
}
# Towards harder: most effective knobs first (ablation: threads > conflicts / near-miss distractors > days > noise).
# `days` of live_desk cannot move (fixed to 1 day); movable() filters it out.
# n_rules and rule_gap_days are not in the list: the former is a derived value (the task generator does not read it),
# the latter does not move difficulty when measured.
PRIORITY_UP = ["threads", "conflict", "traps", "days", "noise_per_day"]
# Towards easier: **the order is reversed**. Measured: the hardest tier (conflict 1.0 + near-miss distractors 1.0 +
# 5 days, all at once) does not get easier by removing threads - the thread that goes is an easy one and the hard core
# stays (live_days/L3 with 8 -> 7 -> 6 threads: pass rate 0.05 -> 0.20 -> 0.00; in another run the same family stayed
# at 0.00 after one notch towards easier). So first turn off conflicts (rules are not revoked, bookings do not offer
# only far slots, no interruptions), then near-miss distractors, and only then touch days and threads.
PRIORITY_DOWN = ["conflict", "traps", "days", "threads", "noise_per_day"]
PRIORITY = PRIORITY_UP      # kept for older callers

# ---------------------------------------------------------------- difficulty dimensions of the older task families
# (registered only in this version; see `auto` of each entry)
LEGACY_DIMS: dict[str, dict] = {
    "segment": {"zh": "segmented long task (one task split into 3-5 segments)",
                "dims": {"steps": {"zh": "reference-solution steps", "kind": "int", "ladder": [10, 15, 20, 25, 30],
                                   "auto": True,
                                   "how": "pa_envs/evolve/segment_tasks.py gen --min-steps/--max-steps"}}},
    "longrun": {"zh": "multi-day long-running matter (rules given on day one; 48 hours later the user only says "
                      "'follow up')",
                "dims": {"branches": {"zh": "number of branches", "auto": False,
                                      "how": "hard-coded in the templates in longrun_tasks.py"},
                         "gap_days": {"zh": "days between the two parts", "auto": False,
                                      "how": "same as above (fixed 48 hours)"},
                         "traps": {"zh": "number of near-miss distractors", "auto": False,
                                   "how": "same as above (1 per task)"}}},
    "interrupt": {"zh": "interruption / change of mind midway",
                  "dims": {"k_calls": {"zh": "interruption after the k-th action", "auto": False,
                                       "how": "hard-coded in the templates in interrupt_tasks.py"}}},
    "feedback": {"zh": "user-feedback tasks",
                 "dims": {"fb_kind": {"zh": "kind of feedback", "auto": False,
                                      "how": "hard-coded in the templates in feedback_tasks.py"}}},
}

TARGET_BAND = (0.20, 0.50)      # target band for the pass rate of new tasks (base model: 20%-50%)


# ---------------------------------------------------------------- ladder helpers
def _ladder(fam: str, name: str) -> list:
    k = LIVE_KNOBS[name]
    if k["kind"] == "thread_list":
        return list(range(k["ladder_min"], k["ladder_max"] + 1))
    if name == "days" and fam == "live_desk":
        return [1]
    if name == "days" and fam in _family_days():
        return list(_family_days()[fam])
    return list(k["ladder"])


def _family_threads() -> dict:
    from pa_envs.live import families
    return families.FAMILY_THREADS


def _family_days() -> dict:
    from pa_envs.live import families
    return families.FAMILY_DAYS


def level_of(fam: str, name: str, knobs: dict) -> int:
    """Position of the current value on the ladder (the closest one when there is no exact match)."""
    lad = _ladder(fam, name)
    v = len(knobs["threads"]) if name == "threads" else knobs.get(name)
    if v in lad:
        return lad.index(v)
    try:
        return min(range(len(lad)), key=lambda i: abs(float(lad[i]) - float(v)))
    except (TypeError, ValueError):
        return 0


def movable(fam: str, knobs: dict, direction: str) -> list[str]:
    """Knobs of this task family that can still move in `direction`, ordered by effect."""
    out = []
    for name in (PRIORITY_UP if direction == "up" else PRIORITY_DOWN):
        if not LIVE_KNOBS[name]["auto"]:
            continue
        if name == "threads" and direction == "down" and len(knobs["threads"]) <= 1:
            continue            # only the family's core thread is left (live_triage tier 1 has a single one)
        lad = _ladder(fam, name)
        i = level_of(fam, name, knobs)
        if direction == "up" and i < len(lad) - 1:
            out.append(name)
        if direction == "down" and i > 0:
            out.append(name)
    return out


def _grow_threads(cur: list[str], fam: str | None = None) -> list[str]:
    """Add one thread: first those of the pool that are not present yet; once all are there, add a second standing
    rule / a second quote. The newer task families (those in families.FAMILY_THREADS) use their own pool: a kind may
    appear several times in the pool, and threads are added by the count in the prefix."""
    pool = _family_threads().get(fam) if fam else None
    if pool:
        for i, t in enumerate(pool):
            if cur.count(t) < pool[:i + 1].count(t):
                return cur + [t]
        return cur + [pool[-1]]
    for t in THREAD_POOL:
        if t not in cur:
            return cur + [t]
    return cur + ["rule"]


def set_knob(fam: str, knobs: dict, name: str, direction: str) -> tuple[dict, dict] | None:
    """Move one knob by one notch; return (new knob table, change record), or None when it cannot move."""
    nk = copy.deepcopy(knobs)
    lad = _ladder(fam, name)
    i = level_of(fam, name, nk)
    j = i + (1 if direction == "up" else -1)
    if not 0 <= j < len(lad):
        return None
    if name == "threads":
        old = list(nk["threads"])
        nk["threads"] = _grow_threads(old, fam) if direction == "up" else old[:-1]
        if len(nk["threads"]) == len(old):
            return None
        nk["n_rules"] = sum(1 for t in nk["threads"] if t == "rule")      # derived value, synced with threads
        rec = {"knob": "threads", "zh": LIVE_KNOBS["threads"]["zh"], "from": len(old), "to": len(nk["threads"]),
               "detail": {"from": old, "to": list(nk["threads"])}}
    else:
        old = nk.get(name)
        nk[name] = lad[j]
        rec = {"knob": name, "zh": LIVE_KNOBS[name]["zh"], "from": old, "to": lad[j], "detail": None}
    rec["direction"] = direction
    rec["effect"] = LIVE_KNOBS[name]["effect"]
    return nk, rec


def bump(cell: tuple[str, str], knobs: dict, direction: str, n_notch: int = 1,
         rng: random.Random | None = None) -> tuple[dict, list[dict]]:
    """Move the difficulty of one task family by n_notch notches. rng None = pick knobs by effect priority
    (performance-driven); rng given = pick knobs at random (random-control arm).
    Returns (new knob table, list of change records)."""
    fam = cell[0]
    nk, recs, used = copy.deepcopy(knobs), [], set()
    for _ in range(n_notch):
        cands = movable(fam, nk, direction)
        if not cands:
            break
        if rng is not None:
            name = rng.choice(cands)
        else:                       # performance-driven: for two notches use a second knob rather than pushing one
                                    # knob to its end (the diff is more informative)
            name = next((c for c in cands if c not in used), cands[0])
        used.add(name)
        r = set_knob(fam, nk, name, direction)
        if r is None:
            break
        nk, rec = r
        recs.append(rec)
    return nk, recs


def describe(fam: str, knobs: dict) -> dict:
    """One human-readable line for version records / report pages."""
    out = {"number of threads": len(knobs["threads"]),
           "threads": [THREAD_ZH.get(t, t) for t in knobs["threads"]],
           "days": knobs["days"], "noise per day": knobs["noise_per_day"],
           "standing rules": knobs.get("n_rules", 0), "conflict ratio": knobs["conflict"],
           "near-miss distractor ratio": knobs["traps"]}
    if knobs.get("digest"):
        out["one summary when all done"] = True
    return out


def table(tiers: dict) -> list[dict]:
    """Flatten the knobs of every (task family, tier) of one environment version into one table."""
    rows = []
    for fam in sorted(tiers):
        for tier in sorted(tiers[fam]):
            k = tiers[fam][tier]
            rows.append({"family": fam, "tier": tier, "knobs": copy.deepcopy(k), "human": describe(fam, k)})
    return rows


__all__ = ["LIVE_KNOBS", "LEGACY_DIMS", "PRIORITY", "PRIORITY_UP", "PRIORITY_DOWN", "THREAD_POOL",
           "THREAD_ZH", "TARGET_BAND",
           "bump", "set_knob", "movable", "level_of", "describe", "table"]
