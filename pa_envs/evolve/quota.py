"""Dimension quotas and the step-count mix. Pure functions, standard library only; shared by the task-generation
scripts and prepare_data.

The seven dimensions (same keys as dims7 in the task pool's SCHEMA.md) and their "non-trivial" thresholds are in
NONTRIVIAL: coverage = the share of tasks that are non-trivial in that dimension.
The four step buckets are in BUCKETS; the target mix of each round is given by target_mix.

Interface for the task-generation side:
    q = next_quota(prev, round_id, n_new=40)        # prev = coverage_and_supply(dims7 list of the previous round's
                                                     # training pool)
    st = new_state(q)
    for task in candidates:
        ok, why = admit(dims7_of_task(task), st)    # accepted: record(st, dims); rejected: why gives the reason
    quota_report(st)                                 # how far the quota of this round is met

too_easy interface: fn(dims, task) -> bool in admit(..., too_easy=fn); nothing is connected to it yet, it is only a
hook.

Generation side: the quota fixes, before generation, how many tasks to generate per bucket; after the gates the pass
rate of each bucket is recorded:
    plan = plan_generation(q, gate_rates(funnel of earlier rounds), operators={bucket: generation mode})
                                                     # plan["gen"]: number of tasks to generate per bucket
    gs = new_gen_state(plan); record_generated(gs, dims); record_gate(gs, dims, passed, stage)
    gate_rate_report(gs)                             # per bucket N generated / M passed, combined pass rate of long tasks
Bucketing always goes through bucket_of(dims): eff_steps (effective steps) is used when present, otherwise steps.
"""
from __future__ import annotations

import math
import re

DIMS = ("steps", "n_segments", "sim_span_s", "async_events", "n_apps", "persistent_state", "interrupt")
NONTRIVIAL = {"steps": 9, "n_segments": 2, "sim_span_s": 3600, "async_events": 1, "n_apps": 3,
              "persistent_state": 1, "interrupt": 1}
# Which task-generation operator can raise which dimension (a dimension without an operator is not a candidate for
# "must rise")
OPERATORS = {"steps": "segment_tasks (segments joined into one long task)", "n_segments": "timeline (several sessions)", "sim_span_s": "timeline (advance_s)",
             "async_events": "event injection", "n_apps": "add an app (op_add_capability)"}

# Generation mode of each bucket (the timeline task generator uses the same table; single58 of the 5_8 bucket: two
# related things of the same week are handled together, and the length is checked by effective steps). With
# plan_generation(..., operators=GEN_MODES) all four buckets have a generation mode.
GEN_MODES = {"le4": "workaround", "5_8": "single58", "9_14": "single", "ge15": "segmented"}

BUCKETS = (("le4", 1, 4), ("5_8", 5, 8), ("9_14", 9, 14), ("ge15", 15, 10 ** 9))
BUCKET_NAMES = tuple(b[0] for b in BUCKETS)
LONG = ("9_14", "ge15")
BASE_MIX = {"le4": 0.15, "5_8": 0.25, "9_14": 0.30, "ge15": 0.30}
LONG_FRAC_MIN = 0.60


def bucket(steps) -> str:
    n = int(steps or 0)
    for name, lo, hi in BUCKETS:
        if n <= hi:
            return name
    return BUCKETS[-1][0]


def target_mix(round_id: int, base: dict | None = None, shift: float = 0.05, floor: float = 0.0) -> dict:
    """Mix of the four buckets in round round_id (counted from 1): round 1 = base; in every later round each of the
    two right buckets gets +shift and shift is taken from each of the two left buckets (down to floor; what cannot be
    taken from one is taken from the other)."""
    m = dict(base or BASE_MIX)
    for _ in range(max(0, int(round_id) - 1)):
        need = 2 * shift
        for b in LONG:
            m[b] += shift
        for b in ("le4", "5_8", "le4", "5_8"):
            take = min(shift, max(0.0, m[b] - floor), need)
            m[b] -= take
            need -= take
        if need > 1e-9:
            for b in LONG:
                m[b] -= need / 2
    return {k: round(v, 6) for k, v in m.items()}


def parse_mix(s: str) -> dict:
    """'15,25,30,30' or '0.15,0.25,0.3,0.3' → {bucket: share}, normalised."""
    xs = [float(x) for x in str(s).split(",") if x.strip()]
    if len(xs) != 4 or any(x < 0 for x in xs) or sum(xs) <= 0:
        raise ValueError(f"the mix needs four non-negative numbers: {s!r}")
    t = sum(xs)
    return dict(zip(BUCKET_NAMES, (x / t for x in xs)))


def shift_mix(base: dict, round_id: int, shift: float = 0.05) -> dict:
    return target_mix(round_id, base, shift)


# ---------------- the seven dimensions ----------------
def dims7_of_task(t: dict, env=None) -> dict:
    """Computes the seven dimensions from an are_pa task body (the same definition as dims7 in the task pool). With
    env, eff_steps (effective steps) is added from a replay of gold."""
    m = t.get("meta") or {}
    gold = t.get("gold_actions") or []
    segs = t.get("segments")
    apps = {a["name"].split("__")[0] for a in gold if "__" in a.get("name", "")}
    return {"steps": m.get("gold_n_actions", len(gold)), "writes": m.get("gold_n_writes"), "n_apps": len(apps),
            "n_segments": len(segs) if segs else 1,
            "sim_span_s": sum(int(s.get("advance_s") or 0) for s in segs) if segs else 0,
            "async_events": sum(len(s.get("events") or []) for s in segs) if segs else 0,
            "persistent_state": 0, "interrupt": 1 if m.get("interrupt") else 0,
            **(_eff(t, env) if env is not None else {})}


def _eff(t: dict, env) -> dict:
    from . import eff_steps as ES
    outs = ES.replay_outputs(env, t)
    r = ES.analyze(t.get("gold_actions") or [], t.get("instruction") or "", (t.get("meta") or {}).get("write_tools"), outs)
    return {"eff_steps": r["eff_steps"], "eff_steps_src": "replay" if r["outputs"] else "static"}


def nontrivial(dims: dict, dim: str) -> bool:
    v = dims.get(dim)
    if v is None:
        return False
    return float(v) >= NONTRIVIAL[dim]


def coverage(dims_list: list[dict]) -> dict:
    n = len(dims_list)
    return {d: (sum(nontrivial(x, d) for x in dims_list) / n if n else 0.0) for d in DIMS}


def supply(dims_list: list[dict]) -> dict:
    out = {b: 0 for b in BUCKET_NAMES}
    for x in dims_list:
        out[bucket_of(x)] += 1
    return out


def coverage_and_supply(dims_list: list[dict]) -> dict:
    return {"n": len(dims_list), "coverage": coverage(dims_list), "supply": supply(dims_list)}


# ---------------- mix and gaps ----------------
def max_mixable(sup: dict, mix: dict) -> int:
    """How many tasks can be drawn at most from the present supply when sampling without replacement at the given mix
    (limited by the tightest bucket)."""
    lim = [sup.get(b, 0) / p for b, p in mix.items() if p > 0]
    return int(math.floor(min(lim) + 1e-9)) if lim else 0


def quota_counts(mix: dict, n: int) -> dict:
    """Distributes n tasks over the four buckets by the mix (largest-remainder method; the sum is exactly n)."""
    raw = {b: mix.get(b, 0) * n for b in BUCKET_NAMES}
    out = {b: int(math.floor(v)) for b, v in raw.items()}
    rest = n - sum(out.values())
    for b in sorted(BUCKET_NAMES, key=lambda b: raw[b] - out[b], reverse=True)[:rest]:
        out[b] += 1
    return out


def gaps(sup: dict, mix: dict, n: int) -> dict:
    """How many tasks each bucket still lacks to make up n tasks (≤0 is recorded as 0)."""
    q = quota_counts(mix, n)
    return {b: max(0, q[b] - sup.get(b, 0)) for b in BUCKET_NAMES}


def long_needed_to_fill_short(sup: dict, mix: dict) -> dict:
    """How many new tasks the two long buckets still need so that the whole supply of the two short buckets (≤8
    steps) is used: N = min(short-bucket supply / short-bucket share)."""
    short = [sup.get(b, 0) / mix[b] for b in ("le4", "5_8") if mix.get(b, 0) > 0]
    n = int(math.floor(min(short))) if short else 0
    return {"n_total": n, "gaps": gaps(sup, mix, n)}


# ---------------- quota of each round ----------------
def next_quota(prev: dict, round_id: int, n_new: int = 40, n_raise: int = 1, raise_by: float = 0.02,
               long_frac_min: float = LONG_FRAC_MIN, base_mix: dict | None = None, shift: float = 0.05,
               operators: dict | None = None) -> dict:
    """prev = coverage_and_supply(training pool of the previous round). Returns the generation quota of this round:
    bucket_min   minimum number of tasks per bucket (first ≥long_frac_min of the new tasks at 9 steps or more; then,
                 by the target mix of this round, the long bucket with the largest gap is filled)
    short_max    maximum number of tasks with ≤8 steps that are accepted
    dim_min      dimensions that must rise: how many of the new tasks of this round must be non-trivial in the
                 dimension for its coverage to rise by raise_by
    """
    ops = OPERATORS if operators is None else operators
    mix = target_mix(round_id, base_mix, shift)
    n_old, cov, sup = prev.get("n", 0), prev.get("coverage", {}), prev.get("supply", {})
    n_long = int(math.ceil(long_frac_min * n_new - 1e-9))
    after = n_old + n_new
    want = quota_counts(mix, after)
    lack = {b: max(0, want[b] - sup.get(b, 0)) for b in LONG}
    tot = sum(lack.values())
    if tot:
        share = {b: lack[b] / tot for b in LONG}
    else:
        s = sum(mix[b] for b in LONG)
        share = {b: mix[b] / s for b in LONG}
    bmin = {"le4": 0, "5_8": 0}
    bmin["ge15"] = int(round(n_long * share["ge15"]))
    bmin["9_14"] = n_long - bmin["ge15"]
    cand = sorted((d for d in DIMS if d in ops), key=lambda d: (cov.get(d, 0.0), DIMS.index(d)))
    must = cand[:max(1, n_raise)]
    dim_min = {}
    for d in must:
        c = cov.get(d, 0.0)
        x = int(math.ceil((c + raise_by) * after - c * n_old - 1e-9))
        dim_min[d] = min(n_new, max(1, x))
    return {"round": int(round_id), "n_new": int(n_new), "target_mix": mix, "long_frac_min": long_frac_min,
            "bucket_min": bmin, "short_max": n_new - n_long, "must_raise": must, "dim_min": dim_min,
            "operators": {d: ops[d] for d in must}, "prev": {"n": n_old, "coverage": cov, "supply": sup}}


def new_state(quota: dict) -> dict:
    return {"quota": quota, "n": 0, "by_bucket": {b: 0 for b in BUCKET_NAMES},
            "by_dim": {d: 0 for d in quota["dim_min"]}, "rejected": {}}


def _unmet(st: dict) -> tuple[dict, dict]:
    q = st["quota"]
    b = {k: v - st["by_bucket"][k] for k, v in q["bucket_min"].items() if v > st["by_bucket"][k]}
    d = {k: v - st["by_dim"][k] for k, v in q["dim_min"].items() if v > st["by_dim"][k]}
    return b, d


def admit(dims: dict, st: dict, too_easy=None, task: dict | None = None) -> tuple[bool, str]:
    """Whether this new task is still accepted in this round. Does not modify st; after accepting, call
    record(st, dims). Rules, in order:
    1. the quota is full (n_new): rejected; 2. too_easy(dims, task) is true: rejected (a hook, not judged by default);
    3. ≤8 steps and the allowance for short tasks (short_max) is used up: rejected;
    4. when the remaining places are just enough to fill the unmet bucket / dimension quotas, a task that helps none
       of the unmet items is rejected."""
    q = st["quota"]
    left = q["n_new"] - st["n"]
    if left <= 0:
        return False, "full"
    if too_easy is not None and too_easy(dims, task):
        return False, "too_easy"
    b = bucket_of(dims)
    if b not in LONG and st["by_bucket"]["le4"] + st["by_bucket"]["5_8"] >= q["short_max"]:
        return False, "short_full"
    ub, ud = _unmet(st)
    helps = (b in ub) or any(nontrivial(dims, d) for d in ud)
    if not helps and left <= max(sum(ub.values()), max(ud.values(), default=0)):
        return False, "reserved_for_quota"
    return True, "ok"


def record(st: dict, dims: dict, accepted: bool = True, why: str = "ok") -> None:
    if not accepted:
        st["rejected"][why] = st["rejected"].get(why, 0) + 1
        return
    st["n"] += 1
    st["by_bucket"][bucket_of(dims)] += 1
    for d in st["by_dim"]:
        if nontrivial(dims, d):
            st["by_dim"][d] += 1


def quota_report(st: dict) -> dict:
    ub, ud = _unmet(st)
    n = st["n"]
    nl = sum(st["by_bucket"][b] for b in LONG)
    return {"n": n, "by_bucket": dict(st["by_bucket"]), "by_dim": dict(st["by_dim"]),
            "long_frac": nl / n if n else 0.0, "unmet_bucket": ub, "unmet_dim": ud,
            "rejected": dict(st["rejected"]), "met": not ub and not ud and n >= st["quota"]["n_new"]}


# ---------------- generation-side quota (the quota is applied at generation time + pass rate per bucket) ----------------
# Prior used when there is no pass rate from earlier rounds (the share of the N tasks generated per bucket that is
# expected to pass); with data from earlier rounds, the measured value smoothed by gate_rates is used.
PRIOR_PASS = {"le4": 0.5, "5_8": 0.4, "9_14": 0.3, "ge15": 0.2}
MIN_RATE = 0.05          # below this pass rate, generating more tasks is no remedy: the bucket is marked blocked and
                         # the amount is capped; fix the gates / the task generator first
MAX_GEN_FACTOR = 4       # tasks generated per bucket ≤ target × this factor


def step_of(dims: dict) -> int:
    """Step count used for bucketing: eff_steps (effective steps) when present, otherwise steps."""
    v = dims.get("eff_steps")
    return int(dims.get("steps") or 0) if v is None else int(v)


def bucket_of(dims: dict) -> str:
    return bucket(step_of(dims))


def gate_rates(funnel: dict, prior: dict | None = None, strength: float = 2.0) -> dict:
    """funnel = {bucket: {"n": tasks generated, "m": tasks that passed the gates}} → {bucket: {n, m, rate, rate_used}}.
    rate = m/n (None when n=0); rate_used = (m + strength·prior) / (n + strength), which pulls small samples towards
    the prior."""
    pr = PRIOR_PASS if prior is None else prior
    out = {}
    for b in BUCKET_NAMES:
        f = funnel.get(b) or {}
        n, m = int(f.get("n", 0)), int(f.get("m", 0))
        out[b] = {"n": n, "m": m, "rate": (m / n if n else None),
                  "rate_used": round((m + strength * pr[b]) / (n + strength), 4)}
    return out


def gen_targets(quota: dict) -> dict:
    """How many tasks each bucket has to yield "after the gates" in this round: the two long buckets = bucket_min;
    short_max is split over the two short buckets by their shares in the target mix of this round."""
    mix = quota["target_mix"]
    t = {b: int(quota["bucket_min"].get(b, 0)) for b in BUCKET_NAMES}
    s = mix.get("le4", 0) + mix.get("5_8", 0)
    if s > 0 and quota.get("short_max", 0) > 0:
        sc = quota_counts({"le4": mix["le4"] / s, "5_8": mix["5_8"] / s, "9_14": 0, "ge15": 0}, int(quota["short_max"]))
        t["le4"] = max(t["le4"], sc["le4"])
        t["5_8"] = max(t["5_8"], sc["5_8"])
    return t


def plan_generation(quota: dict, rates: dict | None = None, *, operators: dict | None = None,
                    min_rate: float = MIN_RATE, max_factor: float = MAX_GEN_FACTOR) -> dict:
    """The generation side fixes, from the quota, how many tasks to generate per bucket in this round.
    quota = next_quota(...); rates = gate_rates(funnel of earlier rounds), the prior by default.
    operators = {bucket: generation mode}; a bucket without a generation mode generates 0 tasks and is recorded in
    no_operator (e.g. when the task generator has no mode for 5–8 steps).
    gen[bucket] = ceil(target / pass rate), capped at target × max_factor; a bucket whose pass rate < min_rate is
    marked blocked (generating more cannot save it)."""
    tgt = gen_targets(quota)
    gen, used, blocked, no_op, exp = {}, {}, [], [], {}
    for b in BUCKET_NAMES:
        r = (rates or {}).get(b, {}).get("rate_used", PRIOR_PASS[b]) if rates else PRIOR_PASS[b]
        used[b] = r
        if tgt[b] <= 0:
            gen[b] = 0
        elif operators is not None and b not in operators:
            gen[b] = 0
            no_op.append(b)
        else:
            gen[b] = min(int(math.ceil(tgt[b] / max(r, 1e-9) - 1e-9)), int(math.ceil(tgt[b] * max_factor)))
            if r < min_rate:
                blocked.append(b)
        exp[b] = round(gen[b] * r, 2)
    return {"round": quota.get("round"), "target": tgt, "rate_used": used, "gen": gen, "n_gen": sum(gen.values()),
            "expected_pass": exp, "expected_unmet": {b: round(max(0.0, tgt[b] - exp[b]), 2) for b in BUCKET_NAMES
                                                     if tgt[b] - exp[b] > 1e-9},
            "blocked": blocked, "no_operator": no_op, "operators": operators}


def new_gen_state(plan: dict | None = None) -> dict:
    return {"plan": plan, "funnel": {b: {"n": 0, "m": 0} for b in BUCKET_NAMES}, "fail_stage": {}}


def record_generated(st: dict, dims: dict) -> None:
    st["funnel"][bucket_of(dims)]["n"] += 1


def record_gate(st: dict, dims: dict, passed: bool, stage: str | None = None) -> None:
    """Gate verdict of a task that was already given to record_generated; when it fails, stage records the gate at
    which it got stuck."""
    b = bucket_of(dims)
    if passed:
        st["funnel"][b]["m"] += 1
    elif stage:
        st["fail_stage"].setdefault(b, {})
        st["fail_stage"][b][stage] = st["fail_stage"][b].get(stage, 0) + 1


def gate_rate_report(st: dict) -> dict:
    """Per bucket: N generated, M passed, pass rate; the two long buckets also get a combined figure (pass rate of
    long tasks)."""
    f = st["funnel"]
    rows = {b: {"n": f[b]["n"], "m": f[b]["m"], "rate": (f[b]["m"] / f[b]["n"] if f[b]["n"] else None)}
            for b in BUCKET_NAMES}
    nl, ml = sum(f[b]["n"] for b in LONG), sum(f[b]["m"] for b in LONG)
    out = {"by_bucket": rows, "long": {"n": nl, "m": ml, "rate": (ml / nl if nl else None)},
           "fail_stage": st["fail_stage"]}
    if st.get("plan"):
        out["plan_gen"] = st["plan"]["gen"]
        out["plan_target"] = st["plan"]["target"]
    return out


# ---------------- whitelist of short tasks (≤4 steps: only workaround tasks and need / cannot-do tasks are kept) ----------------
# Restraint tasks (restraint: the correct answer is to change nothing) count as "cannot-do" and are on the ≤4-step
# whitelist.
SHORT_CLASS = {"workaround": "workaround", "need": "need / cannot-do", "restraint": "need / cannot-do"}
_WORKAROUND = re.compile(r"workaround|no_?cc|old_?version|legacy|变通", re.I)
_NEED = re.compile(r"(^|[_/])(need|cant_?do|cannot|unsupported)", re.I)


def short_kind(task: dict, world_version: dict | None = None, include_restraint: bool = True) -> str | None:
    """Category under which a short task is kept: 'workaround' / 'need' / 'restraint'; None when it is none of them
    (the task is downgraded to a regression case).
    workaround: messages_dir_version == 0 (in task.meta, world_version or world); meta.cc_field is False;
                meta.workaround is true; family / category contains workaround / no_cc / old_version / legacy.
    need: meta.cant_do / meta.need is true; family or task_id has a need_ / cantdo_ part (produced by need_round).
    restraint: meta.restraint is true or category == restraint (the assistant should hold back and not act; counted
               as "cannot-do")."""
    m = task.get("meta") or {}
    wv = world_version or {}
    w = task.get("world") or {}
    mdv = [m.get("messages_dir_version"), wv.get("messages_dir_version"), w.get("messages_dir_version") if isinstance(w, dict) else None]
    fam = f"{task.get('family') or m.get('family') or ''} {task.get('category') or m.get('category') or ''}"
    if any(v == 0 for v in mdv if v is not None) or m.get("cc_field") is False or m.get("workaround") \
            or _WORKAROUND.search(fam):
        return "workaround"
    if m.get("cant_do") or m.get("need") or _NEED.search(fam) or _NEED.search(str(task.get("task_id") or "")):
        return "need"
    if include_restraint and (m.get("restraint") is True or str(task.get("restraint")) == "True"
                              or (task.get("category") or m.get("category")) == "restraint"):
        return "restraint"
    return None
