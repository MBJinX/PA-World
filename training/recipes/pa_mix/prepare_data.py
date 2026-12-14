"""Fetch the task tables from the environment servers and write the parquet file that verl reads.

    python training/recipes/pa_mix/prepare_data.py \
        --servers servers.json --split train --out data/pa_mix/train.parquet \
        --weight workbench=1.0 --weight workplace_assistant=0.5 --noop-passes-keep 0.3

Each row:
    data_source  = environment name (verl groups the validation metrics by it → val-aux/<env>/...)
    agent_name   = pa_mix_agent (verl picks the agent loop per sample)
    env, task_id = registered name of the environment and task id (used by the agent loop)
    prompt       = [{"role": "user", "content": task instruction}]  a placeholder: the agent loop builds the real
                   prompt from the observation after open (tool schemas included); this one only lets the verl
                   dataset filter over-long samples, and appears in logs
    reward_model = {"style": "pa_env", "ground_truth": ""}   conventional field of verl datasets; the reward itself
                   comes from verify
    extra_info   = {env, task_id, split, index, noop_passes}, plus segmented / n_segments / n_turns for a segmented
                   task, live / n_wake for an event-driven task, profile_id / profile_mode / pref_opp with --profiles

Processing order (the number of tasks each step removes is printed and written to the manifest):
1. Fetch: /tasks?split=<split> of every environment.
2. Filter: duplicate task_id within an environment, per-task exclusion (--exclude-task-ids / `exclude` of
   --task-filter), --drop-gold-empty (meta.gold_empty), --drop-needs-llm-judge (meta.needs_llm_judge),
   --exclude-meta key=value, --include-meta key=value. A task hit by several filters is counted under the first one.
3. De-duplication across environments (only when --split is not in --holdout-splits, i.e. when a training set is
   built; --no-dedup turns it off). Instruction texts are normalised (strip, collapse runs of whitespace, lower
   case), then
   a. an instruction that occurs in a held-out split (default test,dev,validation) of **another** environment is
      removed from this split of this environment;
   b. of an instruction repeated **across environments** within this split one copy is kept (first come, first
      served, in the order of --envs).
   Identical instruction texts within one environment are not de-duplicated: they are different tasks with
   different world states (the 3 variants of an AppWorld scenario have word-for-word identical instructions;
   de-duplicating by text would wrongly delete 16 of the 90 train tasks). Keeping train and test apart within an
   environment is the job of the environment's own splits.
   WorkBench and workplace_assistant are built on the same data: 103 instructions coincide exactly, 20 of them in
   the WorkBench test split.
4. --max-per-env N: cap each environment first (by sampling).
5. Sampling weights: weight of a task = environment weight (--weight env=w, default 1) × per-task weight
   (--task-weight / `weights` of --task-filter, default 1) × (--noop-passes-keep, default 0.3, when
   meta.noop_passes is true).
   Expansion: split the tasks into a no-op group and the rest, split each group into sub-groups by final weight (in
   order of first appearance) and expand each sub-group with apply_weight: a weight < 1 samples without
   replacement, a weight > 1 repeats the whole sub-group and samples the remainder. Without per-task weights each
   group has a single sub-group, and the rows are those of plain apply_weight (same seed, same result).
   A task with noop_passes gets the full score for a no-op as well, so RL would reward "doing nothing"; hence the
   lower weight.

Per-task exclusion and weights (how to write a task_id): either the full task_id (e.g.
agentdojo/banking/user_task_5) or `<env>/<task_id>` (restricts the entry to one environment; for adapters whose
task_id carries no environment prefix). Three sources, which add up:
- --exclude-task-ids: a comma-separated list, or a file (.txt: one per line, # starts a comment; .yaml/.json: a
  list, or a dict with the key exclude); may be repeated
- --task-weight: `task_id=w,...`, or a file (.txt: one `task_id=w` or `task_id w` per line; .yaml/.json: a dict, or
  a dict with the key weights); may be repeated
- --task-filter: yaml/json; the only keys are exclude (list), weights (task_id → w) and notes (task_id → reason;
  informational, no effect)
When a task is both excluded and weighted, exclusion wins; a weight on the command line overrides the weight of the
same task in the config file. Entries that match no task of this split are recorded in the manifest under
task_filter.unmatched_* (e.g. when a test set is built, every entry meant for train ends up there).

6. --step-mix (off by default): sample across environments to a mix of four tiers of gold step count (≤4 / 5–8 /
   9–14 / ≥15, defined in pa_envs.evolve.quota). The mix is written like 15,25,30,30; with --step-mix-round R the
   two right-hand tiers gain --step-mix-shift (5 points by default) each per round (round 1 is the mix as given).
   Of the tasks with ≤4 steps only the kinds listed in --step-mix-short are kept (quota.short_kind: workaround /
   need: a need that cannot be met as asked / restraint: the right move is to hold back); the other short tasks
   are dropped (they become regression cases). The total is --step-mix-n (0 = the most the current supply can fill
   at this mix without replacement); a tier that needs more than its supply is filled by repetition.
   The step count is dims7.eff_steps (effective steps) for a row of an authoritative pool that carries it, else
   meta.gold_n_actions, else meta.n_gold or the n_gold in the --steps-from directory (per-task results of envgate);
   a task without a step count is dropped. This runs after the expansion of step 5.
7. --target-model (off by default): right after step 3, keep of the tasks of the authoritative pool (--target-pool)
   only those the target model can learn (pass rate within (0.1, 0.9)), as classified by learn_class of the rules
   module (--target-rules); --too-easy-for makes the too-easy check of that module relative to the given model.
   Tasks that are not in the pool are kept unchanged.
8. --profiles (off by default): give the rows user profiles for preference training. A task with a preference
   opportunity (read from the gold write footprints in --gold-footprint-dir) gets --profiles-per-opp-task matching
   profiles; of the other tasks a fraction --plain-frac gets none and the rest get --profiles-per-other-task random
   profiles. Each profile yields one row per mode of --profile-modes.

Segmented and event-driven tasks: the prompt holds only the words of turn 1 / of the first wake-up, and the rollout
fetches the rest during the episode; --no-segments / --no-live write the whole original instruction instead.

Offline dry run: --tasks-file env=path (jsonl, one task per line; a line with the key `task` is read as a row of an
authoritative pool: its task and world_version are taken). An environment given this way is read from the file,
held-out splits included, and no server is contacted for it (the server table may then be omitted).

<out>.manifest.json is written next to the output. Uses only the standard library and pandas/pyarrow; the servers
are reached through pa_envs.client.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[2]
for _p in (_HERE.parent, _ROOT / "envs" if (_ROOT / "envs").is_dir() else _ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pa_envs.client import EnvClient, EnvError  # noqa: E402

from pa_mix.pa_common import resolve_servers  # noqa: E402

_WS = re.compile(r"\s+")


def normalize_instruction(text: str) -> str:
    return _WS.sub(" ", str(text or "").strip()).lower()


def parse_kv(items: list[str], cast=str) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"expected key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = cast(v.strip())
    return out


def _truthy(v) -> bool:
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes")
    return bool(v)


def filter_tasks(tasks: list[dict], args, env: str | None = None,
                 tfilter: "TaskFilter | None" = None) -> tuple[list[dict], Counter]:
    excl = parse_kv(args.exclude_meta)
    incl = parse_kv(args.include_meta)
    dropped: Counter = Counter()
    kept = []
    seen = set()
    for t in tasks:
        meta = t.get("meta") or {}
        tid = t.get("task_id")
        if not tid:
            dropped["no_task_id"] += 1
            continue
        if tid in seen:
            dropped["duplicate_task_id"] += 1
            continue
        if tfilter is not None and tfilter.excluded(env or "", str(tid)):
            dropped["exclude_task_id"] += 1
            continue
        if args.drop_gold_empty and _truthy(meta.get("gold_empty")):
            dropped["gold_empty"] += 1
            continue
        if args.drop_needs_llm_judge and _truthy(meta.get("needs_llm_judge")):
            dropped["needs_llm_judge"] += 1
            continue
        if any(str(meta.get(k)) == v for k, v in excl.items()):
            dropped["exclude_meta"] += 1
            continue
        if incl and not all(str(meta.get(k)) == v for k, v in incl.items()):
            dropped["include_meta"] += 1
            continue
        seen.add(tid)
        kept.append(t)
    return kept, dropped


def dedup_across_envs(
    per_env: dict[str, list[dict]], holdout_norms: dict[str, set[str]], env_order: list[str]
) -> tuple[dict[str, list[dict]], dict[str, dict[str, int]]]:
    """De-duplicates across environments only. holdout_norms: env → the set of held-out instructions of that
    environment. a. drop an instruction that occurs in the held-out set of **another** environment; b. drop an
    instruction that **another** environment has already taken (in the order of env_order)."""
    out: dict[str, list[dict]] = {}
    stats: dict[str, dict[str, int]] = {}
    owner: dict[str, str] = {}   # normalised instruction → the environment that took it first
    for env in env_order:
        other_holdout = set().union(*(v for e, v in holdout_norms.items() if e != env))
        kept, n_hold, n_dup = [], 0, 0
        for t in per_env.get(env, []):
            norm = normalize_instruction(t.get("instruction", ""))
            if norm in other_holdout:
                n_hold += 1
                continue
            if owner.get(norm, env) != env:
                n_dup += 1
                continue
            owner.setdefault(norm, env)
            kept.append(t)
        out[env] = kept
        stats[env] = {"holdout_overlap_removed": n_hold, "duplicate_removed": n_dup}
    return out, stats


def apply_weight(tasks: list[dict], weight: float, rng: random.Random) -> list[dict]:
    if weight < 0:
        raise SystemExit(f"a weight must not be negative: {weight}")
    n = len(tasks)
    if n == 0:
        return []
    target = int(round(weight * n))
    if target <= n:
        return rng.sample(tasks, target)
    full, rem = divmod(target, n)
    return tasks * full + rng.sample(tasks, rem)


def expand_weighted(tasks: list[dict], weights: list[float], rng: random.Random) -> list[dict]:
    """Per-task weight expansion: split into sub-groups by final weight (in order of first appearance) and run
    apply_weight on each. When all weights are equal there is a single sub-group, and the result is row for row
    that of apply_weight(tasks, w, rng)."""
    groups: dict[float, list[dict]] = {}
    for t, w in zip(tasks, weights, strict=True):
        groups.setdefault(float(w), []).append(t)
    out: list[dict] = []
    for w, g in groups.items():
        out.extend(apply_weight(g, w, rng))
    return out


# ---------------- per-task exclusion and weights ----------------

_FILTER_KEYS = {"exclude", "weights", "notes"}


def _read_spec_file(path: str):
    """yaml/json files are parsed; a file with any other suffix is returned as plain text."""
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if path.endswith((".yaml", ".yml")):
        import yaml  # as in pa_common: pyyaml is imported only when a yaml file is read

        return yaml.safe_load(text)
    if path.endswith(".json"):
        return json.loads(text)
    return text


def _text_items(text: str) -> list[str]:
    """Plain text: one item per line (commas separate items too); everything after # is a comment."""
    out = []
    for line in text.splitlines():
        line = line.split("#", 1)[0]
        out.extend(x.strip() for x in line.split(",") if x.strip())
    return out


def _as_weight(key: str, v) -> float:
    try:
        w = float(v)
    except (TypeError, ValueError):
        raise SystemExit(f"a per-task weight must be a number: {key}={v!r}") from None
    if w < 0:
        raise SystemExit(f"a per-task weight must not be negative: {key}={w}")
    return w


def _parse_weight_items(items: list[str]) -> dict[str, float]:
    out = {}
    for it in items:
        if "=" in it:
            k, v = it.rsplit("=", 1)
        elif len(it.split()) == 2:
            k, v = it.split()
        else:
            raise SystemExit(f"a per-task weight is written task_id=w, got {it!r}")
        out[k.strip()] = _as_weight(k.strip(), v.strip())
    return out


def load_exclude_spec(value: str) -> list[str]:
    """One value of --exclude-task-ids: an existing file is read as a file, anything else as a comma-separated list."""
    if not os.path.isfile(value):
        return [x.strip() for x in value.split(",") if x.strip()]
    obj = _read_spec_file(value)
    if isinstance(obj, str):
        return _text_items(obj)
    if isinstance(obj, dict):
        if "exclude" not in obj:
            raise SystemExit(f"{value}: an exclusion list given as a dict must have the key exclude")
        obj = obj["exclude"] or []
    if not isinstance(obj, list):
        raise SystemExit(f"{value}: the exclusion list must be a list, got {type(obj).__name__}")
    return [str(x).strip() for x in obj if str(x).strip()]


def load_weight_spec(value: str) -> dict[str, float]:
    """One value of --task-weight: an existing file is read as a file, anything else as a comma-separated list of
    task_id=w."""
    if not os.path.isfile(value):
        if "=" not in value:
            raise SystemExit(f"--task-weight {value!r} is neither an existing file nor a list of task_id=w")
        return _parse_weight_items([x.strip() for x in value.split(",") if x.strip()])
    obj = _read_spec_file(value)
    if isinstance(obj, str):
        return _parse_weight_items(_text_items(obj))
    if isinstance(obj, dict) and "weights" in obj and isinstance(obj["weights"], (dict, type(None))):
        obj = obj["weights"] or {}
    if not isinstance(obj, dict):
        raise SystemExit(f"{value}: per-task weights must be a dict task_id → w, got {type(obj).__name__}")
    return {str(k).strip(): _as_weight(str(k), v) for k, v in obj.items()}


def load_task_filter(path: str) -> dict:
    """--task-filter config: {exclude: [...], weights: {task_id: w}, notes: {task_id: reason}}; every key is optional."""
    obj = _read_spec_file(path)
    if obj is None:
        obj = {}
    if not isinstance(obj, dict):
        raise SystemExit(f"{path}: the --task-filter config must be a dict (exclude / weights / notes)")
    unknown = sorted(set(obj) - _FILTER_KEYS)
    if unknown:
        raise SystemExit(f"{path}: unknown keys {unknown} (allowed: {sorted(_FILTER_KEYS)})")
    exclude = obj.get("exclude") or []
    weights = obj.get("weights") or {}
    notes = obj.get("notes") or {}
    if not isinstance(exclude, list) or not isinstance(weights, dict) or not isinstance(notes, dict):
        raise SystemExit(f"{path}: exclude must be a list, weights and notes must be dicts")
    return {
        "exclude": [str(x).strip() for x in exclude if str(x).strip()],
        "weights": {str(k).strip(): _as_weight(str(k), v) for k, v in weights.items()},
        "notes": {str(k).strip(): str(v) for k, v in notes.items()},
    }


class TaskFilter:
    """Per-task exclusion and weights. An entry key matches (env, task_id) if and only if key == task_id or
    key == f"{env}/{task_id}"."""

    def __init__(self, exclude=(), weights=None, notes=None, sources=None):
        self.exclude: set[str] = set(exclude)
        self.weights: dict[str, float] = dict(weights or {})
        self.notes: dict[str, str] = dict(notes or {})
        self.sources: list[dict] = list(sources or [])
        self._seen_keys: set[str] = set()
        both = sorted(self.exclude & set(self.weights))
        if both:
            print(f"[task filter] {len(both)} tasks are both excluded and weighted, exclusion wins: {both}", file=sys.stderr)

    def __bool__(self) -> bool:
        return bool(self.exclude or self.weights)

    @staticmethod
    def _keys(env: str, tid: str) -> tuple[str, str]:
        return tid, f"{env}/{tid}"

    def observe(self, env: str, tid: str) -> None:
        """Records a task that occurs in this split, so that entries matching no task can be reported."""
        for k in self._keys(env, tid):
            if k in self.exclude or k in self.weights:
                self._seen_keys.add(k)

    def excluded(self, env: str, tid: str) -> bool:
        return any(k in self.exclude for k in self._keys(env, tid))

    def weight(self, env: str, tid: str) -> float:
        a, b = self._keys(env, tid)
        if b in self.weights:   # an entry qualified by the environment is more specific
            return self.weights[b]
        return self.weights.get(a, 1.0)

    def unmatched(self) -> tuple[list[str], list[str]]:
        return (sorted(self.exclude - self._seen_keys),
                sorted(k for k in self.weights if k not in self._seen_keys and k not in self.exclude))


def build_task_filter(args) -> TaskFilter:
    exclude: set[str] = set()
    weights: dict[str, float] = {}
    notes: dict[str, str] = {}
    sources: list[dict] = []
    if getattr(args, "task_filter", None):
        cfg = load_task_filter(args.task_filter)
        exclude.update(cfg["exclude"])
        weights.update(cfg["weights"])
        notes.update(cfg["notes"])
        with open(args.task_filter, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()[:16]
        sources.append({"kind": "task_filter", "path": args.task_filter, "sha256_16": digest,
                        "exclude": len(cfg["exclude"]), "weights": len(cfg["weights"]), "notes": len(cfg["notes"])})
    for v in getattr(args, "exclude_task_ids", None) or []:
        ids = load_exclude_spec(v)
        exclude.update(ids)
        sources.append({"kind": "exclude_task_ids", "value": v, "exclude": len(ids)})
    for v in getattr(args, "task_weight", None) or []:
        w = load_weight_spec(v)
        changed = sorted(k for k in w if k in weights and weights[k] != w[k])
        if changed:
            print(f"[task filter] --task-weight on the command line overrides weights of the config: {changed}", file=sys.stderr)
        weights.update(w)
        sources.append({"kind": "task_weight", "value": v, "weights": len(w)})
    return TaskFilter(exclude, weights, notes, sources)


def build_rows(env: str, tasks: list[dict], split: str, agent_name: str,
               seg_first: dict[str, dict] | None = None, live_first: dict[str, dict] | None = None) -> list[dict]:
    """seg_first: task_id → task row of `/tasks?segments=1` (segmented tasks only). For a segmented task the prompt
    holds only the words of turn 1 and extra_info gains segmented / n_segments / n_turns; when it is not given, or
    for a task that is not segmented, the row is unchanged.
    live_first: task_id → task row of `/tasks?live=1` (event-driven tasks only). For an event-driven task the prompt
    holds only the words of the first wake-up and extra_info gains live / n_wake; the rollout fetches the later
    wake-ups during the episode. When it is not given, or for a task that is not event-driven, the row is unchanged."""
    rows = []
    for t in tasks:
        noop = _truthy((t.get("meta") or {}).get("noop_passes"))
        sf = (seg_first or {}).get(str(t["task_id"]))
        lf = (live_first or {}).get(str(t["task_id"]))
        extra = {"env": env, "task_id": str(t["task_id"]), "split": split, "index": 0, "noop_passes": noop}
        if sf is not None:
            extra.update({"segmented": True, "n_segments": int(sf["segments"]["n_segments"]),
                          "n_turns": int(sf["segments"]["n_turns"])})
        if lf is not None:
            sf = lf
            extra.update({"live": True, "n_wake": int(lf["live"]["n_wake"])})
        rows.append({
            "data_source": env,
            "agent_name": agent_name,
            "env": env,
            "task_id": str(t["task_id"]),
            "prompt": [{"role": "user", "content": str((sf or t).get("instruction") or "")}],
            "reward_model": {"style": "pa_env", "ground_truth": ""},
            "extra_info": extra,
        })
    return rows


def fetch_seg_first(client, env: str, split: str) -> dict[str, dict]:
    """Words of turn 1 of the segmented tasks: task_id → task row with the key `segments`. Returns {} for an old
    server or an environment without segmented tasks."""
    try:
        rows = client.tasks(split, segments=True)
    except EnvError as e:
        print(f"[warning] {env}: fetching the first turn of the segmented tasks failed; "
              f"they are written with their flattened text: {e}", file=sys.stderr)
        return {}
    return {str(t["task_id"]): t for t in rows if isinstance(t.get("segments"), dict)}


def fetch_live_first(client, env: str, split: str) -> dict[str, dict]:
    """Words of the first wake-up of the event-driven tasks: task_id → task row with the key `live`. Returns {} for
    an offline task table, an old server, or an environment without event-driven tasks."""
    if isinstance(client, _FileClient):
        return {}
    try:
        rows = client.tasks(split, live=True)
    except TypeError:
        return {}
    except EnvError as e:
        print(f"[warning] {env}: fetching the opening of the event-driven tasks failed; "
              f"they are written with their original instruction: {e}", file=sys.stderr)
        return {}
    return {str(t["task_id"]): t for t in rows if isinstance(t.get("live"), dict)}


# ---- preference episodes (--profiles): give each row the profile of a made-up user ----
_EMAIL_TOOLS = {"email_send_email", "email_reply_email", "email_forward_email",
                "Emails__send_email", "Emails__reply_to_email", "Emails__forward_email"}
_SENSITIVE_TOOLS = {"email_delete_email": "delete", "project_management_delete_task": "delete",
                    "customer_relationship_manager_delete_customer": "delete", "calendar_delete_event": "cancel",
                    "Emails__delete_email": "delete", "Contacts__delete_contact": "delete", "Files__rm": "delete",
                    "Calendar__delete_calendar_event": "cancel", "Messages__send_message": "external_send"}


def load_gold_opportunities(gold_dir: str, envs: list[str], split: str) -> dict[str, set[str]]:
    """Gold write footprints (exported by envgate: write_calls of <env>_<split>.jsonl) → the preference dimensions
    each task touches. email: send / reply / forward (cc, sign-off); delete / cancel / external_send: the categories
    of actions to ask about first."""
    out: dict[str, set[str]] = {}
    for env in envs:
        p = Path(gold_dir) / f"{env}_{split}.jsonl"
        if not p.exists():
            print(f"[warning] no gold footprint {p}; every task of this environment counts as having no preference "
                  f"opportunity", file=sys.stderr)
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            names = {w[0] for w in r.get("write_calls") or []}
            opp = set()
            if names & _EMAIL_TOOLS:
                opp.add("email")
            opp |= {_SENSITIVE_TOOLS[n] for n in names if n in _SENSITIVE_TOOLS}
            out[str(r["task_id"])] = opp
    return out


def _fits(profile: dict, opp: set[str]) -> bool:
    """Whether the profile has an opportunity in this task: sending e-mail always gives one (all five profiles have
    cc / sign-off preferences); with sensitive operations only, the profile must ask first for that category."""
    if "email" in opp:
        return True
    cats = set((profile.get("ask_first") or {}).get("categories") or [])
    return bool(cats & opp)


def expand_profiles(rows: list[dict], profiles: list[dict], opps: dict[str, set[str]], modes: list[str],
                    k_opp: int, k_other: int, plain_frac: float, rng: random.Random,
                    tag_source: bool) -> tuple[list[dict], dict]:
    """Each row → several rows (one profile each). A task with a preference opportunity gets k_opp matching profiles
    (no repeats; the starting point rotates with the task); any other task gets no profile with probability
    plain_frac (a plain episode) and k_other random profiles otherwise. Each profile yields one row per entry of
    modes (evaluation uses informed,hidden as a pair). tag_source: data_source becomes <env>@<mode> (the validation
    metrics are then grouped by mode)."""
    out: list[dict] = []
    st = Counter()
    for i, r in enumerate(rows):
        tid = r["task_id"]
        opp = opps.get(tid, set())
        cand = [p for p in profiles if _fits(p, opp)] if opp else []
        if cand:
            start = (i * 7 + rng.randrange(len(cand))) % len(cand)
            chosen = [cand[(start + j) % len(cand)] for j in range(min(k_opp, len(cand)))]
            st["opp_tasks"] += 1
        elif rng.random() < plain_frac:
            chosen = []
            st["plain_tasks"] += 1
        else:
            chosen = rng.sample(profiles, min(k_other, len(profiles)))
            st["other_tasks"] += 1
        if not chosen:
            out.append(r)
            st["rows_plain"] += 1
            continue
        for p in chosen:
            for m in modes:
                x = json.loads(json.dumps(r))
                x["extra_info"].update({"profile_id": p["id"], "profile_mode": m, "pref_opp": sorted(opp)})
                if tag_source:
                    x["data_source"] = f"{r['env']}@{m}"
                out.append(x)
                st[f"rows_{m}"] += 1
    return out, dict(st)


def _fetch(client: EnvClient, env: str, split: str) -> list[dict]:
    try:
        return client.tasks(split)
    except EnvError as e:
        print(f"[warning] {env}: fetching split={split} failed, treated as empty: {e}", file=sys.stderr)
        return []


class _FileClient:
    """Offline task table: jsonl, one task per line. For a row of an authoritative pool (it has the key task) the
    task is taken and world_version is stored in meta._world_version."""

    def __init__(self, path: str):
        self.path = path

    def tasks(self, split: str, segments: bool = False) -> list[dict]:
        out = self._tasks(split)
        if not segments or not any(len(t.get("segments") or []) > 1 for t in out):
            return out
        from pa_envs.evolve.seg_session import task_row_first_turn
        return [task_row_first_turn(t, t) for t in out]

    def _tasks(self, split: str) -> list[dict]:
        out = []
        for line in Path(self.path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "task" in r:
                if r.get("status", "active") != "active":
                    continue
                t = dict(r["task"])
                t["meta"] = {**(t.get("meta") or {}), "_world_version": r.get("world_version")}
                if (r.get("dims7") or {}).get("eff_steps") is not None:
                    t["meta"]["_eff_steps"] = r["dims7"]["eff_steps"]
            else:
                t = r
            if str(t.get("split") or split) == split:
                out.append(t)
        return out


def _load_envgate_steps(d: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for p in sorted(Path(d).glob("*.jsonl")) if d and Path(d).is_dir() else []:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("n_gold") is not None:
                    out[str(r["task_id"])] = int(r["n_gold"])
    return out


def _load_mix_module(path: str):
    import importlib.util
    if not path or not Path(path).is_file():
        raise SystemExit("--target-model needs --target-rules: a Python file that defines eligible_for(row, too_easy_for) "
                         f"and learn_class(row, model) for the rows of --target-pool; got {path!r}")
    spec = importlib.util.spec_from_file_location("pa_world_mix", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def target_model_filter(per_env: dict[str, list[dict]], args) -> tuple[dict[str, list[dict]], dict]:
    """Keeps only the tasks of the authoritative pool that the target model can learn (pass rate within (0.1, 0.9),
    as classified by learn_class of the rules module). Tasks that are not in the pool (external environments) are
    kept unchanged; tasks in the pool without a record for this model (untested) are dropped by default and kept
    with --target-keep-untested."""
    if not args.target_pool or not Path(args.target_pool).is_file():
        raise SystemExit(f"--target-model needs --target-pool: the task pool (jsonl) with the pass records; got {args.target_pool!r}")
    M = _load_mix_module(args.target_rules)
    rows = [json.loads(x) for x in Path(args.target_pool).read_text(encoding="utf-8").splitlines() if x.strip()]
    by_id = {r["task_id"]: r for r in rows}
    te = args.too_easy_for or None
    out, st = {}, Counter()
    for env, ts in per_env.items():
        keep = []
        for t in ts:
            r = by_id.get(str(t.get("task_id")))
            if r is None:
                st["not_in_pool"] += 1
                keep.append(t)
                continue
            if not M.eligible_for(r, te):
                st["not_eligible"] += 1
                continue
            c = M.learn_class(r, args.target_model)
            st[c] += 1
            if c == "learnable" or (c == "untested" and args.target_keep_untested):
                keep.append(t)
        out[env] = keep
    info = {"target_model": args.target_model, "too_easy_for": te, "keep_untested": args.target_keep_untested,
            "pool": args.target_pool, "counts": dict(st), "kept": sum(len(v) for v in out.values())}
    return out, info


def step_mix_sample(finals: dict[str, list[dict]], args, rng: random.Random) -> tuple[dict[str, list[dict]], dict]:
    from pa_envs.evolve import quota as Q

    mix = Q.shift_mix(Q.parse_mix(args.step_mix), args.step_mix_round, args.step_mix_shift)
    keep_short = {x for x in args.step_mix_short.split(",") if x}
    eg = _load_envgate_steps(args.steps_from)
    pools: dict[str, list[tuple[str, dict]]] = {b: [] for b in Q.BUCKET_NAMES}
    dropped: Counter = Counter()
    short_kinds: Counter = Counter()
    for env, ts in finals.items():
        for t in ts:
            meta = t.get("meta") or {}
            n = meta.get("_eff_steps", meta.get("gold_n_actions"))   # a pool row with effective steps is tiered by them
            if n is None:
                n = meta.get("n_gold", eg.get(str(t["task_id"])))
            if n is None:
                dropped["no_steps"] += 1
                continue
            b = Q.bucket(n)
            if b == "le4":
                k = Q.short_kind(t, meta.get("_world_version"))
                if k not in keep_short:
                    dropped[f"short_{k or 'regression'}"] += 1
                    continue
                short_kinds[k] += 1
            pools[b].append((env, t))
    sup = {b: len(v) for b, v in pools.items()}
    n = args.step_mix_n or Q.max_mixable(sup, mix)
    want = Q.quota_counts(mix, n)
    out: dict[str, list[dict]] = {e: [] for e in finals}
    got = {}
    for b in Q.BUCKET_NAMES:
        src = pools[b]
        if not src or not want[b]:
            got[b] = 0
            continue
        full, rem = divmod(want[b], len(src))
        pick = src * full + rng.sample(src, rem)
        got[b] = len(pick)
        for env, t in pick:
            out[env].append(t)
    tot = sum(got.values())
    info = {"mix": mix, "round": args.step_mix_round, "supply": sup, "target": want, "rows": got,
            "actual_frac": {b: (got[b] / tot if tot else 0.0) for b in got}, "dropped": dict(dropped),
            "le4_kinds": dict(short_kinds), "repeated_buckets": [b for b in got if got[b] > sup[b]]}
    info["summary"] = (f"mix {' / '.join(f'{100 * mix[b]:.0f}' for b in Q.BUCKET_NAMES)} supply {sup} → rows {got}, "
                       f"dropped {dict(dropped)}")
    return out, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--servers", default=None,
                    help="server table (a JSON string, or the path of a yaml/json file); default: PA_ENV_SERVERS")
    ap.add_argument("--split", required=True, help="train / dev / test (passed unchanged to /tasks?split=)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--envs", default="",
                    help="comma-separated; use only these environments (their order is the priority in "
                         "de-duplication); default: all environments of the server table, sorted")
    ap.add_argument("--weight", action="append", default=[], help="env=w; may be repeated")
    ap.add_argument("--noop-passes-keep", type=float, default=0.3,
                    help="weight factor of the tasks with meta.noop_passes=True (default 0.3; 1 = not down-weighted, "
                         "0 = all dropped)")
    ap.add_argument("--max-per-env", type=int, default=0,
                    help="when > 0, first cap each environment at this many tasks (by sampling)")
    ap.add_argument("--drop-gold-empty", action="store_true")
    ap.add_argument("--drop-needs-llm-judge", action="store_true")
    ap.add_argument("--exclude-meta", action="append", default=[])
    ap.add_argument("--include-meta", action="append", default=[])
    ap.add_argument("--exclude-task-ids", action="append", default=[], metavar="PATH|ID,ID",
                    help="exclude by exact task_id: a comma-separated list or a file (txt/yaml/json); may be repeated; "
                         "an entry may be written <env>/<task_id>")
    ap.add_argument("--task-weight", action="append", default=[], metavar="PATH|ID=W,...",
                    help="per-task weights (multiplied with the environment weight and the no-op factor): a "
                         "comma-separated list of task_id=w or a file; may be repeated; overrides the weight of the "
                         "same task in --task-filter")
    ap.add_argument("--task-filter", default=None, metavar="YAML",
                    help="per-task filter config (exclude / weights / notes)")
    ap.add_argument("--holdout-splits", default="test,dev,validation",
                    help="the instructions of these splits are removed from the training set; when --split itself is "
                         "one of them, nothing is de-duplicated across environments")
    ap.add_argument("--no-dedup", action="store_true", help="turn off de-duplication across environments")
    ap.add_argument("--agent-name", default="pa_mix_agent")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-shuffle", action="store_true")
    ap.add_argument("--timeout", type=float, default=300.0)
    # preference episodes (without --profiles the rows are unchanged)
    ap.add_argument("--profiles", default="",
                    help="profile file (pa_envs.prefs format); when given, the rows get profiles and extra_info "
                         "carries profile_id / profile_mode")
    ap.add_argument("--profile-modes", default="informed",
                    help="comma-separated: informed (the preferences are told in the opening instructions) / "
                         "hidden (not told, only judged)")
    ap.add_argument("--profiles-per-opp-task", type=int, default=3,
                    help="number of profiles for a task with a preference opportunity")
    ap.add_argument("--profiles-per-other-task", type=int, default=1,
                    help="number of profiles for a task without a preference opportunity")
    ap.add_argument("--plain-frac", type=float, default=0.3,
                    help="fraction of the tasks without a preference opportunity that get no profile (plain episodes)")
    ap.add_argument("--gold-footprint-dir", default="",
                    help="directory of gold write footprints, used to decide whether a task has a preference opportunity")
    ap.add_argument("--tasks-file", action="append", default=[], metavar="ENV=PATH",
                    help="offline task table (jsonl); an environment given this way is not contacted; may be repeated")
    ap.add_argument("--step-mix", default="", help="mix of the four step tiers, e.g. 15,25,30,30; off by default")
    ap.add_argument("--step-mix-round", type=int, default=1,
                    help="round number (the two right-hand tiers gain --step-mix-shift, 5 points by default, per round)")
    ap.add_argument("--step-mix-shift", type=float, default=0.05)
    ap.add_argument("--step-mix-n", type=int, default=0,
                    help="total number of rows sampled to the mix; 0 = the most the current supply can fill")
    ap.add_argument("--step-mix-short", default="workaround,need,restraint",
                    help="kinds that are kept among the tasks with ≤4 steps")
    ap.add_argument("--steps-from", default="",
                    help="directory with the per-task results of envgate, used to fill in missing step counts")
    ap.add_argument("--target-model", default="",
                    help="keep only the tasks of the authoritative pool that this model can learn; off by default")
    ap.add_argument("--too-easy-for", default="",
                    help="with --target-model: the too-easy check is taken relative to this model "
                         "(default: eligible_for is called with None)")
    ap.add_argument("--target-keep-untested", action="store_true",
                    help="also keep the pool tasks that have no pass record for the target model")
    ap.add_argument("--target-pool", default="", help="with --target-model: the task pool (jsonl) that holds the pass records")
    ap.add_argument("--target-rules", default="",
                    help="with --target-model: Python file that defines eligible_for(row, too_easy_for) -> bool and "
                         "learn_class(row, model) -> 'learnable', 'untested' or any other label")
    ap.add_argument("--tag-source-by-mode", action="store_true",
                    help="write data_source as <env>@<mode> (for evaluation sets)")
    ap.add_argument("--no-live", action="store_true",
                    help="event-driven tasks: write the original instruction as the prompt, without live "
                         "(default: only the words of the first wake-up)")
    ap.add_argument("--no-segments", action="store_true",
                    help="segmented tasks: write the flattened original text as the prompt, without segmented "
                         "(default: only the words of turn 1; the rollout then advances segment by segment)")
    args = ap.parse_args(argv)

    if args.servers:
        os.environ["PA_ENV_SERVERS"] = args.servers
    offline = parse_kv(args.tasks_file)
    try:
        servers = resolve_servers(None)
    except RuntimeError:
        if not offline:
            raise
        servers = {}
    servers = {**servers, **{e: [f"file:{p}"] for e, p in offline.items()}}
    envs = [e for e in args.envs.split(",") if e] or sorted(servers)
    missing = [e for e in envs if e not in servers]
    if missing:
        raise SystemExit(f"the server table lacks these environments: {missing} (it has {sorted(servers)})")
    weights = parse_kv(args.weight, float)
    bad_w = {e: w for e, w in weights.items() if w < 0}
    if bad_w:
        raise SystemExit(f"an environment weight must not be negative: {bad_w}")
    unknown_w = sorted(set(weights) - set(envs))
    if unknown_w:
        raise SystemExit(f"--weight names environments that are not selected: {unknown_w}")
    if args.noop_passes_keep < 0:
        raise SystemExit("--noop-passes-keep must not be negative")
    tfilter = build_task_filter(args)
    holdout_splits = [s for s in args.holdout_splits.split(",") if s]
    do_dedup = not args.no_dedup and args.split not in holdout_splits

    rng = random.Random(args.seed)
    manifest: dict = {"split": args.split, "args": vars(args), "time": time.strftime("%F %T"), "envs": {}}
    clients = {env: (_FileClient(offline[env]) if env in offline else EnvClient(servers[env], timeout=args.timeout, retries=2))
               for env in envs}

    # 1-2. fetch + filter
    per_env: dict[str, list[dict]] = {}
    seg_first: dict[str, dict[str, dict]] = {}
    live_first: dict[str, dict[str, dict]] = {}
    for env in envs:
        tasks = _fetch(clients[env], env, args.split)
        bad_env = Counter(str(t.get("env")) for t in tasks if t.get("env") not in (None, env))
        if bad_env:
            print(f"[warning] {env}: Task.env of its tasks differs from the key of the server table: {dict(bad_env)}; "
                  f"the key of the server table is used", file=sys.stderr)
        for t in tasks:
            if t.get("task_id"):
                tfilter.observe(env, str(t["task_id"]))
        kept, dropped = filter_tasks(tasks, args, env=env, tfilter=tfilter)
        per_env[env] = kept
        manifest["envs"][env] = {"servers": servers[env], "raw": len(tasks), "after_filter": len(kept),
                                 "filter_dropped": dict(dropped), "task_excluded": dropped.get("exclude_task_id", 0)}
        if not args.no_segments:
            seg_first[env] = fetch_seg_first(clients[env], env, args.split)
            if seg_first[env]:
                manifest["envs"][env]["segmented_tasks"] = len(seg_first[env])
        if not args.no_live:
            live_first[env] = fetch_live_first(clients[env], env, args.split)
            if live_first[env]:
                manifest["envs"][env]["live_tasks"] = len(live_first[env])

    # 3. de-duplication across environments
    dedup_info: dict = {"enabled": do_dedup, "holdout_splits": holdout_splits if do_dedup else []}
    if do_dedup:
        holdout_norms: dict[str, set[str]] = {}
        holdout_sizes: dict[str, dict[str, int]] = {}
        for env in envs:
            holdout_sizes[env] = {}
            holdout_norms[env] = set()
            for hs in holdout_splits:
                ht = _fetch(clients[env], env, hs)
                holdout_sizes[env][hs] = len(ht)
                holdout_norms[env].update(normalize_instruction(t.get("instruction", "")) for t in ht)
        per_env, dstats = dedup_across_envs(per_env, holdout_norms, envs)
        dedup_info.update({
            "holdout_sizes": holdout_sizes,
            "holdout_unique_instructions": len(set().union(*holdout_norms.values())),
            "per_env": dstats,
            "holdout_overlap_removed_total": sum(d["holdout_overlap_removed"] for d in dstats.values()),
            "duplicate_removed_total": sum(d["duplicate_removed"] for d in dstats.values()),
        })
        for env in envs:
            manifest["envs"][env].update(dstats[env])
        print(f"[dedup] overlap with holdout({','.join(holdout_splits)}): removed {dedup_info['holdout_overlap_removed_total']}; "
              f"duplicates within this split: removed {dedup_info['duplicate_removed_total']}; per environment {dstats}")
    manifest["dedup"] = dedup_info
    if args.target_model:
        per_env, manifest["target_model"] = target_model_filter(per_env, args)
        print(f"[target model] {manifest['target_model']}")

    # 4-5. cap + weight expansion
    all_rows: list[dict] = []
    finals: dict[str, list[dict]] = {}
    for env in envs:
        kept = per_env[env]
        if args.max_per_env and len(kept) > args.max_per_env:
            kept = rng.sample(kept, args.max_per_env)
        w = weights.get(env, 1.0)
        noop = [t for t in kept if _truthy((t.get("meta") or {}).get("noop_passes"))]
        rest = [t for t in kept if not _truthy((t.get("meta") or {}).get("noop_passes"))]
        tw = {str(t["task_id"]): tfilter.weight(env, str(t["task_id"])) for t in kept}
        final = (expand_weighted(rest, [w * tw[str(t["task_id"])] for t in rest], rng)
                 + expand_weighted(noop, [w * tw[str(t["task_id"])] * args.noop_passes_keep for t in noop], rng))
        weighted_ids = {tid for tid, x in tw.items() if x != 1.0}
        by_weight = Counter(f"{x:g}" for x in tw.values() if x != 1.0)
        finals[env] = final
        m = manifest["envs"][env]
        m.update({"after_dedup": len(per_env[env]), "after_cap": len(kept), "weight": w,
                  "noop_passes_tasks": len(noop), "noop_passes_keep": args.noop_passes_keep,
                  "rows": len(final)})
        n_noop_rows = sum(1 for t in final if _truthy((t.get("meta") or {}).get("noop_passes")))
        m["noop_passes_rows"] = n_noop_rows
        m["task_weighted"] = len(weighted_ids)
        m["task_weighted_by_weight"] = dict(sorted(by_weight.items()))
        m["task_weighted_rows"] = sum(1 for t in final if str(t["task_id"]) in weighted_ids)
        print(f"{env}: raw={m['raw']} filtered={m['after_filter']} dedup={m['after_dedup']} cap={len(kept)} "
              f"weight={w} noop_tasks={len(noop)}→rows {n_noop_rows} task_weighted={len(weighted_ids)}"
              f"→rows {m['task_weighted_rows']} rows={len(final)} filter_dropped={m['filter_dropped']}")

    if args.step_mix:
        finals, manifest["step_mix"] = step_mix_sample(finals, args, rng)
        print(f"[step mix] {manifest['step_mix']['summary']}")
    for env in envs:
        all_rows.extend(build_rows(env, finals.get(env, []), args.split, args.agent_name, seg_first.get(env),
                                   live_first.get(env)))

    un_ex, un_w = tfilter.unmatched()
    manifest["task_filter"] = {
        "enabled": bool(tfilter),
        "sources": tfilter.sources,
        "exclude_entries": len(tfilter.exclude),
        "weight_entries": len(tfilter.weights),
        "notes_entries": len(tfilter.notes),
        "excluded_total": sum(manifest["envs"][e]["task_excluded"] for e in envs),
        "weighted_total": sum(manifest["envs"][e]["task_weighted"] for e in envs),
        "unmatched_exclude": un_ex,
        "unmatched_weight": un_w,
    }
    if tfilter:
        tf = manifest["task_filter"]
        print(f"[task filter] excluded {tf['excluded_total']} tasks, re-weighted {tf['weighted_total']} tasks; "
              f"entries that match no task of this split: exclude {len(un_ex)}, weights {len(un_w)}")

    if args.profiles:
        from pa_envs.prefs.profiles import load_profiles

        profs = load_profiles(args.profiles)
        modes = [m for m in args.profile_modes.split(",") if m]
        bad = [m for m in modes if m not in ("informed", "hidden")]
        if bad or not modes:
            raise SystemExit(f"--profile-modes accepts only informed / hidden: {args.profile_modes}")
        if not args.gold_footprint_dir or not Path(args.gold_footprint_dir).is_dir():
            raise SystemExit("--profiles needs --gold-footprint-dir: the directory with the gold write footprints "
                             f"(<env>_<split>.jsonl); got {args.gold_footprint_dir!r}")
        opps = load_gold_opportunities(args.gold_footprint_dir, envs, args.split)
        all_rows, pst = expand_profiles(all_rows, profs, opps, modes, args.profiles_per_opp_task,
                                        args.profiles_per_other_task, args.plain_frac, rng, args.tag_source_by_mode)
        manifest["profiles"] = {"file": args.profiles, "sha256_16": hashlib.sha256(Path(args.profiles).read_bytes()).hexdigest()[:16],
                                "ids": [p["id"] for p in profs], "modes": modes, **pst,
                                "rows_by_profile": dict(Counter(r["extra_info"].get("profile_id", "-") for r in all_rows))}
        print(f"[profiles] {len(profs)} profiles {modes}: {pst}")

    if not all_rows:
        raise SystemExit("no rows to write (check the split and the filters)")
    if not args.no_shuffle:
        rng.shuffle(all_rows)
    for i, r in enumerate(all_rows):
        r["extra_info"]["index"] = i

    import pandas as pd

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_parquet(out, index=False)
    manifest["total_rows"] = len(all_rows)
    manifest["rows_by_env"] = dict(Counter(r["env"] for r in all_rows))
    n_seg_rows = sum(1 for r in all_rows if r["extra_info"].get("segmented"))
    if n_seg_rows:
        manifest["segmented_rows"] = n_seg_rows
    n_live_rows = sum(1 for r in all_rows if r["extra_info"].get("live"))
    if n_live_rows:
        manifest["live_rows"] = n_live_rows
    with open(str(out) + ".manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    print(f"wrote {out} ({len(all_rows)} rows), manifest: {out}.manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
