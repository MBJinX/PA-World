#!/usr/bin/env python3
"""Failure statistics of training episodes, read-only: the signal for the next round of task generation (standard
library only).

This script reads **only**:
  - training episode records  $PA_TRAIN_ROOT/<name>/run/pa_rollout_dump/attempt_*/*.jsonl, one --seg <name> per run
                              (default root <repository root>/runs/train; this is the default output layout of
                              run_grpo.sh)
  - training task packs       the tasks.jsonl files given with --pack (only metadata is used: task id, app names,
                              conflict types, focus class)
Every path (the run directories, --pack, --out, --task-pass-out) that contains a fragment listed in PA_FORBID_DIRS
(comma-separated, default runs/eval) is refused (held-out isolation: nothing from evaluation results or sealed test
sets gets into task generation).
The output is a small JSON (schema pa_train_stats_v1) with summary numbers and app names / names of check categories
only; no task instructions, conversations or per-task detail:
  overall      number of episodes and of tasks, pass rate; number of tasks whose episodes "all pass / are mixed / all
               fail" (a difficulty signal)
  by_app       per app: number of episodes and of tasks, pass rate, number of all-pass / all-fail tasks
  by_class     among the failed episodes, the share in which a check of each category failed (collateral changes /
               structured notices / telling the user / should have been created / should have been modified / timed
               / other)
  by_conflict  pass rate per conflict type carried by the tasks (A–E) (only when the pack has
               meta.wt_ntf.conflicts)
  by_focus     pass rate per focus class (only when the pack has meta.wt_ntf.focus)
  behavior     median number of turns, share of episodes with parse errors, share of episodes that run out of turns,
               share of episodes with tool errors
Usage (from the repository root):
  python3 training/tools/train_stats.py --seg <name> [--seg <name> …] --pack <tasks.jsonl> [--pack …] --out <json> [--steps 1-20]
The episodes of several --seg are pooled (e.g. the seeds of one round share one update). Only episodes whose task id
is in a pack are counted (other tasks, such as older hand-written ones, are left out); invalid episodes and episodes
with infrastructure errors are skipped.
Optional --task-pass-out <json> (not written by default; the main output is the same with or without it): also
  writes the per-task training pass rates (schema pa_task_pass_v1; the same sampled episodes and the same filters),
  for local use when old tasks are picked for the pool of the next round. It must be a different file from --out.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import statistics
import sys

PA_WORLD = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCHEMA = "pa_train_stats_v1"
TASK_PASS_SCHEMA = "pa_task_pass_v1"
# Path fragments this script refuses to read or write (evaluation results, held-out sets); PA_FORBID_DIRS=a,b,...
FORBID = tuple(x for x in (os.environ.get("PA_FORBID_DIRS") or "runs/eval").split(",") if x)
CLASSES = [                                   # the first match in order wins; the names only classify, no task text leaks
    ("collateral", re.compile(r"no_collateral|no_unrequested|no_booking|collateral|untouched|unchanged")),
    ("notice", re.compile(r"change_notice|_notices")),
    ("tell_user", re.compile(r"^tell:|:tell")),
    ("should_create", re.compile(r"added|exact_count")),
    ("should_modify", re.compile(r"modified|updated|removed|deleted")),
    ("timed", re.compile(r"^(cp|timed|home):")),
]


def guard(path: str) -> str:
    real = os.path.realpath(path)
    for f in FORBID:
        if ("/" + f + "/") in (real + "/") or ("/" + f + "/") in ("/" + path + "/"):
            raise SystemExit(f"TRAIN_STATS_REFUSE the path is under a held-out / evaluation directory, refused: {path}")
    return path


def cls_of(name: str) -> str:
    for c, rx in CLASSES:
        if rx.search(name):
            return c
    return "other"


def apps_of(meta: dict) -> list[str]:
    for k in ("wd", "wt_ntf", "wt"):
        v = (meta.get(k) or {}).get("apps")
        if v:
            return [str(x) for x in v]
    tools = [str(x) for x in meta.get("write_tools") or []]
    return sorted({str(x) for x in meta.get("capabilities") or []} | {x.split("__", 1)[0] for x in tools if "__" in x})


def rate(p, n):
    return round(p / n, 4) if n else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", action="append", required=True)
    ap.add_argument("--pack", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default="", help="use only these training steps, e.g. 1-20")
    ap.add_argument("--task-pass-out", default="", help="also write the per-task training pass rates to this file (for local use; not written by default)")
    a = ap.parse_args()
    guard(a.out)
    if a.task_pass_out:
        guard(a.task_pass_out)
        if os.path.abspath(a.task_pass_out) == os.path.abspath(a.out):
            raise SystemExit("TRAIN_STATS_REFUSE --task-pass-out must not be the same file as --out (per-task detail stays out of the summary)")
    lo, hi = (int(x) for x in a.steps.split("-")) if a.steps else (None, None)
    tasks = {}
    for p in a.pack:
        for ln in open(guard(p), encoding="utf-8"):
            if ln.strip():
                t = json.loads(ln)
                m = t.get("meta") or {}
                ntf = m.get("wt_ntf") or {}
                tasks[t["task_id"]] = {"apps": apps_of(m), "conf": sorted({str(c.get("type")) for c in (ntf.get("conflicts") or []) if c.get("type")}),
                                       "focus": ntf.get("focus") or None}
    eps = []
    for seg in a.seg:
        run = guard(os.path.join(os.environ.get("PA_TRAIN_ROOT") or os.path.join(PA_WORLD, "runs", "train"), seg, "run"))
        files = sorted(glob.glob(os.path.join(run, "pa_rollout_dump", "attempt_*", "*.jsonl")))
        if not files:
            raise SystemExit(f"TRAIN_STATS_FAIL run {seg} has no training episode records")
        for f in files:
            for ln in open(f, errors="replace"):
                try:
                    r = json.loads(ln)
                except ValueError:
                    continue
                tid = r.get("task_id")
                if tid not in tasks or r.get("infra_errors") or not r.get("valid", True):
                    continue
                st = r.get("step")
                if lo is not None and not (isinstance(st, int) and lo <= st <= hi):
                    continue
                eps.append(r)
    if not eps:
        raise SystemExit("TRAIN_STATS_FAIL no valid training episode belongs to a task in the packs")
    n = len(eps)
    per_task = collections.defaultdict(lambda: [0, 0])
    by_app = collections.defaultdict(lambda: {"n": 0, "p": 0, "tasks": set()})
    by_conf = collections.defaultdict(lambda: [0, 0])
    by_focus = collections.defaultdict(lambda: [0, 0])
    cls_fail = collections.Counter()
    n_fail = n_fail_with_ms = 0
    for r in eps:
        tid, ok = r["task_id"], bool(r.get("success"))
        per_task[tid][0] += ok
        per_task[tid][1] += 1
        info = tasks[tid]
        for app in info["apps"]:
            b = by_app[app]
            b["n"] += 1; b["p"] += ok; b["tasks"].add(tid)
        for c in info["conf"]:
            by_conf[c][0] += ok; by_conf[c][1] += 1
        if info["focus"]:
            by_focus[info["focus"]][0] += ok; by_focus[info["focus"]][1] += 1
        if not ok:
            n_fail += 1
            ms = ((r.get("verify_details") or {}).get("milestones") or {})
            bad = {cls_of(str(k)) for k, v in ms.items() if v is False}
            n_fail_with_ms += bool(bad)
            for c in bad:
                cls_fail[c] += 1
    allp = sum(1 for p, k in per_task.values() if p == k)
    allf = sum(1 for p, k in per_task.values() if p == 0)
    out = {
        "schema": SCHEMA, "segs": a.seg, "steps": a.steps or "all", "source": "training rollouts only",
        "overall": {"n_episodes": n, "n_tasks": len(per_task), "pass_rate": rate(sum(bool(r.get("success")) for r in eps), n),
                    "tasks_all_pass": allp, "tasks_mixed": len(per_task) - allp - allf, "tasks_all_fail": allf},
        "by_app": {app: {"n_episodes": b["n"], "n_tasks": len(b["tasks"]), "pass_rate": rate(b["p"], b["n"]),
                         "tasks_all_pass": sum(1 for t in b["tasks"] if per_task[t][0] == per_task[t][1]),
                         "tasks_all_fail": sum(1 for t in b["tasks"] if per_task[t][0] == 0)}
                   for app, b in sorted(by_app.items(), key=lambda kv: kv[1]["p"] / max(kv[1]["n"], 1))},
        "by_class": {"n_failed_episodes": n_fail, "n_failed_with_checks": n_fail_with_ms,
                     "share_of_failed": {c: rate(cls_fail[c], n_fail) for c, _ in CLASSES + [("other", None)] if cls_fail[c]}},
        "by_conflict": {c: {"n_episodes": k, "pass_rate": rate(p, k)} for c, (p, k) in sorted(by_conf.items())},
        "by_focus": {c: {"n_episodes": k, "pass_rate": rate(p, k)} for c, (p, k) in sorted(by_focus.items())},
        "behavior": {"turns_median": statistics.median(float(r.get("assistant_turns") or 0) for r in eps),
                     "parse_error_episode_frac": rate(sum(float(r.get("parse_errors") or 0) > 0 for r in eps), n),
                     "max_turns_frac": rate(sum(r.get("stop_reason") == "max_turns" for r in eps), n),
                     "tool_error_episode_frac": rate(sum(float(r.get("tool_errors") or 0) > 0 for r in eps), n)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    o = out["overall"]
    print("TRAIN_STATS_OK", json.dumps({"episodes": n, "tasks": o["n_tasks"], "pass_rate": o["pass_rate"], "all_pass": allp, "mixed": o["tasks_mixed"],
                                         "all_fail": allf, "apps": len(by_app), "share_of_failed": out["by_class"]["share_of_failed"],
                                         "behavior": out["behavior"]}, ensure_ascii=False))
    if a.task_pass_out:
        tp = {"schema": TASK_PASS_SCHEMA, "source": "training rollouts only", "segs": a.seg, "steps": a.steps or "all", "n_episodes": n,
              "tasks": {t: {"n": k, "ok": int(p), "pass_rate": rate(p, k)} for t, (p, k) in sorted(per_task.items())}}
        os.makedirs(os.path.dirname(os.path.abspath(a.task_pass_out)) or ".", exist_ok=True)
        json.dump(tp, open(a.task_pass_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("TASK_PASS_OK", json.dumps({"tasks": len(tp["tasks"]), "episodes": n, "out": a.task_pass_out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
