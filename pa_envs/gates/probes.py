"""Environment quality probe: gold replay and no-op control. Every new adapter must pass this first.

Runs in-process inside the environment's own venv (no HTTP):
    cd envs && <venv>/bin/python -m pa_envs.probes --env workbench --split train --limit 200 \
        --out ../outputs/probes/workbench_train.jsonl

Each task is run as two episodes:
    gold  : reset → execute gold_actions in order → verify(gold_answer)   expected: success
    no-op : reset → verify(None) directly                                 expected: failure

A passing no-op falls into one of three classes, which must be reported separately:
    noop_legit          : the gold actions are empty (the task asks to leave the state unchanged, or only needs
                          an answer), so a passing no-op is legitimate
    noop_init_satisfied : gold is not empty, but the adapter has set init_satisfied=True in Task.meta
                          (e.g. "set the field to the value it already has"); a known, registered task defect
    noop_leak           : gold is not empty and nothing is registered, yet the no-op passes: an unknown defect
                          (verifier too lenient, etc.) that must be investigated
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import traceback
from collections import Counter

from pa_envs import core


def _now() -> float:
    """Monotonic clock. time.time and perf_counter are not used: environments such as AppWorld freeze time with
    freezegun, which freezes those two as well and turns every duration into 0."""
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def _run_gold(env: core.PAEnv, task_id: str, reset_times: list[float]) -> dict:
    ts = _now()
    env.reset(task_id)
    reset_times.append(_now() - ts)
    acts = env.gold_actions()
    if acts is None:
        return {"gold": "no_gold"}
    errors = 0
    for a in acts:
        if env.call_tool(a.name, a.arguments).error:
            errors += 1
    v = env.verify(env.gold_answer())
    return {"gold": "pass" if v.success else "fail", "gold_reward": v.reward,
            "gold_n_actions": len(acts), "gold_tool_errors": errors,
            "gold_details": v.details if not v.success else None}


def _run_noop(env: core.PAEnv, task_id: str) -> dict:
    env.reset(task_id)
    v = env.verify(None)
    return {"noop": "pass" if v.success else "fail", "noop_reward": v.reward}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    ap.add_argument("--module", default=None)
    ap.add_argument("--env-kwargs", default="{}")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--out", default=None, help="per-task results as JSONL")
    args = ap.parse_args()

    importlib.import_module(args.module or f"pa_envs.adapters.{args.env}")
    env = core.make(args.env, **json.loads(args.env_kwargs))
    tasks = env.list_tasks(args.split)
    if args.limit:
        tasks = tasks[: args.limit]
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = open(args.out, "w") if args.out else None

    stats: Counter = Counter()
    t0 = _now()
    reset_times: list[float] = []
    for i, t in enumerate(tasks):
        row: dict = {"task_id": t.task_id}
        try:
            row.update(_run_gold(env, t.task_id, reset_times))
            row.update(_run_noop(env, t.task_id))
        except Exception as e:
            row["crash"] = f"{type(e).__name__}: {e}"
            row["trace"] = traceback.format_exc(limit=4)
        stats["total"] += 1
        if "crash" in row:
            stats["crash"] += 1
        else:
            stats[f"gold_{row['gold']}"] += 1
            if row["noop"] == "pass":
                if row.get("gold_n_actions") == 0:
                    stats["noop_legit"] += 1
                elif t.meta.get("init_satisfied"):
                    stats["noop_init_satisfied"] += 1
                else:
                    stats["noop_leak"] += 1
        if out:
            out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(tasks)} {dict(stats)}", file=sys.stderr, flush=True)
    env.close()
    if out:
        out.close()

    n = max(stats["total"], 1)
    with_gold = stats["gold_pass"] + stats["gold_fail"]
    reset_times.sort()
    summary = {
        "env": args.env, "split": args.split, "tasks": stats["total"],
        "crash": stats["crash"],
        "gold_pass_rate": round(stats["gold_pass"] / with_gold, 4) if with_gold else None,
        "no_gold": stats["gold_no_gold"],
        "noop_leak_rate": round(stats["noop_leak"] / n, 4),
        "noop_init_satisfied_rate": round(stats["noop_init_satisfied"] / n, 4),
        "noop_legit_rate": round(stats["noop_legit"] / n, 4),
        "reset_p50_ms": round(reset_times[len(reset_times) // 2] * 1000, 2) if reset_times else None,
        "wall_s": round(_now() - t0, 1),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
