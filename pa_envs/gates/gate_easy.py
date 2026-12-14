"""The "too easy" gate: tasks that are too easy are not wanted - the target model is of the Qwen3.8-27B class, and
easy tasks waste training resources.

A strong model solves the task blind (only the task instruction and the tools, as in gate_harden.solve_once) k times
(default 3); if **all k attempts succeed** the task is marked too_easy: it still enters the pool (still usable for
sealed test sets and regression tests), but registry.training_tasks / load_pool(for_training=True) skip it when the
training task bank is exported. The loop stops at the first failed attempt (no need to run all k), so hard tasks are
in fact cheaper.

The preferred strong model is any local or hosted model behind an OpenAI-compatible endpoint; summary["llm"]
records which one was used.

Run standalone:
    python -m pa_envs.evolve.gate_easy --tasks <jsonl> \
        --base-url http://127.0.0.1:8000/v1 --model <model> --no-thinking --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pa_envs.evolve.registry import is_too_easy, mark_too_easy

EASY_K = 3


def easy_one(env, task: dict, llm, *, k: int = EASY_K, max_steps: int = 20, temperature: float = 0.7) -> dict:
    from pa_envs.gates.gate_harden import solve_once
    runs = []
    for i in range(k):
        r = None
        for _ in range(2):  # retry once on an API error (gateway 401/400); not counted as a failed attempt
            try:
                r = solve_once(env, task, llm, max_steps=max_steps, temperature=temperature)
                break
            except Exception as e:  # noqa: BLE001
                r = {"error": f"{type(e).__name__}: {e}"[:200], "success": False}
        runs.append({kk: r.get(kk) for kk in ("success", "progress", "n_calls", "n_write_calls", "failed", "error")})
        if not r.get("success"):
            break
    n_ok = sum(bool(r.get("success")) for r in runs)
    if any(r.get("error") for r in runs) and n_ok < k:
        verdict = "error"
    else:
        verdict = "too_easy" if n_ok == k else "keep"
    return {"task_id": task["task_id"], "verdict": verdict, "n_ok": n_ok, "n_runs": len(runs), "runs": runs}


def mark_easy(tasks: list[dict], llm, *, caps: list | None = None, k: int = EASY_K, max_steps: int = 20,
              temperature: float = 0.7, workers: int = 1, out_dir: str | Path | None = None,
              env_factory=None, done: dict | None = None) -> dict:
    """Returns {tasks: the marked tasks (order unchanged), rows, summary}. With workers>1 each thread has its own
    environment instance. env_factory(tasks) -> env; if not given, registry.make_env(tasks, caps, include_pool=False)
    is used. done: existing results (task_id → row), for resuming an interrupted run."""
    from pa_envs.evolve.registry import make_env
    t0 = time.time()
    fac = env_factory or (lambda ts: make_env(ts, list(caps or []), include_pool=False))
    local = threading.local()
    rows: dict[str, dict] = dict(done or {})
    lock = threading.Lock()
    out = Path(out_dir) if out_dir else None
    u0 = dict(getattr(llm, "usage", {}) or {})

    def one(t):
        if t["task_id"] in rows:
            return
        env = getattr(local, "env", None)
        if env is None:
            env = local.env = fac(tasks)
        r = easy_one(env, t, llm, k=k, max_steps=max_steps, temperature=temperature)
        with lock:
            rows[t["task_id"]] = r
            print(json.dumps({x: r[x] for x in ("task_id", "verdict", "n_ok", "n_runs")}), flush=True)
            if out:
                out.mkdir(parents=True, exist_ok=True)
                (out / "easy_rows.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    with ThreadPoolExecutor(max(1, workers)) as ex:
        list(ex.map(one, tasks))
    name = getattr(llm, "model", getattr(llm, "name", "?"))
    marked = []
    for t in tasks:
        r = rows.get(t["task_id"]) or {}
        marked.append(mark_too_easy(t, {"llm": name, "k": k}) if r.get("verdict") == "too_easy" and not is_too_easy(t)
                      else t)
    u1 = dict(getattr(llm, "usage", {}) or {})
    summary = {"n_tasks": len(tasks), "verdicts": dict(Counter(r.get("verdict") for r in rows.values())),
               "too_easy_ids": sorted(tid for tid, r in rows.items() if r.get("verdict") == "too_easy"),
               "llm": name, "k": k, "max_steps": max_steps, "wall_s": round(time.time() - t0, 1),
               "usage": {kk: u1.get(kk, 0) - u0.get(kk, 0) for kk in u1}}
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "easy_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"tasks": marked, "rows": rows, "summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--caps", nargs="*", default=[])
    ap.add_argument("--k", type=int, default=EASY_K)
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default=None)
    from pa_envs.evolve.llm import add_llm_args, llm_from_args
    add_llm_args(ap)
    args = ap.parse_args()
    from pa_envs.evolve.registry import load_capability, read_jsonl
    tasks = [t for p in args.tasks for t in read_jsonl(p)]
    caps = [load_capability(c) for c in args.caps]
    llm = llm_from_args(args, log_dir=(Path(args.out) / "llm_logs") if args.out else None)
    res = mark_easy(tasks, llm, caps=caps, k=args.k, max_steps=args.max_steps, workers=args.workers, out_dir=args.out)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
