"""Effective steps of a task: its write steps plus the read steps the writes depend on.

The count is decided by a program, from the gold sequence and the text each gold step returns when it is replayed:
  A write call: its name is in meta.write_tools (without that list, the verb regex below decides).
  A read call i is "necessary" when one of these holds:
    (a) it fetches a value: the text returned by i contains a "value to fetch" that no earlier read has returned
        (a value is credited only to the first read that returns it). A value to fetch is a string leaf (each item
        of a list) among the arguments of a write call after i, at least 4 characters long, not purely numeric, and
        not present in the instruction (a value the instruction already gives needs no lookup).
    (b) it is a direct lookup: one of the string arguments of i equals the value of an argument whose key ends in
        "id" in a write call after i (the object being written is looked up directly).
  Not counted: a repeated query with the same name and arguments as an earlier read; a query whose return value no
  later write uses.
eff_steps = number of writes + number of necessary reads. Without replay outputs only (b) is used, and the result
carries outputs=False.
"""
from __future__ import annotations

import json
import re

_SPLIT = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _SPLIT.sub(" ", str(s)).strip().lower()


def _leaves(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _leaves(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _leaves(v)


def _id_values(args: dict) -> set[str]:
    out = set()
    for k, v in (args or {}).items():
        if str(k).lower().endswith("id") or str(k).lower().endswith("ids"):
            out |= {_norm(s) for s in _leaves(v) if str(s).strip()}
    return out


def _is_write_name(name: str, write_tools) -> bool:
    if write_tools:
        return name in write_tools
    tail = name.split("__")[-1].split(".")[-1]
    return bool(re.search(r"(send|reply|forward|create|add|delete|remove|update|edit|move|cancel|reschedule|share|pay|"
                          r"download|change|post|schedule|reserve|transfer|approve|place_order|mark|set|save|book)",
                          tail, re.I))


def analyze(gold: list[dict], instruction: str = "", write_tools=None, outputs: list[str] | None = None) -> dict:
    """Returns {steps, writes, necessary_reads: [{idx, why}], eff_steps, outputs}. outputs has the length of gold (the
    texts returned when gold is replayed)."""
    ins = _norm(instruction)
    wt = set(write_tools or [])
    is_w = [_is_write_name(a.get("name", ""), wt) for a in gold]
    have_out = outputs is not None and len(outputs) == len(gold)
    outs = [_norm(o) for o in outputs] if have_out else None
    seen_calls, credited, nec = set(), set(), []
    for i, a in enumerate(gold):
        if is_w[i]:
            continue
        key = (a.get("name"), json.dumps(a.get("arguments") or {}, sort_keys=True, ensure_ascii=False))
        if key in seen_calls:
            continue
        seen_calls.add(key)
        later_w = [gold[j] for j in range(i + 1, len(gold)) if is_w[j]]
        if not later_w:
            continue
        why = None
        if have_out:
            want = {_norm(s) for w in later_w for s in _leaves(w.get("arguments") or {})}
            want = {s for s in want if len(s) >= 4 and not s.replace(".", "").isdigit() and s not in ins}
            got = {s for s in want if s in outs[i] and s not in credited}
            if got:
                credited |= got
                why = "value:" + sorted(got)[0][:40]
        if why is None:
            mine = {_norm(s) for s in _leaves(a.get("arguments") or {}) if str(s).strip()}
            hit = mine & set().union(*(_id_values(w.get("arguments") or {}) for w in later_w))
            if hit:
                why = "lookup:" + sorted(hit)[0][:40]
        if why:
            nec.append({"idx": i, "name": a.get("name"), "why": why})
    n_w = sum(is_w)
    return {"steps": len(gold), "writes": n_w, "necessary_reads": nec, "eff_steps": n_w + len(nec),
            "outputs": have_out}


def replay_outputs(env, task: dict) -> list[str] | None:
    """Replays gold (a segmented task opens its segments through SegRun) and collects the text each step returns;
    returns None when the replay fails."""
    from .segment_tasks import SegRun
    gold = task.get("gold_actions") or []
    try:
        if task.get("segments"):
            run = SegRun(env, task)
            outs = []
            for si, s in enumerate(task["segments"]):
                if si:
                    run.start_segment(si)
                for a in gold[s["gold_range"][0]:s["gold_range"][1]]:
                    outs.append(env.call_tool(a["name"], a["arguments"]).output)
            return outs if len(outs) == len(gold) else None
        env.reset(task["task_id"])
        return [env.call_tool(a["name"], a["arguments"]).output for a in gold]
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    """Replays every task of the task pool and writes one row per task (task_id, sha256 of its gold, the result of
    analyze) to --out.
        python -m pa_envs.evolve.eff_steps --pool <pool directory> --out <eff_steps.jsonl>"""
    import argparse
    import hashlib
    from pathlib import Path
    from .registry import load_authority_groups, make_env
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "pa_world" / "tasks" / "eff_steps.jsonl"))
    ap.add_argument("--pool", default=None, help="pool directory (default: pa_world/tasks)")
    a = ap.parse_args()
    # one environment per group of tasks with the same cap_roots: versions of an app with the same name cannot share
    # an environment, otherwise the gold replay of some tasks returns no output
    groups = load_authority_groups(**({"root": a.pool} if a.pool else {}),
                                   statuses=("active", "retired", "superseded", "duplicate"))
    rows: dict[str, dict] = {}
    n_fail = 0
    for g in groups:
        env = make_env(g["tasks"], g["caps"], include_pool=False)
        for t in g["tasks"]:
            outs = replay_outputs(env, t)
            n_fail += outs is None
            r = analyze(t.get("gold_actions") or [], t.get("instruction") or "", (t.get("meta") or {}).get("write_tools"),
                        outs)
            sha = hashlib.sha256(json.dumps(t.get("gold_actions") or [], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            rows[t["task_id"]] = {"task_id": t["task_id"], "gold_sha256": sha, **r}
        env.close()
    with open(a.out, "w", encoding="utf-8") as fh:
        for tid in sorted(rows):
            fh.write(json.dumps(rows[tid], ensure_ascii=False) + "\n")
    print(json.dumps({"n": len(rows), "groups": len(groups), "replay_fail": n_fail, "out": a.out}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
