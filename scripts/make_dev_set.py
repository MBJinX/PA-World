#!/usr/bin/env python3
"""Regenerate the public development set `data/dev/live_dev.jsonl` from code (deterministic).

9 task families x 3 difficulty tiers (L1-L3) x N instances, event-driven ("dynamic") version only.
Seven families are the ones used for training in our experiments; `live_bills` and `live_triage` were held out
as whole families (split_hint = "unseen"). Every generated task is self-checked before it is written:
reference policy scores 1, no-op scores 0, an extra unrequested action scores 0, and every built-in
counter-example ("negative") scores 0.

    python scripts/make_dev_set.py --out data/dev/live_dev.jsonl            # default: 2 per (family, tier)
    python scripts/make_dev_set.py --per-cell 5 --out /tmp/bigger_dev.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SEED = 20261129          # public dev-set seed; disjoint from every seed/index range used for our held-out tests
IDX0 = 9000              # instance index offset for the public dev set
TAG = "pub"
# Instances skipped on purpose: one of their user messages is word-for-word identical to a message in one of our
# private test tasks (a short template sentence). Skipping keeps the public set strictly disjoint from them.
SKIP = {("live_desk", "d2", 9000), ("live_desk", "d4", 9000)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/dev/live_dev.jsonl")
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--families", default="", help="comma separated; default all 9")
    a = ap.parse_args()

    from pa_envs.live import families as F
    from pa_envs.live.reference import validate
    from pa_envs.evolve.registry import make_env

    fams = [f for f in a.families.split(",") if f] or list(F.SPLIT)
    rows, bad = [], []
    for fam in fams:
        for tier, level in F.U1_TIER_LEVEL[fam].items():
            idxs = [i for i in range(IDX0, IDX0 + a.per_cell + len(SKIP)) if (fam, level, i) not in SKIP][:a.per_cell]
            for i in idxs:
                dyn, _sta, _b = F.build(fam, level, i, SEED, tag=TAG, tier=tier)
                env = make_env(tasks=[dyn], include_pool=False)
                v = validate(env, dyn)
                rec = {"task_id": dyn["task_id"], "family": fam, "tier": tier, "level": level,
                       "split_hint": F.SPLIT[fam], "ok": v["ok"], "n_negatives": v["n_negatives"],
                       "problems": v["problems"]}
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                # the turn budget of protocol v3 is max(30, 2 x (reference tool calls + wake-ups) + 10)
                dyn["meta"]["gold_n_actions"] = len(v["gold"])
                (rows if v["ok"] else bad).append(dyn)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for t in rows:
            f.write(json.dumps(t, ensure_ascii=False, sort_keys=True) + "\n")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    print(f"wrote {len(rows)} tasks to {out} (sha256 {sha[:16]}), dropped {len(bad)} that failed self-check")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
