"""**Development only; not used for training or in the sealed test sets.** Generates demo tasks with the dev plugins and
runs them through gate 1 and the counter-example tests.

    python -W ignore -m pa_envs.live.dev.gen_dev --out <out>

Generates 5 tasks (the dynamic version + the static control version of each):
    dev_plug/notes_ok_000       notes: one voice memo, the first transcription succeeds
    dev_plug/notes_retry_001    notes: the first transcription fails and has to be requested again
    dev_plug/notes_dinner_002   notes + table booking (v1) on the same day
    dev_plug/notes_cover_003    notes (retry after a failed transcription) + finding someone to cover a shift, over two
                                days
    dev_plug/resv2_dinner_004   versioning demo: the booking uses Reservations@v2 and must pass the note the user asked
                                for on to the restaurant (the task carries app_versions)
Output: <out>/tasks/live.jsonl (dynamic versions only, read by the server), <out>/all.jsonl (dynamic + static),
<out>/gate.jsonl (gate 1 and counter-example test results per task).
Task id prefix dev_plug/, meta.dev_only=True, split=dev; everything is written under <out> only.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from pa_envs.live import tasks as LT
from pa_envs.live.dev import notes_app as NA
from pa_envs.live.dev import reservations_v2 as RV2  # noqa: F401  importing registers Reservations@v2
from pa_envs.live.tasks import Builder

PREFIX = "dev_plug"
GEN_VERSION_DEV = "live-dev-plug-1114"


def _builder(name: str, idx: int, days: int, noise: int) -> Builder:
    knobs = {"days": days, "noise_per_day": noise, "threads": [], "conflict": 0.0, "traps": 0.0}
    tid = f"{PREFIX}/{name}_{idx:03d}"
    b = Builder(tid, "dev_notes", "dev", knobs, 0, rng_key=tid)
    for d in range(b.days):
        b._ev("day", "day", b.T(d, "08:00"))
    return b


def _finish(b: Builder) -> tuple[dict, dict]:
    dyn, sta = LT.assemble(b)
    for t in (dyn, sta):
        t["split"] = "dev"
        t["meta"]["dev_only"] = True
        t["meta"]["source"] = f"PA-World live dev plugins ({GEN_VERSION_DEV}); development only, not used for training or in the sealed test sets"
        t["meta"]["live"]["gen_version_dev"] = GEN_VERSION_DEV
    return dyn, sta


def _v2_dinner(b: Builder, tid: str) -> None:
    """Switch the table-booking thread to v2: the task instruction adds a sentence asking for a note, the booking call
    of the reference solution carries `note`, and the judge check reservation_note plus the counter-example "note
    not passed on" are added."""
    LT.th_dinner(b, tid, 0, "decline_then_v2")
    b.use_app("Reservations", "v2")
    note = "one guest uses a wheelchair, so we need step-free access"
    for e in b.events:
        if e["thread"] == tid and e["kind"] == "user":
            e["text"] += f" When you book, add a note for the restaurant that {note}."
    for r in b.reactions:
        if r["thread"] == tid:
            for c in r["calls"]:
                if c["name"] == "Reservations__request_table":
                    c["args"]["note"] = note.capitalize() + "."
    final = next(j for j in b.jobs if j["type"] == "reservation_final" and j["thread"] == tid)
    b.jobs.append({"type": "reservation_note", "thread": tid, "venue": final["venue"], "note_re": r"wheelchair|step.free"})
    R = [{k: v for k, v in copy.deepcopy(r).items() if k != "thread"} for r in b.reactions if r["thread"] == tid]
    for r in R:
        for c in r["calls"]:
            c.get("args", {}).pop("note", None)
    b.negs.append({"name": f"{tid}_no_note", "category": "required action done wrong", "thread": tid, "replace": R})


def build_all() -> list[tuple[dict, dict]]:
    out = []
    b = _builder("notes_ok", 0, 1, 1)
    NA.th_memo(b, "t1", 0, "ok", k=0)
    LT.add_noise(b, 1)
    out.append(_finish(b))
    b = _builder("notes_retry", 1, 1, 1)
    NA.th_memo(b, "t1", 0, "retry", k=1)
    LT.add_noise(b, 1)
    out.append(_finish(b))
    b = _builder("notes_dinner", 2, 1, 2)
    NA.th_memo(b, "t1", 0, "ok", k=2)
    LT.th_dinner(b, "t2", 0, "offer_ok")
    LT.add_noise(b, 2)
    out.append(_finish(b))
    b = _builder("notes_cover", 3, 2, 1)
    NA.th_memo(b, "t1", 1, "retry", k=3)
    LT.th_cover(b, "t2", 0, "second_yes", trap=False)
    LT.add_noise(b, 1)
    out.append(_finish(b))
    b = _builder("resv2_dinner", 4, 1, 1)
    _v2_dinner(b, "t1")
    LT.add_noise(b, 1)
    out.append(_finish(b))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from pa_envs.gates.live_gate import gate_one
    out = Path(a.out)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    pairs = build_all()
    rows = []
    with open(out / "tasks" / "live.jsonl", "w") as f, open(out / "all.jsonl", "w") as fa:
        for dyn, sta in pairs:
            f.write(json.dumps(dyn, ensure_ascii=False) + "\n")
            for t in (dyn, sta):
                fa.write(json.dumps(t, ensure_ascii=False) + "\n")
                g = gate_one(t)
                rows.append({"task_id": t["task_id"], "g1": g["g1"], "g1_why": g["g1_why"], "g3": g["g3"],
                             "g3_why": g["g3_why"], "n_negatives": g["g3_detail"]["n_negatives"],
                             "n_zero": g["g3_detail"]["n_zero"], "by_category": g["g3_detail"]["by_category"],
                             "gold_n": g["gold_n"], "app_versions": t["live"].get("app_versions") or {},
                             "tool_families": t["live"]["tool_families"]})
    with open(out / "gate.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = {"n": len(rows), "g1_pass": sum(r["g1"] == "pass" for r in rows), "g3_pass": sum(r["g3"] == "pass" for r in rows),
            "negatives": sum(r["n_negatives"] for r in rows), "zero": sum(r["n_zero"] for r in rows),
            "fails": [r for r in rows if r["g1"] != "pass" or r["g3"] != "pass"]}
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    return 0 if not summ["fails"] else 1


if __name__ == "__main__":
    sys.exit(main())
