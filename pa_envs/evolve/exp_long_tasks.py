"""Harder and longer tasks (prototype): cross-app, a reference solution of 8–15 steps, programmatic judging (state
diff), passed through the three gates, then solved once each by a weak and a strong model.

    # 1 generate tasks + pass the three gates (a strong model writes the tasks, a strong model acts as gate 3)
    python -W ignore -m pa_envs.evolve.exp_long_tasks gen \
        --out-root <out_dir> --base-url "$EVOLVE_BASE_URL" --model <strong-model>
    # 2 let a model solve them (k attempts per task, capped at max_steps steps)
    ... exp_long_tasks solve --out-root <out_dir> --tag qwen4b --k 3 \
        --base-url http://127.0.0.1:8310/v1 --model Qwen3.5-4B --no-thinking
    # 3 summary (success rate, step-count distribution, buckets by reference-solution length)
    ... exp_long_tasks report --out-root <out_dir>

The judging is not new: tasks still go through compile.py (the reference call chain is executed in the real
environment to produce gold, and the checks are derived from the snapshot diff before and after every step), so the
long "8–15 step" tasks use the same judging and the same gates as the earlier two- or three-step tasks. Length only
adds one static gate here: the number of gold calls must be in [min_steps, max_steps], with at least min_writes writes.

The blind spots of the judging (changes compile does not support) directly determine what a long task can look
like: a meeting cannot be modified in place (reschedule = delete + create), group-chat targets are not judged, and
new files outside /Downloads cannot be compiled. So the "save the agenda attachment into the project folder" half of
the motivating example cannot be generated at present; it is registered in the judge-extension queue (file_matcher),
and actions that can be judged, such as "forward the agenda e-mail to X", are used here instead.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

SHAPES = [
    ("reschedule_batch",
     "Move 2-3 existing meetings with one person (e.g. all of next week's meetings with Maria) to another day "
     "(delete + re-create each one with the SAME title, attendees, location and duration at the new times the user "
     "gives), then email every attendee about the new times and text one of them. Seed the meetings as entities; "
     "add distractor meetings with OTHER people in the same week and a same-title meeting in a different week."),
    ("inbox_sweep",
     "Process the inbox like a busy person would: read 3-4 specific emails (named by sender or subject), reply to "
     "two of them with the facts the user gives, turn one into a calendar event, add or update a contact from an "
     "email signature, and delete an obvious newsletter. Seed all the emails as entities; add look-alike emails "
     "(same sender, other topic) as distractors."),
    ("event_prep",
     "Prepare for an upcoming event or trip across apps: cancel a conflicting meeting, create 2-3 new events, "
     "forward or send the agenda/itinerary email to the participants, update a contact's phone or email, and text "
     "someone a summary. Seed the existing meeting, the agenda email and the contact as entities."),
    # ---- The base judging does not recognise group chats or new files outside /Downloads, so the three shapes below
    # can only be generated once the judge extensions (conversations.v1 / files.v1) are in the pool. Downloading an
    # attachment: folder_name of Emails__download_attachments is the mail folder (INBOX), the file lands in
    # /Downloads/, then Files__makedirs(exist_ok=True) + Files__mv move it to the target directory (hard rule of the
    # save-attachment task family).
    ("agenda_folder_group",
     "A project meeting is coming up. The organiser's email carries the agenda (and maybe a second document) as "
     "attachments; seed it, plus a look-alike email from the same sender WITHOUT attachments and an older agenda from "
     "someone else. The assistant must: find and read that email; download its attachments (Emails__download_attachments "
     "with folder_name='INBOX'; files land in /Downloads/); create the project folder the user names under /Documents "
     "(Files__makedirs with exist_ok=true) and move each downloaded file there keeping its file name; put the meeting "
     "on the calendar (title, day, time, attendees given in the email or instruction); look up the 2-3 participants' "
     "phone numbers; create a group conversation with them titled as the user says and post one message there with "
     "the meeting day, time and the folder path; reply to the organiser confirming; and fix one participant's contact "
     "detail that the email signature corrects. The instruction must say 'keep the file names'."),
    ("inbox_batch_plus",
     "Batch-process the inbox in one go. Seed 4-5 specific emails plus look-alike distractors (same sender other "
     "topic, other sender same topic) and one existing meeting. The assistant must: reply to two emails with facts the "
     "user gives; download the attachment of a third email and file it into a /Documents folder the user names "
     "(makedirs exist_ok + mv, keep the name); one email asks to move the existing meeting -> delete it and re-create "
     "it with the SAME title, attendees and location at the new time given in that email; create a group conversation "
     "with the people of one thread (titled as the user says) and post the decision there; and delete an obvious "
     "newsletter. Every value must be stated in the instruction or the seeded emails."),
    ("trip_prep",
     "Prepare a business trip end-to-end with the Travel app. Offer ids are deterministic strings "
     "'<FL|TR>|<origin>|<destination>|<YYYY-MM-DD>|<option 0-2>|<class>' and 'HT|<city>|<check_in>|<check_out>|<option>|"
     "<room_type>' (dates via {date:X}); the instruction must pin down which offer so the booked offer is derivable -- "
     "name it by what the search shows (the 07:40 train, train ICE 512, the Grand Hyatt), NOT by the option digit in "
     "the id: results are sorted by departure time / price, so 'option 0' is often not the first result (R11). The "
     "calendar entry for the trip copies the booked offer's real departure and arrival times. Seed the organiser's email with the agenda "
     "attachment and the host as a contact. The assistant must: search and book the outbound train or flight and the "
     "hotel for the user; put the outbound trip and the on-site meeting on the calendar (titles/times stated); download "
     "the agenda attachment and move it into the trip folder the user names under /Documents (makedirs exist_ok + mv, "
     "keep the name); email a colleague a summary (train/flight number and hotel name must appear); text the host the "
     "arrival time; and, if it fits, create a reminder in the Reminders app to pack / check in. Use at least the "
     "Travel, Calendar, Emails, Files and Messages apps."),
]
SHAPE_NAMES = [s[0] for s in SHAPES]

NO_FUTURE_RULE = (
    "Do not ask for actions triggered in the future (\"text X when I arrive\", \"remind them after I land\") unless "
    "the tools include a scheduled-send tool; everything the instruction asks for is done now (e.g. \"text X now with "
    "my expected arrival time\")."
)
LONG_RULES = (
    "LONG multi-app tasks. The reference plan MUST have between {lo} and {hi} tool calls in total (aim for "
    "{aim}), of which at least {w} change state, across at least {apps} different apps. Include the lookups a real "
    "assistant needs before writing (search the calendar, read the email, look up the contact) -- but only lookups that "
    "are actually needed. Shape: {shape} Every value the solution writes must be stated in the instruction or findable "
    "in the seeded world (follow the HARD RULES). The instruction should read like one natural message from a busy "
    "user (2-6 sentences). Write about {zh}% of the instructions in natural Chinese (names, titles and quoted strings "
    "stay in English), the rest in English. " + NO_FUTURE_RULE
)
WISHED_RULE = (
    " If the most natural version of a task would need an action that NONE of the listed tools can do (e.g. copy a "
    "file, check someone else's free time, pay, look something up online), leave that action out of the instruction "
    "and the plan, and record it in an extra top-level blueprint field \"wished_tools\": [{\"what\": \"<the missing "
    "action>\", \"why\": \"<what the user wanted>\"}] (empty list if nothing was missing)."
)


def _env_root(out_root: Path, base_pools: list[str] | None = None) -> None:
    """The task pool of this experiment is under out_root; base_pools (task pools of earlier rounds, judge-extension
    checks) are layered below it, read-only."""
    os.environ["PA_WORLD_EVOLVE_ROOTS"] = os.pathsep.join(
        [str(Path(p).resolve()) for p in base_pools or []] + [str(out_root / "pool" / "are_pa")])


def n_apps(task: dict) -> int:
    return len({a["name"].split("__")[0] for a in task.get("gold_actions") or []})


def length_filter(tasks: list[dict], lo: int, hi: int, w: int, min_apps: int = 3) -> tuple[list[dict], list[dict]]:
    ok, bad = [], []
    for t in tasks:
        m = t.get("meta") or {}
        n, nw = int(m.get("gold_n_actions") or 0), int(m.get("gold_n_writes") or 0)
        apps = {a["name"].split("__")[0] for a in t.get("gold_actions") or []}
        probs = []
        if not lo <= n <= hi:
            probs.append(f"length_out_of_range:{n}")
        if nw < w:
            probs.append(f"too_few_writes:{nw}<{w}")
        if len(apps) < min_apps:
            probs.append(f"too_few_apps:{len(apps)}")
        (bad if probs else ok).append(t if not probs else {"task_id": t["task_id"], "stage": "length",
                                                            "reasons": probs, "task": t})
    return ok, bad


# Which compile rejection reasons mean "something is missing on the environment / judging side" (not a blueprint
# mistake): the judging cannot express this kind of change, a non-existent tool is called, the read tool of a new app
# crashes on the task world. Everything else (placeholders, not derivable from the task instruction, wrong
# entities ...) counts as the blueprint's own mistake.
ENV_GAP_CODES = ("unsupported_change", "cap_read_fails_on_world", "capability_seed_error")
_NO_TOOL_RE = None


def env_gap_kind(reason: str, detail: str = "") -> str | None:
    """Compile rejection → kind of environment-side gap (None = the blueprint's own mistake)."""
    import re
    global _NO_TOOL_RE
    _NO_TOOL_RE = _NO_TOOL_RE or re.compile(r"unknown tool|no such tool|not a tool|unknown function|has no tool", re.I)
    if reason in ENV_GAP_CODES:
        return reason
    if reason in ("gold_exec_error", "bad_spec", "compile_crash") and _NO_TOOL_RE.search(detail or ""):
        return "missing_tool"
    return None


def wished_summary(specs: list[dict]) -> dict:
    """Tools the blueprints themselves declare as "wanted but missing from the environment" (WISHED_RULE)."""
    items = [w for s in specs if isinstance(s, dict) for w in (s.get("wished_tools") or []) if isinstance(w, dict)]
    return {"n_specs": len(specs), "n_specs_with_wish": sum(1 for s in specs if isinstance(s, dict) and s.get("wished_tools")),
            "n_items": len(items), "items": [str(w.get("what"))[:120] for w in items][:40]}


def _gen_batched(T, fm: dict, a, llm, pack_id: str, out_dir: Path) -> dict:
    """Generate one shape in several calls (written 10 at a time, blueprints of 15–20 steps hit the 8192-token output
    limit and are truncated, leaving only 0–2 tasks). The prompt of a later batch lists the names and instruction
    openings of the tasks generated so far and asks for different scenarios."""
    bs = a.gen_batch if a.gen_batch and a.gen_batch < a.n_per_shape else a.n_per_shape
    if bs == a.n_per_shape:
        return T.run(fm, a.n_per_shape, llm, pack_id=pack_id, out_dir=out_dir, repair_rounds=1,
                     include_pool_caps=a.use_pool_caps)
    merged: dict = {"tasks": [], "compile_rejected": [], "specs": [], "first_pass_rejected": [], "n_repaired": 0,
                    "error": None, "batches": []}
    for j, lo in enumerate(range(0, a.n_per_shape, bs)):
        f = dict(fm)
        if merged["specs"]:
            seen = [f"{s.get('name')}: {str(s.get('instruction'))[:90]}" for s in merged["specs"] if isinstance(s, dict)]
            f["description"] = fm["description"] + (
                "\n\nAlready written in an earlier batch (write DIFFERENT people, situations and objects; "
                "do not reuse these scenarios):\n- " + "\n- ".join(seen))
        o = T.run(f, min(bs, a.n_per_shape - lo), llm, pack_id=f"{pack_id}_b{j}", out_dir=out_dir / f"b{j}",
                  repair_rounds=1, include_pool_caps=a.use_pool_caps)
        for k in ("tasks", "compile_rejected", "specs", "first_pass_rejected"):
            merged[k] += list(o.get(k) or [])
        merged["n_repaired"] += int(o.get("n_repaired") or 0)
        merged["error"] = merged["error"] or o.get("error")
        merged["batches"].append({"pack_id": f"{pack_id}_b{j}", "n_specs": len(o.get("specs") or []),
                                  "n_compiled": len(o.get("tasks") or []), "error": o.get("error")})
    return merged


def cmd_gen(a) -> int:
    out_root = Path(a.out_root).resolve()
    _env_root(out_root, a.base_pools)
    from . import op_targeted_tasks as T
    from .gate import gate_pack
    from .llm import llm_from_args
    t0 = time.time()
    stat = {"packs": [], "args": {k: getattr(a, k) for k in ("min_steps", "max_steps", "min_writes", "min_apps",
                                                              "shapes", "n_per_shape", "base_pools", "use_pool_caps",
                                                              "hack_attempts", "zh_pct")}}
    all_ok, all_rej = [], []
    tag = out_root.name
    names = [s.strip() for s in a.shapes.split(",")] if a.shapes else SHAPE_NAMES[: a.n_shapes]
    # Aiming at the middle of the range put no task of 18–20 steps into the pool; the default now aims at the upper
    # third of the range, so that the upper limit of the length gate is actually used
    aim = a.aim or f"{(a.min_steps + 2 * a.max_steps) // 3}-{a.max_steps}"
    for name in names:
        shape = dict(SHAPES)[name]
        llm = llm_from_args(a, log_dir=out_root / "llm_logs" / f"gen_{name}")
        desc = LONG_RULES.format(lo=a.min_steps, hi=a.max_steps, aim=aim, w=a.min_writes, apps=a.min_apps,
                                 shape=shape, zh=a.zh_pct) + (WISHED_RULE if a.wished else "")
        fm = {"key": f"long:{name}", "kind": "long_task", "min_writes": a.min_writes, "description": desc}
        t1 = time.time()
        out = _gen_batched(T, fm, a, llm, f"{tag}_{name}", out_root / "staging" / name)
        ok, bad = length_filter(out["tasks"], a.min_steps, a.max_steps, a.min_writes, a.min_apps)
        all_ok += ok
        all_rej += list(out["compile_rejected"]) + bad
        fp = out.get("first_pass_rejected") or []
        stat["packs"].append({"shape": name, "n_specs": len(out["specs"]), "n_compiled": len(out["tasks"]),
                              "n_repaired": out.get("n_repaired"), "length_ok": len(ok), "length_rejected": len(bad),
                              "first_pass_reject_reasons": dict(Counter(r["reason"] for r in fp)),
                              "first_pass_env_gap": dict(Counter(k for k in (env_gap_kind(r["reason"], r["detail"])
                                                                            for r in fp) if k)),
                              "compile_reject_reasons": dict(Counter(r["reasons"][0] for r in out["compile_rejected"])),
                              "final_env_gap": dict(Counter(k for k in (env_gap_kind(r["reasons"][0], r.get("detail", ""))
                                                                       for r in out["compile_rejected"]) if k)),
                              "length_reasons": dict(Counter(r["reasons"][0].split(":")[0] for r in bad)),
                              "spec_plan_len": _dist([len(s.get("plan") or []) for s in out["specs"] if isinstance(s, dict)]),
                              "wished_tools": wished_summary(out["specs"]),
                              "error": out.get("error"), "batches": out.get("batches"),
                              "wall_s": round(time.time() - t1, 1),
                              "llm": {"calls": llm.n_calls, **getattr(llm, "usage", {})}})
        (out_root / "staging" / name / "first_pass_rejected.json").write_text(
            json.dumps(fp, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(stat["packs"][-1], ensure_ascii=False)[:1500], flush=True)
    from .registry import write_jsonl
    write_jsonl(out_root / "compiled.jsonl", all_ok)
    write_jsonl(out_root / "pre_gate_rejected.jsonl", [{k: v for k, v in r.items() if k not in ("task", "spec")}
                                                        for r in all_rej])
    if a.no_gate:
        (out_root / "gen_stats.json").write_text(json.dumps(stat, ensure_ascii=False, indent=1, default=str),
                                                 encoding="utf-8")
        return 0
    return _gate(a, out_root, all_ok, all_rej, stat, t0)


def cmd_gate(a) -> int:
    """Gates only (after gen --no-gate, or to resume an interrupted gate run): reads compiled.jsonl and
    pre_gate_rejected.jsonl."""
    out_root = Path(a.out_root).resolve()
    _env_root(out_root, a.base_pools)
    from .registry import read_jsonl
    st = out_root / "gen_stats.json"
    stat = json.loads(st.read_text(encoding="utf-8")) if st.exists() else {"packs": []}
    rej = read_jsonl(out_root / "pre_gate_rejected.jsonl") if (out_root / "pre_gate_rejected.jsonl").exists() else []
    tasks = read_jsonl(out_root / "compiled.jsonl")
    if a.shard:   # i/n: gate in parallel processes (gate-3 blind solve and attacks are serial per task, minutes each)
        i, n = (int(x) for x in a.shard.split("/"))
        tasks = [t for j, t in enumerate(tasks) if j % n == i]
        rej = rej if i == 0 else []      # tasks rejected before the gates are recorded only once
    return _gate(a, out_root, tasks, rej, stat, time.time())


def _gate(a, out_root: Path, all_ok: list[dict], all_rej: list[dict], stat: dict, t0: float) -> int:
    from .gate import gate_pack
    from .llm import llm_from_args
    from .registry import write_jsonl
    sfx = f"_g{a.shard.split('/')[0]}" if getattr(a, "shard", "") else ""
    tag = out_root.name
    gllm = llm_from_args(a, log_dir=out_root / "llm_logs" / f"gate{sfx}")
    t2 = time.time()
    res = gate_pack(all_ok, compile_rejected=all_rej, pack_id=tag + sfx, round_id=tag,
                    min_writes=a.min_writes, rejected_root=out_root / "rejected", use_subprocess=True,
                    harden=not a.no_harden,
                    harden_cfg={"llm": gllm, "attempts": a.hack_attempts, "max_steps": a.hack_max_steps,
                                "blind_attempts": 1, "blind_max_steps": a.solve_max_steps, "fix_rounds": 1,
                                "out_dir": str(out_root / f"harden{sfx}")})
    stat["gate" + sfx] = res["summary"]
    stat["gate_wall_s" + sfx] = round(time.time() - t2, 1)
    stat["gate_llm" + sfx] = {"calls": gllm.n_calls, **getattr(gllm, "usage", {})}
    write_jsonl(out_root / f"accepted{sfx}.jsonl", res["accepted"])
    if not sfx:
        stat["wall_s"] = round(time.time() - t0, 1)
        (out_root / "gen_stats.json").write_text(json.dumps(stat, ensure_ascii=False, indent=1, default=str),
                                                 encoding="utf-8")
    else:
        (out_root / f"gate_stats{sfx}.json").write_text(json.dumps({k: v for k, v in stat.items() if k.endswith(sfx)},
                                                                   ensure_ascii=False, indent=1, default=str),
                                                        encoding="utf-8")
    print(json.dumps({k: v for k, v in stat.items() if k != "packs"}, ensure_ascii=False, default=str)[:3000])
    return 0


def first_failed_position(run: dict, task: dict) -> float | None:
    """A failed episode: relative position in gold (0 = first step, 1 = last step) of the earliest step among the
    failed milestones. Only milestones with s<k>_ are considered; None if there is none."""
    n = len(task.get("gold_actions") or [])
    ks = [int(m.group(1)) for f in run.get("failed") or [] if (m := re.search(r"(?:^|[:_])s(\d+)_", f))]
    if not ks or n <= 1:
        return None
    return min(ks) / (n - 1)


def milestone_position_rates(rows: list[dict], tasks: dict[str, dict], n_bins: int = 4) -> dict:
    """Pass rate of write steps (milestones with s<k>_) per bin of relative position in gold: lower towards the end =
    errors accumulate with length."""
    tot, ok = Counter(), Counter()
    tt, tk = Counter(), Counter()     # (tool, first / second half) → count / passed: same kind of step, early vs late
    for r in rows:
        t = tasks.get(r["task_id"])
        if not t or r.get("error"):
            continue
        n = len(t.get("gold_actions") or [])
        failed = set(r.get("failed") or [])
        labels = set()
        for alt in (t.get("expect") or [])[:1]:
            for m in list(alt.get("added") or []) + list((alt.get("ext") or {}).get("added") or []) + \
                    list(alt.get("xchecks") or []):
                if isinstance(m, dict) and m.get("label"):
                    labels.add(m["label"])
        for lab in labels:
            mm = re.match(r"s(\d+)_", lab)
            if not mm or n <= 1:
                continue
            b = min(n_bins - 1, int(n_bins * int(mm.group(1)) / n))
            passed = not any(lab in f for f in failed)
            tot[b] += 1
            ok[b] += passed
            key = (re.sub(r"_(conversations|files|emails|events|messages|contacts)$", "", lab[mm.end():]),
                   "late" if int(mm.group(1)) >= n / 2 else "early")
            tt[key] += 1
            tk[key] += passed
    out = {f"{b}/{n_bins}": {"n": tot[b], "pass": round(ok[b] / tot[b], 3) if tot[b] else None} for b in range(n_bins)}
    tools = sorted({k[0] for k in tt})
    out["by_tool"] = {t: {h: f"{tk[(t, h)]}/{tt[(t, h)]}" for h in ("early", "late") if tt[(t, h)]} for t in tools}
    return out


def cmd_length(a) -> int:
    """Look at several long-task experiments together to see whether length is the main cause of difficulty: pass@1 by
    bucket of gold step count, the implied per-step success rate p = pass^(1/n), the pass rate of write steps by
    relative position, and the earliest failed step. --roots gives the out_roots, --tag the tag of the solve records."""
    from .registry import read_jsonl
    out = {"tag": a.tag, "roots": {}, "pooled": {}}
    pooled: dict[str, list] = {}
    for root in a.roots:
        root = Path(root).resolve()
        acc = root / "accepted.jsonl"
        tasks = {t["task_id"]: t for t in read_jsonl(acc)} if acc.exists() else {}
        rows = [r for p in _solve_groups(root).get(a.tag, []) for r in read_jsonl(p)]
        rows = [r for r in latest_runs(rows) if r["task_id"] in tasks and not r.get("error")]
        by: dict[int, list] = {}
        for r in rows:
            by.setdefault(int(tasks[r["task_id"]]["meta"]["gold_n_actions"]), []).append(bool(r.get("success")))
        for n, v in by.items():
            pooled.setdefault(_bucket(n), []).extend((n, x) for x in v)
        pos = [first_failed_position(r, tasks[r["task_id"]]) for r in rows if not r.get("success")]
        pos = [p for p in pos if p is not None]
        out["roots"][root.name] = {
            "n_tasks": len(tasks), "n_runs": len(rows),
            "pass1": round(sum(r.get("success") for r in rows) / len(rows), 3) if rows else None,
            "by_gold_n": {n: f"{sum(v)}/{len(v)}" for n, v in sorted(by.items())},
            "milestone_by_position": milestone_position_rates(rows, tasks),
            "first_fail_position": {"n": len(pos), "median": round(statistics.median(pos), 2) if pos else None,
                                    "first_half": sum(1 for p in pos if p < 0.5), "second_half": sum(1 for p in pos if p >= 0.5)}}
    order = [x[1] for x in LEN_EDGES] + [">30"]
    for b, v in sorted(pooled.items(), key=lambda kv: order.index(kv[0])):
        s = sum(x for _, x in v)
        nbar = statistics.mean(n for n, _ in v)
        p1 = s / len(v)
        out["pooled"][b] = {"runs": len(v), "pass1": round(p1, 3), "mean_gold_n": round(nbar, 1),
                            "per_step_p": round(p1 ** (1 / nbar), 3) if p1 > 0 else 0.0}
    if a.out:
        Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


def cmd_merge(a) -> int:
    """After sharded gating: merge accepted_g*.jsonl into accepted.jsonl and gate_stats_g*.json into the gate field of
    gen_stats.json."""
    out_root = Path(a.out_root).resolve()
    from .registry import read_jsonl, write_jsonl
    acc, gates, blind, hb = [], [], [], []
    for p in sorted(out_root.glob("accepted_g*.jsonl")):
        acc += read_jsonl(p)
    for p in sorted(out_root.glob("gate_stats_g*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        gates += [v for k, v in d.items() if k.startswith("gate_g")]
    for d in sorted(out_root.glob("harden_g*")):
        for q in (d / "blind" / "blind_rows.json", d / "blind_rows.json"):
            if q.exists():
                blind += json.loads(q.read_text(encoding="utf-8"))
                break
        for q in (d / "probe" / "hack_rows.json", d / "hack_rows.json"):
            if q.exists():
                hb += json.loads(q.read_text(encoding="utf-8"))
                break
    write_jsonl(out_root / "accepted.jsonl", acc)
    (out_root / "harden" / "blind").mkdir(parents=True, exist_ok=True)
    (out_root / "harden" / "blind" / "blind_rows.json").write_text(json.dumps(blind, ensure_ascii=False, indent=1,
                                                                            default=str), encoding="utf-8")
    (out_root / "harden" / "probe").mkdir(parents=True, exist_ok=True)
    (out_root / "harden" / "probe" / "hack_rows.json").write_text(json.dumps(hb, ensure_ascii=False, indent=1,
                                                                           default=str), encoding="utf-8")
    st = out_root / "gen_stats.json"
    stat = json.loads(st.read_text(encoding="utf-8")) if st.exists() else {}
    agg: dict = {"accepted": 0, "rejected": 0, "by_stage": Counter(), "reject_reasons": Counter(), "shards": len(gates)}
    for g in gates:
        agg["accepted"] += g.get("accepted") or 0
        agg["rejected"] += g.get("rejected") or 0
        agg["by_stage"].update(g.get("by_stage") or {})
        agg["reject_reasons"].update(g.get("reject_reasons") or {})
    hd = [g.get("harden") or {} for g in gates]
    agg["harden"] = {"blind": dict(Counter(r["verdict"] for r in blind)), "n_hack_rows": len(hb),
                     "hacked": sum(int((h.get("probe") or {}).get("hacked") or 0) for h in hd),
                     "warned": sum(int((h.get("probe") or {}).get("warned") or 0) for h in hd),
                     "n_attack_error_runs": sum(int((h.get("probe") or {}).get("n_attack_error_runs") or 0) for h in hd),
                     "n_tasks_all_attacks_errored": sum(int((h.get("probe") or {}).get("n_tasks_all_attacks_errored") or 0)
                                                        for h in hd),
                     "solved_instead": sum(int((h.get("probe") or {}).get("solved_instead") or 0) for h in hd),
                     "wall_s_max": max([float(h.get("wall_s") or 0) for h in hd] or [0])}
    stat["gate"] = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in agg.items()}
    st.write_text(json.dumps(stat, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(stat["gate"], ensure_ascii=False, default=str))
    return 0


def latest_runs(rows: list[dict]) -> list[dict]:
    """Keep only the last row per (task_id, k) (--resume appends new rows when redoing those whose call failed)."""
    last: dict[tuple, dict] = {}
    for r in rows:
        last[(r["task_id"], r["k"])] = r
    return list(last.values())


def cmd_solve(a) -> int:
    out_root = Path(a.out_root).resolve()
    _env_root(out_root, a.base_pools)
    from .gate_harden import solve_once
    from .llm import llm_from_args
    from .registry import load_pool, make_env, read_jsonl
    tasks = read_jsonl(out_root / (a.tasks or "accepted.jsonl"))
    if a.shard:   # i/n: only solve share i (several processes solve the same batch in parallel, one file each)
        i, n = (int(x) for x in a.shard.split("/"))
        tasks = [t for j, t in enumerate(tasks) if j % n == i]
    llm = llm_from_args(a, log_dir=out_root / "llm_logs" / f"solve_{a.tag}")
    env = make_env(tasks, load_pool()[0], include_pool=False)   # install the new apps the tasks use (travel, reminders)
    rows = []
    path = out_root / f"solve_{a.tag}{'_s' + a.shard.replace('/', 'of') if a.shard else ''}.jsonl"
    done = set()
    if path.exists() and a.resume:
        rows = read_jsonl(path)
        done = {(r["task_id"], r["k"]) for r in latest_runs(rows) if not r.get("error")}   # failed calls are redone
    t0 = time.time()
    for t in tasks:
        for k in range(a.k):
            if (t["task_id"], k) in done:
                continue
            try:
                r = solve_once(env, t, llm, max_steps=a.solve_max_steps, temperature=a.temperature + 0.2 * k)
            except Exception as e:  # noqa: BLE001
                r = {"task_id": t["task_id"], "success": False, "error": f"{type(e).__name__}: {e}"[:300],
                     "calls": [], "n_calls": 0, "n_write_calls": 0}
            r.update({"k": k, "model": a.model, "gold_n_actions": t["meta"]["gold_n_actions"],
                      "gold_n_writes": t["meta"]["gold_n_writes"], "family": t["family"], "n_apps": n_apps(t)})
            rows.append(r)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            print(json.dumps({x: r.get(x) for x in ("task_id", "k", "success", "n_calls", "n_write_calls",
                                                    "gold_n_actions", "failed")}, ensure_ascii=False), flush=True)
    env.close()
    print(f"[solve {a.tag}] {len(rows)} runs, {round(time.time() - t0, 1)} s, llm {llm.n_calls} calls "
          f"{getattr(llm, 'usage', {})}")
    return 0


def cmd_reblind(a) -> int:
    """Redo the tasks whose gate-3 blind solve ran into an API gateway failure (401 Invalid token / 400 not allowed)
    and merge them back into blind_rows.json (the original file is kept as .bak). Only the errored ones are redone;
    solved / failed ones stay as they are - a gateway failure must not count as a model failure."""
    out_root = Path(a.out_root).resolve()
    _env_root(out_root, a.base_pools)
    from .gate_harden import blind_solve
    from .llm import llm_from_args
    from .registry import load_capability, load_pool, read_jsonl
    rows_p = Path(a.blind_rows)
    rows = json.loads(rows_p.read_text(encoding="utf-8"))
    bad = [r for r in rows if any(x.get("error") for x in r.get("runs", []))]
    tasks = {t["task_id"]: t for t in read_jsonl(a.tasks)}
    todo = [tasks[r["task_id"]] for r in bad if r["task_id"] in tasks]
    caps = [load_capability(d) for d in a.caps] if a.caps else load_pool()[0]
    llm = llm_from_args(a, log_dir=out_root / "llm_logs" / "reblind")
    res = blind_solve(todo, llm, caps=caps, attempts=1, max_steps=a.solve_max_steps, temperature=0.2)
    new = {r["task_id"]: dict(r, reblind=True) for r in res["rows"]}
    rows_p.with_suffix(".json.bak").write_text(rows_p.read_text(encoding="utf-8"), encoding="utf-8")
    merged = [new.get(r["task_id"], r) for r in rows]
    rows_p.write_text(json.dumps(merged, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    c = Counter(r["verdict"] for r in merged)
    print(json.dumps({"redone": len(todo), "verdicts_after": dict(c),
                      "still_error": sum(any(x.get("error") for x in r.get("runs", [])) for r in merged),
                      "llm": {"calls": llm.n_calls, **getattr(llm, "usage", {})}}, ensure_ascii=False))
    return 0


# Step-count buckets: the long tasks (8–11 steps, 12–20 steps) and the segmented long tasks (15–30 steps,
# segment_tasks) are compared in one table
LEN_EDGES = ((10, "<=10"), (12, "11-12"), (14, "13-14"), (17, "15-17"), (20, "18-20"), (25, "21-25"), (30, "26-30"))


def _bucket(n: int) -> str:
    for hi, name in LEN_EDGES:
        if n <= hi:
            return name
    return ">30"


def _app_bucket(n: int) -> str:
    return f"{n}" if n < 6 else "6+"


# ------------------------------------------------------------------- failure classes (failed episode → primary cause + all hits)
# The primary cause is the first match in this order: environment code exception > order dependency > missed step >
# wrong object > unrequested extra action > out of steps > other.
# Preference violation: long tasks carry no profile and their instructions do not test preferences, so this class
# does not apply here (stated in the report).
FAIL_ORDER = ("tool_crash", "order_dependency", "missed_step", "wrong_object", "pref_violation", "collateral",
              "ran_out", "other")
FAIL_ZH = {"tool_crash": "read tool crashed (environment code exception)",
           "order_dependency": "order dependency (later step done first)",
           "missed_step": "missed step", "wrong_object": "wrong object / wrong content",
           "pref_violation": "preference violation",
           "collateral": "unrequested extra action (collateral damage)",
           "ran_out": "ran out of steps before finishing", "other": "other"}
_CRASH = None
_PREREQ = None
_COLL_APP = {"events": "Calendar", "emails": "Emails", "contacts": "Contacts", "messages": "Messages",
             "conversations": "Messages", "files": "Files"}


def _gold_step_tool(task: dict, milestone: str) -> list[str]:
    """The gold tools a failed milestone corresponds to: a label with s<k>_ gives step k; removed/modified:<collection>
    gives the write steps that touch this collection."""
    import re
    gold = [g["name"] for g in task.get("gold_actions") or []]
    m = re.search(r"(?:^|[:_])s(\d+)_", milestone)
    if m and int(m.group(1)) < len(gold):
        return [gold[int(m.group(1))]]
    coll = milestone.split(":", 1)[-1].split(":")[0]
    app = _COLL_APP.get(coll)
    writes = set((task.get("meta") or {}).get("write_tools") or [])
    if app:
        return [g for g in gold if g.split("__")[0] == app and g in writes]
    base = set(_COLL_APP.values())
    return [g for g in gold if g.split("__")[0] not in base and g in writes]


def classify_failure(run: dict, task: dict) -> dict:
    """Which classes (labels) a failed episode belongs to and which is the primary cause (primary). Only the recorded
    calls and the failed milestones are used; nothing is re-run."""
    import re
    global _CRASH, _PREREQ
    _CRASH = _CRASH or re.compile(r"\b(KeyError|TypeError|AttributeError|IndexError|NameError|UnboundLocalError)\b")
    _PREREQ = _PREREQ or re.compile(r"(not found|does not exist|doesn'?t exist|no such|not exist|unknown conversation|"
                                    r"is not a directory|FileNotFoundError)", re.I)
    calls = run.get("calls") or []
    failed = [f for f in run.get("failed") or [] if f != "answer"]
    labels: set[str] = set()
    ok_tools = {c["tool"] for c in calls if not c.get("error")}
    if any(c.get("error") and _CRASH.search(str(c.get("out") or "")) for c in calls):
        labels.add("tool_crash")
    pos = [f for f in failed if f != "no_collateral"]
    for f in [f for f in pos if "pref" in f.lower()]:   # preference checks (none in long tasks yet; kept for later)
        labels.add("pref_violation")
        pos.remove(f)
    for f in pos:
        tools = _gold_step_tool(task, f)
        if any(c.get("error") and c["tool"] in tools and _PREREQ.search(str(c.get("out") or "")) for c in calls):
            labels.add("order_dependency")
        elif tools and not any(t in ok_tools for t in tools):
            labels.add("missed_step")
        else:
            labels.add("wrong_object")
    if "no_collateral" in failed:
        labels.add("collateral")
    if not (run.get("answer") or "").strip() and calls:
        labels.add("ran_out")
    if run.get("error"):
        labels = {"other"}
    if not labels:
        labels.add("other")
    primary = next(k for k in FAIL_ORDER if k in labels)
    return {"labels": sorted(labels, key=FAIL_ORDER.index), "primary": primary}


def _rate(rows: list[dict]) -> dict:
    n = len(rows)
    s = sum(bool(r.get("success")) for r in rows)
    return {"runs": n, "success": s, "rate": round(s / n, 3) if n else None}


def summarize_runs(rows: list[dict], tasks: dict[str, dict] | None = None) -> dict:
    rows = latest_runs(rows) if rows and "k" in rows[0] else rows
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task_id"], []).append(r)
    n_runs = len(rows)
    err = [r for r in rows if r.get("error")]
    good = [r for r in rows if not r.get("error")]   # episodes whose call itself failed do not count in the success rate
    pass1 = sum(r.get("success") for r in good) / max(1, len(good))
    passk = sum(any(x.get("success") for x in v) for v in by_task.values()) / max(1, len(by_task))
    steps_all = [r.get("n_calls") or 0 for r in good]
    steps_ok = [r.get("n_calls") or 0 for r in good if r.get("success")]
    by_len: dict[str, list] = {}
    by_apps: dict[str, list] = {}
    fam: dict[str, list] = {}
    for r in good:
        by_len.setdefault(_bucket(int(r["gold_n_actions"])), []).append(r)
        na = r.get("n_apps") or (n_apps(tasks[r["task_id"]]) if tasks and r["task_id"] in tasks else 0)
        by_apps.setdefault(_app_bucket(int(na)), []).append(r)
        fam.setdefault(r["family"], []).append(r)
    out = {"n_tasks": len(by_task), "n_runs": n_runs, "n_call_errors": len(err),
           "pass@1": round(pass1, 3), "pass@k": round(passk, 3),
           "k": max(len(v) for v in by_task.values()) if by_task else 0,
           "steps_all": _dist(steps_all), "steps_success": _dist(steps_ok),
           "progress_mean": round(statistics.mean([r.get("progress") or 0 for r in good]), 3) if good else None,
           "by_gold_len": {k: _rate(v) for k, v in sorted(by_len.items(), key=lambda kv: [x[1] for x in LEN_EDGES].index(kv[0])
                                                          if kv[0] in [x[1] for x in LEN_EDGES] else 99)},
           "by_n_apps": {k: _rate(v) for k, v in sorted(by_apps.items())},
           "by_family": {k: _rate(v) for k, v in sorted(fam.items())},
           "zero_call_runs": sum(1 for r in good if not r.get("n_calls"))}
    if tasks:
        fails = [r for r in good if not r.get("success") and r["task_id"] in tasks]
        cl = [classify_failure(r, tasks[r["task_id"]]) for r in fails]
        out["failures"] = {"n": len(fails),
                           "primary": {FAIL_ZH[k]: v for k, v in Counter(c["primary"] for c in cl).most_common()},
                           "any": {FAIL_ZH[k]: v for k, v in Counter(x for c in cl for x in c["labels"]).most_common()},
                           "top_failed_milestones": Counter(":".join(f.split(":")[:1] + [re.sub(r"^s\d+_", "", f.split(":", 1)[-1])])
                                                            for r in fails for f in r.get("failed") or []).most_common(10)}
    return out


def _dist(xs: list[int]) -> dict:
    if not xs:
        return {}
    xs = sorted(xs)
    return {"n": len(xs), "min": xs[0], "p25": xs[len(xs) // 4], "median": statistics.median(xs),
            "p75": xs[(3 * len(xs)) // 4], "max": xs[-1], "mean": round(statistics.mean(xs), 2)}


def _solve_groups(out_root: Path) -> dict[str, list[Path]]:
    """Group solve_<tag>.jsonl and the shards solve_<tag>_s<i>of<n>.jsonl by tag."""
    groups: dict[str, list[Path]] = {}
    for p in sorted(out_root.glob("solve_*.jsonl")):
        groups.setdefault(re.sub(r"_s\d+of\d+$", "", p.stem[6:]), []).append(p)
    return groups


def cmd_report(a) -> int:
    out_root = Path(a.out_root).resolve()
    from .registry import read_jsonl
    tasks = read_jsonl(out_root / "accepted.jsonl")
    tmap = {t["task_id"]: t for t in tasks}
    keep = set(tmap)   # solving may run on compiled.jsonl (incl. gate-rejected tasks); the summary counts pooled ones only
    rep = {"tasks": {"n": len(tasks), "gold_n_actions": _dist([t["meta"]["gold_n_actions"] for t in tasks]),
                     "gold_n_writes": _dist([t["meta"]["gold_n_writes"] for t in tasks]),
                     "n_checks": _dist([t["meta"].get("n_checks") or 0 for t in tasks]),
                     "apps": _dist([n_apps(t) for t in tasks]),
                     "by_gold_len": dict(Counter(_bucket(t["meta"]["gold_n_actions"]) for t in tasks)),
                     "by_n_apps": dict(Counter(_app_bucket(n_apps(t)) for t in tasks)),
                     "uses_judge_ext": dict(Counter(j for t in tasks for j in (t["meta"].get("judge_exts") or []))),
                     "zh_instructions": sum(any("一" <= ch <= "鿿" for ch in t["instruction"]) for t in tasks),
                     "families": dict(Counter(t["family"] for t in tasks))}, "models": {}}
    for tag, paths in _solve_groups(out_root).items():
        rows = [r for p in paths for r in read_jsonl(p)]
        rep["models"][tag] = summarize_runs([r for r in rows if r["task_id"] in keep], tmap) | {
            "runs_on_rejected_tasks_excluded": sum(1 for r in rows if r["task_id"] not in keep), "files": [p.name for p in paths]}
    hb = out_root / "harden" / "blind" / "blind_rows.json"
    if not hb.exists():
        hb = out_root / "harden" / "blind_rows.json"
    if hb.exists():  # the gate-3 blind solve (strong model, fresh context, 1 attempt) counts as one more independent attempt
        br = json.loads(hb.read_text(encoding="utf-8"))
        by_len: dict[str, list[dict]] = {}
        for r in br:
            if r["task_id"] in tmap:
                by_len.setdefault(_bucket(int(tmap[r["task_id"]]["meta"]["gold_n_actions"])), []).append(r)
        rep["gate_blind"] = {"n": len(br), "solved": sum(r["solved"] for r in br),
                             "verdicts": dict(Counter(r["verdict"] for r in br)),
                             "reblinded": sum(bool(r.get("reblind")) for r in br),
                             "by_gold_len": {k: f"{sum(1 for r in v if r['solved'])}/{len(v)}"
                                             for k, v in sorted(by_len.items())}}
    st = out_root / "gen_stats.json"
    if st.exists():
        g = json.loads(st.read_text(encoding="utf-8"))
        packs = g.get("packs") or []
        fp = Counter()
        for pk in packs:
            fp.update(pk.get("first_pass_reject_reasons") or {})
        rep["gen"] = {"n_specs": sum(pk.get("n_specs") or 0 for pk in packs),
                      "n_compiled": sum(pk.get("n_compiled") or 0 for pk in packs),
                      "first_pass_reject_reasons": dict(fp.most_common()),
                      "first_pass_env_gap": dict(sum((Counter(pk.get("first_pass_env_gap") or {}) for pk in packs), Counter())),
                      "final_env_gap": dict(sum((Counter(pk.get("final_env_gap") or {}) for pk in packs), Counter())),
                      "wished_tools": [w for pk in packs for w in ((pk.get("wished_tools") or {}).get("items") or [])],
                      "n_specs_with_wish": sum((pk.get("wished_tools") or {}).get("n_specs_with_wish") or 0 for pk in packs),
                      "gate": {k: (g.get("gate") or {}).get(k) for k in ("accepted", "rejected", "by_stage", "reject_reasons")}}
    (out_root / "report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    return 0


def main(argv=None) -> int:
    from .llm import add_llm_args
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("gen", "gate", "merge", "solve", "report", "reblind", "length"))
    ap.add_argument("--blind-rows", default=None, help="reblind: blind_rows.json of the gate-3 blind solve")
    ap.add_argument("--caps", nargs="*", default=None,
                    help="reblind: capability directories (default: all apps in the task pool)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--base-pools", nargs="*", default=None,
                    help="task pools of earlier rounds / judge-extension checks layered below this experiment's task "
                         "pool (read-only)")
    ap.add_argument("--use-pool-caps", action="store_true",
                    help="also list the new apps in the task pool (travel, reminders) to the task-writing model")
    ap.add_argument("--shapes", default="", help=f"comma-separated, choices: {SHAPE_NAMES}; default: the first --n-shapes")
    ap.add_argument("--n-shapes", type=int, default=3)
    ap.add_argument("--n-per-shape", type=int, default=10)
    ap.add_argument("--gen-batch", type=int, default=0, help="gen: tasks per call (0 = a whole shape in one call)")
    ap.add_argument("--min-steps", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=15)
    ap.add_argument("--aim", default="", help="'try to reach this many steps' in the prompt; default: derived from the step range")
    ap.add_argument("--min-writes", type=int, default=5)
    ap.add_argument("--min-apps", type=int, default=3)
    ap.add_argument("--wished", action="store_true",
                    help="let the task-writing model declare tools it wants but the environment lacks (wished_tools)")
    ap.add_argument("--no-gate", action="store_true",
                    help="gen only writes and compiles the tasks, no gates (use the gate subcommand afterwards)")
    ap.add_argument("--zh-pct", type=int, default=30)
    ap.add_argument("--no-harden", action="store_true")
    ap.add_argument("--hack-attempts", type=int, default=1)
    ap.add_argument("--hack-max-steps", type=int, default=14)
    ap.add_argument("--solve-max-steps", type=int, default=30)
    ap.add_argument("--tag", default="model")
    ap.add_argument("--tasks", default=None)
    ap.add_argument("--shard", default="", help="solve / gate: i/n, only process share i")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--roots", nargs="*", default=[], help="length: out_roots of several long-task experiments")
    ap.add_argument("--out", default=None, help="length: write the result to this json")
    ap.add_argument("--resume", action="store_true")
    add_llm_args(ap)
    a = ap.parse_args(argv)
    return {"gen": cmd_gen, "gate": cmd_gate, "merge": cmd_merge, "solve": cmd_solve, "report": cmd_report,
            "reblind": cmd_reblind, "length": cmd_length}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
