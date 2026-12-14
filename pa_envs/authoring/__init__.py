"""Model-assisted authoring: a small, editable layer over the operators in `pa_envs.evolve`.

    tasks     a goal + rule packs -> a model writes task blueprints -> the environment executes each reference chain
              to produce the gold trajectory and derive the grader -> quality gate
    app       the description of a missing app -> a model writes a micro-app (statically audited, smoke-tested) and
              its companion tasks -> quality gate
    plan      aggregate statistics of training rollouts -> how to split the next batch between the focus classes
    domains   the same statistics -> a model proposes app domains to build next
    select    how the current checkpoint did on candidate tasks -> which of them to train on next
    mix       old tasks + selected new tasks -> the task list of the next round

Command line: `python -m pa_envs.cli author <step> ...`; walk-through: docs/authoring.md.

Everything that is a choice rather than a requirement lives in two places that are meant to be edited:

    rules/*.md       what the authoring model is told. Each file is one block of instructions; the packs you name
                     are appended to the prompt word for word, in the order given.
    strategy.json    the numbers of the update loop (share of new tasks, rollouts per candidate, which pass rates
                     are worth training on, how failures map to focus classes, ...)

Pass your own copies with `--rules-dir` / `--strategy`; nothing in the package has to be modified.

Held-out data: `plan` and `domains` accept only the aggregate file written by training/tools/train_stats.py from
training rollouts (no task text, no transcripts), and refuse a file that mentions a path listed under `never_read`.
Nothing here reads evaluation results.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

HERE = Path(__file__).resolve().parent
RULES_DIR = HERE / "rules"
STRATEGY_FILE = HERE / "strategy.json"
STATS_SCHEMA = "pa_train_stats_v1"          # written by training/tools/train_stats.py
STATS_SOURCE = "training rollouts only"
_APP_NAME = re.compile(r"[A-Z][A-Za-z]{5,13}\Z")


# ------------------------------------------------------------------------------------------------ strategy, rules
def load_strategy(path: str | Path | None = None) -> dict:
    """The packaged defaults, overridden key by key with the JSON file at `path`. An unknown key is an error, so a
    typo cannot silently leave a default in place."""
    base = json.loads(STRATEGY_FILE.read_text(encoding="utf-8"))
    if path:
        own = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = sorted(set(own) - set(base))
        if unknown:
            raise ValueError(f"unknown strategy key(s) {unknown}; known keys: {sorted(base)}")
        base.update(own)
    return base


def rule_names(rules_dir: str | Path | None = None) -> list[str]:
    return sorted(p.stem for p in Path(rules_dir or RULES_DIR).glob("*.md"))


def rule_text(names: Iterable[str] | None, rules_dir: str | Path | None = None) -> str:
    """The text of the named rule packs joined by blank lines. A name is a file stem in the rules directory or a
    path to any text file of your own."""
    d = Path(rules_dir or RULES_DIR)
    parts = []
    for name in names or []:
        p = d / f"{name}.md"
        if not p.is_file():
            p = Path(name)
        if not p.is_file():
            raise ValueError(f"no rule pack {name!r}; available in {d}: {', '.join(rule_names(d)) or '(none)'}")
        parts.append(p.read_text(encoding="utf-8").strip())
    return "\n\n".join(x for x in parts if x)


def _goal(goal: str, rules: Iterable[str] | None, min_writes: int, example: str,
          rules_dir: str | Path | None) -> dict:
    rules = list(rules or [])
    fm: dict[str, Any] = {"description": goal, "min_writes": int(min_writes), "key": "author:" + "+".join(rules)}
    text = rule_text(rules, rules_dir)
    if text:
        fm["hard_rules"] = text
    if example:
        fm["example_instruction"] = example
    return fm


# ------------------------------------------------------------------------------------------------ tasks, app
def task_messages(goal: str, n: int, *, rules: Iterable[str] | None = None, min_writes: int = 1, example: str = "",
                  rules_dir: str | Path | None = None) -> list[dict]:
    """The exact messages `author_tasks` sends to the model (nothing is sent here)."""
    from pa_envs.evolve import op_targeted_tasks as T
    from pa_envs.evolve.registry import load_pool, make_env
    caps = load_pool()[0]
    env = make_env([], caps, include_pool=False)
    try:
        return T.build_messages(_goal(goal, rules, min_writes, example, rules_dir), n, T.tool_catalog(env), caps)
    finally:
        env.close()


def check_tool_calling(llm, timeout_s: float = 240) -> str:
    """Send `llm` one small request with a tool and return "" when an answer comes back, else the reason none did.

    The blind solve of the gate needs tool calling. Without this check a model or gateway that cannot do it makes
    every task wait through all retries and end as `blind_error`, which takes minutes per task and says little."""
    tools = [{"name": "Clock__now", "description": "Return the current date and time.",
              "parameters": {"type": "object", "properties": {}}}]
    keep = {k: getattr(llm, k) for k in ("timeout_s", "max_attempts") if hasattr(llm, k)}
    try:
        if "timeout_s" in keep:
            llm.timeout_s = min(keep["timeout_s"], timeout_s)
        if "max_attempts" in keep:
            llm.max_attempts = 1
        llm.chat_full([{"role": "user", "content": "What time is it? Call the tool."}], kind="tool_probe", tools=tools,
                      max_tokens=256)
        return ""
    except Exception as e:  # noqa: BLE001  whatever the client raises is the answer
        return f"{type(e).__name__}: {e}"[:300]
    finally:
        for k, v in keep.items():
            setattr(llm, k, v)


def _blind_cfg(llm, solver, blind: bool, out_dir: str | Path) -> dict | None:
    """The blind-solve settings of the gate: which model attempts the tasks, and where its attempts are written."""
    s = solver if solver is not None else llm
    if not blind or getattr(s, "name", "mock") == "mock":       # the blind solve needs a real model
        return None
    why = check_tool_calling(s)
    if why:
        raise ValueError(
            f"the model for the blind solve ({getattr(s, 'name', '?')}) did not answer a tool-calling request: {why}\n"
            "  ways out: name another model for it (--solver-base-url / --solver-model), tell the client to use the "
            "Responses API for tools (--tools-via-responses), or skip the blind solve (--no-blind).\n"
            f"  Nothing is lost: the compiled tasks are in {Path(out_dir) / 'tasks.jsonl'}.")
    return {"llm": s, "out_dir": str(Path(out_dir) / "blind")}


def author_tasks(goal: str, n: int, llm, *, rules: Iterable[str] | None = None, min_writes: int = 1,
                 example: str = "", gate: bool = True, audit: bool = False, accept: bool = True,
                 repair_rounds: int = 1, out_dir: str | Path | None = None, rules_dir: str | Path | None = None,
                 pack_id: str | None = None, solver=None, blind: bool = True) -> dict:
    """Ask `llm` for `n` blueprints towards `goal`, compile them, and (with gate=True) run the quality gate.

    The gate is mechanical: static checks, the reference chain replayed (twice, and once more in a fresh process),
    doing nothing must fail, and perturbed, partial and duplicated versions of the reference chain must fail. With a
    real model one blind solve is added: `solver` (default: `llm`) attempts each task knowing nothing of how it was
    written. A task is rejected there only when the attempt fails and the reference chain fails too; "the attempt
    fails, the reference passes" is recorded and the task stays, so read <out_dir>/blind/blind_rows.json before
    trusting such a task. blind=False skips the step.
    audit=True adds a review by `llm` of the instruction against the checks (verifiable, every check traceable to
    a requirement, solvable); a single objection rejects the task.

    Returns the result of `op_targeted_tasks.run` plus, when gated, "accepted" (the tasks that passed), "gate" (the
    gate summary) and "accepted_path". Everything about the pack is written to one directory (`out_dir`, default
    outputs/evolve/staging/<pack id>): blueprints, compiled tasks, accepted tasks, and the rejected ones with their
    reasons. With accept=True the accepted tasks also enter the local pool under outputs/evolve/pool/, where later
    calls see them (and the apps they use). The random background world of task i is seeded by "<pack id>:<i>"; the
    default pack id contains the time, so pass `pack_id` to make a run repeatable.
    """
    from pa_envs.evolve import op_targeted_tasks as T
    from pa_envs.evolve.registry import write_jsonl
    out = T.run(_goal(goal, rules, min_writes, example, rules_dir), n, llm, out_dir=out_dir,
                repair_rounds=repair_rounds, pack_id=pack_id)
    if gate and not out.get("error"):
        from pa_envs.evolve.gate import gate_pack
        real = getattr(llm, "name", "mock") != "mock"
        if audit and not real:
            raise ValueError("the audit needs a real model (--base-url / --model); it cannot run on the mock")
        res = gate_pack(out["tasks"], compile_rejected=out["compile_rejected"], pack_id=out["pack_id"],
                        min_writes=min_writes, round_id=out["pack_id"], accept=accept,
                        blind=None if blind else False, blind_cfg=_blind_cfg(llm, solver, blind, out["out_dir"]),
                        audit=audit, audit_cfg={"llm": llm} if audit else None,
                        rejected_root=Path(out["out_dir"]) / "rejected")
        out["accepted"], out["gate"] = res["accepted"], res["summary"]
        out["accepted_path"] = str(Path(out["out_dir"]) / "accepted.jsonl")
        write_jsonl(out["accepted_path"], res["accepted"])
    return out


def author_app(desc: str, llm, *, n_tasks: int = 14, min_tasks: int = 10, rules: Iterable[str] | None = None,
               gate: bool = True, accept: bool = True, out_dir: str | Path | None = None,
               rules_dir: str | Path | None = None, pack_id: str | None = None, solver=None,
               blind: bool = True) -> dict:
    """Ask `llm` for a new micro-app matching `desc` and for `n_tasks` companion tasks; with gate=True the app and
    its tasks go through the capability gate (at least `min_tasks` tasks must pass for the app to be accepted).
    `solver` and `blind` are those of `author_tasks`."""
    from pa_envs.evolve import op_add_capability as AC
    from pa_envs.evolve.registry import write_jsonl
    out = AC.run(desc, llm, n_tasks=n_tasks, out_dir=out_dir, pack_id=pack_id,
                 extra_rules=rule_text(rules, rules_dir))
    cap = out.get("capability")
    if gate and cap is not None and not out["problems"]:
        from pa_envs.evolve.gate import gate_capability
        res = gate_capability(cap, out["tasks"], smoke=out["smoke"], compile_rejected=out["compile_rejected"],
                              pack_id=out["pack_id"], round_id=out["pack_id"], min_tasks=min_tasks,
                              blind=None if blind else False, blind_cfg=_blind_cfg(llm, solver, blind, out["out_dir"]),
                              accept=accept, rejected_root=Path(out["out_dir"]) / "rejected")
        out["accepted"], out["gate"] = res["accepted"], res["summary"]
        out["accepted_path"] = str(Path(out["out_dir"]) / "accepted.jsonl")
        write_jsonl(out["accepted_path"], res["accepted"])
    return out


# ------------------------------------------------------------------------------------------------ plan, domains
def check_stats(stats: Any, strategy: dict | None = None) -> list[str]:
    """Problems that make a statistics file unusable as an authoring signal (empty list = usable)."""
    st = strategy or load_strategy()
    if not isinstance(stats, dict):
        return ["not a JSON object"]
    probs = []
    if stats.get("schema") != STATS_SCHEMA:
        probs.append(f"schema is {stats.get('schema')!r}, expected {STATS_SCHEMA!r} (training/tools/train_stats.py)")
    if stats.get("source") != STATS_SOURCE:
        probs.append(f"source is {stats.get('source')!r}, expected {STATS_SOURCE!r}")
    ov = stats.get("overall")
    if not isinstance(ov, dict) or not isinstance(ov.get("n_episodes"), int) or ov["n_episodes"] <= 0:
        probs.append("overall.n_episodes is missing or zero")
    blob = json.dumps(stats, ensure_ascii=False)
    probs += [f"mentions {tok!r}, which is listed under never_read" for tok in st["never_read"] if tok in blob]
    return probs


def stats_brief(stats: dict) -> str:
    ov = stats.get("overall") or {}
    lines = [f"Training rollout summary (training episodes ONLY, steps={stats.get('steps')}): "
             f"{ov.get('n_episodes')} episodes across {ov.get('n_tasks')} tasks, pass rate {ov.get('pass_rate')}, "
             f"all_pass={ov.get('tasks_all_pass')}, mixed={ov.get('tasks_mixed')}, all_fail={ov.get('tasks_all_fail')}."]
    share = ((stats.get("by_class") or {}).get("share_of_failed")) or {}
    if share:
        lines.append("- Failed episode breakdown by check class: "
                     + ", ".join(f"{k}={v:.2f}" for k, v in sorted(share.items(), key=lambda kv: -kv[1])))
    b = stats.get("behavior") or {}
    lines.append(f"- Behaviour: median turns={b.get('turns_median')}, parse_error_frac="
                 f"{b.get('parse_error_episode_frac')}, max_turns_frac={b.get('max_turns_frac')}, "
                 f"tool_error_frac={b.get('tool_error_episode_frac')}")
    return "\n".join(lines)


def _allocate(n: int, weights: dict[str, float]) -> dict[str, int]:
    keys = list(weights)
    if n <= 0:
        return {k: 0 for k in keys}
    if n < len(keys):
        top = sorted(keys, key=lambda k: (-weights[k], k))[:n]
        return {k: int(k in top) for k in keys}
    tot = sum(weights.values())
    raw = {k: n * weights[k] / tot for k in keys}
    got = {k: max(1, int(raw[k])) for k in keys}
    while sum(got.values()) < n:
        got[max(keys, key=lambda x: (raw[x] - got[x], weights[x]))] += 1
    while sum(got.values()) > n:
        got[max((x for x in keys if got[x] > 1), key=lambda x: (got[x] - raw[x], -weights[x]))] -= 1
    return got


def plan(stats: dict, *, n_apps: int = 6, n_batches: int = 18, strategy: dict | None = None) -> dict:
    """Split the next round between the focus classes in proportion to what failed in training.

    Each focus class collects the failed-check classes listed for it in strategy["focus_from_failed_checks"]; a
    class never gets less than strategy["focus_floor"] of the weight. "apps_by_focus" / "batches_by_focus" divide
    `n_apps` new apps and `n_batches` task batches accordingly; "suggest_harder" is true once the training pass
    rate reaches strategy["harder_when_pass_rate_at_least"].
    """
    st = strategy or load_strategy()
    probs = check_stats(stats, st)
    if probs:
        raise ValueError("unusable statistics file: " + "; ".join(probs))
    share = ((stats.get("by_class") or {}).get("share_of_failed")) or {}
    groups = st["focus_from_failed_checks"]
    raw = {f: sum(float(share.get(c) or 0.0) for c in classes) for f, classes in groups.items()}
    tot = sum(raw.values())
    w = {f: max(float(st["focus_floor"]), raw[f] / tot) for f in groups} if tot > 0 else {f: 1.0 for f in groups}
    s = sum(w.values())
    by_app = stats.get("by_app") or {}
    weak = sorted(by_app.items(), key=lambda kv: (kv[1].get("pass_rate") if kv[1].get("pass_rate") is not None
                                                  else 1.0, kv[0]))[:6]
    rate = (stats.get("overall") or {}).get("pass_rate")
    return {"weights": {f: round(w[f] / s, 3) for f in groups},
            "apps_by_focus": _allocate(n_apps, w), "batches_by_focus": _allocate(n_batches, w),
            "weak_apps": [{"app": a, "pass_rate": i.get("pass_rate"), "n_episodes": i.get("n_episodes")}
                          for a, i in weak],
            "overall_pass_rate": rate,
            "suggest_harder": bool(rate is not None and rate >= float(st["harder_when_pass_rate_at_least"]))}


def read_terms(path: str | Path | None) -> list[str]:
    """Lines of a term list (blank lines and lines starting with # are skipped)."""
    if not path:
        return []
    return [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines()
            if x.strip() and not x.lstrip().startswith("#")]


def domain_messages(stats: dict, n: int, existing: dict[str, str], *, exclude: Iterable[str] = (),
                    apps_by_focus: dict[str, int] | None = None, strategy: dict | None = None) -> list[dict]:
    """The messages `propose_domains` sends: the statistics summary, how many apps to propose per focus class, the
    domains that already exist, and the reserved terms."""
    st = strategy or load_strategy()
    mix = apps_by_focus or plan(stats, n_apps=n, strategy=st)["apps_by_focus"]
    want = [f"- {k} app(s) built mainly to stress {f} ({st['focus_brief'][f]['name']}): {st['focus_brief'][f]['app']}."
            for f, k in mix.items() if k > 0]
    ex = "\n".join(f"- {k}: {v[:160]}" for k, v in sorted(existing.items())) or "- (none yet)"
    reserved = list(exclude)
    system = ("You design small, self-contained personal / household / hobby / work micro-apps for training a "
              "tool-using assistant. Each micro-app is a Python state machine with 8-12 tools. You only propose "
              "domains here; code comes later.")
    user = (f"## Training rollout aggregate summary\n{stats_brief(stats)}\n\n"
            f"## What to propose\nPropose {n} NEW micro-app domains, in this mix:\n" + "\n".join(want)
            + "\n\nEach domain must be clearly different from every existing domain below, realistic for one person "
              "or a small group, and rich enough for 18-30 seed records with near-duplicates.\n\n"
              f"## Existing domains (do not repeat or closely imitate)\n{ex}\n\n"
            + ("## Reserved (do not propose these, or anything that implements them under another name)\n"
               + "\n".join(f"- {t}" for t in reserved) + "\n\n" if reserved else "")
            + '## Output\nJSON only: {"domains": [{"app": "CamelCaseName (letters only, 6-14 chars)", '
              f'"focus": "{"|".join(st["focus_from_failed_checks"])}", '
              '"desc": "one paragraph (60-110 words) in the style: records and their fields, states and allowed '
              'transitions, rules and limits, cross-record links"}]}')
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", text.lower()))


def check_domain(d: Any, existing: dict[str, str], *, exclude: Iterable[str] = (),
                 strategy: dict | None = None) -> list[str]:
    """Reasons to reject a proposed domain (empty list = usable)."""
    st = strategy or load_strategy()
    if not isinstance(d, dict):
        return ["not_an_object"]
    app, desc = str(d.get("app") or ""), str(d.get("desc") or "")
    probs = []
    if not _APP_NAME.match(app):
        probs.append("bad_name")
    if app.lower() in {x.lower() for x in existing}:
        probs.append("name_taken")
    if d.get("focus") not in st["focus_from_failed_checks"]:
        probs.append("bad_focus")
    if len(desc.split()) < 30:
        probs.append("desc_short")
    low = f"{app} {desc}".lower()
    probs += [f"reserved:{t}" for t in exclude if re.search(r"\b" + re.escape(t.lower()), low)]
    ws = _words(desc)
    for k, v in existing.items():
        j = len(ws & _words(v)) / max(1, len(ws | _words(v)))
        if j >= float(st["domain_similarity_max"]):
            probs.append(f"near_domain:{k}:{j:.2f}")
    return probs


def existing_domains() -> dict[str, str]:
    """App name -> description for the apps the environment already has (built-in ones and the local pool)."""
    from pa_envs.evolve.registry import load_pool
    out = {a: "built-in app" for a in ("Calendar", "Contacts", "Emails", "Messages", "Files")}
    for c in load_pool()[0]:
        out[c.app] = str(c.meta.get("desc") or c.meta.get("summary") or "")
    return out


def propose_domains(stats: dict, n: int, llm, *, existing: dict[str, str] | None = None,
                    exclude: Iterable[str] | None = None, strategy: dict | None = None, rounds: int = 2) -> dict:
    """Ask `llm` for `n` app domains. Proposals are checked by `check_domain`; the rejected ones are reported back
    to the model once. Returns {"chosen": [...], "rejected": [...], "prompt": the first user message}."""
    st = strategy or load_strategy()
    probs = check_stats(stats, st)
    if probs:
        raise ValueError("unusable statistics file: " + "; ".join(probs))
    exclude = list(read_terms(st.get("exclude_domains_file")) if exclude is None else exclude)
    existing = dict(existing_domains() if existing is None else existing)
    msgs = domain_messages(stats, n + 2, existing, exclude=exclude, strategy=st,
                           apps_by_focus=plan(stats, n_apps=n + 2, strategy=st)["apps_by_focus"])
    if getattr(llm, "name", "") == "mock" and "propose_domains" not in getattr(llm, "routes", {}):
        llm.routes["propose_domains"] = _mock_domains          # offline dry run: canned proposals
    first = msgs[1]["content"]
    chosen: list[dict] = []
    rejected: list[dict] = []
    for _ in range(max(1, rounds)):
        obj = llm.chat_json(msgs, kind="propose_domains")
        for d in (obj.get("domains") if isinstance(obj, dict) else obj) or []:
            why = check_domain(d, existing | {c["app"]: c["desc"] for c in chosen}, exclude=exclude, strategy=st)
            if why:
                rejected.append({"app": d.get("app") if isinstance(d, dict) else None, "why": why})
            elif len(chosen) < n:
                chosen.append({"app": d["app"], "focus": d["focus"], "desc": d["desc"]})
        if len(chosen) >= n:
            break
        msgs = msgs + [{"role": "user", "content": f"Only {len(chosen)} were usable (rejected: "
                        f"{json.dumps(rejected)[:1500]}). Propose {n - len(chosen) + 2} more, same format, "
                        f"different from all above."}]
    return {"chosen": chosen, "rejected": rejected, "prompt": first}


def _mock_domains(messages: list[dict]) -> str:
    """Canned reply for dry runs without a model: three made-up domains, one per focus class."""
    return json.dumps({"domains": [
        {"app": "SeedLibrary", "focus": "restraint",
         "desc": "Seed packets belong to a shelf and carry a variety, a harvest year, a germination grade and a "
                 "status (stocked, lent, returned, retired). A packet may be lent only while stocked and only to "
                 "a member whose borrowing card is active; retired packets never change again. Every shelf keeps "
                 "a sowing window, and packets of one variety differ only in harvest year or grade, so most of "
                 "them must stay untouched when one is lent."},
        {"app": "ChoirRota", "focus": "comms",
         "desc": "Rehearsal slots list a voice group, a room, a conductor and the singers assigned to them. A "
                 "slot moves from planned to confirmed to finished, and a confirmed slot can be swapped with "
                 "another one of the same voice group. Each swap affects different singers, and every affected "
                 "singer has to learn the old and the new room and hour, while the singers of untouched slots "
                 "hear nothing."},
        {"app": "KayakFleet", "focus": "pick",
         "desc": "Boats have a hull class, a length, a load limit, a service date and a dock. Bookings reserve "
                 "one boat for a paddler on a day and move from requested to approved to completed. Several "
                 "boats are nearly identical, and the valid one is found from the paddler's weight against the "
                 "load limit, the service date against the booking day, and the shortest hull as the "
                 "tie-break."}]})


# ------------------------------------------------------------------------------------------------ select, mix
def _hash(salt: str, task_id: str) -> str:
    return hashlib.sha1(f"{salt}|{task_id}".encode()).hexdigest()


def read_results(run_dirs: Iterable[str | Path]) -> dict[str, dict]:
    """Per task over the given `eval` output directories: n episodes, ok passes, p pass rate, mean progress.
    Episodes that ended in an infrastructure error are not counted."""
    acc: dict[str, list[tuple[bool, float]]] = defaultdict(list)
    for run in run_dirs:
        p = Path(run)
        p = p / "results.jsonl" if p.is_dir() else p
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error"):
                continue
            acc[r["task_id"]].append((bool(r.get("success")), float(r.get("progress") or 0.0)))
    return {tid: {"n": len(v), "ok": sum(s for s, _ in v), "p": sum(s for s, _ in v) / len(v),
                  "progress": sum(g for _, g in v) / len(v)} for tid, v in acc.items()}


def select(results: dict[str, dict], n: int = 0, *, strategy: dict | None = None, salt: str = "select") -> dict:
    """Sort candidate tasks by how much the current checkpoint can learn from them.

    A task needs at least strategy["rollouts_per_candidate"] counted episodes. With [lo, hi] =
    strategy["keep_pass_rate"]:
      keep       lo <= pass rate <= hi, most informative first (4 p (1 - p), ties broken by a hash of the task id)
      too_hard   pass rate < lo: set aside and try again after the next update; those with mean progress of at
                 least strategy["near_miss_progress"] come first (they may fill up `keep` when it is short)
      too_easy   pass rate > hi: a spare pool, used only when nothing else is left
    `n` > 0 cuts "picked" to the first n of keep + near misses.
    """
    st = strategy or load_strategy()
    lo, hi = (float(x) for x in st["keep_pass_rate"])
    need, near = int(st["rollouts_per_candidate"]), float(st["near_miss_progress"])
    keep, hard, easy, short = [], [], [], []
    for tid in sorted(results):
        r = results[tid]
        if r["n"] < need:
            short.append(tid)
        elif r["p"] < lo:
            hard.append(tid)
        elif r["p"] > hi:
            easy.append(tid)
        else:
            keep.append(tid)
    keep.sort(key=lambda t: (-round(4 * results[t]["p"] * (1 - results[t]["p"]), 6), _hash(salt, t)))
    hard.sort(key=lambda t: (-round(results[t]["progress"], 6), _hash(salt, t)))
    near_miss = [t for t in hard if results[t]["progress"] >= near]
    picked = keep + near_miss
    return {"picked": picked[:n] if n > 0 else picked, "keep": keep, "too_hard": hard, "too_easy": easy,
            "not_enough_rollouts": short, "near_miss": near_miss, "window": [lo, hi], "min_rollouts": need}


def mix(old_ids: Iterable[str], new_ids: Iterable[str], size: int, *, used: Iterable[str] = (),
        strategy: dict | None = None, salt: str = "round") -> dict:
    """The task list of one round: strategy["new_task_share"] of `size` from `new_ids` (in the order given, i.e. the
    order of `select`), the rest drawn from `old_ids` by a hash of salt and task id, skipping `used`. The draw looks
    at nothing but task ids, so old tasks are never picked by how the model did on them."""
    st = strategy or load_strategy()
    new_ids, seen = list(new_ids), set(used)
    n_new = min(len(new_ids), int(round(size * float(st["new_task_share"]))))
    pool = sorted((t for t in set(old_ids) if t not in seen), key=lambda t: _hash(salt, t))
    n_old = size - n_new
    if len(pool) < n_old:
        raise ValueError(f"only {len(pool)} unused old tasks for {n_old} places; lower the size or reuse old tasks")
    return {"old": pool[:n_old], "new": new_ids[:n_new], "size": size, "new_task_share": st["new_task_share"]}
