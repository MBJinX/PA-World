"""Command line entry points of the public release.

    # 1) self-check the tasks (no model needed): reference policy = 1, no-op = 0, every counter-example = 0
    python -m pa_envs.cli selfcheck --tasks data/dev/live_dev.jsonl

    # 2) evaluate any OpenAI-compatible chat endpoint under protocol v3
    #    (--agent reference instead of --base-url / --model plays the reference policy: a full episode, no model)
    python -m pa_envs.cli eval --tasks data/dev/live_dev.jsonl \
        --base-url http://127.0.0.1:8000/v1 --model Qwen3.5-4B --k 1 --workers 4 --out runs/qwen35_4b

    # 3) summarise one or more runs
    python -m pa_envs.cli report runs/qwen35_4b [runs/other ...]

    # 4) scaffold a new app plugin (a working skeleton that already passes the quality gate)
    python -m pa_envs.cli new-app Pharmacy --out plugins

    # 5) serve tasks over HTTP for a trainer or an agent in another process (SPEC.md section 3.3)
    python -m pa_envs.cli serve --tasks data/dev/live_dev.jsonl --port 9100

    # 6) let a model write tasks or a new app, then gate them (docs/authoring.md). --mock runs offline on canned
    #    replies; --print-prompt shows the exact prompt without calling anything
    python -m pa_envs.cli author tasks --goal "two-step task: schedule a meeting and send a notice" --n 10 --mock

For selfcheck and eval the environment runs in-process (no separate server is needed). Each episode is one event-driven task: a simulated
clock, e-mails / SMS / late results arriving over several simulated days, and a rule-based judge at the end.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path


def load_tasks(path: str, only: str = "", limit: int = 0) -> list[dict]:
    from pa_envs import api
    try:
        return api.load_tasks(path, only, limit)
    except ValueError as e:
        raise SystemExit(str(e)) from None


# ------------------------------------------------------------------------------------------------ selfcheck
def cmd_selfcheck(a) -> int:
    from pa_envs import api
    tasks = load_tasks(a.tasks, a.only, a.limit)
    n_ok = n_neg = 0
    t0 = time.time()
    for t in tasks:
        row = api.selfcheck_one(t)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        n_ok += int(row["ok"])
        n_neg += row["n_counter_examples"]
    extra = f"; extra action and {n_neg} counter-examples score 0" if n_neg else ""
    print(f"selfcheck: {n_ok}/{len(tasks)} tasks OK (reference scores 1, no-op scores 0{extra}) "
          f"in {time.time() - t0:.1f}s")
    return 0 if n_ok == len(tasks) else 1


# ------------------------------------------------------------------------------------------------ eval
def cmd_eval(a) -> int:
    from pa_envs import api
    proto = api.protocol("v3", window=a.window, temperature=a.temperature)
    tasks = load_tasks(a.tasks, a.only, a.limit)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.agent == "openai" and not (a.base_url and a.model):
        raise SystemExit("eval: --base-url and --model are required (or use --agent reference)")
    meta = {"tasks": a.tasks, "n_tasks": len(tasks), "k": a.k, "agent": a.agent, "base_url": a.base_url,
            "model": a.model,
            "protocol": proto.summary() if hasattr(proto, "summary") else proto.name,
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (out / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str))

    def factory(task):
        if a.agent == "reference":
            return api.reference_agent(task)
        return api.openai_agent(a.base_url, a.model, api_key_env=a.api_key_env, proto=proto, timeout=a.timeout,
                                template_kwargs=not a.no_template_kwargs)

    api.evaluate(tasks, None, k=a.k, workers=a.workers, out=out, proto=proto, agent_factory=factory, verbose=True,
                 session_log=a.session_log)
    return 0


# ------------------------------------------------------------------------------------------------ serve
def cmd_serve(a) -> int:
    from pa_envs import api
    api.serve(load_tasks(a.tasks, a.only, a.limit), a.host, a.port, a.max_sessions, session_log=a.session_log)
    return 0


# ------------------------------------------------------------------------------------------------ new-app
def cmd_new_app(a) -> int:
    from pa_envs.scaffold import new_app
    try:
        files = new_app(a.name, a.out, a.force)
    except (ValueError, FileExistsError) as e:
        raise SystemExit(f"new-app: {e}") from None
    d = files[0].parent
    low = a.name.lower()
    print(f"created {d}/")
    for f in files:
        print(f"  {f.name}")
    print(f"next:\n  python {d}/gen_{low}.py --out runs/{low}_tasks      # builds tasks and runs the quality gate\n"
          f"  then follow {d}/CHECKLIST.md")
    return 0


# ------------------------------------------------------------------------------------------------ author
def _read_jsonl(path: str) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _author_llm(a, kind: str):
    """The model behind --base-url / --model (or the offline mock). Every prompt and reply is logged, without the
    API key: under <--out>/llm_logs when an output directory is given, else under outputs/evolve/llm_logs."""
    from pa_envs.evolve.llm import llm_from_args
    from pa_envs.evolve.registry import EVOLVE_OUT
    out = getattr(a, "out", "")
    log = (Path(out) if Path(out).suffix == "" else Path(out).parent) / "llm_logs" if out else \
        EVOLVE_OUT / "llm_logs" / f"author_{kind}_{time.strftime('%m%d%H%M%S')}"
    if getattr(a, "tools_via_responses", False):
        _tools_via_responses(a.model)
    return llm_from_args(a, log_dir=log)


def _tools_via_responses(model: str | None) -> None:
    """Some gateways answer a chat/completions request that carries tools only after minutes, or not at all, for
    models that must use the Responses API. This tells the client to go there directly for `model`."""
    from pa_envs.evolve import llm as L
    L._QUIRKS.setdefault(model or "default", {})["tools_via_responses"] = True


def _author_solver(a, kind: str):
    """The model for the blind solve when it is not the authoring model (--solver-*); None means "the same"."""
    if not getattr(a, "solver_model", "") and not getattr(a, "solver_base_url", ""):
        return None
    from pa_envs.evolve.llm import make_llm
    model = a.solver_model or a.model
    if getattr(a, "tools_via_responses", False):
        _tools_via_responses(model)
    out = getattr(a, "out", "")
    return make_llm(a.solver_base_url or a.base_url, model, api_key_env=a.solver_api_key_env or a.api_key_env,
                    api_style=a.api_style, log_dir=(Path(out) / "llm_logs_solver") if out else None)


def _author_rules(a, st: dict) -> list[str]:
    rules = [x for x in a.rules.split(",") if x] if a.rules is not None else list(st["default_rules"])
    if getattr(a, "focus", ""):
        rules.append(f"focus_{a.focus}")
    if getattr(a, "harder", False):
        rules.append("harder")
    return rules


def _print_messages(msgs: list[dict]) -> None:
    for m in msgs:
        print(f"===== {m['role']} =====\n{m['content']}\n")


def cmd_author(a) -> int:
    from pa_envs import authoring as A
    try:
        return _author(a, A, A.load_strategy(a.strategy))
    except ValueError as e:
        raise SystemExit(f"author {a.step}: {e}") from None


def _author(a, A, st: dict) -> int:
    def show(obj) -> None:
        print(json.dumps(obj, ensure_ascii=False, indent=1, default=str))

    if a.step == "rules":
        if a.name:
            print(A.rule_text([a.name], a.rules_dir))
        else:
            for n in A.rule_names(a.rules_dir):
                print(f"{n:<20} {A.rule_text([n], a.rules_dir).splitlines()[0][:96]}")
        return 0
    if a.step == "tasks":
        rules = _author_rules(a, st)
        if a.print_prompt:
            _print_messages(A.task_messages(a.goal, a.n, rules=rules, min_writes=a.min_writes, example=a.example,
                                            rules_dir=a.rules_dir))
            return 0
        out = A.author_tasks(a.goal, a.n, _author_llm(a, "tasks"), rules=rules, min_writes=a.min_writes,
                             example=a.example, gate=not a.no_gate, audit=a.audit, out_dir=a.out or None,
                             rules_dir=a.rules_dir, solver=_author_solver(a, "tasks"), blind=not a.no_blind)
        show({"pack_id": out["pack_id"], "llm": out.get("llm"), "rules": rules, "error": out.get("error"),
              "n_blueprints": len(out["specs"]), "n_compiled": len(out["tasks"]),
              "n_compile_rejected": len(out["compile_rejected"]), "n_repaired": out.get("n_repaired"),
              "n_accepted": len(out["accepted"]) if "accepted" in out else None,
              "reject_reasons": (out.get("gate") or {}).get("reject_reasons"),
              "blind_solve": (out.get("gate") or {}).get("blind"),
              "tasks": out.get("accepted_path") or str(Path(out["out_dir"]) / "tasks.jsonl"),
              "out_dir": out["out_dir"]})
        return 0 if (out.get("accepted") if "accepted" in out else out["tasks"]) else 1
    if a.step == "app":
        rules = [x for x in (a.rules or "").split(",") if x]
        out = A.author_app(a.describe, _author_llm(a, "app"), n_tasks=a.n_tasks, min_tasks=a.min_tasks, rules=rules,
                           gate=not a.no_gate, out_dir=a.out or None, rules_dir=a.rules_dir,
                           solver=_author_solver(a, "app"), blind=not a.no_blind)
        cap = out.get("capability")
        show({"pack_id": out["pack_id"], "llm": out.get("llm"), "app": cap.app if cap else None,
              "tools": cap.tool_names if cap else [], "problems": out["problems"],
              "n_compiled": len(out["tasks"]), "n_compile_rejected": len(out["compile_rejected"]),
              "n_accepted": len(out["accepted"]) if "accepted" in out else None,
              "reject_reasons": (out.get("gate") or {}).get("reject_reasons"),
              "tasks": out.get("accepted_path") or str(Path(out["out_dir"]) / "tasks.jsonl"),
              "out_dir": out["out_dir"]})
        return 0 if cap is not None and not out["problems"] and out.get("accepted", out["tasks"]) else 1
    if a.step == "plan":
        show(A.plan(json.loads(Path(a.stats).read_text(encoding="utf-8")), n_apps=a.n_apps, n_batches=a.n_batches,
                    strategy=st))
        return 0
    if a.step == "domains":
        stats = json.loads(Path(a.stats).read_text(encoding="utf-8"))
        exclude = A.read_terms(a.exclude_file or st.get("exclude_domains_file"))
        if a.print_prompt:
            probs = A.check_stats(stats, st)
            if probs:
                raise ValueError("unusable statistics file: " + "; ".join(probs))
            _print_messages(A.domain_messages(stats, a.n, A.existing_domains(), exclude=exclude, strategy=st))
            return 0
        out = A.propose_domains(stats, a.n, _author_llm(a, "domains"), exclude=exclude, strategy=st)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(out["chosen"], ensure_ascii=False, indent=1), encoding="utf-8")
        show({"chosen": out["chosen"], "rejected": out["rejected"], "n_reserved_terms": len(exclude)})
        return 0 if out["chosen"] else 1
    if a.step == "select":
        res = A.read_results(a.run)
        sel = A.select(res, a.n, strategy=st)
        if a.out:
            if not a.tasks:
                raise ValueError("--out needs --tasks (the candidate task file the runs were made on)")
            by_id = {t["task_id"]: t for t in _read_jsonl(a.tasks)}
            for name in ("picked", "too_hard", "too_easy"):
                _write_jsonl(Path(a.out) / f"{name}.jsonl", [by_id[t] for t in sel[name] if t in by_id])
            (Path(a.out) / "select.json").write_text(json.dumps({"select": sel, "results": res}, indent=1),
                                                     encoding="utf-8")
        show({k: (len(v) if isinstance(v, list) and k not in ("window",) else v) for k, v in sel.items()}
             | {"picked_ids": sel["picked"], "out": a.out or None})
        return 0
    if a.step == "mix":
        old, new = _read_jsonl(a.old), _read_jsonl(a.new)
        used_path = Path(a.used) if a.used else None
        used = used_path.read_text(encoding="utf-8").split() if used_path and used_path.is_file() else []
        m = A.mix([t["task_id"] for t in old], [t["task_id"] for t in new], a.size, used=used, strategy=st,
                  salt=a.salt)
        by_id = {t["task_id"]: t for t in old + new}
        _write_jsonl(Path(a.out), [by_id[t] for t in m["old"] + m["new"]])
        if used_path:
            used_path.parent.mkdir(parents=True, exist_ok=True)
            used_path.write_text("\n".join(used + m["old"] + m["new"]) + "\n", encoding="utf-8")
        show({"out": a.out, "size": len(m["old"]) + len(m["new"]), "n_old": len(m["old"]), "n_new": len(m["new"]),
              "new_task_share": m["new_task_share"], "used": str(used_path) if used_path else None})
        return 0
    raise SystemExit(f"author: unknown step {a.step}")


def _author_parser(sub) -> None:
    from pa_envs.evolve.llm import add_llm_args
    au = sub.add_parser("author", help="let a model write tasks or apps, and choose what to train on next",
                        description="Model-assisted authoring (docs/authoring.md). The rule packs and the numbers "
                                    "used here are files you can copy and edit: --rules-dir, --strategy.")
    steps = au.add_subparsers(dest="step", required=True)

    def step(name: str, help_: str, llm: bool = False):
        p = steps.add_parser(name, help=help_)
        p.add_argument("--strategy", default="", help="JSON file overriding keys of pa_envs/authoring/strategy.json")
        p.add_argument("--rules-dir", default=None, help="directory of rule packs (default: pa_envs/authoring/rules)")
        if llm:
            add_llm_args(p)
            p.add_argument("--tools-via-responses", action="store_true",
                           help="send requests that carry tools to the Responses API (for gateways that stall on "
                                "chat/completions with tools)")
        return p

    def solver_args(p) -> None:
        p.add_argument("--solver-base-url", default="", help="endpoint of the model for the blind solve (default: --base-url)")
        p.add_argument("--solver-model", default="", help="model for the blind solve (default: the authoring model)")
        p.add_argument("--solver-api-key-env", default="", help="env var holding its key (default: --api-key-env)")
        p.add_argument("--no-blind", action="store_true", help="skip the blind solve; the mechanical gate still runs")

    r = step("rules", "list the rule packs, or print one")
    r.add_argument("name", nargs="?", default="")
    t = step("tasks", "a model writes task blueprints; they are compiled and gated", llm=True)
    t.add_argument("--goal", required=True, help="what the tasks should exercise, in one or two sentences")
    t.add_argument("--n", type=int, default=10)
    t.add_argument("--rules", default=None, help="comma separated rule packs (default: default_rules of the strategy)")
    t.add_argument("--focus", default="", choices=("", "restraint", "comms", "pick"), help="adds the pack focus_<name>")
    t.add_argument("--harder", action="store_true", help="adds the pack harder")
    t.add_argument("--min-writes", type=int, default=1, help="state-changing steps every task must have")
    t.add_argument("--example", default="", help="a user request that went wrong, shown to the model as raw speech")
    t.add_argument("--no-gate", action="store_true", help="compile only")
    t.add_argument("--audit", action="store_true",
                   help="also let the model review each task's instruction against its checks (needs a real model)")
    t.add_argument("--print-prompt", action="store_true", help="print the messages and exit; no model is called")
    t.add_argument("--out", default="", help="output directory (default: outputs/evolve/staging/<pack id>)")
    solver_args(t)
    ap_ = step("app", "a model writes a new micro-app and its companion tasks; both are gated", llm=True)
    ap_.add_argument("--describe", required=True, help="records and fields, states and transitions, rules and limits")
    ap_.add_argument("--n-tasks", type=int, default=14)
    ap_.add_argument("--min-tasks", type=int, default=10, help="companion tasks that must pass for the app to be kept")
    ap_.add_argument("--rules", default="", help="comma separated rule packs added to the companion-task rules")
    ap_.add_argument("--no-gate", action="store_true")
    ap_.add_argument("--out", default="")
    solver_args(ap_)
    pl = step("plan", "training-rollout statistics -> weights of the focus classes")
    pl.add_argument("--stats", required=True, help="file written by training/tools/train_stats.py")
    pl.add_argument("--n-apps", type=int, default=6)
    pl.add_argument("--n-batches", type=int, default=18)
    d = step("domains", "training-rollout statistics -> a model proposes app domains to build next", llm=True)
    d.add_argument("--stats", required=True)
    d.add_argument("--n", type=int, default=6)
    d.add_argument("--exclude-file", default="", help="reserved terms, one per line (default: the strategy's file)")
    d.add_argument("--print-prompt", action="store_true")
    d.add_argument("--out", default="", help="write the chosen domains to this JSON file")
    s = step("select", "pass counts of candidate tasks under the current checkpoint -> which to train on")
    s.add_argument("--run", action="append", required=True, help="an `eval` output directory; repeatable")
    s.add_argument("--n", type=int, default=0, help="how many to pick (0 = all that qualify)")
    s.add_argument("--tasks", default="", help="the candidate task file (needed with --out)")
    s.add_argument("--out", default="", help="directory for picked.jsonl / too_hard.jsonl / too_easy.jsonl")
    m = step("mix", "old tasks + selected new tasks -> the task file of the next round")
    m.add_argument("--old", required=True, help="task file to draw old tasks from")
    m.add_argument("--new", required=True, help="task file of selected new tasks (e.g. picked.jsonl)")
    m.add_argument("--size", type=int, required=True, help="number of tasks in the round")
    m.add_argument("--used", default="", help="file of task ids already used (one per line); read and extended")
    m.add_argument("--salt", default="round", help="changes the draw of old tasks; use the round number")
    m.add_argument("--out", required=True)


# ------------------------------------------------------------------------------------------------ report
def cmd_report(a) -> int:
    fam_of = {}
    for run in a.runs:
        rp = Path(run) / "results.jsonl"
        dedup: dict[tuple, dict] = {}
        for idx, x in enumerate(open(rp, encoding="utf-8")):
            if not x.strip():
                continue
            r = json.loads(x)
            key = (r["task_id"], r.get("k", idx))
            if key not in dedup or not r.get("error"):
                dedup[key] = r
        rows = list(dedup.values())
        by = defaultdict(list)
        for r in rows:
            tid = r["task_id"]
            fam = fam_of.setdefault(tid, tid.split("/")[-1].rsplit("_", 3)[0] if tid.startswith("live_")
                                    else "starter (static / multi-segment)")
            by[fam].append(bool(r.get("success")))
        allv = [bool(r.get("success")) for r in rows]
        print(f"== {run}: pass {sum(allv)}/{len(allv)} = {100 * sum(allv) / max(1, len(allv)):.1f}%  "
              f"(errors {sum(1 for r in rows if r.get('error'))}, over-context {sum(1 for r in rows if r.get('over_ctx'))})")
        for fam in sorted(by):
            v = by[fam]
            print(f"   {fam:<16} {sum(v):>3}/{len(v):<3} {100 * sum(v) / len(v):5.1f}%")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pa_envs.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selfcheck", help="reference = 1, no-op = 0, counter-examples = 0")
    s.add_argument("--tasks", required=True)
    s.add_argument("--only", default="", help="comma separated task ids (or id suffixes)")
    s.add_argument("--limit", type=int, default=0)
    e = sub.add_parser("eval", help="run a model on tasks under protocol v3")
    e.add_argument("--tasks", required=True)
    e.add_argument("--agent", choices=("openai", "reference"), default="openai",
                   help="openai: a model behind --base-url; reference: the task's scripted reference policy (no model)")
    e.add_argument("--base-url", default="", help="OpenAI-compatible endpoint, e.g. http://127.0.0.1:8000/v1")
    e.add_argument("--model", default="")
    e.add_argument("--api-key-env", default="", help="name of the env var holding the API key (empty = no key)")
    e.add_argument("--out", required=True)
    e.add_argument("--k", type=int, default=1, help="attempts per task")
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--only", default="")
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--window", type=int, default=0, help="context window in tokens (default: protocol v3 = 65536)")
    e.add_argument("--temperature", type=float, default=None, help="default: protocol v3 = 0.7")
    e.add_argument("--timeout", type=float, default=600)
    e.add_argument("--no-template-kwargs", action="store_true",
                   help="do not send chat_template_kwargs (for endpoints other than vLLM / SGLang)")
    e.add_argument("--session-log", action="store_true",
                   help="store the simulated-time action log of each episode in its trajectory file")
    r = sub.add_parser("report", help="pass rate per task family")
    r.add_argument("runs", nargs="+")
    n = sub.add_parser("new-app", help="scaffold a new app plugin that passes the quality gate as generated")
    n.add_argument("name", help="app name in CamelCase, e.g. Pharmacy")
    n.add_argument("--out", default="plugins", help="parent directory (default: ./plugins)")
    n.add_argument("--force", action="store_true", help="overwrite existing files")
    v = sub.add_parser("serve", help="serve tasks over HTTP")
    v.add_argument("--tasks", required=True)
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--port", type=int, default=9100)
    v.add_argument("--max-sessions", type=int, default=64)
    v.add_argument("--only", default="")
    v.add_argument("--limit", type=int, default=0)
    v.add_argument("--session-log", action="store_true")
    _author_parser(sub)
    a = ap.parse_args(argv)
    return {"selfcheck": cmd_selfcheck, "eval": cmd_eval, "report": cmd_report, "new-app": cmd_new_app,
            "serve": cmd_serve, "author": cmd_author}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
