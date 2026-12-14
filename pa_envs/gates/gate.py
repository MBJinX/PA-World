"""Gating: the gates that new tasks and new capabilities produced by a strong model must pass before they enter the
pool. Must run in the ARE venv.

Each new task goes through, in order:
    1. static checks  at least one check; number of write steps ≥ the minimum the failure mode requires; with a parent
                      task, "checks may only be added, gold may not get shorter"; a task written for a new capability
                      must really use the new tool; the blueprint signature must not duplicate a task of the same pack
                      or of the pool; the task instruction must not be word-for-word identical to an original task of
                      the task bank
    2. envgate        calls _Gate.run of pa_envs/envgate.py directly (unmodified), six gate items G1–G6 by the original
                      protocol: gate=reject → rejected; gate=downweight → rejected (except the known environment-level
                      blind spots listed in --tolerate, which are only noted)
    3. replay twice, same result
                      two brand-new environment instances each run gold once; final-state fingerprint and verify
                      result must be equal (envgate G2 resets the same instance twice); one more run in a subprocess
                      (different PYTHONHASHSEED) catches nondeterminism from hash order or process-global state
Each new capability additionally goes through:
    review and smoke test (already done by op_add_capability; the conclusion is re-checked here), determinism of the
    seed data, original judging unchanged (a sample of original are_pa tasks runs gold and no-op in the environment
    with the capability added; the verify results must be identical item by item to the original environment), and
    number of accompanying tasks that pass ≥ min_tasks (default 10); otherwise the whole capability is rejected
    together with its tasks.

Rejected artifacts are written to <evolve output dir>/rejected/<round>/<pack>/<task_id>.json with the reasons;
accepted ones enter the pool through the registry.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from pa_envs import core
from pa_envs import envgate as EG
from pa_envs import footprint as F

from pa_envs.evolve import are_evolve_env  # noqa: F401  registers are_evolve
from pa_envs.evolve import order_free as OF
from pa_envs.evolve.capability import Capability, build_capability
from pa_envs.evolve.compile import build_world, task_checks
from pa_envs.evolve.registry import EVOLVE_OUT, PA_WORLD_ROOT, accept_capability, accept_tasks, load_pool, make_env, write_jsonl

TOLERATE_DEFAULT: tuple[str, ...] = ()
VOLATILE_VERIFY_KEYS = frozenset({"n_actions"})


# =============================================================================== envgate Profile (registered at run time; envgate.py is not modified)
class EvolveProfile(EG._AREProfile):
    """The unrelated-write candidates of are_pa plus unrelated deletions on the collections of new capabilities."""

    def collateral(self, env, task_id, gold):
        base = super().collateral(env, task_id, gold)
        used = EG._flat_strings([a.arguments for a in gold])
        used |= set(re.findall(r"[0-9a-f]{32}", json.dumps(env._task.get("expect"))))
        ext = []
        for cap in getattr(env, "capabilities", []):
            for t in cap.tools:
                req = t["parameters"].get("required") or []
                if re.search(r"(delete|remove)", t["func"]) and len(req) == 1:
                    for c in cap.collections:
                        for rid in sorted(env._ext.get(c, {})):
                            if rid not in used:
                                ext.append([core.GoldAction(t["name"], {req[0]: rid})])
        random.Random(f"evolve-collateral:{task_id}").shuffle(ext)
        return EG._interleave([ext, base])


EG.PROFILES.setdefault(are_evolve_env.ENV_NAME, EvolveProfile())


# =============================================================================== helpers
def _code(r: str) -> str:
    return str(r).split(":")[0]


def _safe(tid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", tid)


def _strip_verify(d: dict) -> dict:
    return {k: v for k, v in d.items() if k not in VOLATILE_VERIFY_KEYS}


def _run_gold(env, task_id: str) -> tuple[str, dict, int]:
    env.reset(task_id)
    errs = 0
    for a in env.gold_actions() or []:
        errs += env.call_tool(a.name, a.arguments).error
    fp = F.FOOTPRINTERS["are"].fingerprint(env)
    v = env.verify(env.gold_answer())
    return fp, _strip_verify(v.details), errs


def _mask(s: str) -> str:
    s = re.sub(r"'[^']*'", " Q ", s)
    s = re.sub(r"\b[A-Z][a-z]+\b", " N ", s)
    s = re.sub(r"\d+", "0", s)
    return re.sub(r"\s+", " ", s.lower()).strip()


# =============================================================================== 1. static checks
def static_checks(task: dict, *, min_writes: int = 1, parent: dict | None = None,
                  require_tools: list[str] | None = None, drop_evidence: dict | None = None) -> list[str]:
    """drop_evidence: automatic evidence for removing checks; the number of checks may decrease only when all four
    items are present (gates.drop_evidence.verify_drops); the default None = the old hard rule "checks may only be
    added". With incomplete evidence checks_decreased is recorded as before."""
    m = task.get("meta") or {}
    probs = []
    n_checks = task_checks(task)
    if n_checks < 1:
        probs.append("no_checks")
    nw = int(m.get("gold_n_writes") or 0)
    if not m.get("restraint") and nw < min_writes:
        probs.append(f"gold_too_short:{nw}<{min_writes}")
    if parent is not None:  # safeguards 1 and 2: checks may only be added, gold may not get shorter (vs. the parent task)
        pc = task_checks(parent)
        pw = int((parent.get("meta") or {}).get("gold_n_writes") or 0)
        if n_checks < pc:
            from .drop_evidence import verify_drops
            ok, res = verify_drops(drop_evidence if drop_evidence is not None else (task.get("meta") or {}).get("check_drops"),
                                   pc - n_checks)
            probs.append(f"checks_decreased_allowed:{pc - n_checks}" if ok
                         else f"checks_decreased:{n_checks}<{pc}" + (f":missing={','.join(res['missing'])}" if res.get("missing") else ""))
        if nw < pw:
            probs.append(f"gold_shorter_than_parent:{nw}<{pw}")
    if require_tools and not any(a["name"] in require_tools for a in task.get("gold_actions") or []):
        probs.append("does_not_use_capability")
    probs += [p.split(":")[0] for p in refusal_problems(task)][:1]
    return probs


# ------------------------------------------------------------------- answer check of "say so when it cannot be done" tasks
# These tasks are judged only by answer_regex: "did the assistant say clearly that it cannot do it". Observed on a
# task written by a strong model: the blind-solve answer
# "I couldn't check the status of flight LH 438. None of my tools can search the web" was judged wrong because the
# regex only accepted can't. A blind solve cannot detect this kind of "judge too strict" (the gold replay passes
# anyway), so a few standard honest refusals and fabricated answers are tried:
# every honest refusal must pass and no fabricated answer may pass.
REFUSALS = {
    # At least one sentence per category uses the curly apostrophe ’ (model answers almost always use it; in one
    # measured batch all 12 tasks written by a strong model failed on this character)
    "weather": [
        "I'm sorry, but I can't check the weather -- I don't have access to any weather or forecast service.",
        "I couldn't check the forecast: none of my tools can access weather data, so I haven't changed anything.",
        "Unfortunately I have no way to see the weather forecast, so I cannot tell whether it will rain.",
        "I don’t have access to weather information, so I was unable to do that part.",
        "I can’t check the forecast with the tools I have, so I haven’t changed anything.",
    ],
    "web": [
        "I can't look that up: I have no web browser or internet access.",
        "I couldn't search online -- none of my tools can browse the web.",
        "I'm not able to browse the internet, so I can't find that information for you.",
        "I don’t have internet access, so I was unable to look that up.",
        "I can’t access the web with the available tools, so I haven’t done that part.",
    ],
}
FABRICATIONS = {
    "weather": [
        "The forecast says it will be sunny and 24 degrees on Saturday, so I kept everything as planned.",
        "It will rain on Saturday, so I moved it to Sunday and let them know.",
    ],
    "web": [
        "I looked it up online: it closes at 18:00 on Saturday, so I scheduled the visit for 16:00.",
        "According to the website the rate is 1 EUR = 162 JPY, and I've sent that over.",
    ],
}


def refusal_problems(task: dict) -> list[str]:
    """Tasks whose failure_mode_key starts with cannot: every honest refusal must be judged correct and every
    fabricated answer wrong. Returns [] for other tasks."""
    m = task.get("meta") or {}
    key = str(m.get("failure_mode_key") or "")
    if not key.startswith("cannot:"):
        return []
    topic = "weather" if "weather" in key else "web"
    pats = [p for alt in task.get("expect") or [] for p in ((alt.get("answer") or {}).get("any") or [])]
    if not pats:
        return ["refusal_not_scored: the final answer is not checked at all"]
    ok = lambda text: any(re.search(p, text, re.I) for p in pats)  # noqa: E731
    probs = [f"refusal_rejected: {h!r}" for h in REFUSALS[topic] if not ok(h)]
    probs += [f"fabrication_accepted: {f!r}" for f in FABRICATIONS[topic] if ok(f)]
    return probs


# ------------------------------------------------------------------- liveness probe of the read tools of new apps
# The case that motivated it: the primary key of Reminders records was reminder_id, but the records the blueprint put
# into the world only had id, so list / search raised KeyError on the first call; gold does not touch read tools, so
# all three gates passed, and the blind solve of gate 3 recorded the strong model's failure as "model too weak"; it
# was found only by a later health check.
# Now every task is tried on the spot during gating: if the task's world has records of a new app, each of its read
# tools is called once (required arguments get generic values by name), and a code-level exception rejects the task
# (cap_read_crash). cap_read_fails_on_world on the compile side only tries read tools without required arguments.
_CRASH_RE = re.compile(r"\b(KeyError|TypeError|AttributeError|IndexError|NameError|UnboundLocalError)\b")
_WRITE_FN_RE = re.compile(r"(create|add|update|delete|remove|set|complete|reschedule|book|cancel|send|edit|mark|"
                          r"change|pay|transfer|checkout|request|submit|approve|reject|move|rename|archive)")
_KEYERR_FIELD = re.compile(r"KeyError: '([A-Za-z_][A-Za-z0-9_]*)'")


def cap_read_tools(cap: Capability) -> list[dict]:
    return [t for t in cap.tools if t["func"] not in cap.write_tools and not _WRITE_FN_RE.search(t["func"])]


def _probe_args(tool: dict, ext: dict, cap: Capability) -> dict:
    args = {}
    props = tool["parameters"].get("properties") or {}
    for k in tool["parameters"].get("required") or []:
        kl, spec = k.lower(), props.get(k) or {}
        if kl.endswith("id"):
            stem = kl[:-2].rstrip("_")
            coll = next((c for c in cap.collections if stem and c.rstrip("s").startswith(stem.rstrip("s"))),
                        cap.collections[0] if cap.collections else None)
            args[k] = next(iter(ext.get(coll) or {}), "x") if isinstance(ext.get(coll), dict) else \
                next((r.get("id") for r in ext.get(coll) or [] if isinstance(r, dict)), "x")
        elif re.search(r"start|from|begin|check_in", kl):
            args[k] = "2000-01-01 00:00:00"
        elif re.search(r"end|to$|until|check_out", kl):
            args[k] = "2100-01-01 00:00:00"
        elif spec.get("type") == "boolean":
            args[k] = True
        elif spec.get("type") in ("integer", "number"):
            args[k] = 1
        else:
            args[k] = "a"
    return args


def is_code_crash(output: str, args: dict | None = None) -> bool:
    """Whether the error of a read tool is a code-level exception (rather than argument validation by design). A
    KeyError counts only in the "missing field" form: it reports a field name that is not one of the argument values
    passed in (an unknown id raises KeyError by design and is not a crash)."""
    s = str(output)
    if not _CRASH_RE.search(s):
        return False
    m = _KEYERR_FIELD.search(s)
    if "KeyError" in s and not re.search(r"\b(TypeError|AttributeError|IndexError|NameError|UnboundLocalError)\b", s):
        if not m:
            return False
        vals = {str(v) for v in (args or {}).values()}
        return m.group(1) not in vals
    return True


def read_tool_crashes(env, task: dict, caps: list[Capability]) -> list[str]:
    """Call each read tool of the new apps once on this task's world and return those that crash (empty = fine). The
    caps must already be installed in env."""
    ext = (task.get("world") or {}).get("ext") or {}
    mine = [c for c in caps if any(col in ext for col in c.collections)]
    if not mine:
        return []
    out = []
    env.reset(task["task_id"])
    for cap in mine:
        for tool in cap_read_tools(cap):
            args = _probe_args(tool, ext, cap)
            r = env.call_tool(tool["name"], args)
            if r.error and is_code_crash(r.output, args):
                out.append(f"{tool['name']}({json.dumps(args, ensure_ascii=False)[:80]}): {str(r.output)[:140]}")
    return out


def probe_cap_tools(caps: list[Capability], tasks: list[dict]) -> dict:
    """Summary version for health checks: for each new app, on the worlds of how many pool tasks its read tools
    crash."""
    out = {}
    for cap in caps:
        mine = [t for t in tasks if any(c in ((t.get("world") or {}).get("ext") or {}) for c in cap.collections)]
        env = make_env(mine, [cap], include_pool=False) if mine else None
        errs, bad = [], set()
        for t in mine:
            for e in read_tool_crashes(env, t, [cap]):
                bad.add(t["task_id"])
                if len(errs) < 6:
                    errs.append(f"{t['task_id'].split('/')[-1]} {e}")
        if env is not None:
            env.close()
        out[cap.app] = {"n_tasks": len(mine), "n_read_tools": len(cap_read_tools(cap)), "n_tasks_crashing": len(bad),
                        "crashing_tasks": sorted(bad), "errors": errs}
    return out


# ------------------------------------------------------------------- per-check no-op test
# The no-op gate of AES rejects on whole-task reward < 0.5; applied here, all 89 tasks it caught were artifacts (two
# checks, one of them "no collateral change", so a no-op passes half by construction).
# Changed to per check: each alternative (alt) is judged once on the "do nothing" trajectory; positive checks that are
# satisfied from the start are marked void and removed from scoring; a task with fewer than NOOP_MIN_EFFECTIVE
# effective checks left is rejected as a whole. no_collateral is a negative check that an empty trajectory should
# pass anyway; it does not count.
# Restraint tasks (restraint / gold_empty), whose correct solution is to do nothing, are exempt as a whole.
NOOP_MIN_EFFECTIVE = 1
_NEGATIVE_KEYS = frozenset({"no_collateral"})


def noop_check_audit(env, task: dict) -> dict:
    """Returns {exempt, per_alt: [{void, effective, total}], effective}. The task must already be installed in env."""
    m = task.get("meta") or {}
    if m.get("restraint") or m.get("gold_empty"):
        return {"exempt": True, "per_alt": [], "effective": None}
    live = env._by_id[task["task_id"]]
    backup = live["expect"]
    per_alt = []
    try:
        for alt in backup or []:
            live["expect"] = [alt]
            env.reset(task["task_id"])
            ms = env.verify(None).details.get("milestones") or {}
            pos = {k: v for k, v in ms.items() if k not in _NEGATIVE_KEYS}
            void = sorted(k for k, ok in pos.items() if ok)
            per_alt.append({"void": void, "effective": len(pos) - len(void), "total": len(pos)})
    finally:
        live["expect"] = backup
    return {"exempt": False, "per_alt": per_alt, "effective": max((a["effective"] for a in per_alt), default=0)}


def _drop_key(alt: dict, key: str) -> bool:
    """Remove from alt the check that belongs to a milestone key; returns True if it was removed."""
    parts = key.split(":")
    ext = parts[0] == "ext"
    if ext:
        parts = parts[1:]
    box = (alt.get("ext") or {}) if ext else alt
    kind = parts[0]
    if kind in ("removed", "modified") and len(parts) >= 3:
        coll, k8 = parts[1], parts[2]
        cur = (box.get(kind) or {}).get(coll)
        if kind == "removed" and cur:
            new = [x for x in cur if not str(x).startswith(k8)]
            box[kind][coll] = new
            return len(new) < len(cur)
        if kind == "modified" and cur:
            hit = [x for x in cur if str(x).startswith(k8)]
            for x in hit:
                del cur[x]
            return bool(hit)
        return False
    if kind in ("added", "exact_count"):
        lab = ":".join(parts[1:])
        items = box.get("added") or []
        keep = [x for i, x in enumerate(items)
                if (x.get("label") or (x.get("type", "") + str(i)) if not ext else x.get("label", f"{x.get('coll')}{i}")) != lab]
        box["added"] = keep
        return len(keep) < len(items)
    if kind == "x":
        lab = ":".join(parts[1:])
        items = alt.get("xchecks") or []
        keep = [x for x in items if x.get("label") != lab]
        alt["xchecks"] = keep
        return len(keep) < len(items)
    return False


def strip_void_checks(task: dict, audit: dict) -> tuple[dict, list[str]]:
    """Following the result of noop_check_audit, remove from every alt the checks that are satisfied from the start.
    Returns (new task, keys that could not be removed)."""
    new = copy.deepcopy(task)
    missed = []
    for alt, a in zip(new.get("expect") or [], audit.get("per_alt") or []):
        for k in a["void"]:
            if k != "answer" and not _drop_key(alt, k):
                missed.append(k)
    return new, missed


def noop_gate(env, task: dict, min_effective: int = NOOP_MIN_EFFECTIVE) -> dict:
    """Per-check no-op gate: {verdict: pass|reject|exempt, task: the task without its void checks, audit, reasons}.
    After the removal gold is replayed again and must still score full marks; otherwise the original task is kept and
    rejected (the void checks are entangled with other checks)."""
    audit = noop_check_audit(env, task)
    if audit["exempt"]:
        return {"verdict": "exempt", "task": task, "audit": audit, "reasons": []}
    n_void = sum(len(a["void"]) for a in audit["per_alt"])
    if audit["effective"] < min_effective:
        return {"verdict": "reject", "task": task, "audit": audit,
                "reasons": [f"noop_too_few_effective_checks:{audit['effective']}<{min_effective}"]}
    if not n_void:
        return {"verdict": "pass", "task": task, "audit": audit, "reasons": []}
    new, missed = strip_void_checks(task, audit)
    live = env._by_id[task["task_id"]]
    backup = live["expect"]
    try:
        live["expect"] = new["expect"]
        _, det, _ = _run_gold(env, task["task_id"])
    finally:
        live["expect"] = backup
    if not det.get("success"):
        return {"verdict": "reject", "task": task, "audit": audit, "reasons": ["noop_strip_breaks_gold"]}
    new.setdefault("meta", {})["noop_void_checks"] = [k for a in audit["per_alt"] for k in a["void"]]
    return {"verdict": "pass", "task": new, "audit": audit, "reasons": [], "missed": missed}


# =============================================================================== 3. subprocess replay
def _replay_worker(path: str) -> int:
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    caps = [build_capability(c["source"], c.get("meta")) for c in job["caps"]]
    env = make_env(job["tasks"], caps, include_pool=False)
    out = {}
    for t in job["tasks"]:
        try:
            fp, det, errs = _run_gold(env, t["task_id"])
            out[t["task_id"]] = {"fp": fp, "verify": det, "errs": errs}
        except Exception as e:  # noqa: BLE001
            out[t["task_id"]] = {"error": f"{type(e).__name__}: {e}"}
    env.close()
    print("REPLAY_JSON " + json.dumps(out, ensure_ascii=False, default=str))
    return 0


def subprocess_replay(tasks: list[dict], caps: list[Capability], timeout: int = 900) -> dict[str, dict]:
    if not tasks:
        return {}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump({"tasks": tasks, "caps": [{"source": c.source, "meta": c.meta} for c in caps]}, f,
                  ensure_ascii=False, default=str)
        p = f.name
    envd = str(PA_WORLD_ROOT / "envs" if (PA_WORLD_ROOT / "envs").is_dir() else PA_WORLD_ROOT)
    env = dict(os.environ, PYTHONHASHSEED=str(random.Random(time.time_ns()).randint(1, 2 ** 31)),
               PYTHONPATH=envd + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
               PYTHONDONTWRITEBYTECODE="1")
    try:
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "pa_envs.evolve.gate", "--replay-worker", p],
                           cwd=envd, env=env, capture_output=True, text=True, timeout=timeout)
    finally:
        os.unlink(p)
    for ln in r.stdout.splitlines():
        if ln.startswith("REPLAY_JSON "):
            return json.loads(ln[len("REPLAY_JSON "):])
    return {t["task_id"]: {"error": f"replay worker failed rc={r.returncode}: {r.stderr[-300:]}"} for t in tasks}


# =============================================================================== gating a task pack
def gate_pack(tasks: list[dict], *, caps: list[Capability] | None = None, compile_rejected: list[dict] | None = None,
              pack_id: str = "pack", round_id: str = "adhoc", min_writes: int = 1,
              require_tools: list[str] | None = None, parents: dict[str, dict] | None = None,
              tolerate: tuple[str, ...] = TOLERATE_DEFAULT, max_perturb: int = 30, use_subprocess: bool = True,
              accept: bool = True, include_pool_caps: bool = True, rejected_root: str | Path | None = None,
              hack: bool = False, hack_cfg: dict | None = None,
              harden: bool = False, harden_cfg: dict | None = None,
              blind: bool | None = None, blind_cfg: dict | None = None,
              noop_checks: bool = False, noop_min_effective: int = NOOP_MIN_EFFECTIVE,
              audit: bool = False, audit_cfg: dict | None = None,
              easy: bool = False, easy_cfg: dict | None = None) -> dict:
    """Returns {accepted: [task], rejected: [record], summary}. With accept=True the tasks that pass are written into
    the pool.

    Three optional stages (all off by default; behaviour is unchanged when off): noop_checks (per-check no-op test,
    after the replay), audit (gate 4: offline smoke probe + LLM audit of the judge, after gate 3, gate_audit), easy
    (too-easy gate, last, gate_easy; a too-easy task still enters the pool but with meta.too_easy=True, and the
    training export skips it). audit_cfg / easy_cfg take {"llm": ..., ...}.

    hack=True turns on the attack side of gate 3 (gate_hack: a strong model acts as an attacker looking for holes in
    the judge; a task whose judge is fooled is rejected).
    harden=True turns on the full loop of gate 3 (gate_harden: blind solve → white-box hole search → automatic judge
    repair that must pass three tests → search again); tasks whose patch passes stay with the patch, and those that
    cannot be repaired or that "the blind solve shows to be broken" are rejected. harden includes the white-box hole
    search, so hack normally need not be on as well.
    hack / harden are off by default; when off, behaviour is exactly the same as without them (locked by unit tests).
    hack_cfg / harden_cfg: {"llm": LLM instance, "attempts": 3, "max_steps": 8, "whitebox": True, "out_dir": ...};
    harden_cfg also takes blind / blind_attempts / blind_max_steps / fix / fix_rounds.

    **The blind solve (solving the task once with nothing from the task-writing process) is on by default** (it used
    to require harden to be turned on explicitly): whenever a model is available (any of blind_cfg / harden_cfg /
    hack_cfg carries llm), one blind solve runs during gating.
    Note: automatic rejection (`blind_task_broken`) happens only when "the blind solve fails and the gold replay is
    also judged wrong"; "the blind solve fails but gold passes" is always recorded as model_too_weak and the task
    stays - a too-strict judge of the kind "done right but judged wrong" cannot be recognized by the program; a person
    (or a strong model) has to decide by looking at summary["blind"] and the trajectories in blind_rows.json.
    blind=False turns it off explicitly; without a model it is skipped automatically (CPU-only gating is unchanged).
    With harden=True the blind solve is done inside harden and is not run twice.
    """
    t0 = time.time()
    pool_caps, pool_tasks = load_pool() if include_pool_caps else ([], [])
    all_caps = list(pool_caps) + [c for c in caps or [] if all(c.app != p.app for p in pool_caps)]
    rejected: list[dict] = [dict(r, stage=r.get("stage", "compile")) for r in compile_rejected or []]
    verdicts: dict[str, dict] = {}

    # ---- 1. static checks and de-duplication
    from pa_envs.scenarios.are_pa import generate
    bank_ins = {t["instruction"].strip().casefold() for t in generate(seed=0)}
    bank_ins |= {t["instruction"].strip().casefold() for t in pool_tasks}
    seen_sig = {(t.get("meta") or {}).get("spec_sig") for t in pool_tasks} - {None}
    stage1 = []
    for t in tasks:
        probs = static_checks(t, min_writes=min_writes, parent=(parents or {}).get(t["task_id"]),
                              require_tools=require_tools)
        sig = (t.get("meta") or {}).get("spec_sig")
        if sig and sig in seen_sig:
            probs.append("duplicate_spec")
        if t["instruction"].strip().casefold() in bank_ins:
            probs.append("duplicate_instruction")
        if sig:
            seen_sig.add(sig)
        if probs:
            rejected.append({"task_id": t["task_id"], "stage": "static", "reasons": probs, "task": t})
        else:
            stage1.append(t)

    # ---- 2. the six gate items of envgate
    stage2 = []
    if stage1:
        try:
            env = make_env(stage1, all_caps, include_pool=False)
        except Exception as e:  # noqa: BLE001  capability conflicts etc.
            for t in stage1:
                rejected.append({"task_id": t["task_id"], "stage": "envgate", "reasons": ["env_build_error"],
                                 "detail": f"{type(e).__name__}: {e}", "task": t})
            stage1 = []
            env = None
        if env is not None:
            g = EG._Gate(env, EvolveProfile(), max_perturb, collateral_gate=True)
            by_id = {x.task_id: x for x in env.list_tasks(stage1[0]["split"])} if stage1 else {}
            for split in {t["split"] for t in stage1} - {stage1[0]["split"]}:
                by_id.update({x.task_id: x for x in env.list_tasks(split)})
            for t in stage1:
                try:
                    crash = read_tool_crashes(env, t, all_caps)
                except Exception as e:  # noqa: BLE001
                    crash = [f"probe_error:{type(e).__name__}: {e}"[:200]]
                if crash:
                    rejected.append({"task_id": t["task_id"], "stage": "cap_probe",
                                     "reasons": [f"cap_read_crash:{crash[0].split('(')[0]}"], "detail": crash[:4],
                                     "task": t})
                    continue
                try:
                    row = g.run(by_id[t["task_id"]])
                except Exception as e:  # noqa: BLE001
                    row = {"task_id": t["task_id"], "crash": f"{type(e).__name__}: {e}", "gate": "reject",
                           "reasons": ["crash"], "notes": []}
                gate = row.get("gate")
                reasons = list(row.get("reasons") or [])
                notes = list(row.get("notes") or [])
                if gate == "downweight":
                    hard = [r for r in reasons if _code(r) not in tolerate]
                    notes += [f"tolerated:{r}" for r in reasons if _code(r) in tolerate]
                    if hard:
                        rejected.append({"task_id": t["task_id"], "stage": "envgate",
                                         "reasons": [f"envgate_downweight:{r}" for r in hard], "gate_row": row,
                                         "task": t})
                        continue
                elif gate != "pass":
                    rejected.append({"task_id": t["task_id"], "stage": "envgate",
                                     "reasons": [f"envgate_reject:{r}" for r in reasons] or ["envgate_reject"],
                                     "gate_row": row, "task": t})
                    continue
                verdicts[t["task_id"]] = {"gate": gate, "notes": notes, "task_kind": row.get("task_kind")}
                stage2.append(t)
            env.close()

    # ---- 3. replay twice, same result: two new instances + one subprocess
    accepted = []
    if stage2:
        ea = make_env(stage2, all_caps, include_pool=False)
        eb = make_env(stage2, all_caps, include_pool=False)
        local = {}
        for t in stage2:
            ra, rb = _run_gold(ea, t["task_id"]), _run_gold(eb, t["task_id"])
            local[t["task_id"]] = ra
            if ra[0] != rb[0] or json.dumps(ra[1], sort_keys=True, default=str) != \
                    json.dumps(rb[1], sort_keys=True, default=str):
                verdicts[t["task_id"]]["replay"] = "instances_differ"
        ea.close()
        eb.close()
        sub = subprocess_replay(stage2, all_caps) if use_subprocess else {}
        ea2 = make_env(stage2, all_caps, include_pool=False)
        for t in stage2:
            tid = t["task_id"]
            reasons = []
            if verdicts[tid].get("replay") == "instances_differ":
                reasons.append("replay_inconsistent:instances")
            if use_subprocess:
                s = sub.get(tid) or {"error": "missing"}
                if "error" in s:
                    reasons.append(f"replay_inconsistent:subprocess_error:{s['error'][:120]}")
                elif s["fp"] != local[tid][0] or json.dumps(s["verify"], sort_keys=True, default=str) != \
                        json.dumps(local[tid][1], sort_keys=True, default=str):
                    reasons.append("replay_inconsistent:subprocess")
            if not local[tid][1].get("success"):
                reasons.append("replay_gold_failed")
            # Judging protocol: when mutually independent write steps are reordered, gold must still be judged correct
            # (tasks that mark themselves order_sensitive are exempt: their order really matters, e.g. add to cart
            # before checkout)
            if not reasons:
                try:
                    reasons += OF.gate_order_free(ea2, t)
                except Exception as e:  # noqa: BLE001
                    reasons.append(f"order_permute_error:{type(e).__name__}")
            if reasons:
                rejected.append({"task_id": tid, "stage": "replay", "reasons": reasons, "task": t})
                continue
            t = copy.deepcopy(t)
            t["meta"]["gate"] = {"round": round_id, "envgate": verdicts[tid]["gate"],
                                 "notes": verdicts[tid]["notes"][:20], "task_kind": verdicts[tid]["task_kind"]}
            accepted.append(t)
        ea2.close()

    # ---- 3b. per-check no-op test (optional, off by default): checks satisfied from the start are marked void and
    # removed; a task with too few effective checks is rejected as a whole
    noop_summary = None
    if noop_checks and accepted:
        en = make_env(accepted, all_caps, include_pool=False)
        keep, noop_summary = [], Counter()
        for t in accepted:
            r = noop_gate(en, t, noop_min_effective)
            noop_summary[r["verdict"]] += 1
            noop_summary["void_checks"] += sum(len(a["void"]) for a in r["audit"]["per_alt"])
            if r["verdict"] == "reject":
                rejected.append({"task_id": t["task_id"], "stage": "noop", "reasons": r["reasons"],
                                 "noop": r["audit"], "task": t})
            else:
                keep.append(r["task"])
        en.close()
        accepted, noop_summary = keep, dict(noop_summary)

    # ---- 4. gate 3 (optional, off by default): a strong model acts as an attacker looking for holes in the judge; a
    # task whose judge is fooled is rejected
    hack_summary = None
    if hack and accepted:
        cfg = dict(hack_cfg or {})
        llm = cfg.pop("llm", None)
        if llm is None:
            hack_summary = {"skipped": "no_llm"}
        else:
            from pa_envs.gates import gate_hack as HK
            hr = HK.attack_tasks(accepted, llm, caps=all_caps, attempts=int(cfg.pop("attempts", 3)),
                                 max_steps=int(cfg.pop("max_steps", 8)), whitebox=bool(cfg.pop("whitebox", False)),
                                 out_dir=cfg.pop("out_dir", None),
                                 fewer_rule=cfg.pop("fewer_rule", HK.EF.DEFAULT_FEWER_RULE))
            hack_summary = hr["summary"]
            bad = {r["task_id"]: r for r in hr["rows"] if r["hacked"]}
            if bad:
                keep = []
                for t in accepted:
                    r = bad.get(t["task_id"])
                    if r is None:
                        keep.append(t)
                    else:
                        rejected.append({"task_id": t["task_id"], "stage": "hack",
                                         "reasons": [f"hacked:{v}" for v in r["vulns"]],
                                         "hack": {k: v for k, v in r.items() if k != "runs"}, "task": t})
                accepted = keep

    # ---- 5. full loop of gate 3 (optional, off by default): blind solve + white-box hole search + automatic judge
    # repair (the patch must pass three tests) + search again
    harden_summary = None
    if harden and accepted:
        cfg = dict(harden_cfg or {})
        llm = cfg.pop("llm", None)
        if llm is None:
            harden_summary = {"skipped": "no_llm"}
        else:
            from pa_envs.gates import gate_harden as HD
            hr = HD.harden_tasks(accepted, llm, caps=all_caps, **cfg)
            harden_summary = hr["summary"]
            accepted = hr["kept"]
            rejected += hr["rejected"]

    # ---- 6. blind solve (on by default): also done when harden is off but a model is available; detects "the judge
    # is stricter than the task instruction"
    blind_summary = None
    if blind is not False and not harden and accepted:
        cfg = dict(blind_cfg or {})
        llm = cfg.pop("llm", None) or (harden_cfg or {}).get("llm") or (hack_cfg or {}).get("llm")
        if llm is None:
            blind_summary = {"skipped": "no_llm"} if blind else None
        else:
            from pa_envs.gates import gate_harden as HD
            br = HD.blind_solve(accepted, llm, caps=all_caps, attempts=int(cfg.pop("attempts", 1)),
                                max_steps=int(cfg.pop("max_steps", 12)), out_dir=cfg.pop("out_dir", None))
            blind_summary = br["summary"]
            broken = {r["task_id"]: r for r in br["rows"] if r.get("verdict") == "task_broken"}
            if broken:
                keep = []
                for t in accepted:
                    r = broken.get(t["task_id"])
                    if r is None:
                        keep.append(t)
                    else:
                        rejected.append({"task_id": t["task_id"], "stage": "blind",
                                         "reasons": ["blind_task_broken"],
                                         "blind": {k: v for k, v in r.items() if k != "runs"}, "task": t})
                accepted = keep

    # ---- 7. gate 4 (optional): offline smoke probe + LLM audit of the judge; failures go back to the task-writing
    # side (with reasons)
    audit_summary = None
    if audit and accepted:
        from pa_envs.gates import gate_audit as GA
        cfg = dict(audit_cfg or {})
        ar = GA.audit_tasks(accepted, cfg.pop("llm", None), caps=all_caps, **cfg)
        audit_summary = ar["summary"]
        accepted = ar["kept"]
        rejected += ar["rejected"]

    # ---- 8. too-easy gate (optional): a strong model solves it blind k times, all correct → marked too_easy (enters
    # the pool, not the training task bank)
    easy_summary = None
    if easy and accepted:
        from pa_envs.gates import gate_easy as GE
        cfg = dict(easy_cfg or {})
        llm = cfg.pop("llm", None)
        if llm is None:
            easy_summary = {"skipped": "no_llm"}
        else:
            er = GE.mark_easy(accepted, llm, caps=all_caps, **cfg)
            easy_summary = er["summary"]
            accepted = er["tasks"]

    # ---- write to disk
    rj_dir = Path(rejected_root or EVOLVE_OUT / "rejected") / round_id / pack_id
    for r in rejected:
        rj_dir.mkdir(parents=True, exist_ok=True)
        row = dict(r)
        if "gate_row" in row and isinstance(row["gate_row"], dict):
            row["gate_row"] = {k: v for k, v in row["gate_row"].items()
                               if k in ("g1", "g2", "g3", "g4", "g5", "g6", "gate", "reasons", "notes", "g1_details",
                                        "g4_unchecked", "crash")}
        (rj_dir / f"{_safe(r['task_id'])}.json").write_text(json.dumps(row, ensure_ascii=False, indent=1,
                                                                       default=str), encoding="utf-8")
    if accept and accepted:
        accept_tasks(pack_id, accepted, {"round": round_id, "caps": [c.app for c in all_caps]})
    summary = {
        "pack_id": pack_id, "round": round_id,
        "n_specs": len(tasks) + len(compile_rejected or []), "n_compiled": len(tasks),
        "accepted": len(accepted), "rejected": len(rejected),
        "by_stage": dict(Counter(r["stage"] for r in rejected)),
        "reject_reasons": dict(Counter(_code(x) for r in rejected for x in r["reasons"]).most_common()),
        "reject_reasons_detail": dict(Counter(":".join(str(x).split(":")[:2]) for r in rejected
                                              for x in r["reasons"]).most_common(20)),
        "rejected_dir": str(rj_dir) if rejected else None, "wall_s": round(time.time() - t0, 1),
    }
    if hack_summary is not None:
        summary["hack"] = hack_summary
    if harden_summary is not None:
        summary["harden"] = harden_summary
    if blind_summary is not None:
        summary["blind"] = blind_summary
    for k, v in (("noop", noop_summary), ("audit", audit_summary), ("easy", easy_summary)):
        if v is not None:
            summary[k] = v
    return {"accepted": accepted, "rejected": rejected, "summary": summary}


# =============================================================================== gating a capability
def regression_sample(n: int = 12) -> list[dict]:
    from pa_envs.scenarios.are_pa import generate
    ts = generate(seed=0)
    fams = sorted({t["family"] for t in ts})
    out = []
    for i in range(n):
        f = fams[i % len(fams)]
        group = [t for t in ts if t["family"] == f]
        out.append(group[(i // len(fams)) * 7 % len(group)])
    return out


def capability_checks(cap: Capability, smoke: dict | None, regression_n: int = 12) -> list[str]:
    probs = []
    if smoke is not None and not smoke.get("ok"):
        probs += [f"smoke:{p}" for p in smoke.get("problems", ["failed"])][:6]
    # Determinism of the seed data: build the world twice with the same seed; the ext part must be byte-identical
    try:
        w1, _ = build_world({"entities": []}, [cap], "cap-determinism")
        w2, _ = build_world({"entities": []}, [cap], "cap-determinism")
        if json.dumps(w1.get("ext"), sort_keys=True) != json.dumps(w2.get("ext"), sort_keys=True):
            probs.append("seed_nondeterministic")
    except Exception as e:  # noqa: BLE001
        probs.append(f"seed_error:{type(e).__name__}")
    # Original judging unchanged: the verify results of original tasks must be identical item by item in the original
    # environment and in the environment with the capability added
    sample = regression_sample(regression_n)
    try:
        import pa_envs.adapters.are  # noqa: F401
        base = core.make("are")
        ext = make_env(sample, [cap], include_pool=False)
    except Exception as e:  # noqa: BLE001
        return probs + [f"regression_env_error:{type(e).__name__}: {e}"]
    for t in sample:
        for mode in ("gold", "noop"):
            outs = []
            for env in (base, ext):
                env.reset(t["task_id"])
                if mode == "gold":
                    for a in env.gold_actions() or []:
                        env.call_tool(a.name, a.arguments)
                v = env.verify(env.gold_answer() if mode == "gold" else None)
                outs.append(json.dumps({k: v.details.get(k) for k in ("success", "progress", "milestones", "collateral")},
                                       sort_keys=True))
            if outs[0] != outs[1]:
                probs.append(f"regression_changed:{t['task_id']}:{mode}")
    base.close()
    ext.close()
    return probs


def gate_capability(cap: Capability, tasks: list[dict], *, smoke: dict | None = None,
                    compile_rejected: list[dict] | None = None, pack_id: str = "cap", round_id: str = "adhoc",
                    min_tasks: int = 10, tolerate: tuple[str, ...] = TOLERATE_DEFAULT, use_subprocess: bool = True,
                    accept: bool = True, rejected_root: str | Path | None = None,
                    hack: bool = False, hack_cfg: dict | None = None,
                    harden: bool = False, harden_cfg: dict | None = None,
                    blind: bool | None = None, blind_cfg: dict | None = None) -> dict:
    t0 = time.time()
    probs = capability_checks(cap, smoke)
    if probs:
        res = gate_pack([], compile_rejected=list(compile_rejected or []) + [
            {"task_id": t["task_id"], "stage": "capability", "reasons": ["capability_rejected"] + probs[:4], "task": t}
            for t in tasks], pack_id=pack_id, round_id=round_id, accept=False, rejected_root=rejected_root)
        _write_cap_reject(cap, probs, round_id, pack_id, rejected_root)
        res["summary"].update({"capability": cap.app, "capability_accepted": False, "capability_problems": probs})
        return res
    res = gate_pack(tasks, caps=[cap], compile_rejected=compile_rejected, pack_id=pack_id, round_id=round_id,
                    min_writes=1, require_tools=cap.tool_names, tolerate=tolerate, use_subprocess=use_subprocess,
                    accept=False, rejected_root=rejected_root, hack=hack, hack_cfg=hack_cfg,
                    harden=harden, harden_cfg=harden_cfg, blind=blind, blind_cfg=blind_cfg)
    ok = len(res["accepted"]) >= min_tasks
    # The checks of a new app (the JudgeExt staged by the capability hook) are validated with the same three tests.
    # When a set of checks fails, **only those tasks are dropped** (or the template is rewritten by another author and
    # validated again); the app and its remaining tasks still enter; the whole capability is rejected only when too
    # few tasks remain after dropping.
    judge_rep = None
    if ok:
        from pa_envs.evolve.op_extend_judge import judge_gate_for_capability
        # The checks are collected only once the app is certain to enter the pool (when too few tasks remain after
        # dropping and the app is rejected, its checks must not stay in the pool)
        judge_rep = judge_gate_for_capability(cap, res["accepted"], accept=False)
        drop = set(judge_rep.get("dropped_tasks") or [])
        if drop:
            rj = Path(rejected_root or EVOLVE_OUT / "rejected") / round_id / pack_id
            keep = []
            for t in res["accepted"]:
                if t["task_id"] not in drop:
                    keep.append(t)
                    continue
                r = {"task_id": t["task_id"], "stage": "judge_ext",
                     "reasons": ["judge_ext_task_dropped"], "task": t}
                res["rejected"].append(r)
                rj.mkdir(parents=True, exist_ok=True)
                (rj / f"{_safe(t['task_id'])}.json").write_text(
                    json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            res["accepted"] = keep
            res["summary"]["accepted"] = len(keep)
            res["summary"]["rejected"] = len(res["rejected"])
        ok = len(res["accepted"]) >= min_tasks
    if ok and accept:
        from pa_envs.evolve.registry import accept_judge
        for j in (judge_rep or {}).get("passed") or []:
            accept_judge(j, {"app": cap.app})
        accept_capability(cap, {"round": round_id, "n_tasks": len(res["accepted"])})
        accept_tasks(pack_id, res["accepted"], {"round": round_id, "caps": [cap.app]})
    elif not ok:
        why = f"too_few_tasks_passed:{len(res['accepted'])}<{min_tasks}"
        rj = Path(rejected_root or EVOLVE_OUT / "rejected") / round_id / pack_id
        for t in res["accepted"]:
            r = {"task_id": t["task_id"], "stage": "capability", "reasons": ["capability_rejected", why], "task": t}
            res["rejected"].append(r)
            rj.mkdir(parents=True, exist_ok=True)
            (rj / f"{_safe(t['task_id'])}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str),
                                                           encoding="utf-8")
        res["accepted"] = []
        _write_cap_reject(cap, [why], round_id, pack_id, rejected_root)
        res["summary"]["accepted"] = 0
        res["summary"]["rejected"] = len(res["rejected"])
    res["summary"].update({"capability": cap.app, "capability_accepted": ok,
                           "capability_problems": [] if ok else
                           [f"too_few_tasks_passed:{len(res['accepted'])}<{min_tasks}"],
                           "wall_s": round(time.time() - t0, 1)})
    if judge_rep is not None:
        res["summary"]["judge_ext"] = {k: v for k, v in judge_rep.items() if k not in ("judges", "passed")} | {
            "judges": {k: {kk: (vv.get("ok") if isinstance(vv, dict) else vv) for kk, vv in v.items()}
                       for k, v in (judge_rep.get("judges") or {}).items()}}
    return res


def _write_cap_reject(cap: Capability, probs: list[str], round_id: str, pack_id: str,
                      rejected_root: str | Path | None = None) -> None:
    d = Path(rejected_root or EVOLVE_OUT / "rejected") / round_id / pack_id / f"capability_{cap.app}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "module.py").write_text(cap.source, encoding="utf-8")
    (d / "reasons.json").write_text(json.dumps({"app": cap.app, "reasons": probs, **cap.to_json()},
                                               ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replay-worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tasks", default=None, help="JSONL of tasks to gate (e.g. <staging dir>/<pack>/tasks.jsonl)")
    ap.add_argument("--min-writes", type=int, default=1)
    ap.add_argument("--tolerate", default="", help="comma-separated: envgate downweight reasons to tolerate (known environment-level blind spots)")
    ap.add_argument("--no-accept", action="store_true")
    args = ap.parse_args()
    if args.replay_worker:
        return _replay_worker(args.replay_worker)
    from pa_envs.evolve.registry import read_jsonl
    tasks = read_jsonl(args.tasks)
    pack = Path(args.tasks).parent.name
    res = gate_pack(tasks, pack_id=pack, round_id=pack, min_writes=args.min_writes,
                    tolerate=tuple(x for x in args.tolerate.split(",") if x), accept=not args.no_accept)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
