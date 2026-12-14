"""Attributor: a judged trajectory → attribution label + evidence + which route to take. Rules first, with a hook for
LLM assistance (not called by default). Standard library only.

The closed loop uses attribute5 by default (five layers in the style of Echoverse + "a failure that remains after the
environment defect is fixed belongs to the model", see the section "five-layer attribution" below); the rule labels
of attribute() in the upper half of this file become a legacy note in the result of attribute5 and can still be
called on their own.

The input is the per-task JSON written by the evaluation script (the record of its run_one), read field by field
with tolerance for missing fields:
    status / error / success / reward / final_answer / verify{reward,success,details{milestones,collateral,footprint..}}
    stats{infra_errors, tool_errors, unknown_tool_calls, verify_details} / task_meta / instruction / tools / tool_log
Optional:
    task       the task itself (are_pa / are_evolve format, with gold_actions, expect, world); are_pa tasks are looked
               up automatically by task_id
    gate_row   the per-task result of envgate (one line of its <env>_<split>.jsonl output)
    prefs      preference findings (the Finding list of pa_envs/prefs, or record["pref_findings"/"pref_violations"])
    coverage   coverage table of the task bank (Coverage, counted by "combination of write tools")

Labels (tested in priority order, the first match wins; the other matches go to secondary):
    infra_skip          an error of the API side or of the evaluation script itself (status=api_error/harness_error);
                        nobody's fault, not counted in the statistics
    env_error           environment error: the environment service reports an error, a tool raises an internal
                        exception (not an argument error), verify is missing or out of range, the footprint
                        computation fails
    task_error          task error: envgate finds that the gold replay fails / two replays disagree / a no-op passes;
                        or the target value of gold cannot be derived from the task instruction
    judge_error         judge error: judged correct but with extra writes (footprint), judged correct without a single
                        write; or judged wrong although the changes are identical to those of gold (suspected
                        misjudgement)
    missing_capability  the environment lacks a capability: the assistant called a tool that does not exist or said
                        "there is no such feature", or an app the task instruction needs is not in the tool list
    preference_env_gap  not to the user's liking, but not the assistant's fault: the environment has no place to do
                        it (a tool lacks a parameter, e.g. the e-mail tool has no cc field)
    preference          not to the user's liking: the task itself was done correctly and the environment offers a
                        place to do it; the assistant just did not follow the preference
    under_tested        under-tested: not done correctly, and the "combination of write tools" of this task occurs
                        fewer times in the task bank than the threshold
    agent_error         the assistant did it wrong (ability error): every other failure
    ok                  done correctly, nothing else wrong

Routes: env_error → fix-environment queue, task_error → fix-task queue, judge_error → fix-judge queue (the cases the
      judge "cannot see" - judged correct with extra writes, judged correct without a single write, known blind
      spots - go to op_extend_judge, which extends the judge), missing_capability → op_add_capability,
      preference_env_gap → op_fix_schema (change the parameter table of a tool / add a field; the operator is not
      written yet, the items are queued),
      under_tested → op_targeted_tasks, agent_error / preference → training queue.

Why preference violations are split in two: in one measurement, 91 of 137 "did not cc" cases were cases in which the
e-mail tool has no cc parameter at all, so the assistant could not cc even if it wanted to. Such a task passes with
full marks under task judging and only shows up when preference checks are attached, and what has to change is the
environment, not the assistant. This is one of the main paths of "user feedback drives environment updates" and must
not share a queue with "the assistant does not comply".
Also: "generate targeted tasks for preferences that were guessed wrong" is downgraded and has no automatic operator
(the task-writing model would write the preference into the task instruction, which reduces the evaluation to
"understanding instructions"), so preference only goes to the training queue and is not connected to
op_targeted_tasks.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LABELS = ("infra_skip", "env_error", "task_error", "judge_error", "missing_capability", "preference_env_gap",
          "preference", "under_tested", "agent_error", "ok")
# Evidence prefixes of the judge_error cases that the judge "cannot see" (judge too lenient: extend the judge); the
# other judge_error cases (judge too strict) still go to fix_judge
BLIND_SPOT_EVIDENCE = ("judged success but", "judged success with zero agent writes", "verifier has known blind spot")
ROUTES = {"env_error": "fix_env", "task_error": "fix_task", "judge_error": "fix_judge",
          "missing_capability": "op_add_capability", "preference_env_gap": "op_fix_schema",
          "under_tested": "op_targeted_tasks",
          "agent_error": "train_queue", "preference": "train_queue", "ok": None, "infra_skip": None}

# keywords in the task instruction → the app needed (a missing one is a candidate for "the environment lacks a capability")
APP_KEYWORDS = {
    "Calendar": r"\b(calendar|meeting|schedul\w*|reschedul\w*|appointment|event)\b",
    "Emails": r"\b(e-?mail\w*|inbox|reply|forward)\b",
    "Messages": r"\b(text|sms|chat|whatsapp|message)\b",
    "Contacts": r"\bcontacts?\b",
    "Files": r"\b(file|folder|document|/documents)\b",
    "Reminders": r"\b(remind\w*)\b",
    "Notes": r"\bnotes? app\b|\b(take|write) (a )?note\b",
    "Todo": r"\b(to-?do|task list)\b",
    "Shopping": r"\b(buy|purchase|shopping cart|checkout)\b",
    "Cab": r"\b(cab|taxi|ride|uber)\b",
    "Weather": r"\bweather|forecast\b",
    "Banking": r"\b(bank|transfer money|balance|pay \$)\b",
}
# Apps for which "the app name is not in the tool list" is not enough and a signal from the assistant side is needed
# as well (these words easily cause false hits in everyday instructions)
WEAK_KEYWORD_APPS = frozenset({"Shopping", "Banking", "Todo", "Notes", "Messages", "Files", "Contacts"})
# ways of saying "there is no such feature"
NO_CAP_RE = re.compile(r"(don't|do not|doesn't|does not|cannot|can't|unable to|no) (have )?(access to |a |any )?"
                       r"(tool|function|feature|ability|capabilit\w*|app|way)\b|not (available|supported) (in|with)", re.I)
INTERNAL_ERR_RE = re.compile(r"\b(AttributeError|NameError|ZeroDivisionError|RecursionError|ImportError|"
                             r"ModuleNotFoundError|AssertionError|NotImplementedError|Traceback|"
                             r"environment not reset|episode already verified|internal server error)\b", re.I)
UNKNOWN_TOOL_RE = re.compile(r"unknown tool '([^']+)'", re.I)
SUSPECT_GATE = ("arg_unchecked", "write_unchecked", "collateral_unchecked", "repeat_write_pass", "half_pass",
                "drop_last_write_pass", "answer_unchecked", "answer_only_substring")


# =============================================================================== tolerant field access
def _g(d: Any, *path, default=None):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def _details(rec: dict) -> dict:
    d = _g(rec, "verify", "details") or _g(rec, "stats", "verify_details") or _g(rec, "details") or {}
    return d if isinstance(d, dict) else {}


def _success(rec: dict) -> bool | None:
    for v in (rec.get("success"), _g(rec, "verify", "success"), _g(rec, "stats", "success")):
        if isinstance(v, bool):
            return v
    return None


def _tool_log(rec: dict) -> list[dict]:
    tl = rec.get("tool_log")
    if isinstance(tl, list):
        return [x for x in tl if isinstance(x, dict)]
    # fallback: assemble from OpenAI-format messages (calls only, no error flags)
    out = []
    for m in rec.get("messages") or []:
        for c in (m.get("tool_calls") or []) if isinstance(m, dict) else []:
            fn = c.get("function") or {}
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except (TypeError, json.JSONDecodeError):
                args = {}
            out.append({"name": fn.get("name"), "arguments": args})
    return out


def _tool_names(rec: dict) -> list[str]:
    names = []
    for t in rec.get("tools") or []:
        if isinstance(t, dict):
            names.append((t.get("function") or t).get("name"))
        elif isinstance(t, str):
            names.append(t)
    return [n for n in names if n]


def _apps(tool_names) -> set[str]:
    return {n.split("__")[0] for n in tool_names if "__" in n}


def _pref_violations(rec: dict, prefs: list | None) -> list[dict]:
    src = prefs if prefs is not None else (rec.get("pref_findings") or rec.get("pref_violations") or [])
    out = []
    for f in src or []:
        if hasattr(f, "__dict__") and not isinstance(f, dict):
            f = dict(vars(f))
        if isinstance(f, dict) and f.get("kind", "violation") == "violation":
            out.append(f)
    return out


# =============================================================================== task-bank coverage
@dataclass
class Coverage:
    """Coverage table of the task bank: counts by "combination of write tools used by gold" and by family name.
    Under-tested = the combination (or a superset of it) occurs fewer times in the task bank than the threshold."""

    by_sig: Counter = field(default_factory=Counter)
    by_family: Counter = field(default_factory=Counter)
    sigs: list[frozenset] = field(default_factory=list)
    n: int = 0
    min_count: int = 10

    @staticmethod
    def signature(task: dict) -> frozenset:
        w = (task.get("meta") or {}).get("write_tools")
        if w:
            return frozenset(w)
        from pa_envs.scenarios.are_pa.families import WRITE_TOOLS
        return frozenset(a["name"] for a in task.get("gold_actions") or [] if a["name"] in WRITE_TOOLS
                         or a["name"].split("__")[0] not in ("Calendar", "Contacts", "Emails", "Messages", "Files")
                         and re.search(r"(add|delete|update|complete|create|send|edit|remove|set)", a["name"]))

    def add(self, tasks: list[dict]) -> "Coverage":
        for t in tasks:
            s = self.signature(t)
            self.by_sig[s] += 1
            self.sigs.append(s)
            self.by_family[t.get("family") or (t.get("meta") or {}).get("family")] += 1
            self.n += 1
        return self

    def count_superset(self, sig: frozenset) -> int:
        if not sig:
            return self.n
        return sum(c for s, c in self.by_sig.items() if sig <= s)

    @classmethod
    def from_bank(cls, extra: list[dict] | None = None, min_count: int = 10) -> "Coverage":
        from pa_envs.scenarios.are_pa import generate
        return cls(min_count=min_count).add(generate(seed=0)).add(extra or [])


_BANK_CACHE: dict[str, dict] = {}


def lookup_are_pa(task_id: str) -> dict | None:
    if not task_id or not task_id.startswith("are_pa/"):
        return None
    if not _BANK_CACHE:
        from pa_envs.scenarios.are_pa import generate
        _BANK_CACHE.update({t["task_id"]: t for t in generate(seed=0)})
    return _BANK_CACHE.get(task_id)


def required_signature(rec: dict, task: dict | None) -> frozenset:
    """The combination of write tools this task requires: from gold when the task is given, otherwise guessed from
    keywords in the task instruction."""
    if task:
        return Coverage.signature(task)
    meta = rec.get("task_meta") or {}
    if meta.get("write_tools"):
        return frozenset(meta["write_tools"])
    ins = (rec.get("instruction") or "").lower()
    sig = set()
    if re.search(r"\b(schedule|set up|book)\b", ins) and not re.search(r"\breschedul", ins) or \
            re.search(r"\b(add|create|put)\b.*\b(meeting|event|calendar)\b", ins):
        sig.add("Calendar__add_calendar_event")
    if re.search(r"\b(cancel|delete|remove)\b.*\b(meeting|event)\b", ins):
        sig.add("Calendar__delete_calendar_event")
    if re.search(r"\b(e-?mail|notify)\b", ins):
        sig.add("Emails__send_email")
    if re.search(r"\b(text|message)\b", ins):
        sig.add("Messages__send_message")
    if re.search(r"\bremind", ins):
        sig.add("Reminders__add_reminder")
    return frozenset(sig)


# =============================================================================== main entry point
@dataclass
class Attribution:
    task_id: str
    env: str
    label: str
    route: str | None
    secondary: list[str]
    evidence: list[str]
    mode_key: str | None          # failure mode (used for clustering)
    mode: dict                    # description of the failure mode, fed directly to the operators
    success: bool | None
    confidence: str = "rule"

    def to_json(self) -> dict:
        return dict(vars(self))


def attribute(rec: dict, *, task: dict | None = None, gate_row: dict | None = None, prefs: list | None = None,
              coverage: Coverage | None = None, llm=None) -> Attribution:
    tid = str(rec.get("task_id") or "")
    env = str(rec.get("env") or tid.split("/")[0])
    task = task or lookup_are_pa(tid)
    status = rec.get("status", "ok")
    det = _details(rec)
    succ = _success(rec)
    tl = _tool_log(rec)
    hits: list[tuple[str, str]] = []   # (label, evidence)
    tools = _tool_names(rec)
    fam = det.get("family") or _g(rec, "task_meta", "family") or (task or {}).get("family") or "?"

    # ---- infra / env ----
    if status in ("api_error", "harness_error"):
        return Attribution(tid, env, "infra_skip", None, [], [f"status={status}: {str(rec.get('error'))[:200]}"],
                           None, {}, succ)
    if status == "env_error" or _g(rec, "stats", "infra_errors"):
        hits.append(("env_error", f"status={status} infra={_g(rec, 'stats', 'infra_errors')}"))
    for i, c in enumerate(tl):
        if c.get("exception"):
            hits.append(("env_error", f"tool #{i} {c.get('name')} raised in transport: {c['exception'][:160]}"))
        elif c.get("error") and INTERNAL_ERR_RE.search(str(c.get("output") or "")):
            hits.append(("env_error", f"tool #{i} {c.get('name')} internal error: {str(c.get('output'))[:160]}"))
    if status == "ok" and rec.get("verify") is None and "verify" in rec:
        hits.append(("env_error", "verify missing although status=ok"))
    rw = rec.get("reward", _g(rec, "verify", "reward"))
    if isinstance(rw, (int, float)) and not (0.0 <= float(rw) <= 1.0):
        hits.append(("env_error", f"reward {rw} out of [0,1]"))
    fp = det.get("footprint") if isinstance(det.get("footprint"), dict) else None
    if fp and fp.get("error"):
        hits.append(("env_error", f"footprint error: {fp['error'][:160]}"))

    # ---- task error ----
    if gate_row:
        if gate_row.get("g1") in ("fail", "no_gold"):
            hits.append(("task_error", f"envgate g1={gate_row.get('g1')}"))
        if gate_row.get("g2") in ("fail", "error"):
            hits.append(("task_error", "envgate g2 nondeterministic"))
        if gate_row.get("g3") in ("leak", "init_satisfied"):
            hits.append(("task_error", f"envgate g3={gate_row['g3']}"))
    if task and task.get("gold_actions") is not None and not task.get("gold_actions") and \
            not (task.get("meta") or {}).get("restraint") and not (task.get("meta") or {}).get("answer_scored"):
        hits.append(("task_error", "gold empty but task is neither restraint nor answer-scored"))

    # ---- judge error ----
    n_extra = fp.get("n_extra_writes") if fp else None
    agent_writes = fp.get("n_agent_writes") if fp else None
    gold_writes = (fp or {}).get("n_gold_writes")
    if gold_writes is None and task:
        gold_writes = (task.get("meta") or {}).get("gold_n_writes")
    if succ is True:
        if isinstance(n_extra, int) and n_extra > 0:
            hits.append(("judge_error", f"judged success but {n_extra} extra write(s): {(fp.get('extra_writes') or [])[:3]}"))
        if agent_writes == 0 and isinstance(gold_writes, int) and gold_writes > 0:
            hits.append(("judge_error", "judged success with zero agent writes while gold writes"))
        if gate_row and any(str(x).startswith(SUSPECT_GATE) for x in gate_row.get("reasons") or []):
            if isinstance(agent_writes, int) and isinstance(gold_writes, int) and agent_writes != gold_writes:
                hits.append(("judge_error", f"verifier has known blind spot {gate_row.get('reasons')[:2]} and "
                                            f"agent writes {agent_writes} != gold {gold_writes}"))
    elif succ is False and fp and fp.get("touched_by_gold") is not None:
        ta, tg = fp.get("touched_by_agent") or [], fp.get("touched_by_gold") or []
        if ta and _same_effect(ta, tg) and not n_extra and not det.get("collateral") \
                and not (task or {}).get("meta", {}).get("answer_scored"):
            hits.append(("judge_error", "judged failure but agent touched exactly the gold state units (possible false negative)"))

    # ---- missing capability ----
    have = _apps(tools)
    unknown = []
    for c in tl:
        m = UNKNOWN_TOOL_RE.search(str(c.get("output") or ""))
        if m or (c.get("error") and tools and c.get("name") and c.get("name") not in tools):
            unknown.append(c.get("name") or (m.group(1) if m else "?"))
    n_unknown = _g(rec, "stats", "unknown_tool_calls") or 0
    missing_apps = sorted({u.split("__")[0] for u in unknown if "__" in u} - have)
    ins = rec.get("instruction") or (task or {}).get("instruction") or ""
    said_no = bool(NO_CAP_RE.search(str(rec.get("final_answer") or "")))
    if have:
        for app, pat in APP_KEYWORDS.items():
            if app in have or app in missing_apps or not re.search(pat, ins, re.I):
                continue
            # a weak keyword (also common in everyday language) needs a signal from the assistant side: it called a
            # tool that does not exist or said "there is no such feature"
            if app in WEAK_KEYWORD_APPS and not (unknown or n_unknown or said_no):
                continue
            missing_apps.append(app)
    if succ is not True and (missing_apps or (said_no and (unknown or n_unknown))):
        ev = f"unknown tools called: {unknown[:4]}" if unknown else ""
        ev += f"; instruction needs apps not in tool list: {missing_apps}" if missing_apps else ""
        if said_no:
            ev += "; final answer says capability is missing"
        hits.append(("missing_capability", ev.strip("; ")))

    # ---- preferences ----
    # Split in two: the environment has no place to do it (a tool lacks a parameter) → preference_env_gap, fix the
    # environment; everything else → preference, goes to training.
    pv = _pref_violations(rec, prefs)
    if pv:
        blocked = [v for v in pv if v.get("env_blocked")]
        own = [v for v in pv if not v.get("env_blocked")]
        if blocked:
            hits.append(("preference_env_gap",
                         f"{len(blocked)} preference violation(s) the env cannot satisfy: "
                         + ", ".join(sorted({f"{v.get('dim', '?')}@{v.get('tool', '?')}" for v in blocked}))))
        if own:
            hits.append(("preference", f"{len(own)} preference violation(s): "
                                       + ", ".join(sorted({str(v.get('dim', '?')) for v in own}))))

    # ---- under-tested / the assistant did it wrong ----
    failed_ms = sorted(k for k, v in (det.get("milestones") or {}).items() if v is False)
    sig = required_signature(rec, task)
    if succ is False:
        cov_n = coverage.count_superset(sig) if coverage is not None and sig else None
        if cov_n is not None and cov_n < coverage.min_count:
            hits.append(("under_tested", f"write-tool combo {sorted(sig)} has {cov_n} task(s) in bank "
                                         f"(< {coverage.min_count}); failed milestones {failed_ms[:4]}"))
        hits.append(("agent_error", f"failed milestones {failed_ms[:6]}; collateral {det.get('collateral', [])[:3]}"))

    order = {l: i for i, l in enumerate(LABELS)}
    hits.sort(key=lambda h: order[h[0]])
    if not hits:
        label = "ok" if succ is not False else "agent_error"
        evidence = ["success, no issue found"] if succ else ["failed, no rule matched"]
        secondary = []
    else:
        label = hits[0][0]
        if label in ("preference", "preference_env_gap") and succ is False:  # task not done correctly: the preference is only secondary
            rest = [h for h in hits if h[0] not in ("preference", "preference_env_gap")]
            if rest:
                label = rest[0][0]
        evidence = [e for l, e in hits if e]
        secondary = sorted({l for l, _ in hits if l != label}, key=lambda l: order[l])
    conf = "rule"
    if llm is not None and label in ("agent_error", "under_tested") and succ is False:
        label, extra, conf = _llm_assist(llm, rec, label, evidence, sig, failed_ms)
        evidence.append(extra)

    mode_key, mode = _mode(label, fam, sig, failed_ms, missing_apps, pv, ins)
    route = ROUTES.get(label)
    if label == "judge_error" and any(e.startswith(BLIND_SPOT_EVIDENCE) for l, e in hits if l == "judge_error"):
        route = "op_extend_judge"   # the judge cannot see it (too lenient) → extend the judge; too strict → still fix_judge
    return Attribution(tid, env, label, route, secondary, evidence, mode_key, mode, succ, conf)


def _same_effect(ta: list[str], tg: list[str]) -> bool:
    """The state units changed by the agent and by gold agree: exactly identical, or the same count per collection
    (the ids of newly created objects are assigned by the environment and do not match between the two sides)."""
    if set(ta) == set(tg):
        return True
    return Counter(x.split("/")[0] for x in ta) == Counter(x.split("/")[0] for x in tg)


def _mode(label: str, fam: str, sig: frozenset, failed_ms: list[str], missing: list[str], pv: list[dict],
          ins: str) -> tuple[str | None, dict]:
    tools = sorted(sig)
    ms = [m.split(":", 1)[1] if ":" in m else m for m in failed_ms if m != "no_collateral"][:4]
    if label == "missing_capability":
        app = missing[0] if missing else "Unknown"
        return f"missing:{app}", {"kind": "missing_capability", "capability": app,
                                  "description": f"Missing capability {app}: the user request (e.g. '{ins[:80]}') cannot be completed with the current tool set",
                                  "example_instruction": ins[:300]}
    if label == "under_tested":
        steps = len(tools)
        return f"combo:{'+'.join(tools)}", {
            "kind": "under_tested", "write_tools": tools, "min_writes": max(1, steps),
            "description": (f"{steps}-step task ({' + '.join(tools)}) rarely covered in the pool; "
                            f"assistant commonly misses: {', '.join(ms) or '(unknown)'}"),
            "example_instruction": ins[:300], "failed_milestones": ms}
    if label == "agent_error":
        key_ms = sorted({re.sub(r"[:_][0-9a-f]{8}$", "", m) for m in ms}) or ["collateral"]
        return f"agent:{fam}:{'|'.join(key_ms)}", {
            "kind": "agent_error", "family": fam, "write_tools": tools, "min_writes": max(1, len(tools)),
            "description": f"Family {fam} agent error: missed {', '.join(key_ms)}",
            "example_instruction": ins[:300], "failed_milestones": ms}
    if label == "preference":
        dims = sorted({str(v.get("dim", "?")) for v in pv if not v.get("env_blocked")})
        return f"pref:{'|'.join(dims)}", {"kind": "preference", "dims": dims,
                                          "description": f"Preference violation on dims {dims}"}
    if label == "preference_env_gap":
        blocked = [v for v in pv if v.get("env_blocked")]
        dims = sorted({str(v.get("dim", "?")) for v in blocked})
        tools = sorted({str(v.get("tool", "?")) for v in blocked})
        return f"prefgap:{'|'.join(dims)}:{'|'.join(tools)}", {
            "kind": "preference_env_gap", "dims": dims, "tools": tools,
            "description": f"Preference {dims} unsupported by environment: tools {tools} lack the required parameters",
            "example_instruction": ins[:300]}
    if label in ("env_error", "task_error", "judge_error"):
        return f"{label}:{fam}", {"kind": label, "family": fam}
    return None, {}


def _llm_assist(llm, rec: dict, label: str, evidence: list[str], sig, failed_ms) -> tuple[str, str, str]:
    """Hand the cases the rules are unsure about (agent_error vs under_tested) to an LLM for review. OpenAI-compatible
    API; not called by default."""
    msgs = [{"role": "system", "content": "You classify why a personal-assistant agent failed a task. Answer JSON "
                                          '{"label": one of ["agent_error","under_tested","task_error","judge_error",'
                                          '"missing_capability"], "reason": "..."}.'},
            {"role": "user", "content": json.dumps({
                "instruction": rec.get("instruction"), "final_answer": rec.get("final_answer"),
                "tool_calls": [{"name": c.get("name"), "error": c.get("error")} for c in _tool_log(rec)][:40],
                "failed_milestones": failed_ms, "rule_label": label, "rule_evidence": evidence,
                "write_tool_combo": sorted(sig)}, ensure_ascii=False)}]
    try:
        out = llm.chat_json(msgs, kind="attribute")
        lab = out.get("label")
        if lab in LABELS:
            return lab, f"llm: {str(out.get('reason'))[:200]}", "rule+llm"
    except Exception as e:  # noqa: BLE001
        return label, f"llm assist failed: {type(e).__name__}", "rule"
    return label, "llm returned invalid label", "rule"


# =============================================================================== five-layer attribution (default of the closed loop)
# The layers follow Echoverse (arXiv 2607.28074 §4.3/§4.6/§4.7; its code is not released):
#   database world data / backend tool behaviour / frontend tool list and descriptions (missing field, missing
#   capability) / task task instruction / verifier judging / model the model.
# One rule is added (it addresses the main error of the Echoverse scheme found in a spot check): **when the environment
# side has a defect but the model still fails after it is fixed, the failure belongs to the model**.
#   Decided by the union of three paths: (1) the list of "model errors unrelated to the environment defect" given by
#   the LLM is not empty, or the LLM itself reports still_fails_after_fix;
#   (2) verifier layer: besides the wrong checks the LLM names, other checks still fail (equivalent to "judging again
#   with a changed judge");
#   (3) the caller supplies a recheck(rec, verdict) callback (a real replay: add the entity / change the judge and
#   run again), which returns True = still fails.
# The labels of the old attribute() (under_tested etc.) are only kept as a note in the legacy field and are no longer
# the main conclusion.
LAYERS = ("database", "backend", "frontend", "task", "verifier", "model")
WORLD_LAYERS = frozenset(LAYERS[:-1])
LAYER_ROUTES = {"database": "fix_world", "backend": "fix_env", "frontend": "op_add_capability", "task": "fix_task",
                "verifier": "fix_judge", "model": "train_queue", "infra_skip": None, "ok": None}
LEGACY_TO_LAYER = {"env_error": "backend", "task_error": "task", "judge_error": "verifier",
                   "missing_capability": "frontend", "preference_env_gap": "frontend",
                   "preference": "model", "under_tested": "model", "agent_error": "model"}
ENV_BRIEF = {
    "are": "ARE personal-assistant world (calendar, contacts, email, messages, files), tasks generated by the are_pa "
           "generator; the grader diffs the initial and final state against expected changes.",
    "are_evolve": "ARE personal-assistant world, long multi-step tasks written by a strong model with gold by "
                  "execution; the grader diffs the initial and final state against expected changes.",
    "workbench": "WorkBench workplace sandbox; the grader compares the final database state with the gold state.",
    "workplace_assistant": "NeMo-Gym workplace_assistant (WorkBench-derived tools); the grader compares the final "
                           "database state with the gold state.",
    "agentdojo": "AgentDojo user tasks without injections; the grader is the task's own utility function.",
}

SYS_FIVE = """You triage one failed, graded rollout of an AI agent in a synthetic application environment.

The score is never a measure of the model alone: it reflects the agent, the environment, the task and the verifier.
A zero can mean the agent failed, but also that the environment is broken, the requested state is unreachable, or the
verifier checks the wrong condition. Ask: is the goal reachable through the agent's interface? does the state the task
names exist? was the check that graded it the right one?

Layers:
  database  - the seeded world state (missing / inconsistent / wrong records)
  backend   - the application logic behind the tools (a tool misbehaves, computes wrongly, loses data)
  frontend  - the interface: tool set, parameters, descriptions, what outputs show (a needed tool/field is missing,
              or cannot be operated reliably). A usage the tool descriptions do not document counts here: e.g. the
              messaging lookup finds nobody and only an undocumented trick (passing the contact's phone number
              directly as user_id) works -> frontend defect (missing function), NOT a model error. This holds
              only if nothing the agent saw (request text, tool descriptions, tool outputs) showed that the
              phone number works as the id; if the user gave the number or outputs showed phone-number ids and
              the agent still gave up, that is the agent's mistake.
  task      - the task text (ambiguous, underspecified, contradicts the world, asks for something other than graded)
  verifier  - the grader (too strict, too lenient, wrong condition)
  model     - the task is valid, solvable through the interface and correctly verified, and the agent failed.

Do TWO separate things.
(1) List every environment-side defect you see (may be empty), each with the grader checks it wrongly fails
    (copy milestone keys exactly from GRADER RESULT) and a concrete fix. Goals are never weakened by a fix.
(2) COUNTERFACTUAL: imagine every defect in (1) repaired (grader fixed, missing record added, tool fixed, task text
    clarified) and the SAME trajectory re-graded. List the agent's own mistakes that would still make it fail
    (skipped a required step, wrong argument, wrong recipient/channel, unwanted writes, gave up although a usable path
    existed, ...). Each must be independent of the defects. Failing to find an undocumented workaround for a
    frontend defect is NOT an agent error here (it disappears once the defect is fixed); report it only as
    model_missed_workaround = true. The agent's OTHER mistakes in the same run (a skipped step, a missing
    message or final answer, unwanted writes) still go into agent_errors.

Reply with ONE JSON object only:
{"defects": [{"layer": "database|backend|frontend|task|verifier", "what": "...", "blamed_checks": ["..."],
              "fix": "...", "missing_capability": "App name if a whole tool/app/field is missing, else null"}],
 "agent_errors": ["..."], "still_fails_after_fix": true|false, "model_missed_workaround": true|false,
 "layer": "the ONE layer that must change for THIS failure; model if no defect or if still_fails_after_fix",
 "evidence": "2-4 sentences citing the trajectory / grader / gold"}"""


def case_file(rec: dict, task: dict | None = None, gold: Any = None, max_out: int = 700, max_calls: int = 40) -> str:
    """A failed trajectory → the case file shown to the attribution model: task instruction, tool list, trajectory
    (with tool outputs), check results, gold."""
    env = rec.get("env") or str(rec.get("task_id", "")).split("/")[0]
    tools = []
    for t in rec.get("tools") or []:
        f = t.get("function", t) if isinstance(t, dict) else {"name": t}
        desc = (f.get("description") or "").splitlines()[0][:140] if f.get("description") else ""
        tools.append(f"- {f.get('name')}({', '.join((f.get('parameters') or {}).get('properties', {}).keys())}): {desc}")
    tl = _tool_log(rec)
    traj = []
    for i, c in enumerate(tl[:max_calls]):
        out = str(c.get("output") if c.get("output") is not None else c.get("exception", ""))
        out = out if len(out) <= max_out else out[:max_out] + "..."
        traj.append(f"[{i}] CALL {c.get('name')}({json.dumps(c.get('arguments'), ensure_ascii=False)[:400]})"
                    f"{' [error]' if c.get('error') else ''}\n    -> {out}")
    if len(tl) > max_calls:
        traj.append(f"... {len(tl) - max_calls} more calls omitted")
    det = _details(rec)
    grader = {k: det.get(k) for k in ("progress", "milestones", "collateral", "alternative", "n_alternatives",
                                      "answer_scored", "restraint", "gold_empty") if k in det}
    fp = det.get("footprint") or {}
    if isinstance(fp, dict) and fp:
        grader["footprint"] = {k: fp.get(k) for k in ("n_extra_writes", "extra_writes", "n_agent_writes",
                                                      "n_gold_writes", "touched_by_agent", "touched_by_gold")}
    for k, val in det.items():
        if k not in grader and k not in ("footprint", "family", "category", "diff_summary") \
                and len(json.dumps(val, default=str)) < 600:
            grader[k] = val
    g = ""
    if task:
        g = (f"gold_actions = {json.dumps(task.get('gold_actions'), ensure_ascii=False)[:3000]}\n"
             f"gold_answer = {json.dumps(task.get('gold_answer'), ensure_ascii=False)}\n"
             f"grader spec (expect) = {json.dumps(task.get('expect'), ensure_ascii=False)[:3000]}")
    elif gold:
        g = f"gold = {json.dumps(gold, ensure_ascii=False, default=str)[:3000]}"
    meta = rec.get("task_meta") or {}
    return f"""ENVIRONMENT: {env} -- {ENV_BRIEF.get(env, '')}
TASK ID: {rec.get('task_id')}
TASK META: {json.dumps({k: meta.get(k) for k in ('family', 'restraint', 'gold_empty', 'answer_scored', 'gold_n_writes') if k in meta}, ensure_ascii=False)}

SYSTEM PROMPT GIVEN TO THE AGENT:
{rec.get('system_prompt_env') or ''}

USER REQUEST:
{rec.get('instruction') or (task or {}).get('instruction')}

TOOLS AVAILABLE TO THE AGENT:
{chr(10).join(tools)}

TRAJECTORY:
{chr(10).join(traj) or '(no tool calls)'}

FINAL ANSWER: {str(rec.get('final_answer') or '')[:1200]}

GRADER RESULT: success={_success(rec)} reward={rec.get('reward', _g(rec, 'verify', 'reward'))}
{json.dumps(grader, ensure_ascii=False, default=str)[:3000]}

REFERENCE (gold) SOLUTION AND GRADER SPEC:
{g or '(not available)'}
"""


@dataclass
class Attribution5:
    task_id: str
    env: str
    layer: str                    # main conclusion: one of LAYERS, or infra_skip / ok
    coarse: str | None            # env / model (None for infra_skip and ok)
    route: str | None
    first_layer: str | None       # the layer before the counterfactual rule changed it (equals layer when unchanged)
    flipped: str | None           # reason for the change: agent_errors / still_fails / uncovered_checks / recheck
    defects: list[dict]           # environment-side defects (kept after a change to model; queued as a side fix)
    agent_errors: list[str]
    evidence: str
    need: dict | None             # frontend and a whole capability is missing → capability request entry (same fields as requests.jsonl of need_round)
    side_need: dict | None        # main conclusion is not frontend but frontend defects are listed (e.g. changed to model) → same format, primary=False
    legacy: dict                  # label / route / secondary / evidence of the old attribute() (a note)
    success: bool | None
    source: str = "rule"          # rule / llm / rule_fallback
    model_missed_workaround: bool = False   # secondary label: the environment lacks a description / capability, and the model did not find an existing workaround

    def to_json(self) -> dict:
        return dict(vars(self))


def _norm_ms(k: str) -> str:
    return re.sub(r"\s+", "", str(k)).lower()


def apply_counterfactual(verdict: dict, failed_ms: list[str], recheck_result: bool | None = None
                         ) -> tuple[str, str | None]:
    """The rule "a failure that remains after the environment defect is fixed belongs to the model". Returns
    (final layer, reason for the change)."""
    layer = verdict.get("layer") if verdict.get("layer") in LAYERS else "model"
    if layer == "model":
        return "model", None
    if recheck_result is True:
        return "model", "recheck"
    if recheck_result is False:
        return layer, None
    if [e for e in verdict.get("agent_errors") or [] if str(e).strip()]:
        return "model", "agent_errors"
    if verdict.get("still_fails_after_fix") is True:
        return "model", "still_fails"
    blamed = {_norm_ms(b) for d in verdict.get("defects") or [] if isinstance(d, dict)
              for b in d.get("blamed_checks") or []}
    if layer == "verifier" and blamed:
        rest = [m for m in failed_ms if _norm_ms(m) not in blamed and _norm_ms(m.split(":", 1)[-1]) not in blamed]
        if rest:
            return "model", "uncovered_checks"
    return layer, None


def _need_item(rec: dict, task_id: str, defects: list[dict], evidence: str) -> dict | None:
    caps = [d for d in defects if isinstance(d, dict) and d.get("layer") == "frontend"]
    if not caps:
        return None
    d = next((x for x in caps if x.get("missing_capability")), caps[0])
    app = str(d.get("missing_capability") or "").strip() or None
    meta = rec.get("task_meta") or {}
    return {"id": f"attr/{task_id}", "profile": meta.get("profile") or "attribution",
            "text": rec.get("instruction") or "", "why": str(d.get("what") or evidence)[:300],
            "lang": "zh" if re.search(r"[\u4e00-\u9fff]", rec.get("instruction") or "") else "en",
            "source": "attribution", "suggested_app": [app] if app else [], "need_what": str(d.get("fix") or "")[:300],
            "kind": "missing_capability" if app else "fix_schema"}


def attribute5(rec: dict, *, task: dict | None = None, gold: Any = None, gate_row: dict | None = None,
               prefs: list | None = None, coverage: Coverage | None = None, llm=None, recheck=None,
               retries: int = 3) -> Attribution5:
    """Five-layer attribution. With llm=None it falls back to the rules (old labels mapped to layers);
    recheck(rec, verdict)->bool|None is an optional callback that does a real replay."""
    old = attribute(rec, task=task, gate_row=gate_row, prefs=prefs, coverage=coverage)
    legacy = {"label": old.label, "route": old.route, "secondary": old.secondary, "evidence": old.evidence[:4],
              "mode_key": old.mode_key}
    tid, env, succ = old.task_id, old.env, old.success
    det = _details(rec)
    failed_ms = sorted(k for k, v in (det.get("milestones") or {}).items() if v is False)

    def out(layer, first, flipped, defects, agent_errors, evidence, source):
        coarse = None if layer in ("infra_skip", "ok") else ("model" if layer == "model" else "env")
        need = _need_item(rec, tid, defects, evidence) if layer == "frontend" else None
        side = None if layer == "frontend" else _need_item(rec, tid, defects, evidence)
        if side:
            side["primary"] = False
        route = LAYER_ROUTES.get(layer)
        if layer == "frontend" and need and need["kind"] == "fix_schema":
            route = "op_fix_schema"
        return Attribution5(tid, env, layer, coarse, route, first, flipped, defects, agent_errors, evidence,
                            need, side, legacy, succ, source)

    if old.label == "infra_skip":
        return out("infra_skip", None, None, [], [], "; ".join(old.evidence), "rule")
    if succ is not False:
        return out("ok", None, None, [], [], "not a failure; legacy label kept as note", "rule")
    # Decided by rules alone: a call to a tool that does not exist plus the assistant saying there is no such feature
    # (the synthetic records of need_round are of this kind); no need to ask the model
    tl = _tool_log(rec)
    unknown = [c.get("name") for c in tl if UNKNOWN_TOOL_RE.search(str(c.get("output") or ""))]
    if old.label == "missing_capability" and unknown and NO_CAP_RE.search(str(rec.get("final_answer") or "")):
        app = (old.mode or {}).get("capability")
        d = [{"layer": "frontend", "what": "; ".join(old.evidence)[:300], "blamed_checks": [],
              "fix": (old.mode or {}).get("description", ""), "missing_capability": app}]
        return out("frontend", "frontend", None, d, [], "; ".join(old.evidence), "rule")
    if llm is None:
        layer = LEGACY_TO_LAYER.get(old.label, "model")
        d = [] if layer == "model" else [{"layer": layer, "what": "; ".join(old.evidence)[:300], "blamed_checks": [],
                                          "fix": None, "missing_capability": (old.mode or {}).get("capability")}]
        return out(layer, layer, None, d, [], "; ".join(old.evidence)[:500], "rule_fallback")

    from .llm import extract_json
    msgs = [{"role": "system", "content": SYS_FIVE}, {"role": "user", "content": case_file(rec, task, gold)}]
    verdict, err = None, ""
    for _ in range(retries):
        try:
            v = extract_json(llm.chat(msgs, kind="attribute5"))
            if isinstance(v, dict) and v.get("layer") in LAYERS:
                verdict = v
                break
            err = f"bad output {str(v)[:160]}"
        except Exception as e:  # noqa: BLE001  intermittent API 401/400 errors are retried as transient failures
            err = f"{type(e).__name__}: {e}"[:200]
            time.sleep(3)
    if verdict is None:
        layer = LEGACY_TO_LAYER.get(old.label, "model")
        return out(layer, layer, None, [], [], f"llm failed ({err}); legacy mapping", "rule_fallback")
    defects = [d for d in verdict.get("defects") or [] if isinstance(d, dict) and d.get("layer") in WORLD_LAYERS]
    agent_errors = [str(e) for e in verdict.get("agent_errors") or [] if str(e).strip()]
    first = verdict["layer"]
    rr = None
    if recheck is not None and first != "model":
        try:
            rr = recheck(rec, verdict)
        except Exception:  # noqa: BLE001
            rr = None
    layer, flipped = apply_counterfactual(verdict, failed_ms, rr)
    att = out(layer, first, flipped, defects, agent_errors, str(verdict.get("evidence") or "")[:800], "llm")
    att.model_missed_workaround = verdict.get("model_missed_workaround") is True
    return att


def summarize5(atts: list[Attribution5]) -> dict:
    fails = [a for a in atts if a.layer not in ("infra_skip", "ok")]
    return {"n": len(atts), "n_fail": len(fails), "layers": dict(Counter(a.layer for a in fails)),
            "first_layers": dict(Counter(a.first_layer for a in fails)),
            "flipped": dict(Counter(a.flipped for a in fails if a.flipped)),
            "coarse_env": sum(a.coarse == "env" for a in fails),
            "by_route": dict(Counter(a.route for a in fails if a.route)),
            "legacy_labels": dict(Counter(a.legacy["label"] for a in fails)),
            "n_need_items": sum(a.need is not None for a in fails),
            "n_side_need_items": sum(a.side_need is not None for a in fails)}


# =============================================================================== batch
def load_records(path: str | Path) -> list[dict]:
    from .registry import assert_not_eval_path; assert_not_eval_path(path)  # noqa: E702
    p = Path(path)
    files = [p] if p.is_file() else sorted(x for x in p.rglob("*.json")
                                           if x.name not in ("summary.json", "servers.json") and
                                           not x.name.endswith(".tmp"))
    out = []
    for f in files:
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(r, dict) and r.get("task_id"):
            r.setdefault("_path", str(f))
            out.append(r)
    return out


def load_gate_rows(directory: str | Path | None, env: str = "are") -> dict[str, dict]:
    rows = {}
    d = Path(directory) if directory else None
    if not d or not d.is_dir():
        return rows
    for f in sorted(d.glob(f"{env}_*.jsonl")):
        if "_" in f.stem[len(env) + 1:]:
            continue
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                rows[r["task_id"]] = r
    return rows


def summarize(atts: list[Attribution]) -> dict:
    c = Counter(a.label for a in atts)
    modes = Counter(a.mode_key for a in atts if a.mode_key and a.route in ("op_add_capability", "op_targeted_tasks",
                                                                            "train_queue"))
    return {"n": len(atts), "labels": {l: c.get(l, 0) for l in LABELS},
            "by_route": dict(Counter(a.route for a in atts if a.route)),
            "top_modes": modes.most_common(10)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="attribute every task of an evaluation result directory")
    ap.add_argument("eval_dir")
    ap.add_argument("--gate-dir", default=None, help="directory with the per-task results of envgate")
    ap.add_argument("--min-cov", type=int, default=10)
    ap.add_argument("--out", default=None, help="per-task attribution JSONL")
    args = ap.parse_args()
    recs = load_records(args.eval_dir)
    cov = Coverage.from_bank(min_count=args.min_cov)
    gates = load_gate_rows(args.gate_dir)
    atts = [attribute(r, gate_row=gates.get(r["task_id"]), coverage=cov) for r in recs]
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            for a in atts:
                f.write(json.dumps(a.to_json(), ensure_ascii=False) + "\n")
    print(json.dumps(summarize(atts), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
