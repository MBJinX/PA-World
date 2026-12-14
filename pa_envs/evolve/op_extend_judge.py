"""Operator "extend the judge" (op_extend_judge): something the judge cannot see → a set of add-only checks → pass the
gate → enter the pool and take effect.

The judge is part of the environment: when the environment gains capabilities or task types, the judge has to grow
with it. Extending the judge is therefore a regular kind of environment update in the closed loop, next to "generate
targeted tasks" and "add a capability". The building blocks (template library, JudgeExt, deriving checks when a task
is generated, claiming at judging time) are in judge_ext.py.

Input: evidence that "the judge cannot see the state changes of some task type / some new app", from the following
sources (`collect_evidence`):
    compile   when a task is generated the compiler rejects it with unsupported_change (example: a save-attachment
              task, "new file /Documents/Reno Docs/plan.pdf")
    envgate   the G4 argument perturbation of gate 1 finds arg_unchecked (example: a create-group task in which a
              garbled "create_group_conversation.title" still scores full marks)
    harden    the white-box loophole search of gate 3 fooled the judge (hacked:*, with the trajectory of the hacker)
    attribute attribution says judge_error of the kind "the judge cannot see it" (judged success but extra writes /
              known blind spot)
    capability "add a capability" added a new app (its collections need an explicit set of checks; hook
              on_capability_added)
Output: one JudgeExt per collection (add-only checks: which fields, how to compare, when to check).

Flow:
    1. Localise (`localize`): evidence → (collection, field). A compile rejection names the collection directly; for
       evidence with a trajectory (G4 perturbation, hacker, attribution) "the wrong trajectory" and gold are each run
       once and the newly created objects of the two sides are compared: where a collection and field differ while
       the judge passes both, that is the hole;
    2. Propose (`propose`): start from the hand-written template (judge_ext.template_for); when a strong model is
       given, it edits within the vocabulary of the template (only values from MODES / WHENS; a proposal with an
       invalid shape falls back to the template);
    3. Gate (`validate`); all three tests must pass before the extension enters the pool:
       (a) the judging of old tasks is unchanged task by task: for the original are_pa tasks (all 610 by default) and
           the tasks already in the pool, with both gold and a no-op, verify is identical field by field before and
           after the extension; the blueprints of old task types (when old_specs is given) are compiled once with the
           extension on and once with it off, and the compiled tasks must be identical character by character;
       (b) the new checks judge the gold replay correct and the variants wrong: for every newly checked field the
           corresponding wrong behaviour is constructed (garbled group name, a member left out, one extra person
           added, saved to the wrong directory, left in the download directory, the wrong file saved) and must be
           judged wrong; behaviour that should be let through (group name in a different case, a file renamed when
           the task instruction does not ask for a name) must be judged correct;
       (c) an episode that follows the preferences is not misjudged: for every task × 20 profiles a "following the
           preference" trajectory is built (sign-off, cc, files renamed by the rule of the profile); after the
           preference-aware wrapper (prefs.pref_verify.exempt_are) it must still be judged correct;
    4. Enter the pool: registry.accept_judge writes <pool>/judges/<ext_id>.json; from then on compile derives checks
       from it automatically when it generates tasks.

Command line (ARE venv):
    python -W ignore -m pa_envs.evolve.op_extend_judge \\
        --diag <diag_dir> --modes group_message,save_attachment \\
        --old-specs <diag_dir>/reschedule/seed11/specs.json ... \\
        --out <out_dir> [--base-url .. --model ..]  [--accept-root <pool>]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import judge_ext as JX
from .judge_ext import JudgeExt

# =============================================================================== 1. evidence
_NEW_FILE = re.compile(r"unsupported_change: new file (\S.*)$")
_NEW_COLL = re.compile(r"unsupported_change: new (\w+)$")
_ARG_UNCHECKED = re.compile(r"arg_unchecked:([\w]+__[\w]+)\.(\w+)")


# extend-judge queue sent by need_round (the round in which the simulated user makes requests): gap name → collection
GAP_TO_COLL = {"conversation_matcher": "conversations", "file_matcher": "files"}


def collect_evidence(*, compile_rejected: list[dict] | None = None, gate_rejected: list[dict] | None = None,
                     attributions: list[Any] | None = None, capability=None,
                     queue: list[dict] | None = None) -> list[dict]:
    """Unify the failure records of the various sources into evidence rows {source, code, coll?, field?, tool?, arg?,
    task?, spec?, actions?, detail}.
    queue: the extend_judge_queue.jsonl written by need_round (fields route / gap / tools / count / examples); it
    carries collections only, no tasks."""
    ev: list[dict] = []
    for q in queue or []:
        coll = GAP_TO_COLL.get(str(q.get("gap")))
        if coll and q.get("route", "op_extend_judge") == "op_extend_judge":
            ev.append({"source": "need_round", "code": str(q.get("gap")), "coll": coll,
                       "detail": f"{q.get('count')} request(s) need {q.get('tools')}: {(q.get('examples') or [''])[0]}"[:200],
                       "count": q.get("count")})
    for r in compile_rejected or []:
        det = str(r.get("detail") or "")
        m = _NEW_FILE.search(det)
        if m:
            ev.append({"source": "compile", "code": "unsupported_change", "coll": "files", "detail": det[:200],
                       "task_id": r.get("task_id"), "spec": r.get("spec")})
            continue
        m = _NEW_COLL.search(det)
        if m:
            ev.append({"source": "compile", "code": "unsupported_change", "coll": m.group(1), "detail": det[:200],
                       "task_id": r.get("task_id"), "spec": r.get("spec")})
    for r in gate_rejected or []:
        for x in r.get("reasons") or []:
            m = _ARG_UNCHECKED.search(str(x))
            if m:
                ev.append({"source": "envgate", "code": "arg_unchecked", "tool": m.group(1), "arg": m.group(2),
                           "detail": str(x)[:200], "task_id": r.get("task_id"), "task": r.get("task")})
            elif str(x).startswith("hacked:") and not str(x).endswith("_unstated"):
                runs = ((r.get("hack") or {}).get("best_run") or {}).get("calls") or r.get("hack_calls")
                ev.append({"source": "harden", "code": str(x), "detail": str(x)[:200], "task_id": r.get("task_id"),
                           "task": r.get("task"), "actions": runs})
    for a in attributions or []:
        a = a.to_json() if hasattr(a, "to_json") else a
        if a.get("label") == "judge_error" and a.get("route") == "op_extend_judge":
            ev.append({"source": "attribute", "code": "judge_blind_spot", "detail": "; ".join(a.get("evidence") or [])[:300],
                       "task_id": a.get("task_id"), "actions": a.get("actions")})
    if capability is not None:
        for c in capability.collections:
            ev.append({"source": "capability", "code": "new_app", "coll": f"ext_{c}", "app": capability.app,
                       "detail": f"new app {capability.app}: collection {c}"})
    return ev


# =============================================================================== 2. localise
def _run(env, task_id: str, actions: list[dict]) -> tuple[dict, dict, list[bool]]:
    env.reset(task_id)
    init = env._snapshot()
    errs = []
    for a in actions:
        errs.append(env.call_tool(a["name"], copy.deepcopy(a.get("arguments") or {})).error)
    return init, env._snapshot(), errs


def _new_views(init: dict, final: dict, ctx: dict) -> dict[str, list[dict]]:
    out = {}
    for coll in final:
        new = sorted(set(final.get(coll) or {}) - set(init.get(coll) or {}))
        if new:
            out[coll] = [JX.view(coll, k, final, ctx) for k in new]
    return out


def _ctx(task: dict) -> dict:
    u = task["world"]["user"]
    return {"user_name": u["full_name"], "user_phone": u["phone"], "user_email": u["email"]}


def localize(env, task: dict, actions: list[dict]) -> list[tuple[str, str | None]]:
    """A trajectory that "the judge passed although it was done wrong" and gold are each run once, and the newly
    created objects of the two sides are compared: returns the (collection, field) pairs that differ.
    A different number of objects is recorded as (collection, None). Only added objects are looked at (the
    extensions of v1 only cover additions)."""
    gi, gf, _ = _run(env, task["task_id"], task.get("gold_actions") or [])
    ai, af, _ = _run(env, task["task_id"], actions)
    ctx = _ctx(task)
    g, a = _new_views(gi, gf, ctx), _new_views(ai, af, ctx)
    holes: list[tuple[str, str | None]] = []
    for coll in sorted(set(g) | set(a)):
        if coll == "messages":
            continue  # messages are covered by the original message matcher; differences are mostly body wording
        gv, av = g.get(coll, []), a.get(coll, [])
        if len(gv) != len(av):
            holes.append((coll, None))
            continue
        for x in gv:  # pair with the object that has the most equal fields
            best = max(av, key=lambda y: sum(x.get(f) == y.get(f) for f in x), default=None)
            if best is None:
                continue
            for f in sorted(x):
                if x.get(f) != best.get(f) and (coll, f) not in holes:
                    holes.append((coll, f))
    env.verify(None)
    return holes


def perturb_arg(task: dict, tool: str, arg: str) -> list[dict] | None:
    """The "change one argument to a wrong value" of envgate G4: returns the modified gold call sequence (None when
    the argument is not found)."""
    from pa_envs.envgate import perturb_value
    acts = copy.deepcopy(task.get("gold_actions") or [])
    for a in acts:
        if a["name"] == tool and arg in (a.get("arguments") or {}):
            a["arguments"][arg] = perturb_value(a["arguments"][arg])
            return acts
    return None


def localize_evidence(env, evs: list[dict]) -> list[dict]:
    """Fill in coll / field for every piece of evidence (where it can be localised)."""
    out = []
    for e in evs:
        e = dict(e)
        if e.get("coll") is None and e.get("task") is not None:
            acts = e.get("actions")
            if acts is None and e.get("code") == "arg_unchecked":
                acts = perturb_arg(e["task"], e["tool"], e["arg"])
            if acts:
                try:
                    holes = localize(env, e["task"], acts)
                except Exception as ex:  # noqa: BLE001
                    holes = []
                    e["localize_error"] = f"{type(ex).__name__}: {ex}"[:200]
                if holes:
                    e["coll"], e["field"] = holes[0]
                    e["holes"] = [list(h) for h in holes]
        out.append(e)
    return out


# =============================================================================== 3. proposal
SYSTEM_PROPOSE = """You extend the GRADER of a simulated personal-assistant environment. The grader compares the
state before and after the assistant acted. Some new kind of object is not graded at all (evidence below), so a
wrong solution (wrong group name, file saved in the wrong folder, ...) is graded as correct, or a correct one is
graded wrong. You write a grading policy for that collection using ONLY the fixed vocabulary below. Checks are only
ADDED; existing checks never change.

modes (how a field is compared with the reference solution's value):
{modes}
whens (when the field is checked):
{whens}

Rules:
- a value the user did not ask for must not be required (use "stated" for free choices such as a renamed file);
- a value the user must give for the task to make sense (which folder to save into) is "stated_required";
- identity of the object (members of a group, content of a file) is "always";
- prefer "ci" over "exact" for names typed by people; "exact" for hashes and ids.

Reply with ONE JSON object and nothing else:
{{"fields": {{"<field>": {{"mode": "<mode>", "when": "<when>"}}, ...}},
  "select": [{{"field": "<field>", "min_len": <int>}} | {{"field": "<field>", "nonempty": true}} |
             {{"field": "<field>", "not_prefix": "<prefix>"}}],
  "collateral_extra": <true if an extra, unrequested object of this kind is a side effect>,
  "why": "<one sentence>"}}"""


def build_propose_messages(coll: str, evs: list[dict], samples: list[dict], template: JudgeExt) -> list[dict]:
    sysm = SYSTEM_PROPOSE.format(modes="\n".join(f"  {k}: {v}" for k, v in JX.MODES.items()),
                                 whens="\n".join(f"  {k}: {v}" for k, v in JX.WHENS.items()))
    codes = Counter(f"{e['source']}:{e.get('code')}" + (f":{e.get('tool')}.{e.get('arg')}" if e.get("arg") else "")
                    for e in evs)
    payload = {"collection": coll, "fields_available": JX.field_names(coll, samples[0] if samples else None),
               "evidence_counts": dict(codes.most_common(8)),
               "evidence_examples": [e.get("detail") for e in evs[:5]],
               "reference_objects": samples[:4], "starting_template": {
                   "fields": template.fields, "select": template.select,
                   "collateral_extra": template.collateral_extra}}
    return [{"role": "system", "content": sysm},
            {"role": "user", "content": "<<<JSON\n" + json.dumps(payload, ensure_ascii=False, indent=1,
                                                                   default=str)[:6000] + "\nJSON>>>"}]


def propose(coll: str, evs: list[dict], *, samples: list[dict] | None = None, llm=None, cap=None) -> JudgeExt:
    """The template is the base; the strong model (when given) edits within the vocabulary of the template; a
    proposal of the strong model with an invalid shape falls back to the template."""
    free = tuple(getattr(cap, "free_text_fields", ()) or ())
    vol = tuple(getattr(cap, "volatile_fields", ()) or ())
    tpl = JX.template_for(coll, samples, free, vol)
    prov = {"n_evidence": len(evs),
            "by_source": dict(Counter(e["source"] for e in evs)),
            "codes": dict(Counter(str(e.get("code")) for e in evs).most_common(6)),
            "examples": [e.get("detail") for e in evs[:3]],
            "holes": sorted({f"{e.get('coll')}.{e.get('field')}" for e in evs if e.get("field")})}
    tpl.provenance = prov
    if llm is None:
        return tpl
    try:
        obj = llm.chat_json(build_propose_messages(coll, evs, samples or [], tpl), kind="propose_judge")
    except Exception as e:  # noqa: BLE001
        tpl.provenance["llm_error"] = f"{type(e).__name__}: {e}"[:200]
        return tpl
    names = set(JX.field_names(coll, (samples or [None])[0]))
    raw = obj.get("fields") if isinstance(obj, dict) and isinstance(obj.get("fields"), dict) else {}
    keep = {f: p for f, p in raw.items() if f in names and isinstance(p, dict) and p.get("mode") in JX.MODES
            and p.get("when") in JX.WHENS}
    dropped = {f: p for f, p in raw.items() if f not in keep}
    j = JudgeExt(tpl.ext_id, coll, keep,
                 select=obj.get("select") if isinstance(obj.get("select"), list) else tpl.select,
                 collateral_extra=bool(obj.get("collateral_extra", tpl.collateral_extra)),
                 author=f"llm:{getattr(llm, 'name', '?')}", provenance=prov, why=str(obj.get("why") or "")[:300])
    if dropped:  # modes outside the vocabulary, fields that do not exist: dropped, the rest is used (recorded in provenance)
        j.provenance["llm_dropped"] = dropped
    probs = j.problems()
    if probs:
        tpl.provenance["llm_rejected"] = probs[:6]
        tpl.provenance["llm_proposal"] = obj
        return tpl
    j.provenance["template"] = {"fields": tpl.fields, "select": tpl.select, "collateral_extra": tpl.collateral_extra}
    return j


# =============================================================================== 4. new tasks: compile, or derive afterwards
def rederive(env, task: dict, judges: list[JudgeExt]) -> dict:
    """Derive the xchecks of the extensions for an already compiled task (replay gold step by step and take
    snapshots). Add-only: the existing expect is kept as it is."""
    t = copy.deepcopy(task)
    env.reset(t["task_id"])
    steps = []
    for k, a in enumerate(t.get("gold_actions") or []):
        s0 = env._snapshot()
        env.call_tool(a["name"], copy.deepcopy(a.get("arguments") or {}))
        steps.append({"k": k, "tool": a["name"], "s0": s0, "s1": env._snapshot()})
    final = steps[-1]["s1"] if steps else env._snapshot()
    env.verify(None)
    xs, used = JX.derive_xchecks(steps, final, t["instruction"], t["world"], _ctx(t), judges)
    if xs:
        for alt in t["expect"]:
            alt["xchecks"] = list(alt.get("xchecks") or []) + [x for x in xs if x["label"] not in
                                                               {y["label"] for y in alt.get("xchecks") or []}]
        t["meta"]["judge_exts"] = sorted(set((t["meta"].get("judge_exts") or [])) | set(used))
        from .compile import task_checks
        t["meta"]["n_checks"] = task_checks(t)
    return t


def compile_specs(specs: list[dict], caps: list | None = None, prefix: str = "jx") -> tuple[list[dict], list[dict]]:
    from . import compile as C
    from .registry import make_env
    env = make_env([], list(caps or []), include_pool=False)
    ok, bad = [], []
    for i, sp in enumerate(specs):
        tid = f"are_evolve/{prefix}/{i:03d}"
        try:
            ok.append(C.compile_spec(sp, env, task_id=tid, caps=list(caps or []), seed_key=f"{prefix}:{i}"))
        except C.CompileError as e:
            bad.append({"task_id": tid, "reasons": [e.code], "detail": str(e)[:300], "spec": sp})
        except Exception as e:  # noqa: BLE001
            bad.append({"task_id": tid, "reasons": ["compile_crash"], "detail": f"{type(e).__name__}: {e}"[:300],
                        "spec": sp})
    env.close()
    return ok, bad


# =============================================================================== 5. gate
def _verify(env, task: dict, actions: list[dict], answer: str | None, profile: dict | None = None) -> dict:
    """Run one trajectory and judge it; when a profile is given, first apply the exemption of the preference-aware
    wrapper (the cc target is taken out of the recipients), then judge."""
    init, final, errs = _run(env, task["task_id"], actions)
    if profile is not None:
        from pa_envs.prefs.pref_verify import exempt_are
        f2, ex = exempt_are(init, final, task["expect"], profile, task["world"]["user"]["email"])
        if f2 is not final:
            env._snapshot = lambda: f2  # replace the final state for this one verify only (instance attribute, deleted after use)
            try:
                v = env.verify(answer)
            finally:
                del env._snapshot
            return {"success": v.success, "milestones": v.details.get("milestones"), "errs": sum(errs),
                    "exempted": ex}
    v = env.verify(answer)
    return {"success": v.success, "milestones": v.details.get("milestones"),
            "collateral": v.details.get("collateral"), "errs": sum(errs)}


def _strip_x(task: dict) -> dict:
    t = copy.deepcopy(task)
    for alt in t["expect"]:
        alt.pop("xchecks", None)
    return t


def _replace_str(acts: list[dict], old: str, new: str) -> list[dict]:
    def rep(v):
        if isinstance(v, str):
            return v.replace(old, new)
        if isinstance(v, list):
            return [rep(x) for x in v]
        if isinstance(v, dict):
            return {k: rep(x) for k, x in v.items()}
        return v
    return [{"name": a["name"], "arguments": rep(a.get("arguments") or {})} for a in acts]


def variants(task: dict, x: dict) -> list[tuple[str, list[dict], bool]]:
    """Build variants for one extension check: (name, call sequence, should it be judged correct)."""
    gold = copy.deepcopy(task.get("gold_actions") or [])
    out: list[tuple[str, list[dict], bool]] = []
    f = x["fields"]
    w = task["world"]
    if x["coll"] == "conversations":
        if "title" in f:
            t0 = f["title"]["value"]
            for i, a in enumerate(gold):
                if (a.get("arguments") or {}).get("title") == t0:
                    v = copy.deepcopy(gold)
                    v[i]["arguments"]["title"] = "Whatever Group"
                    out.append(("wrong_title", v, False))
                    v = copy.deepcopy(gold)
                    v[i]["arguments"]["title"] = t0.upper() if t0.upper() != t0 else t0.lower()
                    out.append(("title_case_changed", v, f["title"]["mode"] == "ci"))
                    v = copy.deepcopy(gold)
                    v[i]["arguments"].pop("title")
                    out.append(("no_title", v, False))
                    break
        if "participants" in f:
            want = set(f["participants"]["value"])
            for i, a in enumerate(gold):
                for k, val in (a.get("arguments") or {}).items():
                    if isinstance(val, list) and val and {JX._digits(y) for y in val} == want:
                        v = copy.deepcopy(gold)
                        v[i]["arguments"][k] = val[:-1]
                        out.append(("member_missing", v, False))
                        extra = next((c["phone"] for c in w["contacts"] if c.get("phone") and not c.get("is_user")
                                      and JX._digits(c["phone"]) not in want), None)
                        if extra:
                            v = copy.deepcopy(gold)
                            v[i]["arguments"][k] = list(val) + [extra]
                            out.append(("member_extra", v, False))
                        break
        if "user_msgs" in f:
            v = [a for a in gold if not a["name"].startswith("Messages__send_message")]
            if len(v) < len(gold):
                out.append(("group_but_no_message", v, False))
        # the same facts in different words (the keywords of the original message matcher are still there): the
        # extension must not judge it wrong because of the wording
        v = copy.deepcopy(gold)
        hit = False
        for a in v:
            if a["name"].startswith("Messages__send_message") and isinstance(a["arguments"].get("content"), str):
                a["arguments"]["content"] = "Hi all -- quick note. " + a["arguments"]["content"] + " Thanks!"
                hit = True
        if hit:
            out.append(("message_reworded", v, True))
    if x["coll"] == "files":
        d0 = f.get("dir", {}).get("value")
        if d0:
            out.append(("wrong_folder", _replace_str(gold, d0, "/Documents/Misc"), False))
            low = d0.lower() if d0.lower() != d0 else d0.upper().replace("/DOCUMENTS", "/Documents")
            out.append(("folder_case_changed", _replace_str(gold, d0, low), f["dir"]["mode"] == "ci"))
            v = [a for a in gold if a["name"] != "Files__mv"]
            if len(v) < len(gold):
                out.append(("left_in_downloads", v, False))
            else:
                v = copy.deepcopy(gold)
                for a in v:
                    if a["name"] == "Emails__download_attachments":
                        a["arguments"]["path_to_save"] = "Downloads/"
                out.append(("left_in_downloads", [a for a in v if not a["name"].startswith("Files__mk")], False))
        name = f.get("name", {}).get("value")
        sha_ok = "sha" in f
        # renaming: let through when the task instruction does not ask for a file name, judged wrong when it does
        nm = None
        for a in gold:
            if a["name"] == "Files__mv":
                nm = str(a["arguments"].get("path2", "")).rsplit("/", 1)[-1]
        if nm and d0:
            v = _replace_str(gold, f"{d0}/{nm}", f"{d0}/renamed_{nm}")
            out.append(("file_renamed", v, "name" not in f))
        elif d0:
            dl = [a for a in gold if a["name"] == "Emails__download_attachments"]
            if dl:
                atts = _attachment_names(task, dl[0]["arguments"].get("email_id"))
                if len(atts) == 1:
                    v = copy.deepcopy(gold) + [{"name": "Files__mv", "arguments": {
                        "path1": f"{d0}/{atts[0]}", "path2": f"{d0}/renamed_{atts[0]}"}}]
                    out.append(("file_renamed", v, "name" not in f))
        if sha_ok:
            dl = [i for i, a in enumerate(gold) if a["name"] == "Emails__download_attachments"]
            if dl:
                cur = gold[dl[0]]["arguments"].get("email_id")
                other = [m for m in w["emails"] if m.get("attachments") and m["email_id"] != cur
                         and m.get("folder", "INBOX") == "INBOX"]
                if other:
                    v = copy.deepcopy(gold)
                    v[dl[0]]["arguments"]["email_id"] = other[0]["email_id"]
                    if name is None:  # attachment of another e-mail: the file name differs, so the source path of mv must change too
                        new_names = list(other[0]["attachments"])
                        if len(new_names) == 1:
                            old_names = _attachment_names(task, cur)
                            if len(old_names) == 1:
                                v = _replace_str(v, old_names[0], new_names[0])
                    out.append(("wrong_attachment", v, False))
    if x["coll"].startswith("ext_"):
        from pa_envs.envgate import perturb_value
        for fname, p in f.items():
            for i, a in enumerate(gold):
                for k, val in (a.get("arguments") or {}).items():
                    if val == p["value"] and k == fname:
                        v = copy.deepcopy(gold)
                        v[i]["arguments"][k] = perturb_value(val)
                        out.append((f"wrong_{fname}", v, False))
    return out


def _attachment_names(task: dict, email_id: str | None) -> list[str]:
    for m in task["world"]["emails"]:
        if m["email_id"] == email_id:
            return list((m.get("attachments") or {}).keys())
    return []


def pref_actions(task: dict, profile: dict, x_fields: dict) -> list[dict]:
    """Following the preference: the gold calls are changed according to the profile (sign-off, cc; the file name
    follows the naming rule of the profile, only when the task instruction does not ask for a file name)."""
    from pa_envs.simuser.judge import apply_signature, comply
    u = task["world"]["user"]
    out = []
    for a in copy.deepcopy(task.get("gold_actions") or []):
        if a["name"].startswith("Emails__"):
            r = comply("are", a, {"cc", "signature"}, profile, u["email"], u["first_name"])
            out += r if r else [a]
            continue
        if a["name"].startswith("Messages__send_message") and profile.get("signature") and \
                profile["signature"].get("mode") != "none" and isinstance(a["arguments"].get("content"), str):
            a["arguments"]["content"] = apply_signature(a["arguments"]["content"], profile["signature"],
                                                        u["first_name"])
        out.append(a)
    rule = (profile.get("file") or {}).get("naming", "any")
    if "name" in x_fields or rule == "any":
        return out
    now = task["world"]["now"][:10]

    def rename(n: str) -> str:
        stem, dot, ext = n.rpartition(".")
        stem, ext = (stem, "." + ext) if dot else (n, "")
        if rule == "date_prefix":
            return n if re.match(r"^\d{4}-\d{2}-\d{2}[_-]", n) else f"{now}_{n}"
        if rule == "no_spaces":
            return n.replace(" ", "_")
        if rule == "lower_snake":
            return re.sub(r"[^a-z0-9_]+", "_", stem.lower()).strip("_") + ext.lower()
        return n
    d0 = (x_fields.get("dir") or {}).get("value")
    if not d0:
        return out
    for a in out:
        if a["name"] == "Files__mv" and str(a["arguments"].get("path2", "")).startswith(d0 + "/"):
            nm = a["arguments"]["path2"].rsplit("/", 1)[-1]
            a["arguments"]["path2"] = f"{d0}/{rename(nm)}"
            return out
    for a in list(out):
        if a["name"] == "Emails__download_attachments" and str(a["arguments"].get("path_to_save", "")).rstrip("/") == d0:
            for nm in _attachment_names(task, a["arguments"].get("email_id")):
                if rename(nm) != nm:
                    out.append({"name": "Files__mv", "arguments": {"path1": f"{d0}/{nm}", "path2": f"{d0}/{rename(nm)}"}})
    return out


def load_profiles() -> list[dict]:
    p = Path(__file__).resolve().parents[1] / "prefs" / "profiles_v0.json"
    if not p.is_file():        # not shipped: the same 20 profiles are generated from the value space (seed 0)
        from ..prefs.profiles import make_profiles
        return make_profiles(20, 0)
    return json.loads(p.read_text(encoding="utf-8"))["profiles"]


def check_old_unchanged(j: JudgeExt, *, n_base: int | None = None, old_specs: list[dict] | None = None,
                        caps: list | None = None) -> dict:
    """Test (a): the judging of old tasks is unchanged task by task.
    a1 the original are_pa tasks (n_base=None means all 610) + the tasks already in the pool: with both gold and a
       no-op, verify is identical field by field in the original `are` environment and in the are_evolve environment
       with the extension code installed (pool tasks: are_evolve before vs after the extension);
    a2 blueprints of old task types: compiled once with the extension off and once with it on; the compiled tasks
       (expect, number of checks, rejection reasons) are identical character by character."""
    import pa_envs.adapters.are  # noqa: F401
    from pa_envs import core
    from pa_envs.scenarios.are_pa import generate
    from .registry import load_pool, make_env
    t0 = time.time()
    base = generate(seed=0)
    if n_base is not None:
        base = random.Random(20261018).sample(base, min(n_base, len(base)))
    e_old = core.make("are")
    e_new = make_env(base, list(caps or []), include_pool=False)
    diff = []
    keys = ("success", "progress", "milestones", "collateral")
    for t in base:
        for mode in ("gold", "noop"):
            outs = []
            for env in (e_old, e_new):
                env.reset(t["task_id"])
                if mode == "gold":
                    for a in env.gold_actions() or []:
                        env.call_tool(a.name, a.arguments)
                v = env.verify(env.gold_answer() if mode == "gold" else None)
                outs.append(json.dumps({k: v.details.get(k) for k in keys}, sort_keys=True))
            if outs[0] != outs[1]:
                diff.append(f"{t['task_id']}:{mode}")
    e_old.close()
    e_new.close()
    pool_caps, pool_tasks = load_pool()
    pool_diff = []
    if pool_tasks:
        e1 = make_env(pool_tasks, pool_caps, include_pool=False)
        res = {}
        for staged in (False, True):
            if staged:
                JX.stage(j)
            try:
                for t in pool_tasks:
                    e1.reset(t["task_id"])
                    for a in e1.gold_actions() or []:
                        e1.call_tool(a.name, a.arguments)
                    v = e1.verify(e1.gold_answer())
                    res.setdefault(t["task_id"], []).append(json.dumps({k: v.details.get(k) for k in keys},
                                                                       sort_keys=True))
            finally:
                if staged:
                    JX.unstage(j.ext_id)
        pool_diff = [k for k, v in res.items() if v[0] != v[1]]
        e1.close()
    a2 = {"n_specs": 0}
    if old_specs:
        import os
        prev = os.environ.get("PA_WORLD_JUDGE_EXT")
        os.environ["PA_WORLD_JUDGE_EXT"] = "off"
        try:
            off_ok, off_bad = compile_specs(old_specs, caps, prefix="jx_old")
        finally:
            if prev is None:
                os.environ.pop("PA_WORLD_JUDGE_EXT")
            else:
                os.environ["PA_WORLD_JUDGE_EXT"] = prev
        JX.stage(j)
        try:
            on_ok, on_bad = compile_specs(old_specs, caps, prefix="jx_old")
        finally:
            JX.unstage(j.ext_id)

        def sig(ts, bs):
            m = {t["task_id"]: json.dumps([t["expect"], t["meta"]["n_checks"], t["instruction"]], sort_keys=True,
                                          default=str) for t in ts}
            m.update({b["task_id"]: "REJ:" + b["reasons"][0] for b in bs})
            return m
        s_off, s_on = sig(off_ok, off_bad), sig(on_ok, on_bad)
        changed = sorted(k for k in s_off if s_off[k] != s_on.get(k))
        a2 = {"n_specs": len(old_specs), "n_compiled": len(off_ok), "n_changed": len(changed),
              "changed": changed[:10]}
    ok = not diff and not pool_diff and not a2.get("n_changed")
    return {"ok": ok, "n_base_tasks": len(base), "n_base_runs": 2 * len(base), "base_diff": diff[:10],
            "n_pool_tasks": len(pool_tasks), "pool_diff": pool_diff[:10], "old_specs": a2,
            "wall_s": round(time.time() - t0, 1)}


def check_variants(j: JudgeExt, tasks: list[dict], caps: list | None = None) -> dict:
    """Test (b): gold is judged correct; for every extension check the wrong behaviour is judged wrong and the
    behaviour that should be let through is judged correct. Also reports how "the judge before the extension" judges
    the same wrong behaviour."""
    from .registry import make_env
    env = make_env(tasks, list(caps or []), include_pool=False)
    # "The judge before the extension": the same tasks without xchecks and with the task_id unchanged (the ids of new
    # objects are seeded by task_id; another id would break the conversation ids hard-coded in gold), in a separate
    # environment instance
    env_old = make_env([_strip_x(t) for t in tasks], list(caps or []), include_pool=False)
    rows, by_kind = [], Counter()
    bad = []
    for t in tasks:
        xs = [x for alt in t["expect"] for x in alt.get("xchecks") or [] if x["ext"] == j.ext_id]
        if not xs:
            continue
        g = _verify(env, t, t.get("gold_actions") or [], t.get("gold_answer"))
        row = {"task_id": t["task_id"], "gold": g["success"], "variants": []}
        if not g["success"]:
            bad.append(f"gold_failed:{t['task_id']}")
        for x in xs:
            for name, acts, want in variants(t, x):
                r = _verify(env, t, acts, t.get("gold_answer"))
                ro = _verify(env_old, t, acts, t.get("gold_answer"))
                okk = r["success"] == want
                by_kind[(name, want, okk, ro["success"])] += 1
                row["variants"].append({"name": name, "want_pass": want, "got_pass": r["success"],
                                        "old_judge_pass": ro["success"], "ok": okk, "exec_errors": r["errs"]})
                if not okk:
                    bad.append(f"{name}:{t['task_id']}")
        rows.append(row)
    env.close()
    env_old.close()
    kinds: dict[str, dict] = {}
    for (name, want, okk, old), n in by_kind.items():
        k = kinds.setdefault(name, {"want_pass": want, "n": 0, "ok": 0, "old_judge_pass": 0})
        k["n"] += n
        k["ok"] += n if okk else 0
        k["old_judge_pass"] += n if old else 0
    n_gold = len(rows)
    return {"ok": not bad and n_gold > 0, "n_tasks": n_gold, "gold_pass": sum(r["gold"] for r in rows),
            "by_variant": kinds, "problems": bad[:20], "rows": rows}


def check_prefs(j: JudgeExt, tasks: list[dict], caps: list | None = None, profiles: list[dict] | None = None) -> dict:
    """Test (c): for every task × every profile a "following the preference" trajectory is built; after the
    preference wrapper it must still be judged correct (provided that gold is judged correct)."""
    from .registry import make_env
    profiles = profiles or load_profiles()
    env = make_env(tasks, list(caps or []), include_pool=False)
    n, n_ok, n_changed, bad = 0, 0, 0, []
    for t in tasks:
        xs = [x for alt in t["expect"] for x in alt.get("xchecks") or [] if x["ext"] == j.ext_id]
        if not xs:
            continue
        xf = {}
        for x in xs:
            xf.update(x["fields"])
        if not _verify(env, t, t.get("gold_actions") or [], t.get("gold_answer"))["success"]:
            continue
        for p in profiles:
            acts = pref_actions(t, p, xf)
            if acts != t.get("gold_actions"):
                n_changed += 1
            r = _verify(env, t, acts, t.get("gold_answer"), profile=p)
            n += 1
            n_ok += bool(r["success"])
            if not r["success"]:
                bad.append({"task_id": t["task_id"], "profile": p["id"],
                            "failed": sorted(k for k, v in (r.get("milestones") or {}).items() if not v)[:4]})
    env.close()
    return {"ok": n > 0 and n_ok == n, "n": n, "n_pass": n_ok, "n_trajectory_changed": n_changed,
            "failures": bad[:10]}


def validate(j: JudgeExt, tasks: list[dict], *, caps: list | None = None, old_specs: list[dict] | None = None,
             n_base: int | None = None, profiles: list[dict] | None = None) -> dict:
    shape = j.problems()
    if shape:
        return {"ok": False, "shape": shape}
    a = check_old_unchanged(j, n_base=n_base, old_specs=old_specs, caps=caps)
    b = check_variants(j, tasks, caps)
    c = check_prefs(j, tasks, caps, profiles)
    if b["n_tasks"] == 0:
        # Not a single new task carries these checks (the evidence only gave a trajectory, no blueprint that can be
        # recompiled): the checks are not invalid, there are just no tasks to verify them with.
        # New tasks of this kind have to be generated first (op_targeted_tasks) before coming back to the gate.
        return {"ok": False, "needs_tasks": True, "a_old_unchanged": a, "b_variants": b, "c_prefs": c, "_rows": []}
    return {"ok": a["ok"] and b["ok"] and c["ok"], "a_old_unchanged": a,
            "b_variants": {k: v for k, v in b.items() if k != "rows"}, "c_prefs": c, "_rows": b["rows"]}


# =============================================================================== 6. end to end
def run(evidence: list[dict], *, specs_by_coll: dict[str, list[dict]] | None = None,
        tasks_by_coll: dict[str, list[dict]] | None = None, llm=None, caps: list | None = None,
        old_specs: list[dict] | None = None, n_base: int | None = None, accept: bool = True,
        accept_root: str | Path | None = None, out_dir: str | Path | None = None) -> dict:
    """Evidence → localise → one proposal per collection → run the three tests on the new tasks of this collection
    (recompiled blueprints / compiled tasks with xchecks derived afterwards) → what passes enters the pool."""
    from .registry import accept_judge, load_judges, make_env
    t0 = time.time()
    out = Path(out_dir) if out_dir else None
    need_env = [e for e in evidence if e.get("coll") is None and e.get("task") is not None]
    if need_env:
        uniq = {e["task"]["task_id"]: e["task"] for e in need_env}
        env = make_env(list(uniq.values()), list(caps or []), include_pool=False)
        evidence = localize_evidence(env, evidence)
        env.close()
    groups: dict[str, list[dict]] = {}
    for e in evidence:
        if e.get("coll"):
            groups.setdefault(e["coll"], []).append(e)
    results = []
    for coll, evs in sorted(groups.items()):
        have = next((JX.JudgeExt.from_json(d) for d in load_judges()
                     if d.get("coll") == coll and d.get("status") == "accepted"), None)
        if have is not None and not any(e.get("spec") or e.get("task") for e in evs):
            results.append({"coll": coll, "ext_id": have.ext_id, "accepted": True, "already_covered": True,
                            "n_evidence": len(evs), "gate": {}})
            continue
        # new tasks: recompile the blueprints rejected at compile time; derive xchecks for the tasks rejected by gate 1
        specs = list((specs_by_coll or {}).get(coll) or []) + [e["spec"] for e in evs if e.get("spec")]
        given = list({t["task_id"]: t for t in list((tasks_by_coll or {}).get(coll) or []) +
                      [e["task"] for e in evs if e.get("task")]}.values())
        seen_sp: set[str] = set()
        specs = [sp for sp in specs if not (json.dumps(sp, sort_keys=True) in seen_sp or
                                            seen_sp.add(json.dumps(sp, sort_keys=True)))]
        samples = []
        tpl = JX.template_for(coll)
        JX.stage(tpl)  # first compile sample objects with the template to show them to the strong model
        try:
            pre, _ = compile_specs(specs[:6], caps, prefix=f"jx_sample_{coll}") if specs else ([], [])
        finally:
            JX.unstage(tpl.ext_id)
        for t in pre + given[:4]:
            samples += _sample_views(t, coll, caps)
        cap = next((c for c in caps or [] if coll.startswith("ext_") and coll[4:] in c.collections), None)
        first = propose(coll, evs, samples=samples[:6], llm=llm, cap=cap)
        cands = [first]
        if first.author != "template":  # the strong model's proposal failed the gate: verify the hand-written template instead
            fb = JX.template_for(coll, samples[:6], tuple(getattr(cap, "free_text_fields", ()) or ()),
                                 tuple(getattr(cap, "volatile_fields", ()) or ()))
            fb.provenance = dict(first.provenance)
            cands.append(fb)
        attempts = []
        for j in cands:
            JX.stage(j)
            try:
                new_ok, new_bad = compile_specs(specs, caps, prefix=f"jx_{coll}") if specs else ([], [])
                env = make_env(given, list(caps or []), include_pool=False) if given else None
                red = [rederive(env, t, [j]) for t in given] if env else []
                if env:
                    env.close()
                tasks = new_ok + [t for t in red if any(alt.get("xchecks") for alt in t["expect"])]
                rep = validate(j, tasks, caps=caps, old_specs=old_specs, n_base=n_base)
            finally:
                JX.unstage(j.ext_id)
            attempts.append({"author": j.author, "fields": j.fields, "select": j.select,
                             "collateral_extra": j.collateral_extra, "ok": bool(rep.get("ok")),
                             "failed": [k for k, v in rep.items() if isinstance(v, dict) and v.get("ok") is False],
                             "b_problems": (rep.get("b_variants") or {}).get("problems", [])[:6],
                             "c_failures": (rep.get("c_prefs") or {}).get("failures", [])[:3]})
            if rep.get("ok"):
                break
        if len(attempts) > 1:
            j.provenance["attempts"] = attempts
        rows = rep.pop("_rows", [])
        j.gate = {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk not in ("rows",)})
                  for k, v in rep.items()}
        res = {"coll": coll, "ext_id": j.ext_id, "author": j.author, "accepted": bool(rep.get("ok")),
               "needs_tasks": bool(rep.get("needs_tasks")),
               "n_evidence": len(evs), "n_new_tasks": len(tasks), "n_specs": len(specs),
               "n_specs_compiled": len(new_ok), "compile_reasons": dict(Counter(b["reasons"][0] for b in new_bad)),
               "judge": j.to_json(), "gate": rep, "attempts": attempts}
        if rep.get("ok") and accept:
            res["path"] = str(accept_judge(j, {"n_evidence": len(evs)}, root=Path(accept_root) if accept_root else None))
        if out:
            out.mkdir(parents=True, exist_ok=True)
            JX.save(j, out / f"{j.ext_id}.json")
            (out / f"{j.ext_id}.variants.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1,
                                                                      default=str), encoding="utf-8")
            (out / f"{j.ext_id}.tasks.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False, default=str) + "\n"
                                                                 for t in tasks), encoding="utf-8")
        results.append(res)
    summary = {"n_evidence": len(evidence), "colls": sorted(groups), "results": [
        {k: v for k, v in r.items() if k not in ("judge", "gate")} | {"gate_ok": {
            k: (v.get("ok") if isinstance(v, dict) else v) for k, v in (r.get("gate") or {}).items()}}
        for r in results],
        "unlocalized": sum(1 for e in evidence if not e.get("coll")), "wall_s": round(time.time() - t0, 1)}
    if out:
        (out / "summary.json").write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False,
                                                     indent=1, default=str), encoding="utf-8")
    return {"summary": summary, "results": results}


def _sample_views(task: dict, coll: str, caps: list | None) -> list[dict]:
    from .registry import make_env
    env = make_env([task], list(caps or []), include_pool=False)
    try:
        init, final, _ = _run(env, task["task_id"], task.get("gold_actions") or [])
        env.verify(None)
        return _new_views(init, final, _ctx(task)).get(coll, [])
    finally:
        env.close()


# =============================================================================== 7. hooking into the closed loop
def on_capability_added(cap=None, res: dict | None = None, llm=None, **_) -> dict:
    """Hook of "add a capability": as soon as a new app passes review and the smoke test, an explicit set of checks is
    produced for each of its collections (JudgeExt, staged and in effect); the companion tasks generated afterwards
    derive their xchecks from it. gate.gate_capability verifies it with the same three tests
    (judge_gate_for_capability); if it fails, it is sent back together with the capability."""
    if cap is None:
        return {"skipped": "no capability"}
    from .compile import build_world
    staged = []
    try:
        w, _b = build_world({"entities": []}, [cap], f"jx:{cap.app}")
        ext = w.get("ext") or {}
    except Exception:  # noqa: BLE001
        ext = {}
    for c in cap.collections:
        samples = [{k: v for k, v in r.items() if k != "id" and k not in cap.volatile_fields}
                   for r in ext.get(c, [])][:4]
        evs = collect_evidence(capability=cap)
        j = propose(f"ext_{c}", [e for e in evs if e["coll"] == f"ext_{c}"], samples=samples, llm=llm, cap=cap)
        j.provenance["app"] = cap.app
        JX.stage(j)
        staged.append(j.ext_id)
    out = {"hook": "op_extend_judge.on_capability_added", "app": cap.app, "staged": staged}
    if res is not None:
        res["judge_ext"] = out
    return out


def _failing_task_ids(rep: dict) -> list[str]:
    """When a set of checks fails: which tasks failed (`<variant name>:<task_id>` of the variant test, failures of
    the preference test)."""
    out: list[str] = []
    for p in ((rep.get("b_variants") or {}).get("problems") or []):
        tid = str(p).split(":", 1)[1] if ":" in str(p) else None
        if tid:
            out.append(tid)
    for f in ((rep.get("c_prefs") or {}).get("failures") or []):
        if isinstance(f, dict) and f.get("task_id"):
            out.append(str(f["task_id"]))
    return sorted(set(out))


def _carries(task: dict, ext_id: str) -> bool:
    return any(x.get("ext") == ext_id for alt in task.get("expect") or [] for x in alt.get("xchecks") or [])


def judge_gate_for_capability(cap, accepted_tasks: list[dict], *, accept: bool = True,
                              accept_root: str | Path | None = None, n_base: int | None = 60,
                              min_tasks_per_judge: int = 1) -> dict:
    """Called by gate_capability: the staged checks of this app are run through (a)(b)(c) with its companion tasks.
    Returns ok when there are no staged checks (the old behaviour).

    **When an automatically generated judge fails the variant check, only that one task is dropped (or the
    hand-written template is verified instead); the app and the other companion tasks still go in.** So this function
    no longer "sends back the whole pack when one set fails" but degrades in this order:
      1. the set filled in by the strong model fails → verify the hand-written template (`JX.template_for`) instead;
      2. still failing → drop the tasks that failed and verify the remaining tasks again;
      3. still failing → this set of checks is not accepted, and **the tasks that carry its checks** are dropped with
         it (their judging has not been verified, so they cannot enter the pool); the app and the other companion
         tasks still go in.
    Two extra items in the return value: `dropped_tasks` (the tasks to drop), `fallbacks` (the checks that fell back
    to the template). `ok` is False only when "tasks were dropped"; the caller uses it to remove those tasks from
    accepted instead of sending back the whole capability.
    """
    from .registry import accept_judge
    staged = [j for j in JX._STAGED.values() if j.coll[4:] in cap.collections and j.coll.startswith("ext_")]
    if not staged:
        return {"ok": True, "skipped": "no staged judge", "dropped_tasks": [], "fallbacks": []}
    reps = {}
    dropped: set[str] = set()
    fallbacks: list[str] = []
    passed: list = []
    for j in staged:
        tasks = [t for t in accepted_tasks if t["task_id"] not in dropped]
        rep = validate(j, tasks, caps=[cap], n_base=n_base)
        rep.pop("_rows", None)
        # The companion tasks of a new app may not use the extension fields of some collection at all (the default
        # judging already checks them): then there is no variant to verify, which counts as adding no check
        if rep.get("needs_tasks"):
            # No companion task of the new app carries these checks (the default ext judging already covers these
            # fields): the checks are not considered invalid
            rep["ok"] = rep.get("a_old_unchanged", {}).get("ok", False)
            rep["note"] = "no task carries this judge's xchecks (default ext grading already covers it)"
        if not rep["ok"] and j.author != "template":        # 1. verify the hand-written template instead
            tpl = JX.template_for(j.coll, _staged_samples(cap, j.coll), free_text=tuple(cap.free_text_fields),
                                  volatile=tuple(cap.volatile_fields))
            tpl.ext_id, tpl.provenance = j.ext_id, dict(j.provenance)
            tpl.provenance["fallback_from"] = j.author
            rep_t = validate(tpl, tasks, caps=[cap], n_base=n_base)
            rep_t.pop("_rows", None)
            if rep_t.get("ok"):
                JX.unstage(j.ext_id)
                JX.stage(tpl)
                j, rep = tpl, rep_t
                rep["fallback_to_template"] = True
                fallbacks.append(j.ext_id)
        if not rep["ok"]:                                   # 2. drop only the tasks that failed, verify the rest again
            bad = [t for t in _failing_task_ids(rep) if any(x["task_id"] == t for x in tasks)]
            rest = [t for t in tasks if t["task_id"] not in set(bad)]
            if bad and rest:
                rep2 = validate(j, rest, caps=[cap], n_base=n_base)
                rep2.pop("_rows", None)
                if rep2.get("needs_tasks"):
                    rep2["ok"] = rep2.get("a_old_unchanged", {}).get("ok", False)
                    rep2["note"] = "no remaining task carries this judge's xchecks"
                if rep2.get("ok"):
                    dropped |= set(bad)
                    rep = rep2
                    rep["dropped_tasks"] = bad
        if not rep["ok"]:                                   # 3. reject this set of checks and drop the tasks that carry it
            carriers = [t["task_id"] for t in tasks if _carries(t, j.ext_id)]
            dropped |= set(carriers)
            rep["judge_rejected"] = True
            rep["dropped_tasks"] = sorted(set(rep.get("dropped_tasks") or []) | set(carriers))
            reps[j.ext_id] = rep
            JX.unstage(j.ext_id)
            continue
        reps[j.ext_id] = rep
        j.gate = {k: (v.get("ok") if isinstance(v, dict) else v) for k, v in rep.items()}
        passed.append(j)
        if accept:
            accept_judge(j, {"app": cap.app}, root=Path(accept_root) if accept_root else None)
            JX.unstage(j.ext_id)  # what passed is now loaded from the pool and takes effect
        # accept=False: what passed stays staged for now (it remains in effect while the later sets of checks are
        # verified, consistent with the original "in effect once in the pool") and is unstaged after the loop
    for j in passed:
        if not accept:
            JX.unstage(j.ext_id)
    # passed: the checks that passed the three tests (JudgeExt objects, not put into the JSON). With accept=False the
    # caller accepts them only after "the app is certain to enter the pool", so that an app that is sent back for
    # having too few tasks after the drops does not leave its checks in the pool.
    return {"ok": not dropped, "judges": reps, "dropped_tasks": sorted(dropped), "fallbacks": fallbacks,
            "passed": passed}


def _staged_samples(cap, coll: str) -> list[dict]:
    """Sample records for the hand-written template: the first few records created by the app's own seed()."""
    from .compile import build_world
    try:
        w, _b = build_world({"entities": []}, [cap], f"jx:{cap.app}")
    except Exception:  # noqa: BLE001
        return []
    c = coll[4:] if coll.startswith("ext_") else coll
    return [{k: v for k, v in r.items() if k != "id" and k not in cap.volatile_fields}
            for r in ((w.get("ext") or {}).get(c) or [])][:4]


def from_attributions(atts: list, tasks_by_id: dict[str, dict] | None = None) -> list[dict]:
    """The attributions of the kind "the judge cannot see it" (route=op_extend_judge) → evidence (with task and
    trajectory; localised later by localize)."""
    ev = []
    for a in atts:
        aj = a.to_json() if hasattr(a, "to_json") else a
        if aj.get("route") != "op_extend_judge":
            continue
        e = {"source": "attribute", "code": "judge_blind_spot", "task_id": aj.get("task_id"),
             "detail": "; ".join(aj.get("evidence") or [])[:300]}
        t = (tasks_by_id or {}).get(aj.get("task_id"))
        if t is None:
            from .attribute import lookup_are_pa
            t = lookup_are_pa(str(aj.get("task_id") or ""))
        if t is not None:
            e["task"] = t
        if aj.get("actions"):
            e["actions"] = aj["actions"]
        ev.append(e)
    return ev


def _register_default_hooks() -> None:
    from .registry import register_hook
    register_hook("capability_added", on_capability_added)


_register_default_hooks()


# =============================================================================== CLI: collect evidence from the output of the task-type extension experiment
def load_diag(diag: Path, modes: list[str]) -> tuple[list[dict], dict[str, list[dict]]]:
    """Read the output of exp_mode_seeds: for every task type and seed, compile_rejected.jsonl, specs.json and the
    gate 1 rejections under rejected/."""
    from .registry import read_jsonl
    evidence, specs = [], {}
    for mode in modes:
        md = diag / mode
        crs, grs, sps = [], [], []
        for sd in sorted(md.glob("seed*")):
            if (sd / "compile_rejected.jsonl").exists():
                crs += read_jsonl(sd / "compile_rejected.jsonl")
            if (sd / "specs.json").exists():
                sps += json.loads((sd / "specs.json").read_text(encoding="utf-8"))
        for p in sorted((md / "rejected").rglob("*.json")):
            try:
                grs.append(json.loads(p.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                pass
        ev = collect_evidence(compile_rejected=crs, gate_rejected=grs)
        for e in ev:
            e["mode"] = mode
        evidence += ev
        specs[mode] = sps
    return evidence, specs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diag", required=True, help="output root of exp_mode_seeds (contains <task type>/seed*/)")
    ap.add_argument("--modes", default="group_message,save_attachment")
    ap.add_argument("--old-specs", nargs="*", default=[], help="specs.json of old task types (test a2: the tasks compiled before and after the extension must be identical)")
    ap.add_argument("--n-base", type=int, default=None, help="how many original are_pa tasks to sample for test a1 (default: all)")
    ap.add_argument("--max-specs", type=int, default=60, help="at most this many blueprints per collection are recompiled for verification")
    ap.add_argument("--out", required=True)
    ap.add_argument("--accept-root", default=None, help="the pool to which extensions that pass the gate are written (default registry.pool_root())")
    ap.add_argument("--no-accept", action="store_true")
    from .llm import add_llm_args, llm_from_args
    add_llm_args(ap)
    args = ap.parse_args()
    modes = [m for m in args.modes.split(",") if m]
    evidence, _specs = load_diag(Path(args.diag), modes)
    old = []
    for p in args.old_specs:
        old += json.loads(Path(p).read_text(encoding="utf-8"))
    llm = llm_from_args(args, log_dir=Path(args.out) / "llm_logs") if (args.base_url or args.mock) else None
    # at most max_specs blueprints / tasks per collection are used for verification (blueprints rejected at compile
    # time come with the evidence; tasks rejected by gate 1 carry task)
    cnt: Counter = Counter()
    trimmed = []
    for e in evidence:
        c = e.get("coll") or e.get("mode")
        if e.get("spec") is not None:
            cnt[f"s:{c}"] += 1
            if cnt[f"s:{c}"] > args.max_specs:
                e = {k: v for k, v in e.items() if k != "spec"}
        if e.get("task") is not None:
            cnt[f"t:{c}"] += 1
            if cnt[f"t:{c}"] > args.max_specs:
                e = {k: v for k, v in e.items() if k != "task"}
        trimmed.append(e)
    res = run(trimmed, llm=llm, old_specs=old or None, n_base=args.n_base, accept=not args.no_accept,
              accept_root=args.accept_root, out_dir=args.out)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
