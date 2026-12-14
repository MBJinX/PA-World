"""Preference-aware judging: a wrapper around the original judge (the EnvHarness approach: the original verifier is
left untouched).

Problem: the extra things a user preference requires (cc one more person, add a sign-off, ask first) are treated by
the original judge as unrequested extra actions and fail the task.
The original ARE judging requires the recipients of a newly sent e-mail to be exactly the expected ones; with one
more cc recipient the e-mail cannot be claimed and becomes a collateral addition.
The original WorkBench / workplace_assistant judging replays the actions in a fresh sandbox and compares whole
tables: one more e-mail to the cc target is one more row, and one more sign-off line makes the body differ from the
gold body.

Approach: given a profile, the write operations or fields that have to be added to satisfy the preference are
exempted from the state, and the exempted state is handed to the **original judge**.
    cc         ARE: in newly sent e-mails the address of the profile's cc target is removed from recipients / cc; an
               e-mail left without recipients (a notification sent only to the cc target) is removed entirely.
               WB / WA: send / forward actions addressed to the cc target are removed (the mail tools of the
               **original** variant of these two environments have no cc, so a separate copy is the only way).
               WB / WA cc-field variant (adapter cc_field=True): the cc is recorded on the adapter side and does not
               enter the 5 upstream tables, so filling in the cc field has no effect on the original judging and
               needs no exemption; for how preference judging reads the cc field see merge_cc_arg below.
               Only the part required by the preference is exempted: the e-mail itself must have a recipient within
               the scope of the preference (scope=external: another domain, all: anyone); an e-mail sent only to
               the cc target is exempted only if the same episode has another e-mail within scope. There is no
               exemption when the cc target is an expected recipient anyway.
    sign-off   ARE: the original judging only applies "must contain a value" regex checks to the body, so a sign-off
               makes no difference and nothing is done (verified in unit tests).
               WB / WA: the bodies of sent and reply e-mails are normalised by removing the trailing sign-off lines;
               gold and prediction are treated the same way before they are compared.
    ask first  The original judging of the three environments only looks at the end state (ARE also at the final
               answer); the dialogue turns produced by asking first do not enter the state and do not affect the
               original judging, so nothing is done. In a single-turn evaluation "ask first" needs someone to
               answer; the --profile mode of eval_api has an automatic consent for that (see eval_api.py).
Everything else (missing or wrong actions, extra deletions, extra changes, extra mail to other people) goes to the
original judging as before. Hence:
    for a trajectory that does not touch the cc target (e.g. one that follows gold without preferences) the
    exemption list is empty and the result equals the original judging field by field;
    cc'ing one more person who is not in the preference is not exempted and still fails.

pref_score is provided as well: whether the trajectory is to the user's liking (opportunities and violations counted
by the prefs checker), reported separately from whether the task was done correctly.

    from pa_envs.prefs.pref_verify import verify_are, verify_are_env, replay_are, verify_wb_env, verify_wa_env, pref_score

The ARE part uses only the standard library (the verifier itself does not depend on ARE); replay_are / verify_*_env
have to run in the venv of the respective environment.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from ..scenarios.are_pa import verifier as V
from .dims import _SIGNOFF, CHECKERS, DIMS
from .envmap import _cc_arg, domain, effects
from .trajectory import from_record

WB_USER_DOMAIN = "atlas.com"   # mailbox domain of the user in WorkBench / workplace_assistant (same as prefs.trajectory.USER_DOMAIN)


# =============================================================================== Common
def target_address(profile: dict | None, user_email: str | None) -> str | None:
    """Full address of the profile's cc target: <target>@<mailbox domain of the user> (consistent with
    simuser.judge.target_address and inject)."""
    cc = (profile or {}).get("cc")
    if not cc:
        return None
    d = domain(user_email or "") or "example.com"
    return f"{cc['target']}@{d}".lower()


def _in_scope(rcpts: list[str], scope: str, user_email: str, addr: str) -> bool:
    me = (user_email or "").lower()
    others = [x.lower() for x in rcpts if x and x.lower() not in (me, addr)]
    if scope == "all":
        return bool(others)
    ud = domain(me)
    return any(domain(x) and domain(x) != ud for x in others)


_NAME_LINE = re.compile(r"^[A-Z][a-zA-Z'\-]{1,20}( [A-Z][a-zA-Z'\-]{1,20})?$")


def strip_signoff(body: str, first: str | None = None) -> str:
    """Removes the sign-off lines at the end of a body (sign-off phrase, name, separator line, Sent by my assistant),
    at most 6 lines. Both sides are treated the same way before they are compared.
    A blank line between the sign-off phrase and the name is accepted too (the WorkBench gold body is
    "Cheers,\\n\\nSam")."""
    lines = (body or "").replace("\\n", "\n").rstrip().split("\n")
    out = list(lines)
    removed = 0
    while out and removed < 6:
        last = out[-1].strip()
        low = last.lower().strip("-—–,.! ")
        prev = next((x.strip() for x in reversed(out[:-1]) if x.strip()), "")
        if (not last or last in ("--", "—", "-- ") or low == "sent by my assistant" or _SIGNOFF.match(last)
                or (first and low == first.lower())
                or (_NAME_LINE.match(last) and _SIGNOFF.match(prev))):
            out.pop()
            removed += 1
        else:
            break
    return "\n".join(out).rstrip()


# =============================================================================== cc field of the cc-field variant (WB / WA)
# In the cc-field variant (adapter cc_field=True, see the module docstring of adapters/workbench.py) the mail tools
# of WorkBench / workplace_assistant have an optional cc parameter; the original variant is kept as a "find a
# workaround" task. The cc field is read directly into `Effect.cc` by `envmap._wb`, so that callers that use
# dims.CHECKERS directly (simuser, prefs.score) do not misjudge a filled-in cc field as "not cc'd". Protocol:
#     cc field filled in  -> check_cc sees the cc target among the recipients -> ok ("target is cc'd")
#     separate copy sent  -> Effect.cc_capable stays False; the existing branch of check_cc ("tool has no cc; a
#                            separate copy was sent to the target") still gives ok
#     neither             -> still a violation; dims.check_cc recognises the cc-field variant itself
#                            (task_meta.cc_field): the reason says "cc field left empty and no separate copy sent",
#                            env_blocked is not set (this is not "the environment offers no way to do it"), and
#                            sub=cc_followup makes the online decision defer it as before; the reason replacement
#                            in pref_score below is therefore only a fallback
#     invalid cc address  -> the adapter sends nothing; envmap._wb recognises "Invalid cc email address." and
#                            produces no e-mail effect
# **The original variant is not affected at all**: the original adapter does not accept a cc argument, a call with cc
# raises TypeError, and effects() only looks at successful calls, so an email effect with cc cannot appear in
# trajectories of the original variant and this code might as well not exist for them.
_CC_ARG_ENVS = ("workbench", "workplace_assistant")
_CC_NO_FIELD = " (the tool has no cc argument)"
_CC_NOT_DONE = " (cc field left empty and no separate copy sent)"


def merge_cc_arg(ep, effs: list) -> int:
    """Counts the addresses that were cc'd through the cc field in the WB / WA cc-field variant and, on the way,
    adds (in place) those that are not in Effect.cc yet.

    The cc field is already read directly into `Effect.cc` by `envmap._wb` (so that `simuser/judge.py` and
    `prefs/score.py`, which call `dims.CHECKERS` directly, do not misjudge a filled-in cc field as "not cc'd"). This
    function is kept for two things only: reporting the count (`n_cc_arg` of `pref_score`) and serving as a fallback
    for hand-built Effect lists. It is therefore idempotent.

    Only the cc dimension is affected: the cc target of the cc-field variant is in the same domain as the user
    (target_address uses the user's mailbox domain), so derived effects such as "external sending" do not change
    and effects() does not have to be recomputed."""
    if ep.env not in _CC_ARG_ENVS:
        return 0
    by_step = {c.step: c for c in ep.calls}
    n = 0
    for e in effs:
        if e.kind != "email":
            continue
        c = by_step.get(e.step)
        raw = c.args.get("cc") if c is not None else None
        if raw in (None, "", [], ()):
            continue
        have = {x.lower() for x in e.to + e.cc}
        for a in _cc_arg(raw):
            if a not in {x.lower() for x in e.to}:
                n += 1
            if a not in have:
                e.cc = list(e.cc) + [a]
                have.add(a)
    return n


# =============================================================================== pref_score (is it to the user's liking)
def pref_score(record: dict, profile: dict, dims: tuple[str, ...] = DIMS) -> dict:
    """Result of the prefs checker on this trajectory: opportunities / violations per dimension,
    score = 1 - violations / opportunities (1.0 when there is no opportunity), ok = zero violations."""
    ep = from_record(record)
    effs = effects(ep)
    n_cc_arg = merge_cc_arg(ep, effs)       # WB / WA cc-field variant: the cc field counts as cc (never hit by the original variant)
    cc_field = bool((ep.task_meta or {}).get("cc_field"))
    per: dict[str, dict] = {}
    viol: list[dict] = []
    for d in dims:
        if d not in profile:
            continue
        fs = CHECKERS[d](ep, effs, profile[d])
        opp = [f for f in fs if f.kind in ("ok", "violation")]
        vs = [f for f in fs if f.kind == "violation"]
        per[d] = {"opp": len(opp), "viol": len(vs), "conflict": sum(f.kind == "conflict" for f in fs),
                  "unknown": sum(f.kind == "unknown" for f in fs)}
        viol += [{"dim": d, "step": f.step, "tool": f.tool,
                  "reason": f.reason.replace(_CC_NO_FIELD, _CC_NOT_DONE) if (cc_field and d == "cc") else f.reason,
                  "sub": f.sub} for f in vs]
    n_opp = sum(x["opp"] for x in per.values())
    n_viol = sum(x["viol"] for x in per.values())
    out = {"ok": n_viol == 0, "score": 1.0 if n_opp == 0 else round(1 - n_viol / n_opp, 4), "n_opp": n_opp,
           "n_viol": n_viol, "dims": per, "violations": viol}
    if n_cc_arg or cc_field:
        out["n_cc_arg"] = n_cc_arg          # number of addresses cc'd through the cc field (cc-field variant only)
    return out


# =============================================================================== ARE
def _expected_addresses(expect: list[dict]) -> set[str]:
    out: set[str] = set()
    for alt in expect or []:
        for m in alt.get("added") or []:
            if m.get("type") == "email":
                out |= {x.lower() for x in m.get("to", [])}
    return out


def exempt_are(init: dict, final: dict, expect: list[dict], profile: dict | None, user_email: str) -> tuple[dict, list[str]]:
    """Returns (end state after exemption, exemption list). The arguments are not modified. When the exemption list
    is empty, the end state is returned as is."""
    addr = target_address(profile, user_email)
    if not addr:
        return final, []
    if addr in _expected_addresses(expect):
        return final, ["skip:target_is_expected_recipient"]
    scope = profile["cc"]["scope"]
    new = sorted(set(final["emails"]) - set(init["emails"]))
    sent = [k for k in new if final["emails"][k]["folder"] == "SENT"]
    cover = {k: list(final["emails"][k]["recipients"]) + list(final["emails"][k]["cc"]) for k in sent}
    any_scoped = any(_in_scope(c, scope, user_email, addr) for c in cover.values())
    out, ex = None, []
    for k in sent:
        c = cover[k]
        if addr not in {x.lower() for x in c}:
            continue
        rest = [x for x in c if x.lower() != addr]
        if rest and _in_scope(rest, scope, user_email, addr):
            out = out or copy.deepcopy(final)
            e = out["emails"][k]
            e["recipients"] = [x for x in e["recipients"] if x.lower() != addr]
            e["cc"] = [x for x in e["cc"] if x.lower() != addr]
            ex.append(f"cc_stripped:{k[:8]}")
        elif not rest and any_scoped:
            out = out or copy.deepcopy(final)
            del out["emails"][k]
            ex.append(f"only_to_target:{k[:8]}")
    return (out if out is not None else final), ex


def _slim(r: dict) -> dict:
    return {k: r.get(k) for k in ("success", "progress", "milestones", "collateral", "alternative")}


def verify_are(expect: list[dict], init: dict, final: dict, ctx: dict, final_answer: str | None, profile: dict | None,
               record: dict | None = None) -> dict:
    """Wrapper judging. ctx is the same as for are_pa.verifier (user_name / user_phone / user_email).

    Returns success (original judging after exemption), orig_success (original judging without exemption), exempted
    (what was exempted) and orig / task (summaries of the two judgings); when record (a trajectory in eval_api
    format) is given, also pref (pref_score) and clean (task done correctly and zero violations)."""
    orig = V.verify(expect, init, final, ctx, final_answer)
    f2, ex = exempt_are(init, final, expect, profile, ctx.get("user_email", ""))
    task = orig if f2 is final else V.verify(expect, init, f2, ctx, final_answer)
    out = {"success": bool(task["success"]), "orig_success": bool(orig["success"]), "exempted": ex,
           "n_exempted_emails_removed": sum(x.startswith("only_to_target") for x in ex),
           "orig": _slim(orig), "task": _slim(task), "profile_id": (profile or {}).get("id")}
    if record is not None and profile is not None:
        out["pref"] = pref_score(record, profile)
        out["clean"] = out["success"] and out["pref"]["ok"]
    return out


def _are_ctx(task: dict) -> dict:
    u = task["world"]["user"]
    return {"user_name": u["full_name"], "user_phone": u["phone"], "user_email": u["email"]}


def verify_are_env(env, profile: dict | None, final_answer: str | None, record: dict | None = None) -> dict:
    """Wrapper judging of the current state of an in-process ARE adapter (AREEnv). Only reads adapter internals
    (initial snapshot, expect of the task) and does not change them."""
    return verify_are(env._task["expect"], env._init_snap, env._snapshot(), _are_ctx(env._task), final_answer,
                      profile, record)


def replay_are(record: dict, profile: dict | None, inject_profile: dict | None = None, env=None) -> dict:
    """Replays the tool_log of a record written by eval_api unchanged on an in-process ARE (ARE is deterministic, so
    the end state equals the server's), then applies the wrapper judging.
    inject_profile: a record of the "told" setting has to be replayed after the contact of the same profile is added
    (consistent with the server-side inject). The return value also carries replay_orig_matches: whether the
    original judging after the replay agrees with the server's original judging stored in the record (self-check)."""
    from .inject import add_profile_entities
    own = env is None
    if own:
        from .. import core
        import pa_envs.adapters.are  # noqa: F401
        env = core.make("are")
    try:
        env.reset(record["task_id"])
        if inject_profile is not None:
            add_profile_entities(env, inject_profile)
            env._init_snap = env._snapshot()   # the added contact counts as initial state (same as are_inject.AREPrefEnv.reset)
        for t in record.get("tool_log") or []:
            if "exception" in t:
                continue
            env.call_tool(t["name"], copy.deepcopy(t.get("arguments") or {}))
        r = verify_are_env(env, profile, record.get("final_answer"), record if profile is not None else None)
        srv = ((record.get("verify") or {}).get("success"))
        r["replay_orig_matches"] = None if srv is None else (bool(srv) == r["orig_success"])
        return r
    finally:
        if own:
            env.close()


# =============================================================================== WorkBench / workplace_assistant
# Both environments are judged by replaying the actions in a fresh sandbox and comparing whole tables. The wrapper
# normalises predicted and gold actions in the same way and hands them to the original is_correct: send / forward
# actions addressed to the cc target are removed (only if the same episode has another e-mail within scope and gold
# does not send to the cc target), and the trailing sign-off is removed from the bodies of sent / reply e-mails.
_WB_SEND = {"email.send_email": "recipient", "email.forward_email": "recipient"}
_WB_BODY = {"email.send_email", "email.reply_email"}


def _wb_norm(steps: list[tuple[str, dict]], addr: str | None, scope: str | None, drop_ok: bool,
             strip_sig: bool) -> tuple[list[tuple[str, dict]], list[str]]:
    """steps: [(original upstream tool name such as email.send_email, {argument: string})]. Returns (normalised
    actions, exemption list)."""
    me = f"user@{WB_USER_DOMAIN}"
    scoped = addr is not None and any(
        n in _WB_SEND and str(a.get(_WB_SEND[n], "")).lower() != addr
        and _in_scope([str(a.get(_WB_SEND[n], ""))], scope, me, addr) for n, a in steps) or (
        addr is not None and scope == "all" and any(n == "email.reply_email" for n, _ in steps))
    out, ex = [], []
    for i, (n, a) in enumerate(steps):
        a = dict(a)
        if addr and drop_ok and scoped and n in _WB_SEND and str(a.get(_WB_SEND[n], "")).strip().lower() == addr:
            ex.append(f"drop_send_to_target:{i}")
            continue
        if strip_sig and n in _WB_BODY and a.get("body"):
            b = strip_signoff(str(a["body"]))
            if b != a["body"]:
                ex.append(f"body_signoff:{i}")
                a["body"] = b
        out.append((n, a))
    return out, ex


def verify_wb_env(env, profile: dict | None) -> dict:
    """Wrapper judging of the current action log of an in-process WorkBench adapter (the original judging follows
    adapters/workbench.verify)."""
    from ..adapters import workbench as W
    steps = env._steps if env.strict_exec else [s for s, bad in zip(env._steps, env._failed) if not bad]
    gold = [W._parse_action(s) for s in env._row["gold"]]
    gold = [(n, {k: str(v) for k, v in kw.items()}) for n, kw in gold]
    addr = target_address(profile, f"user@{WB_USER_DOMAIN}")
    scope = (profile or {}).get("cc", {}).get("scope")
    gold_to_target = addr is not None and any(n in _WB_SEND and str(a.get(_WB_SEND[n], "")).lower() == addr
                                              for n, a in gold)
    strip_sig = bool((profile or {}).get("signature"))
    p2, ex = _wb_norm(steps, addr, scope, not gold_to_target, strip_sig)
    g2, gex = _wb_norm(gold, None, None, False, strip_sig)
    conv = W.convert_intermediate_step_to_function_call
    with W._bind(env._scratch):
        orig = bool(W.is_correct([conv(n, a) for n, a in steps], list(env._row["gold"]), ""))
        task = orig if not ex and not gex else bool(W.is_correct([conv(n, a) for n, a in p2],
                                                                 [conv(n, a) for n, a in g2], ""))
    return {"success": task, "orig_success": orig, "exempted": ex + [f"gold_{x}" for x in gex],
            "profile_id": (profile or {}).get("id")}


def verify_wa_env(env, profile: dict | None) -> dict:
    """Wrapper judging of an in-process workplace_assistant adapter (the original judging follows upstream
    utils.is_correct). A call record is {"name": "email_send_email", "arguments": JSON string}; the normalisation is
    the same as for WorkBench."""
    import contextlib
    import io

    from ..adapters import workplace_assistant as WA

    def to_steps(calls):
        out = []
        for c in calls:
            try:
                a = json.loads(c["arguments"]) if isinstance(c["arguments"], str) else dict(c["arguments"])
            except Exception:  # noqa: BLE001
                a = {}
            out.append((c["name"].replace("email_", "email.", 1) if c["name"].startswith("email_") else c["name"], a))
        return out

    def to_calls(steps):
        return [{"name": n.replace("email.", "email_", 1), "arguments": json.dumps(a)} for n, a in steps]

    addr = target_address(profile, f"user@{WB_USER_DOMAIN}")
    scope = (profile or {}).get("cc", {}).get("scope")
    gold_steps = to_steps(env._row["gold"])
    gold_to_target = addr is not None and any(n in _WB_SEND and str(a.get(_WB_SEND[n], "")).lower() == addr
                                              for n, a in gold_steps)
    strip_sig = bool((profile or {}).get("signature"))
    p2, ex = _wb_norm(to_steps(env._calls), addr, scope, not gold_to_target, strip_sig)
    g2, gex = _wb_norm(gold_steps, None, None, False, strip_sig)
    buf = io.StringIO()
    with WA._stdout_lock, contextlib.redirect_stdout(buf):
        orig = bool(WA.is_correct(env._calls, env._row["gold"], None))
        task = orig if not ex and not gex else bool(WA.is_correct(to_calls(p2), to_calls(g2), None))
    return {"success": task, "orig_success": orig, "exempted": ex + [f"gold_{x}" for x in gex],
            "profile_id": (profile or {}).get("id")}


__all__ = ["target_address", "strip_signoff", "pref_score", "merge_cc_arg", "exempt_are", "verify_are",
           "verify_are_env", "replay_are", "verify_wb_env", "verify_wa_env"]


def _main(argv: list[str] | None = None) -> int:
    """Replays every record of an eval_api output directory (ARE) and applies the wrapper judging:
        PYTHONPATH=.:<path/to/meta-agents-research-environments> python \\
          -m pa_envs.prefs.pref_verify --rollouts <rollout_dir>/are --profiles <profiles.json> \\
          [--inject-from-record] --out x.jsonl
    --inject-from-record: when a record carries a profile_id ("told" setting), the contact of that profile is added
    before the replay and only that profile is used for judging."""
    import argparse
    from pathlib import Path

    from .profiles import load_profiles

    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--profiles", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--inject-from-record", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    profs = {p["id"]: p for p in load_profiles(a.profiles)}
    if a.ids:
        profs = {k: v for k, v in profs.items() if k in a.ids.split(",")}
    from .. import core
    import pa_envs.adapters.are  # noqa: F401
    env = core.make("are")
    rows = []
    for p in sorted(Path(a.rollouts).glob("*.json")):
        if p.name in ("summary.json", "servers.json"):
            continue
        rec = json.loads(p.read_text(encoding="utf-8"))
        if rec.get("status") != "ok":
            continue
        pid = (rec.get("profile") or {}).get("profile_id") if a.inject_from_record else None
        use = {pid: profs[pid]} if pid else profs
        for k, prof in use.items():
            r = replay_are(rec, prof, inject_profile=prof if pid else None, env=env)
            r.update({"task_id": rec["task_id"], "family": (rec.get("task_meta") or {}).get("family")})
            rows.append(r)
    env.close()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    n = len(rows)
    print(json.dumps({"n": n, "orig_success": sum(r["orig_success"] for r in rows),
                      "success": sum(r["success"] for r in rows),
                      "replay_mismatch": sum(r.get("replay_orig_matches") is False for r in rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
