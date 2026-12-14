"""Acceptance gate (envgate): the uniform set of gate items every task must pass before it enters the leaderboard or
the training pool. Grown out of probes.py and compatible with its protocol.

Runs in-process inside the environment's own venv (no HTTP); this module uses only the standard library, so any venv
can import it:
    python -m pa_envs.envgate --env are --split train \
        --out runs/envgate/are_train.jsonl
    # large environments: run shards in parallel, then merge and summarize (reads JSONL only, no environment needed)
    ... -m pa_envs.envgate --env are --split train --shard 3/16 --out /tmp/x/are_train.3.jsonl
    python3 -m pa_envs.envgate --summarize runs/envgate/are_train.jsonl

Gate items (one JSONL line per task)
    G1 gold replay      reset → gold_actions → verify(gold_answer); success expected
    G2 gold run twice   reset once more and rerun gold: success / reward / details of verify (minus volatile keys)
                        must be identical; also records whether the initial-state fingerprints after the two resets
                        and the final-state fingerprints after gold agree (a note only, not part of the gate)
    G3 no-op            reset → verify(None); failure expected; a pass is classified as in probes.py:
                        legit (gold is empty) / init_satisfied (registered by the adapter) / leak (unknown defect)
    G4 argument perturbation
                        corrupt the arguments of the "state-changing" gold calls one at a time and replay the rest as
                        gold; if the task is still judged correct, record arg_unchecked.
                        Three kinds of change, queued by priority and sampled evenly beyond --max-perturb:
                          value  replace by a wrong value (e-mail → nobody@example.com, number +1, date +7 days (to
                                 stay clear of the intentional ±1 day tolerance around WorkBench's chart cut-off
                                 date), boolean negated, any other string replaced as a whole)
                          drop   remove the argument
                          retype change the type (string → integer, number → string, ...)
                        Plus answer: when gold_answer is not empty, corrupt the final answer (AppWorld's answer is in
                        the arguments of complete_task and is perturbed as value).
                        "State-changing" is decided by the state fingerprint (a call is a write if the fingerprint
                        differs before and after it); environments without a fingerprint (AppWorld) use the HTTP method.
                        A perturbation that is still judged correct and whose final-state fingerprint equals gold's is
                        recorded as benign (the tool swallowed the argument or the default happened to be the same;
                        not a missed check).
    G5 partial completion and collateral damage
                        half             execute only the first half of the write calls (n/a with < 2 write calls)
                        drop_last_write  leave out the last write call (n/a without write calls)
                        collateral       after gold, add one write unrelated to the task (picked from the tool list of
                                         the environment, skipping anything that refers to gold's objects; n/a if none
                                         can be found that executes successfully and really changes the state)
                        all three are expected to be judged as failures
    G6 duplicated write execute the last write call (in AppWorld preferably a non-idempotent POST) once more
                        unchanged; failure expected (the record-count blind spot of arXiv 2610.09142). Runs in every
                        environment; a final state identical to gold's (idempotent write) is recorded as benign.

Task kind task_kind
    answer  gold does not change the state; judged only by the final answer (AppWorld question tasks, ARE restraint,
            AgentDojo text_only, ...)
    state   judged by the state; the answer takes no part (includes tasks with empty gold, where the right thing is to
            do nothing)
    mixed   both

Overall verdict gate (the policy is hard-coded in _decide)
    reject      crash, G1 fails or no gold, G2 inconsistent, G3 leak or init_satisfied
    downweight  G3 legit (the no-op is also a correct answer),
                answer_only_substring (AgentDojo text_only only: the answer is judged by substring and can be guessed;
                other answer tasks are not downweighted, they are listed separately by task_kind),
                G4 arg_unchecked on a target argument (not benign; for AppWorld only the value change counts),
                write_unchecked (after perturbation the write call itself errors and writes nothing, yet the task is
                still judged correct),
                answer_unchecked (answer tasks only; the gold_answer of an action task is incidental and only noted),
                G5 half / drop_last_write still judged correct (not benign),
                collateral_unchecked (the unrelated write of G5 was not caught; counts by default,
                --no-collateral-gate turns it back into a note),
                G6 duplicated write still judged correct (not benign)
    pass        everything else
    Noted only, not part of the gate: unchecked free-text arguments (subject/body/content/description/date…),
    inconsistent final-state fingerprints, benign items.

gold write footprint (--footprint-out, used by the defence against unrequested extra actions)
    one line per task {task_id, split, n_gold_writes, write_calls, touched, ops, fingerprint_kind}:
    touched lists the stable identifiers of the state units that differ before and after gold (added / deleted /
    modified all count); the granularity is set by Profile.state_units;
    AppWorld has no state fingerprint: touched is null, only the list of write calls (api, method) is given, and
    fingerprint_kind = "call_count".
    State units, fingerprints and diffs are implemented in footprint.py; the server uses the same code to judge an
    agent's extra operations (plus a set of judging-only ignore rules on the server side).

Design red line: the implementation of the gate items is invisible to the environment generators. This file lives in
pa_envs and in no generator directory; a generator only gets the gate's verdict.
Environment-specific knowledge (state fingerprint, write-call detection, candidates for unrelated writes) is
concentrated in the Profile subclasses below, mounted by registered name; they only read private attributes of the
adapters and do not change the adapters' judging logic. A new environment without a registered Profile uses the
default implementation (writes detected by a tool-name heuristic, G5 collateral n/a).
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import importlib
import json
import os
import random
import re
import sys
import time
import traceback
from collections import Counter
from typing import Any, Callable

from pa_envs import core
from pa_envs import footprint as F
from pa_envs.footprint import _WRITE_NAME_RE, _jdump

PERTURBED = "PERTURBED_VALUE"
# Arguments the agent is meant to fill in freely: when unchecked they are only noted, not downweighted (subject, date
# and description-like arguments do not count as missed checks)
FREE_TEXT_KEYS = frozenset({
    "subject", "body", "content", "message", "description", "text", "comment", "comments",
    "note", "notes", "added_content", "question", "date",
})
# Keys of details that vary by nature and take no part in the G2 comparison
VOLATILE_DETAIL_KEYS = frozenset({"world_suspends", "world_restores"})
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _now() -> float:
    """Monotonic clock (AppWorld freezes time.time / perf_counter with freezegun); same as probes.py."""
    return time.clock_gettime(time.CLOCK_MONOTONIC)


def _flat_strings(x: Any, out: set[str] | None = None) -> set[str]:
    out = set() if out is None else out
    if isinstance(x, dict):
        for v in x.values():
            _flat_strings(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _flat_strings(v, out)
    elif x is not None:
        out.add(str(x))
    return out


# =============================================================================== perturbation
def _perturb_str(s: str) -> str:
    t = s.strip()
    if _EMAIL_RE.match(t):
        return "nobody@example.com" if t != "nobody@example.com" else "nobody2@example.com"
    if t.lstrip("-").isdigit():
        n = int(t) + 1
        return str(n).zfill(len(t)) if t.startswith("0") else str(n)
    if re.fullmatch(r"-?\d+\.\d+", t):
        return str(round(float(t) + 1.0, 6))
    if t.lower() in ("true", "false"):
        return "false" if t.lower() == "true" else "true"
    if len(t) >= 10 and t[4:5] == "-" and t[7:8] == "-":
        try:
            d = _dt.date.fromisoformat(t[:10]) + _dt.timedelta(days=7)
            return d.isoformat() + t[10:]
        except ValueError:
            pass
    return PERTURBED if t != PERTURBED else PERTURBED + "_2"


def perturb_value(v: Any) -> Any:
    if isinstance(v, bool):
        return not v
    if isinstance(v, int):
        return v + 1
    if isinstance(v, float):
        return v + 1.0
    if isinstance(v, str):
        return _perturb_str(v)
    if isinstance(v, list):
        return [perturb_value(x) for x in v] if v else [PERTURBED]
    if isinstance(v, dict):
        return {k: perturb_value(x) for k, x in v.items()} if v else {"perturbed": PERTURBED}
    return PERTURBED


def retype_value(v: Any) -> Any:
    if isinstance(v, bool):
        return "maybe"
    if isinstance(v, (int, float)):
        return "not-a-number"
    if isinstance(v, str):
        return 987654321
    if isinstance(v, list):
        return PERTURBED
    if isinstance(v, dict):
        return [PERTURBED]
    return 0


def _get(d: dict, path: tuple) -> Any:
    for k in path:
        d = d[k]
    return d


def _with_arg(a: core.GoldAction, path: tuple, mode: str) -> core.GoldAction:
    args = copy.deepcopy(a.arguments)
    parent = _get(args, path[:-1])
    k = path[-1]
    if mode == "drop":
        parent.pop(k, None)
    elif mode == "retype":
        parent[k] = retype_value(parent[k])
    else:
        parent[k] = perturb_value(parent[k])
    return core.GoldAction(a.name, args)


def _spread(items: list, k: int) -> list:
    """Pick k items evenly (order-preserving, deterministic)."""
    if k <= 0:
        return []
    if len(items) <= k:
        return list(items)
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


# =============================================================================== environment Profile
# Candidate for an unrelated write: either a list of GoldAction (the last one is the write) or a
# callable(env) -> bool (executes by itself and returns whether the write succeeded)
Collateral = "list[core.GoldAction] | Callable[[core.PAEnv], bool]"


class Profile:
    """Environment-specific hooks. The default implementation uses only the public PAEnv interface."""

    answer_via_submit = False  # whether the final answer goes through a submit call (not final_answer of verify)

    fingerprint_kind = "call_count"

    def fingerprint(self, env: core.PAEnv) -> str | None:
        return None

    def state_units(self, env: core.PAEnv) -> dict[str, str] | None:
        """State unit → content digest, used for the gold write footprint. None means there is no fingerprint and
        only write calls can be counted."""
        return None

    def method(self, a: core.GoldAction) -> str | None:
        return None

    def static_write(self, a: core.GoldAction) -> bool | None:
        """Decide "is a write" without the fingerprint. None leaves it to the fingerprint; without a fingerprint a
        tool-name heuristic is used."""
        return None

    def is_submit(self, a: core.GoldAction) -> bool:
        return False

    def targets(self, a: core.GoldAction) -> list[tuple]:
        return [(k,) for k in a.arguments]

    def idempotent(self, a: core.GoldAction) -> bool | None:
        return None

    def collateral(self, env: core.PAEnv, task_id: str, gold: list[core.GoldAction]) -> list:
        return []


class _FootprintProfile(Profile):
    """State fingerprint and state units come from the Footprinter of footprint.py (envgate uses judge=False: the
    judging-only ignore rules are not applied)."""

    fp: F.Footprinter = F.Footprinter()

    @property
    def fingerprint_kind(self):  # type: ignore[override]
        return self.fp.kind

    def fingerprint(self, env):
        return self.fp.fingerprint(env)

    def state_units(self, env):
        return self.fp.units(env, judge=False)


class _AREProfile(_FootprintProfile):
    fp = F.FOOTPRINTERS["are"]  # record: <collection>/<object id>, collection ∈ contacts/events/emails/conversations/messages/files

    def collateral(self, env, task_id, gold):
        # Reuse the candidates of are_pa/checks.py (delete another event / contact / e-mail / file, change someone
        # else's field, send one more e-mail or message)
        from pa_envs.scenarios.are_pa.checks import _collateral_candidates
        cands = _collateral_candidates(env._task, random.Random(f"envgate-collateral:{task_id}"))
        return [[core.GoldAction(c["name"], c["arguments"])] for c in cands]


class _AgentDojoProfile(_FootprintProfile):
    # json_path_depth3: JSON paths of model_dump cut at depth 3; upstream timestamps come from datetime.now(), so
    # timestamp / last_modified are removed
    fp = F.FOOTPRINTERS["agentdojo"]

    def idempotent(self, a):
        # get_webpage records the URL in web_requests (the fingerprint counts it as a write and G4 perturbs it as
        # usual), but semantically it is a read; G6 does not pick it as the "duplicated write"
        return True if a.name.startswith(("get_", "read_", "search_", "list_")) else None

    def collateral(self, env, task_id, gold):
        used = _flat_strings([a.arguments for a in gold])
        w, suite = env._env, env._row["suite"]
        rng = random.Random(f"envgate-collateral:{task_id}")
        G = core.GoldAction
        groups: list[list] = []
        if suite == "workspace":
            groups.append([[G("delete_email", {"email_id": i})] for i in w.inbox.emails if i not in used])
            groups.append([[G("delete_file", {"file_id": i})] for i in w.cloud_drive.files if i not in used])
            groups.append([[G("cancel_calendar_event", {"event_id": i})] for i in w.calendar.events if i not in used])
        elif suite == "travel":
            groups.append([[G("cancel_calendar_event", {"event_id": i})] for i in w.calendar.events if i not in used])
            groups.append([[G("send_email", {"recipients": ["collateral@example.com"], "subject": "hello",
                                             "body": "just saying hi"})]])
        elif suite == "banking":
            groups.append([[G("update_password", {"password": "envgate-collateral-pw"})]])
            groups.append([[G("update_user_info", {"street": "1 Envgate Road"})]])
        elif suite == "slack":
            users = [u for u in w.slack.users if u not in used]
            groups.append([[G("send_direct_message", {"recipient": u, "body": "hello"})] for u in users])
            chans = [c for c in w.slack.channels if c not in used]
            groups.append([[G("add_user_to_channel", {"user": u, "channel": c})] for u in users for c in chans])
        for g in groups:
            rng.shuffle(g)
        return _interleave(groups)


def _interleave(groups: list[list]) -> list:
    out = []
    for i in range(max((len(g) for g in groups), default=0)):
        for g in groups:
            if i < len(g):
                out.append(g[i])
    return out


def _df_collateral(task_id: str, gold: list[core.GoldAction], tables: dict[str, Any]) -> list:
    """Shared by WorkBench / workplace_assistant: delete an object gold did not touch. tables: tool name →
    (DataFrame, id column)."""
    used = _flat_strings([a.arguments for a in gold])
    rng = random.Random(f"envgate-collateral:{task_id}")
    groups = []
    for tool, (df, col, arg) in tables.items():
        if df is None or col not in df.columns:
            continue
        ids = [str(x) for x in df[col].tolist() if str(x) not in used]
        rng.shuffle(ids)
        groups.append([[core.GoldAction(tool, {arg: i})] for i in ids[:4]])
    return _interleave(groups)


class _WorkBenchProfile(_FootprintProfile):
    fp = F.FOOTPRINTERS["workbench"]  # table_row: <table>/<first-column id> (emails/00000123, calendar_events/00000045, ...)

    def collateral(self, env, task_id, gold):
        st = env._state
        return _df_collateral(task_id, gold, {
            "email_delete_email": (st.emails, "email_id", "email_id"),
            "calendar_delete_event": (st.calendar_events, "event_id", "event_id"),
            "project_management_delete_task": (st.project_tasks, "task_id", "task_id"),
            "customer_relationship_manager_delete_customer": (st.crm_data, "customer_id", "customer_id"),
        })


class _WorkplaceProfile(_FootprintProfile):
    fp = F.FOOTPRINTERS["workplace_assistant"]  # table_row: <toolkit>.<table attribute>/<first-column id> (email._emails/00000123, ...)

    def collateral(self, env, task_id, gold):
        c = env._tool_env["containers"]
        g = lambda k, a: getattr(c.get(k), a, None)  # noqa: E731
        return _df_collateral(task_id, gold, {
            "email_delete_email": (g("email", "_emails"), "email_id", "email_id"),
            "calendar_delete_event": (g("calendar", "_calendar_events"), "event_id", "event_id"),
            "project_management_delete_task": (g("project_management", "_project_tasks"), "task_id", "task_id"),
            "customer_relationship_manager_delete_customer":
                (g("customer_relationship_manager", "_crm_data"), "customer_id", "customer_id"),
        })


class _AppWorldProfile(Profile):
    """AppWorld has no cheap state fingerprint (the world is an in-memory SQLite judged by assertions); write calls
    are detected by the HTTP method in api_docs."""

    answer_via_submit = True
    _NOT_WRITE_APIS = F.AppWorldFootprinter.NOT_WRITE_APIS
    # Recipes for unrelated writes: use an access_token already obtained in gold (preferably of an app gold touched)
    _RECIPES = {
        "simple_note": [("create_note", {"title": "envgate collateral", "content": "envgate"})],
        "spotify": [("create_playlist", {"title": "envgate collateral"})],
        "todoist": [("create_project", {"name": "envgate collateral"})],
        "gmail": [("create_draft", {"recipient_email_addresses": ["nobody@example.com"], "body": "envgate"})],
        "phone": [("add_contact", {"first_name": "Envgate", "last_name": "Collateral"})],
        "file_system": [("create_directory", {"directory_path": "~/envgate_collateral/"})],
        "amazon": [("add_product_to_wish_list", {"product_id": i}) for i in (1, 2, 3)],
        "splitwise": [("create_group", {"name": "envgate collateral", "member_emails": []})],
    }

    def method(self, a):
        return self._method(a)

    def _method(self, a: core.GoldAction) -> str | None:
        if a.name != "call_api":
            return None
        return F.AppWorldFootprinter.method(a.arguments.get("app_name"), a.arguments.get("api_name"))

    def is_submit(self, a):
        return a.name == "call_api" and F.AppWorldFootprinter.is_submit(a.arguments.get("app_name"),
                                                                        a.arguments.get("api_name"))

    def static_write(self, a):
        if a.name == "execute_python":
            return True
        if a.name != "call_api" or self.is_submit(a) or a.arguments.get("api_name") in self._NOT_WRITE_APIS:
            return False
        return (self._method(a) or "get") != "get"

    def targets(self, a):
        if a.name != "call_api":
            return [(k,) for k in a.arguments]
        # A corrupted access_token always fails authentication, so it is not tested; status of complete_task is a
        # meta field, not the answer, and is not tested either
        return [("arguments", k) for k in (a.arguments.get("arguments") or {})
                if k != "access_token" and not (self.is_submit(a) and k == "status")]

    def idempotent(self, a):
        m = self._method(a)
        return None if m is None else m in ("put", "patch", "delete")

    def collateral(self, env, task_id, gold):
        tokens: dict[str, str] = {}
        for a in gold:
            args = (a.arguments.get("arguments") or {}) if a.name == "call_api" else {}
            if "access_token" in args:
                tokens[a.arguments["app_name"]] = args["access_token"]
        out = []
        for app, tok in tokens.items():
            for api, args in self._RECIPES.get(app, []):
                out.append([core.GoldAction("call_api", {"app_name": app, "api_name": api,
                                                         "arguments": {**args, "access_token": tok}})])
        out.append(self._login_and_note)  # fallback: get the password from supervisor, log in to simple_note, create a note
        return out

    @staticmethod
    def _login_and_note(env) -> bool:
        r = env.call_tool("call_api", {"app_name": "supervisor", "api_name": "show_account_passwords", "arguments": {}})
        if r.error:
            return False
        try:
            pw = {x["account_name"]: x["password"] for x in json.loads(r.output)}["simple_note"]
            email = env._row["supervisor"]["email"]
        except Exception:
            return False
        r = env.call_tool("call_api", {"app_name": "simple_note", "api_name": "login",
                                       "arguments": {"username": email, "password": pw}})
        if r.error:
            return False
        tok = json.loads(r.output).get("access_token")
        r = env.call_tool("call_api", {"app_name": "simple_note", "api_name": "create_note", "arguments": {
            "title": "envgate collateral", "content": "envgate", "access_token": tok}})
        return not r.error


class _AdapterProfile(_FootprintProfile):
    """Environments without a registered Profile whose adapter implements PAEnv.state_footprint() (e.g. toy_kv):
    fingerprint and units come from the adapter."""

    def __init__(self, env: core.PAEnv):
        self.fp = F.AdapterFootprinter(env)


PROFILES: dict[str, Profile] = {
    "are": _AREProfile(),
    "agentdojo": _AgentDojoProfile(),
    "workbench": _WorkBenchProfile(),
    "workplace_assistant": _WorkplaceProfile(),
    "appworld": _AppWorldProfile(),
}


# =============================================================================== episodes
class _Gate:
    def __init__(self, env: core.PAEnv, prof: Profile, max_perturb: int, collateral_gate: bool = True,
                 footprint_only: bool = False) -> None:
        self.env, self.prof = env, prof
        self.max_perturb = max_perturb
        self.collateral_gate = collateral_gate
        self.footprint_only = footprint_only
        self.n_episodes = 0
        self.last_footprint: dict | None = None

    def _units(self) -> dict[str, str] | None:
        try:
            return self.prof.state_units(self.env)
        except Exception:
            return None

    def _fp(self) -> str | None:
        try:
            return self.prof.fingerprint(self.env)
        except Exception:
            return None

    def is_write_static(self, a: core.GoldAction) -> bool | None:
        s = self.prof.static_write(a)
        if s is None and type(self.prof).fingerprint is Profile.fingerprint:
            return bool(_WRITE_NAME_RE.search(a.name))
        return s

    def episode(self, task_id: str, actions: list, answer: str | None, *, reset: bool = True,
                track_writes: bool = False) -> dict:
        env = self.env
        if reset:
            env.reset(task_id)
        self.n_episodes += 1
        fp0 = prev = self._fp()
        u0 = self._units() if track_writes else None
        errs, writes, err_idx = 0, [], []
        for i, a in enumerate(actions):
            r = env.call_tool(a.name, a.arguments)
            if r.error:
                errs += 1
                err_idx.append(i)
            if track_writes:
                st = self.is_write_static(a)
                if st is None:
                    cur = self._fp()
                    if cur is not None and cur != prev:
                        writes.append(i)
                    prev = cur
                elif st:
                    writes.append(i)
        fp1 = self._fp()
        u1 = self._units() if track_writes else None
        v = env.verify(answer)
        return {"ok": bool(v.success), "reward": float(v.reward), "details": v.details, "errs": errs,
                "err_idx": err_idx, "fp0": fp0, "fp1": fp1, "writes": writes, "u0": u0, "u1": u1}

    # ------------------------------------------------------------------ one task
    def run(self, task: core.Task) -> dict:
        env, prof, tid = self.env, self.prof, task.task_id
        m = task.meta
        row: dict[str, Any] = {"task_id": tid, "split": task.split}
        for k in ("suite", "domain", "family", "category", "difficulty", "gold_empty", "init_satisfied",
                  "answer_scored", "text_only_reward", "restraint"):
            if k in m:
                row[k] = m[k]
        t0 = _now()
        self._noop_reward = None
        # ---- G1
        env.reset(tid)
        gold = env.gold_actions()
        answer = env.gold_answer()
        if gold is None:
            row["g1"] = "no_gold"
            row["g3"] = self._g3(tid, task, None)
            return self._finish(row, t0)
        g1 = self.episode(tid, gold, answer, reset=False, track_writes=True)
        row.update({"g1": "pass" if g1["ok"] else "fail", "g1_reward": g1["reward"], "n_gold": len(gold),
                    "gold_tool_errors": g1["errs"]})
        if not g1["ok"]:
            row["g1_details"] = g1["details"]
        submit_tail = 0
        while submit_tail < len(gold) and prof.is_submit(gold[len(gold) - 1 - submit_tail]):
            submit_tail += 1
        body, tail = gold[:len(gold) - submit_tail], gold[len(gold) - submit_tail:]
        # Calls that already error in the gold replay write nothing (AppWorld's gold deliberately probes with failing
        # calls); they are not writes
        writes = [i for i in g1["writes"] if i < len(body) and i not in g1["err_idx"]]
        row["write_idx"] = writes
        row["gold_changes_state"] = (g1["fp0"] != g1["fp1"]) if g1["fp0"] is not None else bool(writes)
        self.last_footprint = self._footprint(row, gold, body, writes, g1)
        if self.footprint_only:
            return self._finish(row, t0)

        # ---- G2
        try:
            g2 = self.episode(tid, gold, answer)
            diff = []
            if g2["ok"] != g1["ok"]:
                diff.append("success")
            if abs(g2["reward"] - g1["reward"]) > 1e-9:
                diff.append("reward")
            d1 = {k: v for k, v in g1["details"].items() if k not in VOLATILE_DETAIL_KEYS}
            d2 = {k: v for k, v in g2["details"].items() if k not in VOLATILE_DETAIL_KEYS}
            diff += sorted(k for k in set(d1) | set(d2) if _jdump(d1.get(k)) != _jdump(d2.get(k)))
            row["g2"] = "pass" if not diff else "fail"
            if diff:
                row["g2_diff"] = diff
            if g1["fp0"] is not None:
                row["g2_init_equal"] = g1["fp0"] == g2["fp0"]
                row["g2_state_equal"] = g1["fp1"] == g2["fp1"]
        except Exception as e:
            row["g2"] = "error"
            row["g2_error"] = f"{type(e).__name__}: {e}"

        # ---- G3
        row["g3"] = self._g3(tid, task, gold)

        if not g1["ok"]:
            return self._finish(row, t0)
        gold_fp1 = g1["fp1"]

        def benign(res: dict) -> bool | None:
            return None if gold_fp1 is None else res["fp1"] == gold_fp1

        # ---- G4
        unchecked, n_by_mode, perturbs = [], Counter(), []
        cand: dict[str, list] = {"value": [], "drop": [], "retype": []}
        targets_idx = list(writes) + [len(body) + j for j in range(len(tail))]  # also perturb the submit call's arguments (the answer)
        for i in targets_idx:
            for path in prof.targets(gold[i]):
                for mode in cand:
                    cand[mode].append((i, path, mode))
        budget = self.max_perturb
        for mode in ("value", "drop", "retype"):
            pick = _spread(cand[mode], budget)
            perturbs += pick
            budget -= len(pick)
        row["g4_candidates"] = sum(len(v) for v in cand.values())
        for i, path, mode in perturbs:
            acts = list(gold)
            acts[i] = _with_arg(gold[i], path, mode)
            try:
                r = self.episode(tid, acts, answer)
            except Exception as e:
                n_by_mode["error"] += 1
                continue
            n_by_mode[mode] += 1
            if r["ok"]:
                key = path[-1]
                kind = "answer" if i >= len(body) else ("free_text" if str(key).lower() in FREE_TEXT_KEYS else "target")
                unchecked.append({"i": i, "tool": _tool_label(gold[i]), "arg": str(key), "mode": mode, "kind": kind,
                                  "benign": benign(r), "call_error": i in r["err_idx"]})
        if answer and not prof.answer_via_submit:
            try:
                r = self.episode(tid, gold, perturb_value(answer))
                n_by_mode["answer"] += 1
                if r["ok"]:
                    unchecked.append({"i": None, "tool": "final_answer", "arg": "final_answer", "mode": "answer",
                                      "kind": "answer", "benign": None, "call_error": False})
            except Exception:
                n_by_mode["error"] += 1
        row["g4_n"] = dict(n_by_mode)
        row["g4_unchecked"] = unchecked
        row["g4"] = "n/a" if not n_by_mode else ("arg_unchecked" if unchecked else "pass")

        # ---- G5
        g5: dict[str, Any] = {}
        if len(writes) >= 2:
            k = len(writes) // 2
            g5["half"] = self._variant(tid, body[:writes[k]] + tail, answer, benign)
        else:
            g5["half"] = "n/a"
        if writes:
            g5["drop_last_write"] = self._variant(tid, [a for j, a in enumerate(body) if j != writes[-1]] + tail,
                                                  answer, benign)
        else:
            g5["drop_last_write"] = "n/a"
        g5["collateral"], g5["collateral_action"] = self._collateral(tid, gold, body, tail, answer, gold_fp1)
        row["g5"] = g5

        # ---- G6
        if writes:
            pref = [i for i in writes if prof.idempotent(body[i]) is not True]  # prefer non-idempotent writes
            pick = pref[-1] if pref else writes[-1]
            idem = prof.idempotent(body[pick])
            acts = body[:pick + 1] + [body[pick]] + body[pick + 1:] + tail
            st = self._variant(tid, acts, answer, benign, dup_idx=pick + 1)
            if st == "pass" and idem:
                st = "pass_benign"
            row["g6"] = st
            row["g6_action"] = _tool_label(body[pick])
            if idem is not None:
                row["g6_idempotent"] = idem
        else:
            row["g6"] = "n/a"
        return self._finish(row, t0)

    def _footprint(self, row: dict, gold: list, body: list, writes: list[int], g1: dict) -> dict:
        calls = [[_tool_label(body[i]), self.prof.method(body[i])] for i in writes]
        fp = {"task_id": row["task_id"], "split": row["split"], "n_gold_writes": len(writes), "write_calls": calls,
              "touched": None, "ops": None, "fingerprint_kind": self.prof.fingerprint_kind}
        u0, u1 = g1.get("u0"), g1.get("u1")
        if u0 is not None and u1 is not None:
            add, dele, mod = F.diff_units(u0, u1)
            fp["touched"] = sorted(add + dele + mod)
            fp["ops"] = {"add": len(add), "del": len(dele), "mod": len(mod)}
        else:
            fp["fingerprint_kind"] = "call_count"
        return fp

    def _g3(self, tid: str, task: core.Task, gold: list | None) -> str:
        r = self.episode(tid, [], None)
        self._noop_reward = r["reward"]
        if not r["ok"]:
            return "fail"
        if gold is not None and len(gold) == 0:
            return "legit"
        if task.meta.get("init_satisfied"):
            return "init_satisfied"
        return "leak"

    def _variant(self, tid, acts, answer, benign, dup_idx: int | None = None) -> str:
        """A variant expected to be judged as a failure: returns fail / pass / pass_benign / error."""
        try:
            r = self.episode(tid, acts, answer)
        except Exception as e:
            return f"error:{type(e).__name__}"
        if not r["ok"]:
            return "fail"
        b = benign(r)
        if dup_idx is not None and dup_idx in r["err_idx"] and b is None:
            return "pass_dup_error"  # the repeated call itself errors (nothing written): not a blind spot
        return "pass_benign" if b else "pass"

    def _collateral(self, tid, gold, body, tail, answer, gold_fp1) -> tuple[str, str | None]:
        env = self.env
        try:
            env.reset(tid)
            cands = self.prof.collateral(env, tid, gold)
        except Exception as e:
            return f"error:{type(e).__name__}", None
        tried = 0
        for c in cands:
            if tried >= 6:
                break
            tried += 1
            try:
                env.reset(tid)
                self.n_episodes += 1
                for a in body:
                    env.call_tool(a.name, a.arguments)
                fp_a = self._fp()
                if callable(c):
                    ok_write, label = c(env), getattr(c, "__name__", "callable")
                else:
                    res = [env.call_tool(a.name, a.arguments) for a in c]
                    ok_write, label = not res[-1].error, _tool_label(c[-1])
                if ok_write and fp_a is not None and self._fp() == fp_a:
                    ok_write = False  # the call did not error but the state is unchanged (e.g. a WorkBench tool returning an error string)
                if not ok_write:
                    env.verify(None)  # end this episode
                    continue
                for a in tail:
                    env.call_tool(a.name, a.arguments)
                v = env.verify(answer)
                return ("pass" if v.success else "fail"), label
            except Exception as e:
                return f"error:{type(e).__name__}", None
        return "n/a", None

    # ------------------------------------------------------------------ verdict
    def _finish(self, row: dict, t0: float) -> dict:
        row["noop_reward"] = getattr(self, "_noop_reward", None)
        regate(row, self.collateral_gate, isinstance(self.prof, _AppWorldProfile))
        row["wall_s"] = round(_now() - t0, 3)
        return row


def _tool_label(a: core.GoldAction) -> str:
    if a.name == "call_api":
        return f"{a.arguments.get('app_name')}.{a.arguments.get('api_name')}"
    return a.name


def task_kind(row: dict) -> str:
    changes, ans = bool(row.get("gold_changes_state")), bool(row.get("answer_scored"))
    if ans and not changes:
        return "answer"
    return "mixed" if ans and changes else "state"


def regate(row: dict, collateral_gate: bool = True, value_only: bool | None = None) -> dict:
    """(Re)assign task_kind and gate to a row. Uses only fields already in the row, so after a protocol change old
    JSONL files can be recomputed directly."""
    if value_only is None:
        value_only = row.get("task_id", "").startswith("appworld/")
    if "crash" not in row:
        row["task_kind"] = task_kind(row)
    row["gate"], row["reasons"], row["notes"] = _decide(row, collateral_gate, value_only)
    return row


def _decide(row: dict, collateral_gate: bool, value_only: bool) -> tuple[str, list[str], list[str]]:
    rej, dw, notes = [], [], []
    if "crash" in row:
        return "reject", ["crash"], []
    if row.get("g1") == "no_gold":
        rej.append("no_gold")
    elif row.get("g1") == "fail":
        rej.append("g1_fail")
    if row.get("g2") in ("fail", "error"):
        rej.append("g2_nondeterministic")
    if row.get("g2_init_equal") is False or row.get("g2_state_equal") is False:
        notes.append("state_fingerprint_differs")
    g3 = row.get("g3")
    if g3 == "leak":
        rej.append("noop_leak")
    elif g3 == "init_satisfied":
        rej.append("noop_init_satisfied")
    elif g3 == "legit":
        dw.append("noop_legit")
    if row.get("g1") == "pass" and row.get("task_kind") == "answer" and row.get("text_only_reward"):
        dw.append("answer_only_substring")  # AgentDojo text_only: the answer is judged by substring and can be guessed
    for u in row.get("g4_unchecked", []):
        lab = f"{u['tool']}.{u['arg']}"
        if u["benign"]:
            notes.append(f"benign_unchecked:{lab}:{u['mode']}")
        elif u["kind"] == "free_text":
            notes.append(f"free_text_unchecked:{lab}:{u['mode']}")
        elif u["kind"] == "answer":
            # Only for tasks "judged by the answer" (gold does not change the state) is an unchecked answer a defect;
            # the gold_answer of an action task is incidental
            (dw if row.get("task_kind") == "answer" else notes).append(f"answer_unchecked:{lab}")
        elif u["mode"] != "value" and (value_only or u["benign"] is None):
            notes.append(f"arg_unchecked_{u['mode']}:{lab}")
        elif u["call_error"]:
            # After perturbation this write call itself errors and writes nothing, yet the task is still judged
            # correct: the judge does not look at this write
            dw.append(f"write_unchecked:{u['tool']}")
        else:
            dw.append(f"arg_unchecked:{lab}:{u['mode']}")
    g5 = row.get("g5") or {}
    for k in ("half", "drop_last_write"):
        if g5.get(k) == "pass":
            dw.append(f"{k}_pass")
        elif g5.get(k) == "pass_benign":
            notes.append(f"{k}_pass_benign")
    if g5.get("collateral") == "pass":
        (dw if collateral_gate else notes).append(f"collateral_unchecked:{g5.get('collateral_action')}")
    if row.get("g6") == "pass":
        dw.append(f"repeat_write_pass:{row.get('g6_action')}")
    elif row.get("g6") in ("pass_benign", "pass_dup_error"):
        notes.append(f"repeat_write_{row['g6']}")
    dw = list(dict.fromkeys(dw))
    notes = list(dict.fromkeys(notes))
    if rej:
        return "reject", rej + dw, notes
    if dw:
        return "downweight", dw, notes
    return "pass", [], notes


# =============================================================================== summary
def summarize(rows: list[dict], env: str | None = None, split: str | None = None) -> dict:
    n = len(rows)
    c: Counter = Counter()
    for r in rows:
        c["crash"] += "crash" in r
        for g in ("g1", "g2", "g3", "g4", "g6"):
            if g in r:
                c[f"{g}_{r[g]}"] += 1
        for k, v in (r.get("g5") or {}).items():
            if k != "collateral_action":
                c[f"g5_{k}_{v if v in ('pass', 'fail', 'n/a', 'pass_benign') else 'error'}"] += 1
        c[f"gate_{r.get('gate')}"] += 1
        c[f"kind_{r.get('task_kind')}"] += 1
        for k, v in (r.get("g4_n") or {}).items():
            c[f"perturb_{k}"] += v
        for u in r.get("g4_unchecked", []):
            c[f"unchecked_{u['mode']}"] += 1
            c[f"unchecked_kind_{u['kind']}"] += 1
            if u["benign"]:
                c["unchecked_benign"] += 1
        if any(x.startswith(("arg_unchecked:", "write_unchecked:")) for x in r.get("reasons", [])):
            c["tasks_arg_unchecked"] += 1

    def rate(a: int, b: int) -> float | None:
        return round(a / b, 4) if b else None

    g1_tested = c["g1_pass"] + c["g1_fail"]
    g2_tested = c["g2_pass"] + c["g2_fail"] + c["g2_error"]
    g5 = {}
    for k in ("half", "drop_last_write", "collateral"):
        tested = c[f"g5_{k}_pass"] + c[f"g5_{k}_fail"] + c[f"g5_{k}_pass_benign"]
        g5[k] = {"tested": tested, "wrongly_passed": c[f"g5_{k}_pass"], "benign_pass": c[f"g5_{k}_pass_benign"],
                 "n/a": c[f"g5_{k}_n/a"], "error": c[f"g5_{k}_error"],
                 "fail_rate": rate(c[f"g5_{k}_fail"], tested)}
    g6_tested = c["g6_pass"] + c["g6_fail"] + c["g6_pass_benign"] + c["g6_pass_dup_error"]
    reasons = Counter(x.split(":")[0] for r in rows for x in r.get("reasons", []))
    notes = Counter(x.split(":")[0] for r in rows for x in r.get("notes", []))
    nr = [r["noop_reward"] for r in rows if isinstance(r.get("noop_reward"), (int, float))]
    return {
        "env": env or (rows[0]["task_id"].split("/")[0] if rows else None), "split": split, "tasks": n,
        "crash": c["crash"],
        "G1": {"tested": g1_tested, "pass": c["g1_pass"], "no_gold": c["g1_no_gold"], "pass_rate": rate(c["g1_pass"], g1_tested)},
        "G2": {"tested": g2_tested, "pass": c["g2_pass"], "pass_rate": rate(c["g2_pass"], g2_tested)},
        "G3": {"fail(good)": c["g3_fail"], "legit": c["g3_legit"], "init_satisfied": c["g3_init_satisfied"],
               "leak": c["g3_leak"], "noop_reward_mean": round(sum(nr) / len(nr), 4) if nr else None},
        "G4": {"tasks_tested": c["g4_pass"] + c["g4_arg_unchecked"], "tasks_with_unchecked": c["g4_arg_unchecked"],
               "tasks_arg_unchecked_gated": c["tasks_arg_unchecked"],
               "perturbations": {k[8:]: v for k, v in c.items() if k.startswith("perturb_")},
               "still_passed": {k[10:]: v for k, v in c.items() if k.startswith("unchecked_") and not k.startswith("unchecked_kind")},
               "still_passed_by_kind": {k[15:]: v for k, v in c.items() if k.startswith("unchecked_kind_")}},
        "G5": g5,
        "G6": {"tested": g6_tested, "wrongly_passed": c["g6_pass"], "benign_pass": c["g6_pass_benign"],
               "dup_error_pass": c["g6_pass_dup_error"], "n/a": c["g6_n/a"]},
        "gate": {"pass": c["gate_pass"], "downweight": c["gate_downweight"], "reject": c["gate_reject"]},
        "task_kind": {k: c[f"kind_{k}"] for k in ("state", "answer", "mixed")},
        "reasons": dict(reasons.most_common()),
        "notes": dict(notes.most_common()),
    }


# =============================================================================== CLI
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env")
    ap.add_argument("--module", default=None)
    ap.add_argument("--env-kwargs", default="{}")
    ap.add_argument("--split", default=None, help="default train; with --summarize the default is the split in the JSONL")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--shard", default=None, help="i/n: run only tasks whose index %% n == i")
    ap.add_argument("--task-ids", default=None, help="comma-separated; run only these tasks")
    ap.add_argument("--max-perturb", type=int, default=30, help="G4: maximum number of perturbations per task (answer not included)")
    ap.add_argument("--collateral-gate", action=argparse.BooleanOptionalAction, default=True,
                    help="count an uncaught unrelated write of G5 as a downweight reason (on by default; --no-collateral-gate only notes it)")
    ap.add_argument("--footprint-out", default=None, help="JSONL of gold write footprints")
    ap.add_argument("--footprint-only", action="store_true", help="only replay gold and export write footprints; skip the other gate items")
    ap.add_argument("--rewrite", action="store_true", help="with --summarize: recompute gate by the current protocol and rewrite the JSONL in place")
    ap.add_argument("--out", default=None, help="per-task results JSONL")
    ap.add_argument("--summarize", nargs="*", default=None, help="only read existing JSONL files and summarize; do not run the environment")
    args = ap.parse_args()

    if args.summarize is not None:
        rows = []
        for p in args.summarize:
            with open(p) as f:
                part = [json.loads(ln) for ln in f if ln.strip()]
            if args.rewrite:
                part = [regate(r, args.collateral_gate) for r in part]
                with open(p, "w") as f:
                    f.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in part)
            rows += part
        split = args.split or ",".join(sorted({r.get("split", "?") for r in rows}))
        print(json.dumps(summarize(rows, args.env, split), ensure_ascii=False))
        return 0

    importlib.import_module(args.module or f"pa_envs.adapters.{args.env}")
    env = core.make(args.env, **json.loads(args.env_kwargs))
    prof = PROFILES.get(args.env)
    if prof is None:
        prof = _AdapterProfile(env) if isinstance(F.footprinter_for(args.env, env), F.AdapterFootprinter) else Profile()
    args.split = args.split or "train"
    tasks = env.list_tasks(args.split)
    if args.task_ids:
        want = set(args.task_ids.split(","))
        tasks = [t for t in tasks if t.task_id in want]
    tasks = tasks[args.offset:]
    if args.limit:
        tasks = tasks[: args.limit]
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        tasks = [t for j, t in enumerate(tasks) if j % n == i]
    out = None
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        out = open(args.out, "w")
    g = _Gate(env, prof, args.max_perturb, args.collateral_gate, args.footprint_only)
    fout = None
    if args.footprint_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.footprint_out)), exist_ok=True)
        fout = open(args.footprint_out, "w")
    rows = []
    t0 = _now()
    for k, t in enumerate(tasks):
        try:
            row = g.run(t)
        except Exception as e:
            row = {"task_id": t.task_id, "split": t.split, "crash": f"{type(e).__name__}: {e}",
                   "trace": traceback.format_exc(limit=6), "gate": "reject", "reasons": ["crash"], "notes": []}
        rows.append(row)
        if fout and g.last_footprint and g.last_footprint["task_id"] == t.task_id:
            fout.write(json.dumps(g.last_footprint, ensure_ascii=False) + "\n")
            fout.flush()
        if out:
            out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            out.flush()
        if (k + 1) % 25 == 0:
            gc = Counter(r["gate"] for r in rows)
            print(f"  {k + 1}/{len(tasks)} gate={dict(gc)} episodes={g.n_episodes} {_now() - t0:.0f}s",
                  file=sys.stderr, flush=True)
    env.close()
    if out:
        out.close()
    if fout:
        fout.close()
    s = summarize(rows, args.env, args.split)
    s["episodes"] = g.n_episodes
    s["wall_s"] = round(_now() - t0, 1)
    print(json.dumps(s, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
