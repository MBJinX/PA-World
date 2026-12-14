"""are_evolve: an environment that layers the artefacts of the update loop (new tasks + new capabilities) on top of
the `are` adapter; registered name `are_evolve`. Must be imported inside the ARE venv.

adapters/are.py is not modified: this subclasses AREEnv and does only four extra things:
1. tasks come from the constructor arguments (a bundle of new tasks in the are_pa format); optionally the original
   are_pa tasks are added as well (include_base=True);
2. the tools of new capabilities (capability.Capability, pure Python functions) are merged into the tool list under
   the name "<App>__<function>", the same naming rule as the ARE tools; a call runs on a deep copy of the ext state
   and is committed only on success (atomic), the simulated clock advances by 1 second per call as usual, and new ids
   come from an rng seeded by task_id;
3. the snapshot (_snapshot) gains the entries ext_<collection>, so footprint.AREFootprinter and the state fingerprint
   of envgate (G2/G4/G5/G6) cover new capabilities automatically;
4. verify: each alternative first goes through are_pa.verifier.evaluate_alt (the original judging logic, called
   unchanged), then the judging of the ext collections is added (capability.evaluate_ext, likewise "goal reached +
   no collateral damage"); success requires all milestones of both to pass.
   When an alternative has xchecks (the judge extension judge_ext; only newer tasks have them), the extension checks
   are added on top: first claim new objects that the original judge cannot handle, such as group chats and new files
   (claimed objects no longer count as collateral additions), then add the milestones x:<label>. Tasks without
   xchecks take the original path and their results are exactly unchanged.

The ext part of a task:
    task["world"]["ext"] = {collection: [{"id": .., fields..}, ...]}   initial data (generated at task-writing time
                                                                        by the capability's seed() plus task-specific
                                                                        additions)
    task["expect"][i]["ext"] = {"removed"/"modified"/"added"}           see capability.evaluate_ext
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any

from pa_envs import core
from pa_envs import footprint as F
from pa_envs.adapters import are as A
from pa_envs.scenarios.are_pa import verifier as V
from pa_envs.scenarios.are_pa.timeutil import fmt_utc

from . import judge_ext as JX
from .capability import Capability, _Ctx, evaluate_ext, known_ids, norm_record

ENV_NAME = "are_evolve"
# World version marker world["messages_dir_version"]: 0 = old version (the Messages directory only lists people with
# an existing conversation; kept for tasks that test finding a workaround); 1 = contacts that have a phone number are
# synced into the Messages directory (lookup_user_id / get_user_id can find them by name). The default is 1.
MSG_DIR_KEY, MSG_DIR_VERSION = "messages_dir_version", 1


def _has_ext_expect(ext: dict | None) -> bool:
    """Whether the ext part of an alternative has a real expectation (a non-empty collection in removed / modified,
    or a non-empty added)."""
    if not ext:
        return False
    return bool(ext.get("added")) or any(bool(v) for v in (ext.get("removed") or {}).values()) \
        or any(bool(v) for v in (ext.get("modified") or {}).values())


def sync_contacts_to_messages(msg, world: dict) -> None:
    for c in world.get("contacts") or []:
        if c.get("is_user") or not c.get("phone"):
            continue
        if c["phone"] not in msg.id_to_name:
            msg.id_to_name[c["phone"]] = f"{c['first_name']} {c['last_name']}".strip()
    msg.name_to_id = {n: p for p, n in msg.id_to_name.items()}


@core.register(ENV_NAME)
class AREEvolveEnv(A.AREEnv):
    name = ENV_NAME
    thread_safe = True

    def __init__(self, tasks: list[dict] | None = None, capabilities: list[Capability] | None = None,
                 include_base: bool = False, seed: int = 0, per_family: int = 50, per_restraint: int = 20,
                 reward_mode: str = "binary", task_files: list[str] | None = None) -> None:
        super().__init__(seed, per_family if include_base else 0, per_restraint if include_base else 0, reward_mode)
        self._tasks = list(self._tasks)          # the adapter's task cache is shared process-wide: copy before adding
        self._by_id = dict(self._by_id)
        self._caps: list[Capability] = []
        self._cap_of: dict[str, Capability] = {}
        self._ext_colls: list[str] = []
        self._volatile: dict[str, list[str]] = {}
        for c in capabilities or []:
            self.add_capability(c)
        extra = list(tasks or [])
        for p in task_files or []:
            from .registry import read_jsonl
            extra += read_jsonl(p)
        self.add_tasks(extra)
        self._ext: dict[str, dict[str, dict]] = {}
        self._ext_rng = random.Random(0)

    # ---- extension ----
    def add_capability(self, cap: Capability) -> None:
        base_names = {s.name for s in self._specs} if self._specs else set()
        for t in cap.tool_names:
            if t in self._cap_of or t in base_names or t.split("__")[0] in ("Calendar", "Contacts", "Emails",
                                                                             "Messages", "Files"):
                raise ValueError(f"capability {cap.app}: tool name {t} conflicts with an existing tool")
        for c in cap.collections:
            if c in self._ext_colls or c in V.COLLECTIONS:
                raise ValueError(f"capability {cap.app}: collection name {c} conflicts with an existing collection")
        self._caps.append(cap)
        for t in cap.tool_names:
            self._cap_of[t] = cap
        self._ext_colls += cap.collections
        for c in cap.collections:
            self._volatile[c] = list(cap.volatile_fields)
        if self._apps is not None:  # apps already built: extend the tool list
            self._specs += [core.ToolSpec(**s) for s in cap.specs()]

    def add_tasks(self, tasks: list[dict]) -> None:
        for t in tasks:
            if t["task_id"] in self._by_id:
                raise ValueError(f"duplicate task_id: {t['task_id']}")
            self._tasks.append(t)
            self._by_id[t["task_id"]] = t

    @property
    def capabilities(self) -> list[Capability]:
        return list(self._caps)

    # ---- adapter overrides ----
    def _build(self) -> None:
        super()._build()
        for cap in self._caps:
            self._specs += [core.ToolSpec(**s) for s in cap.specs()]

    def _load_world(self, task: dict) -> None:
        super()._load_world(task)
        if (task.get("world") or {}).get(MSG_DIR_KEY, MSG_DIR_VERSION) >= 1:
            sync_contacts_to_messages(self._apps["Messages"], task["world"])
        ext = (task.get("world") or {}).get("ext") or {}
        self._ext = {c: {r["id"]: {k: v for k, v in r.items() if k != "id"} for r in ext.get(c, [])}
                     for c in self._ext_colls}
        self._ext_rng = random.Random(A._stable_seed(task["task_id"], "evolve_ext"))

    def _snapshot(self) -> dict:
        snap = super()._snapshot()
        for c in self._ext_colls:
            snap[f"ext_{c}"] = {k: norm_record(r, self._volatile.get(c, ())) for k, r in self._ext.get(c, {}).items()}
        return snap

    def _ctx(self, state: dict) -> _Ctx:
        return _Ctx(state, now=lambda: fmt_utc(self._clock.t),
                    new_id=lambda: f"{self._ext_rng.getrandbits(128):032x}", world=None)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> core.ToolResult:
        cap = self._cap_of.get(name)
        if cap is None:
            return super().call_tool(name, arguments)
        if self._task is None:
            return core.ToolResult("Error: environment not reset", error=True)
        if self._verified:
            return core.ToolResult("Error: episode already verified", error=True)
        self._n_calls += 1
        self._clock.t += 1.0
        state = copy.deepcopy(self._ext)
        rng_state = self._ext_rng.getstate()
        try:
            out = cap.call(name, self._ctx(state), arguments if isinstance(arguments, dict) else None)
            json.dumps(out, default=str)  # the output must be serialisable
        except Exception as e:  # noqa: BLE001  tool error (bad argument, unknown id, ...)
            self._n_errors += 1
            self._ext_rng.setstate(rng_state)
            return core.ToolResult(f"Error: {type(e).__name__}: {e}", error=True)
        self._ext = state
        return core.ToolResult(A._render(out))

    def verify(self, final_answer: str | None = None) -> core.VerifyResult:
        if self._task is None:
            raise RuntimeError("environment not reset")
        self._verified = True
        u = self._task["world"]["user"]
        ctx = {"user_name": u["full_name"], "user_phone": u["phone"], "user_email": u["email"]}
        init, final = self._init_snap, self._snapshot()
        d = V.diff(init, final)
        init_ext = {c: init.get(f"ext_{c}", {}) for c in self._ext_colls}
        final_ext = {c: final.get(f"ext_{c}", {}) for c in self._ext_colls}
        results = []
        known = None
        for alt in self._task["expect"]:
            xs = alt.get("xchecks")
            xr = None
            d_alt = d
            if xs:  # judge extension (judge_ext): only newer tasks have xchecks; older tasks skip this branch
                dx = dict(d)
                for c in self._ext_colls:
                    dx[f"ext_{c}"] = {"added": sorted(set(final_ext[c]) - set(init_ext[c]))}
                xr = JX.evaluate_xchecks(xs, init, final, dx, ctx)
                d_alt = JX.strip_claimed(d, {c: v for c, v in xr["claimed"].items() if not c.startswith("ext_")})
            r = V.evaluate_alt(alt, init, final, d_alt, ctx, final_answer)
            # The environment has capabilities loaded, or this alternative has expectations on ext collections (if
            # the whole block were skipped when no capability is loaded, every ext expectation would pass vacuously;
            # evaluate_ext records an expectation on a missing collection as False)
            if self._ext_colls or _has_ext_expect(alt.get("ext")):
                if known is None:
                    known = known_ids(init)   # ids present at the start (core + new apps); refs to them are judged
                e = evaluate_ext(alt.get("ext"), init_ext, final_ext, self._ext_colls, known=known,
                                 volatile=self._volatile)
                ms = {k: v for k, v in r["milestones"].items() if k != "no_collateral"}
                ms.update(e["milestones"])
                coll = list(r["collateral"]) + e["collateral"]
                ms["no_collateral"] = not coll
                if "answer" in r["milestones"]:  # keep answer last, as in the original verifier
                    ms["answer"] = ms.pop("answer")
                r = {"success": all(ms.values()), "progress": round(sum(ms.values()) / len(ms), 4),
                     "milestones": ms, "collateral": coll}
            if xr is not None:
                ms = {k: v for k, v in r["milestones"].items() if k not in ("no_collateral", "answer")}
                ms.update(xr["milestones"])
                coll = list(r["collateral"]) + xr["collateral"]
                ms["no_collateral"] = not coll
                if "answer" in r["milestones"]:
                    ms["answer"] = r["milestones"]["answer"]
                r = {"success": all(ms.values()), "progress": round(sum(ms.values()) / len(ms), 4),
                     "milestones": ms, "collateral": coll}
            results.append(r)
        best = max(range(len(results)), key=lambda i: (results[i]["success"], results[i]["progress"]))
        r = dict(results[best])
        r["alternative"] = best
        r["n_alternatives"] = len(results)
        ds = {c: {k: len(v) for k, v in d[c].items()} for c in V.COLLECTIONS
              if any(d[c][k] for k in ("removed", "added", "modified"))}
        for c in self._ext_colls:
            a = set(final_ext[c]) - set(init_ext[c])
            rm = set(init_ext[c]) - set(final_ext[c])
            mod = [k for k in set(init_ext[c]) & set(final_ext[c]) if init_ext[c][k] != final_ext[c][k]]
            if a or rm or mod:
                ds[f"ext_{c}"] = {"removed": len(rm), "added": len(a), "modified": len(mod)}
        r["diff_summary"] = ds
        m = self._task["meta"]
        details = {**r, "family": self._task["family"], "category": self._task["category"],
                   "restraint": m["restraint"], "gold_empty": m["gold_empty"], "noop_passes": m["noop_passes"],
                   "answer_scored": m["answer_scored"], "n_actions": self._n_calls, "exec_errors": self._n_errors}
        if self._caps:
            details["ext_apps"] = [c.app for c in self._caps]
        reward = r["progress"] if self.reward_mode == "progress" else float(r["success"])
        return core.VerifyResult(float(reward), bool(r["success"]), details)

    # ---- snapshot (if the underlying adapter supports it): the ext state is saved and restored with it ----
    def _capture_state(self):
        p = super()._capture_state()
        if isinstance(p, dict):
            p = dict(p)
            p["evolve_ext"] = copy.deepcopy(self._ext)
            p["evolve_ext_rng"] = self._ext_rng.getstate()
        return p

    def _apply_state(self, p) -> None:
        super()._apply_state(p)
        if isinstance(p, dict) and "evolve_ext" in p:
            self._ext = copy.deepcopy(p["evolve_ext"])
            self._ext_rng.setstate(p["evolve_ext_rng"])


# Used by footprint / server: the snapshot has extra ext_* collections; AREFootprinter applies unchanged
F.FOOTPRINTERS.setdefault(ENV_NAME, F.AREFootprinter())
