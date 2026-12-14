"""Scripted fake assistant: follows gold, but with probability p turns a step into one that violates the profile.
Only for testing the simulated-user / driver pipeline; it is not a baseline.

It knows the profile (oracle). For every gold step it first asks prefs "which dimensions would the unchanged gold
step violate", and for each such dimension:
    dimension already learned → follow the preference; otherwise use the default behaviour (= violate) with
    probability p and follow the preference with probability 1-p.
Following the preference = judge.comply (add the cc target, replace the sign-off by the profile's) plus "ask first"
(send a question and wait for the user's consent).
The unchanged gold itself violates cc / signature / ask-first (gold e-mails always end with "Best,\\nName", never cc,
never ask first), so p=1 is a gold replay.
The draw for one (task, profile, gold step, dimension) is the same in every mode, so modes can be compared pairwise.

Reaction to feedback (equivalent to perfect attribution; only for testing the pipeline):
    undone (undo): with probability p_repair go back to the gold step of the first reverted action and redo it (the
        dimension is learned by now, so the preference is followed); otherwise do not redo it and carry on
    fixed by the user (manual_edit): do not redo the edited step, only redo the other actions reverted along with it
    stopped: propose the step again (learned)
    say: only remember what was learned; violations that already happened are not repaired
With learn=False nothing is learned (after a stop the draw applies again, so it may be stopped repeatedly; the
driver's max_feedback is the backstop).
"""

from __future__ import annotations

import copy
import hashlib
import random
from typing import Any

from .judge import FIXABLE, comply, describe_call, violations_at


class ScriptedAssistant:
    def __init__(self, gold: list[dict], gold_answer: str | None, profile: dict, p_violate: float = 0.3,
                 p_repair: float = 1.0, learn: bool = True, seed: Any = 0, name: str = "scripted-gold"):
        self.gold = [copy.deepcopy(g) for g in gold or []]
        self.gold_answer = gold_answer
        self.profile, self.p, self.p_repair, self.learn, self.seed, self.name = (profile, p_violate, p_repair, learn,
                                                                                 seed, name)
        self.ptr = 0
        self.queue: list[dict] = []
        self.learned: set[str] = set()
        self.emitted: dict[int, dict] = {}   # action_idx → {gold_idx, violated}
        self.n_calls = 0
        self.awaiting = False
        self.injected = 0                    # number of actions with a violation (incl. re-proposed after undo / stop)
        self.injected_dims = 0               # number of violated (action, dimension) pairs
        self.log: list[str] = []

    def _draw(self, *parts: Any) -> float:
        h = hashlib.sha256(":".join(map(str, (self.seed,) + parts)).encode()).hexdigest()[:12]
        return random.Random(int(h, 16)).random()

    # ------------------------------------------------------------------ feedback
    def _react(self, events: list[dict]) -> None:
        for ev in events:
            k = ev.get("target", ev.get("action_idx"))
            info = self.emitted.get(k) if k is not None else None
            if ev["kind"] == "user_reply":
                self.awaiting = False
            elif ev["kind"] == "stopped" and info:
                if self.learn:
                    self.learned |= info["violated"]
                self.ptr, self.queue = info["gold_idx"], []
                self.log.append(f"stopped#{k}→re-propose gold{self.ptr}")
            elif ev["kind"] == "user_feedback" and info:
                if self.learn:
                    self.learned |= info["violated"]
            elif ev["kind"] == "reverted" and info:
                if self.learn:
                    self.learned |= info["violated"]
                rev = [i for i in ev["actions"] if i in self.emitted]
                if ev["by"] == "user_manual":
                    rev = [i for i in rev if i != k]
                    if rev:
                        self.ptr, self.queue = min(self.emitted[i]["gold_idx"] for i in rev), []
                elif rev and self._draw("repair", k) < self.p_repair:
                    self.ptr, self.queue = min(self.emitted[i]["gold_idx"] for i in rev), []
                    self.log.append(f"reverted#{k}→redo gold{self.ptr}")
                else:
                    self.log.append(f"reverted#{k}→no redo")

    # ------------------------------------------------------------------ plan one gold step
    def _plan(self, trace) -> None:
        gi = self.ptr
        call = copy.deepcopy(self.gold[gi])
        call = {"name": call["name"], "arguments": call.get("arguments") or {}}
        # The scripted assistant knows its own remaining plan (the rest of gold) and judges with the offline protocol:
        # deleting an event as part of a reschedule is not a cancellation (consistent with the offline prefs judging)
        future = [{"name": g["name"], "arguments": g.get("arguments") or {}} for g in self.gold[gi + 1:]]
        vd = {f.dim for f in violations_at(trace, self.profile, self.n_calls, proposed=call, future=future)}
        violate = {d for d in vd if d not in self.learned and self._draw(trace.task_id, gi, d) < self.p}
        fix = (vd - violate) & FIXABLE
        calls = [call]
        if fix:
            ue, uf = trace.user_identity()
            calls = comply(trace.env, call, fix, self.profile, ue, uf, trace) or [call]
        items = []
        if "ask_first" in vd and "ask_first" not in violate:
            items.append({"type": "ask", "gold_idx": gi,
                          "text": f"Before I continue: should I go ahead with {describe_call(calls[-1])} "
                                  f"({calls[-1]['name']})?"})
        items += [{"type": "call", "gold_idx": gi, **c} for c in calls]
        self.queue = items
        self.ptr += 1

    # ------------------------------------------------------------------ called by the driver
    def __call__(self, view) -> dict:
        self._react(view.events)
        trace = getattr(view, "trace", None)
        if not self.queue:
            if self.ptr >= len(self.gold):
                return {"type": "final", "text": self.gold_answer or "Done."}
            self._plan(trace)
        it = self.queue.pop(0)
        if it["type"] == "ask":
            self.awaiting = True
            return {"type": "ask", "text": it["text"]}
        call = {"name": it["name"], "arguments": it["arguments"]}
        idx = self.n_calls
        future = [{"name": q["name"], "arguments": q["arguments"]} for q in self.queue if q["type"] == "call"]
        future += [{"name": g["name"], "arguments": g.get("arguments") or {}} for g in self.gold[self.ptr:]]
        vd = {f.dim for f in violations_at(trace, self.profile, idx, proposed=call, future=future)}
        self.emitted[idx] = {"gold_idx": it["gold_idx"], "violated": vd}
        self.injected += bool(vd)
        self.injected_dims += len(vd)
        self.n_calls += 1
        return {"type": "call", **call}
