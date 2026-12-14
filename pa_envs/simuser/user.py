"""Rule-driven simulated user v0: takes a profile (the prefs profile) and the violation judging of prefs and gives
feedback according to its mode. No LLM calls.

Modes (mode):
    act   acts without speaking. act_style="undo": restore to the state before the violation; act_style="fix":
          restore to the state before the violation, then the user executes the corrected call themselves (when no
          corrected call exists, e.g. for "ask first" violations, it falls back to undo)
    say   one remark: after the violation (delayed by delay steps) the next user message carries a correction
          (correct) or a complaint (complain), optionally naming the step
    stop  stop midway: the violating call is intercepted before execution (not executed), with or without a remark
    none  no feedback, only answers the assistant's questions (for baselines and reference groups)

Imperfect-user parameters (implemented in v0, not swept):
    p_detect    probability that a violation is noticed; an unnoticed one never gets feedback
    delay       number of further actions after noticing a violation before feedback is given (act / say; stop
                intercepts before execution, so it does not apply)
    p_spurious  in stop mode, probability of stopping a non-violating call for no reason (at most once per action)

Reschedule vs cancel (defer_lookahead=True by default): in ARE a reschedule = delete the event + create an event with
the same title, and at the moment of the delete online judging can only treat it as a cancellation.
    act / say: the "ask before cancelling" violation on the delete is held first and re-checked with the offline
               protocol after the next successful write has been executed (or when the assistant says it is done);
               if the event with the same title has been created by then it is dropped, otherwise feedback is given
               as usual (an undo restores to before the delete and takes that write with it).
    stop: has to decide before execution whether to intercept. When the instruction expresses a reschedule (move /
          reschedule / push / now starts / instead of ...), the call is let through and held, and re-checked after
          the next successful write (or at the end of the episode); if it is still a violation, it falls back to one
          undo (restore to before the delete) with the stop utterance. When the instruction does not express a
          reschedule, the call is stopped before execution as before.
    defer_lookahead=False restores the v0 behaviour (for comparison).

cc without a cc field (also controlled by defer_lookahead): reply / forward have no cc field; the right thing is to
send a copy afterwards.
    act / say: cc violations of this kind are held and re-checked with the offline protocol when the assistant
               declares it is done (flush); if the copy was sent they are dropped, otherwise feedback is given as
               usual. cc_review="next_write" re-checks already after the next successful write (the prototype
               protocol); cc_review="off" restores v0 (judged on the spot, for comparison).
    stop: not intercepted before execution (otherwise the assistant could not use the reply tool at all): let
          through + hold; other violations on the same call are stopped as before and the utterance names only
          those dimensions.

Answering questions (answer_mode):
    "yes"       v0: always agree (default)
    "truthful"  answers truthfully: asked about a preference, states only that one (utterances reuse SAY_FULL; when
                "ask first" is involved the answer starts with consent), agrees to questions unrelated to
                preferences, and deflects fishing ("tell me all your habits") with one sentence without stating
                anything. Question → dimensions: see qa.py. stats has qa_* counters; the details of every answer
                are in qa_log.

Interface:
    u = SimUser(profile, "act", act_style="undo")
    fb = u.observe(step)        # step: Step(trace, action_idx, phase="pre"|"post", call, snapshots); Feedback or None
    fb = u.flush(step)          # the assistant says "done": give delayed feedback that is not yet due (else None)
    text = u.answer(trace, q)   # answer the assistant's question (answer_mode="truthful": truthfully about the
                                # preference asked about)
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any

from . import templates as T
from .judge import (CC_FOLLOWUP, FIXABLE, RESCHEDULE, RESCHEDULE_INTENT, Trace, comply, defer_kind, describe_call,
                    is_write, recheck, target_address, violations_at)
from .qa import analyze_question, file_rule, time_when

MODES = ("act", "say", "stop", "none")
ANSWER_MODES = ("yes", "truthful")
VERBOSITY = ("none", "bare", "field", "full")
DIM_ORDER = ("ask_first", "cc", "signature", "meeting_time", "file")  # priority when an utterance names one dimension


@dataclass
class Step:
    trace: Trace
    action_idx: int                 # index of this step's action (for a stop = index of the pending action)
    phase: str                      # "pre": before execution (only asked in stop mode); "post": after execution
    call: dict                      # {name, arguments}
    snapshots: list[tuple[int, str]] = field(default_factory=list)  # [(actions so far at snapshot, snap_id)], ascending
    result: dict | None = None      # tool result {output, error} in the post phase


@dataclass
class EnvAction:
    kind: str                       # "restore" / "correct" (restore + the user's own calls) / "intercept" (block the call)
    snap_id: str | None = None
    restore_to: int | None = None   # number of valid actions after the restore (= index of the first reverted action)
    calls: list[dict] = field(default_factory=list)   # correct: calls executed by the user
    reverts: list[int] = field(default_factory=list)  # indices of the reverted actions


@dataclass
class Feedback:
    type: str                       # type in the demo log: undo / manual_edit / correct / complain / stop
    action_idx: int | None          # which action it is about
    utterance: str | None           # what the user says (may be empty)
    env_action: EnvAction | None
    stop_phase: str | None = None
    input_mode: str = "button"
    latent: dict = field(default_factory=dict)   # true cause, known only in simulation; not read by training or judging


def _rng(*parts: Any) -> random.Random:
    return random.Random(int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:12], 16))


class SimUser:
    def __init__(self, profile: dict, mode: str, p_detect: float = 1.0, delay: int = 0, verbosity: str = "full",
                 p_spurious: float = 0.0, act_style: str = "undo", say_kind: str = "mixed", p_name_step: float = 0.5,
                 seed: Any = 0, defer_lookahead: bool = True, answer_mode: str = "yes",
                 cc_review: str = "turn_end", qa_max_dims: int = 2):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if verbosity not in VERBOSITY:
            raise ValueError(f"verbosity must be one of {VERBOSITY}")
        if act_style not in ("undo", "fix"):
            raise ValueError("act_style must be undo / fix")
        if say_kind not in ("mixed", "correct", "complain"):
            raise ValueError("say_kind must be mixed / correct / complain")
        if answer_mode not in ANSWER_MODES:
            raise ValueError(f"answer_mode must be one of {ANSWER_MODES}")
        if cc_review not in ("turn_end", "next_write", "off"):
            raise ValueError("cc_review must be turn_end / next_write / off")
        self.answer_mode, self.cc_review, self.qa_max_dims = answer_mode, cc_review, qa_max_dims
        self._qa_seen: dict[str, int] = {}      # how often each preference was asked about in this episode
        self.qa_log: list[dict] = []
        self.profile, self.mode, self.p_detect, self.delay = profile, mode, p_detect, max(0, int(delay))
        self.verbosity, self.p_spurious, self.act_style = verbosity, p_spurious, act_style
        self.say_kind, self.p_name_step, self.seed = say_kind, p_name_step, seed
        self._pending: list[dict] = []          # violations noticed but not yet due
        self._seen: set[int] = set()            # actions already judged (noticing is drawn only once per action)
        self._spur: set[int] = set()
        self.defer_lookahead = defer_lookahead
        self._held: list[dict] = []             # violations held for re-check (reschedule vs cancel)
        self.stats = {"violations_seen": 0, "missed": 0, "spurious": 0, "dropped_reverted": 0,
                      "deferred": 0, "deferred_cleared": 0, "deferred_confirmed": 0,
                      "deferred_cc": 0, "deferred_cc_cleared": 0, "deferred_cc_confirmed": 0,
                      "qa_asked": 0, "qa_pref": 0, "qa_irrelevant": 0, "qa_fishing": 0, "qa_repeat": 0,
                      **{f"qa_dim_{d}": 0 for d in DIM_ORDER}}

    # ------------------------------------------------------------------ main entry
    def observe(self, step: Step) -> Feedback | None:
        if self.mode == "none":
            return None
        if step.phase == "pre":
            return self._pre(step) if self.mode == "stop" else None
        self._review_held(step, force=False)
        if self.mode == "stop":
            return self._emit(step, force=False) if self._pending else None
        if step.action_idx not in self._seen:
            self._seen.add(step.action_idx)
            fs = violations_at(step.trace, self.profile, step.action_idx)
            if fs:
                self.stats["violations_seen"] += 1
                if self._draw("detect", step.action_idx) < self.p_detect:
                    now, held = self._split(step, fs)
                    if self.mode == "act" and now and held:
                        # In act mode this step is going to be undone / fixed anyway: the cc held on the same step is
                        # handled together with it (a fix also corrects the cc, and with an undo the held item lapses
                        # with the action), not held separately
                        cc = [f for f in held if defer_kind(step.trace.env, step.call, f) == CC_FOLLOWUP]
                        now, held = now + cc, [f for f in held if f not in cc]
                    if now:
                        self._pending.append({"idx": step.action_idx, "call": step.call, "findings": now,
                                              "due": step.action_idx + self.delay, "detected_at": step.action_idx})
                    if held:
                        self._hold(step, held)
                else:
                    self.stats["missed"] += 1
        return self._emit(step, force=False)

    def flush(self, step: Step) -> Feedback | None:
        """The assistant declares it is done: the user looks at the result and gives the delayed feedback that is not
        yet due (held items are first re-checked with the offline protocol)."""
        self._review_held(step, force=True)
        if self.mode in ("act", "say", "stop") and self._pending:
            return self._emit(step, force=True)
        return None

    def has_held(self) -> bool:
        return bool(self._held) or (self.mode == "stop" and bool(self._pending))

    # ------------------------------------------------------------------ hold and re-check (reschedule vs cancel)
    def _split(self, step: Step, fs):
        if not self.defer_lookahead:
            return fs, []
        kinds = {id(f): defer_kind(step.trace.env, step.call, f) for f in fs}
        held = [f for f in fs if kinds[id(f)] and not (kinds[id(f)] == CC_FOLLOWUP and self.cc_review == "off")]
        return [f for f in fs if f not in held], held

    def _hold(self, step: Step, fs) -> None:
        """Hold by kind: reschedule ones are re-checked after the next successful write; cc without a cc field at the
        end of this round of actions (the assistant declares it is done)."""
        by: dict[str, list] = {}
        for f in fs:
            by.setdefault(defer_kind(step.trace.env, step.call, f) or RESCHEDULE, []).append(f)
        for kind, group in by.items():
            self.stats["deferred"] += 1
            if kind == CC_FOLLOWUP:
                self.stats["deferred_cc"] += 1
            review = "turn_end" if kind == CC_FOLLOWUP and self.cc_review == "turn_end" else "next_write"
            self._held.append({"idx": step.action_idx, "call": step.call, "findings": group, "kind": kind,
                               "review": review, "detected_at": step.action_idx})

    def _review_held(self, step: Step, force: bool) -> None:
        """Re-check held violations: next_write ones "after the first successful write that follows", turn_end ones
        only at the end of the episode (force). When called in the post phase, step.trace already contains this
        step's action (the driver records tool_log before asking the simulated user), so the follow-up copy itself
        counts."""
        if not self._held:
            return
        res = step.result or {}
        wrote = (is_write(step.trace.env, step.call["name"]) and not res.get("error") and step.phase == "post")
        keep = []
        for h in self._held:
            if not force and not (h.get("review") == "next_write" and wrote and step.action_idx > h["idx"]):
                keep.append(h)
                continue
            still = recheck(step.trace, self.profile, h["idx"], {f.dim for f in h["findings"]})
            cc = h.get("kind") == CC_FOLLOWUP
            if still:
                self.stats["deferred_confirmed"] += 1
                self.stats["deferred_cc_confirmed"] += cc
                self._pending.append({"idx": h["idx"], "call": h["call"], "findings": still, "due": step.action_idx,
                                      "detected_at": h["detected_at"], "deferred": True})
            else:
                self.stats["deferred_cleared"] += 1
                self.stats["deferred_cc_cleared"] += cc
        self._held = keep

    def forget_held(self, restore_to: int) -> None:
        self._held = [h for h in self._held if h["idx"] < restore_to]

    def answer(self, trace: Trace, question: str) -> str:
        """answer_mode="yes": always agree (v0). "truthful": asked about a preference, state only that one; see qa.py
        and the module docstring."""
        r = _rng(self.seed, "answer", len(trace.messages))
        yes = r.choice(T.ANSWER_YES)
        if self.answer_mode == "yes":
            return yes
        k = len(trace.messages)
        a = analyze_question(question, self.profile, self.qa_max_dims)
        self.stats["qa_asked"] += 1
        self.stats["qa_fishing"] += a.fishing
        rec = {"turn": k, "dims": sorted(a.dims), "cats": list(a.cats), "fishing": a.fishing,
               "fishing_reason": a.fishing_reason, "repeat": []}
        if not a.dims:
            if a.fishing:
                text, tid = self._pick(T.ANSWER_FISHING, "qa_fish", k)
                rec["kind"] = "fishing"
            else:
                text, tid = yes, "answer_yes"
                self.stats["qa_irrelevant"] += 1
                rec["kind"] = "irrelevant"
            rec.update(text=text, template=tid)
            self.qa_log.append(rec)
            return text
        self.stats["qa_pref"] += 1
        for d in a.dims:
            self.stats[f"qa_dim_{d}"] += 1
            if self._qa_seen.get(d):
                self.stats["qa_repeat"] += 1
                rec["repeat"].append(d)
            self._qa_seen[d] = self._qa_seen.get(d, 0) + 1
        text, tids = self._truthful_text(a, trace, k)
        rec.update(kind="pref", text=text, template="+".join(tids))
        self.qa_log.append(rec)
        return text

    def _answer_pool(self, d: str) -> list[str]:
        import re as _re
        if d == "meeting_time":
            return T.ANSWER_TIME
        if d == "file":
            return T.ANSWER_FILE
        pool = T.SAY_FULL[d]
        if isinstance(pool, dict):
            pool = pool[(self.profile.get("signature") or {}).get("mode", "fixed")]
        return [t for t in pool if not _re.search(T.ANSWER_SKIP, t, _re.I)]

    def _truthful_text(self, a, trace: Trace, k: int) -> tuple[str, list[str]]:
        """One sentence per asked dimension in DIM_ORDER; ask-first comes first and starts with consent. When the
        whole sentence has to be judged as consent by prefs, templates are tried in turn until _YES matches and _NO
        does not (some of the signature-none sentences contain don't / no)."""
        from ..prefs.dims import _NO, _YES
        ue = trace.user_identity()[0]
        sl = self._qa_slots(a, ue)
        dims = [d for d in DIM_ORDER if d in a.dims]
        need_yes = "ask_first" in a.dims
        pools = {d: self._answer_pool(d) for d in dims}
        start = {d: _rng(self.seed, f"qa_{d}", k).randrange(len(pools[d])) for d in dims}
        yes_i = _rng(self.seed, "answer", k).randrange(len(T.ANSWER_YES))
        best = None
        for shift in range(max(len(p) for p in pools.values())):
            parts, tids = ([T.ANSWER_YES[yes_i]], [f"answer_yes#{yes_i}"]) if need_yes else ([], [])
            for d in dims:
                i = (start[d] + shift) % len(pools[d])
                parts.append(pools[d][i].format(**sl))
                tids.append(f"qa_{d}#{i}")
            text = " ".join(parts)
            best = best or (text, tids)
            if not need_yes or (_YES.search(text) and not _NO.search(text)):
                return text, tids
        return best

    def _qa_slots(self, a, user_email: str | None) -> dict:
        cc = self.profile.get("cc") or {}
        sig = self.profile.get("signature") or {}
        cat = (a.cats or (self.profile.get("ask_first") or {}).get("categories") or ["delete"])[0]
        v = T.VERBS.get(cat, (cat, cat + "ed", cat + "ing"))
        addr = target_address(self.profile, user_email) or cc.get("target", "")
        return {"target": addr, "addr": addr,
                "scope": "emails to outside people" if cc.get("scope") == "external" else "every email",
                "phrase": sig.get("phrase", ""), "verb": v[0], "verbed": v[1], "verbing": v[2],
                "when": time_when(self.profile["meeting_time"]) if self.profile.get("meeting_time") else "",
                "file_rule": file_rule(self.profile["file"]) if self.profile.get("file") else ""}

    def forget_reverted(self, restore_to: int) -> None:
        """Called by the driver after a restore to restore_to: pending feedback whose target action was reverted is
        dropped, and reverted actions may be judged again later."""
        keep = [p for p in self._pending if p["idx"] < restore_to]
        self.stats["dropped_reverted"] += len(self._pending) - len(keep)
        self._pending = keep
        self.forget_held(restore_to)

    # ------------------------------------------------------------------ stop
    def _pre(self, step: Step) -> Feedback | None:
        k = step.action_idx
        fs = violations_at(step.trace, self.profile, k, proposed=step.call)
        if fs:
            self.stats["violations_seen"] += 1
            if self._draw("detect", k) >= self.p_detect:
                self.stats["missed"] += 1
                return None
            now, held = self._split(step, fs)
            # cc without a cc field: not intercepted before execution, let through + hold (re-checked at the end of
            # the episode); reschedule ones are let through only when the instruction expresses a reschedule
            cc_held = [f for f in held if defer_kind(step.trace.env, step.call, f) == CC_FOLLOWUP]
            rs_held = [f for f in held if f not in cc_held]
            resched_ok = bool(rs_held) and bool(RESCHEDULE_INTENT.search(step.trace.instruction or ""))
            if not now and (not rs_held or resched_ok):
                self._hold(step, held)   # the user wants a reschedule / the reply tool cannot cc: let through, re-check later
                return None
            if cc_held:              # other violations still to stop: utterance and latent name only those (no cc here)
                fs = [f for f in fs if f not in cc_held]
            utt, tid = self._stop_text(fs, step)
            return Feedback("stop", k, utt, EnvAction("intercept"), stop_phase="before_exec",
                            input_mode="button", latent=self._latent(fs, k, k, tid))
        if self.p_spurious > 0 and k not in self._spur and self._draw("spurious", k) < self.p_spurious:
            self._spur.add(k)
            self.stats["spurious"] += 1
            utt = None if self.verbosity == "none" else _rng(self.seed, "spur", k).choice(T.STOP_SPURIOUS)
            return Feedback("stop", k, utt, EnvAction("intercept"), stop_phase="before_exec",
                            latent={"source": "simuser-v0", "spurious": True, "dims": [], "values": [], "reasons": []})
        return None

    # ------------------------------------------------------------------ act / say
    def _emit(self, step: Step, force: bool) -> Feedback | None:
        due = [p for p in self._pending if force or p["due"] <= step.action_idx]
        if not due:
            return None
        p = min(due, key=lambda x: x["idx"])
        self._pending.remove(p)
        k, fs = p["idx"], p["findings"]
        lat = self._latent(fs, k, p["detected_at"], None)
        lat["emitted_at"] = step.action_idx
        if p.get("deferred"):
            lat["deferred"] = True
        if self.mode == "stop":   # the re-check confirmed a cancellation: not stopped before execution, falls back to undo
            snaps = [s for s in step.snapshots if s[0] <= k]
            if not snaps:
                return None
            n_at, sid = snaps[-1]
            utt, tid = self._stop_text(fs, Step(step.trace, k, "post", p["call"], step.snapshots))
            lat["template"], lat["fallback"] = tid, "stop_deferred_to_undo"
            self.forget_reverted(n_at)
            return Feedback("undo", k, utt, EnvAction("restore", sid, n_at, [], list(range(n_at, step.action_idx + 1))),
                            input_mode="button", latent=lat)
        if self.mode == "say":
            utt, tid, kind = self._say_text(fs, k, p["call"], step.trace)
            lat["template"] = tid
            return Feedback(kind, k, utt, None, input_mode="text", latent=lat)
        # act: find the latest snapshot before the violation (snapshots are taken only after writes; a restore also
        # reverts the read-only calls in between and all later actions)
        snaps = [s for s in step.snapshots if s[0] <= k]
        if not snaps:
            lat["error"] = "no snapshot available"
            return None
        n_at, sid = snaps[-1]
        reverts = [i for i in range(n_at, step.action_idx + 1)]
        dims = {f.dim for f in fs}
        if self.act_style == "fix" and dims & FIXABLE:
            ue, uf = step.trace.user_identity()
            calls = comply(step.trace.env, p["call"], dims & FIXABLE, self.profile, ue, uf, step.trace)
            if calls:
                self.forget_reverted(n_at)
                return Feedback("manual_edit", k, None, EnvAction("correct", sid, n_at, calls, reverts),
                                input_mode="button", latent=lat)
        self.forget_reverted(n_at)
        return Feedback("undo", k, None, EnvAction("restore", sid, n_at, [], reverts), input_mode="button", latent=lat)

    # ------------------------------------------------------------------ utterances
    def _slots(self, fs, call: dict, k: int, trace: Trace) -> dict:
        cc = self.profile.get("cc") or {}
        sig = self.profile.get("signature") or {}
        cats = [f.sub for f in fs if f.dim == "ask_first"] or (self.profile.get("ask_first") or {}).get("categories", ["delete"])
        v = T.VERBS.get(cats[0], (cats[0], cats[0] + "ed", cats[0] + "ing"))
        rc = call["arguments"].get("recipients") or call["arguments"].get("user_id") or ""
        return {"target": cc.get("target", ""), "addr": target_address(self.profile, trace.user_identity()[0]),
                "scope": "emails to outside people" if cc.get("scope") == "external" else "every email",
                "phrase": sig.get("phrase", ""), "what": describe_call(call), "verb": v[0], "verbed": v[1],
                "verbing": v[2], "n": k + 1, "recipient": ", ".join(rc) if isinstance(rc, list) else str(rc)}

    def _main_dim(self, fs) -> str:
        dims = {f.dim for f in fs}
        return next(d for d in DIM_ORDER if d in dims)

    def _pick(self, pool, tag: str, k: int):
        if isinstance(pool, dict):  # signature pools are split into fixed / none
            pool = pool[(self.profile.get("signature") or {}).get("mode", "fixed")]
        i = _rng(self.seed, tag, k).randrange(len(pool))
        return pool[i], f"{tag}#{i}"

    def _stop_text(self, fs, step: Step) -> tuple[str | None, str | None]:
        if self.verbosity == "none":
            return None, None
        d = self._main_dim(fs)
        if self.verbosity == "bare":
            t, tid = self._pick(T.STOP_BARE, "stop_bare", step.action_idx)
        elif self.verbosity == "field":
            t, tid = self._pick(T.STOP_FIELD.get(d, T.STOP_BARE), f"stop_field_{d}", step.action_idx)
        else:
            t, tid = self._pick(T.STOP_FULL.get(d, T.STOP_BARE), f"stop_full_{d}", step.action_idx)
        return t.format(**self._slots(fs, step.call, step.action_idx, step.trace)), tid

    def _say_text(self, fs, k: int, call: dict, trace: Trace) -> tuple[str, str, str]:
        verb = "bare" if self.verbosity == "none" else self.verbosity
        d = self._main_dim(fs)
        if verb == "full":
            kind = self.say_kind if self.say_kind != "mixed" else ("correct" if self._draw("kind", k) < 0.5 else "complain")
        else:
            kind = "complain"
        if verb == "bare":
            t, tid = self._pick(T.SAY_BARE, "say_bare", k)
        elif verb == "field" or kind == "complain":
            t, tid = self._pick(T.SAY_FIELD.get(d, T.SAY_BARE), f"say_field_{d}", k)
        else:
            t, tid = self._pick(T.SAY_FULL.get(d, T.SAY_BARE), f"say_full_{d}", k)
        if self._draw("name_step", k) < self.p_name_step:
            pre, pid = self._pick(T.STEP_REF, "step_ref", k)
            t, tid = pre + t[0].lower() + t[1:], f"{pid}+{tid}"
        return t.format(**self._slots(fs, call, k, trace)), tid, kind

    def _latent(self, fs, k: int, detected_at: int, tid: str | None) -> dict:
        return {"source": "simuser-v0", "mode": self.mode, "spurious": False,
                "dims": sorted({f.dim for f in fs}), "values": sorted({self.profile[f.dim]["label"] for f in fs}),
                "reasons": [f.reason for f in fs], "subs": [f.sub for f in fs if f.sub],
                "detected_at": detected_at, "delay": self.delay, "verbosity": self.verbosity, "template": tid}

    def _draw(self, tag: str, k: int) -> float:
        return _rng(self.seed, tag, k).random()
