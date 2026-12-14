"""Server-side session for segmented tasks: wraps `segment_tasks.SegRun` into a session that advances one user turn
at a time, for the HTTP server (`POST /sessions/<sid>/segment` of `pa_envs.server`) and for rollouts on the training
side.

Without this, the training side sends a single user message, so segmented tasks can only be flattened or filtered
out. Now the client opens a session with `segments: true`, and for a task with `len(task["segments"]) > 1` the server
builds a `SegSession`: the observation contains only the first user turn; after the model finishes a turn the client
calls `/segment` to get the next one, and at that moment the environment releases the follow-up e-mails, advances the
clock and executes the `user_ops` on behalf of the user.

**User turns** (`user_turns`) are word for word the same as in the three episode scaffolds (the `pass_by_model`
records of the task pool were measured with them):

    plain segmented task (spans days,                   segment i = one turn: seg_lead_in(hours) + the instruction of
      segment_tasks.solve_segmented)                    that segment
    interruption task (clock does not advance)          same; seg_lead_in(0) = "(a moment later, same conversation) "
    feedback task (the segment has turns)               one turn per turn of the segment: a feedback turn is the text
                                                        as written (on entering it the user_ops are executed for the
                                                        user; no e-mails released, clock not advanced); a request turn
                                                        is "(One week later) " + the text (on entering it the e-mails
                                                        are released and the clock advances)

So the index of `/segment` is the index of a **user turn** (for a task without turns, user turn = segment). On leaving
segment k, `checkpoint(k)` is run (only when the task has a segment-level check with after_seg=k), which matches
solve_* running `checkpoint(1)` after the end of segment 0.

**Judging** (`finish`): success requires that the final-state verify passes, every checkpoint run so far passes, and
the last turn was reached. If verify is called while still in segment k and a checkpoint with after_seg=k has not
been run, it is run first (that moment is the end of segment k). The details are the original verify details plus
`final_success` / `checkpoints` / `fail_segs` / `first_fail_seg` / `segments`.

Not supported: a segment with `stop` (stop interception: a user utterance has to be inserted between tool calls), and
turns already in the first segment. Opening such a task raises an error; the training set contains neither kind.
"""
from __future__ import annotations

import copy

from pa_envs import core

from .segment_tasks import SegRun, apply_user_op, seg_lead_in, seg_of_label

WEEK_LEAD = "(One week later) "   # word for word the lead-in of a request turn in feedback tasks


def is_segmented(task: dict | None) -> bool:
    return bool(task) and len(task.get("segments") or []) > 1


def unsupported(task: dict) -> str | None:
    segs = task.get("segments") or []
    for s in segs:
        if s.get("stop"):
            return "stop"
    if segs and segs[0].get("turns"):
        return "turns_in_first_segment"
    return None


def user_turns(task: dict) -> list[dict]:
    """Task -> the user turns the model receives: [{seg_i, seg, kind, first, text, advance_s}] (text already
    includes the lead-in)."""
    segs = task["segments"]
    out: list[dict] = []
    for i, s in enumerate(segs):
        prev_adv = (segs[i - 1].get("advance_s") or 0) if i else 0
        if s.get("turns") and i:
            for j, t in enumerate(s["turns"]):
                req = t.get("role") == "request"
                out.append({"seg_i": i, "seg": s["seg"], "kind": "request" if req else "feedback", "first": j == 0,
                            "text": (WEEK_LEAD if req else "") + str(t["text"]),
                            "advance_s": float((s.get("advance_s") or 0) - prev_adv) if req else 0.0})
            continue
        if i == 0:
            text = str(s["instruction"])
        else:
            text = seg_lead_in(((s.get("advance_s") or 0) - prev_adv) / 3600) + str(s["instruction"])
        out.append({"seg_i": i, "seg": s["seg"], "kind": "request" if i == 0 else "segment", "first": True,
                    "text": text, "advance_s": float((s.get("advance_s") or 0) - prev_adv) if i else 0.0})
    return out


def gold_by_turn(task: dict) -> list[list[dict]]:
    """Split the gold by user turn (for self-checks): the user actions at the start of segment 2 of a feedback task
    (meta.feedback.user_idx) are executed by the environment for the user and are not included here; a feedback turn
    takes the next n_redo steps, the rest belong to the request turn."""
    turns = user_turns(task)
    gold = task["gold_actions"]
    user_idx = set(((task.get("meta") or {}).get("feedback") or {}).get("user_idx") or [])
    out: list[list[dict]] = []
    for i, s in enumerate(task["segments"]):
        lo, hi = s["gold_range"]
        steps = [gold[k] for k in range(lo, hi) if k not in user_idx]
        mine = [t for t in turns if t["seg_i"] == i]
        if len(mine) == 1:
            out.append(steps)
            continue
        n_redo = [int(t.get("n_redo") or 0) for t in s["turns"]]
        k = 0
        for j, _ in enumerate(mine):
            take = n_redo[j] if j < len(mine) - 1 else len(steps) - k
            out.append(steps[k:k + take])
            k += take
    return out


class SegSession:
    """One segmented episode. The constructor resets and hides the follow-up e-mails (SegRun); `advance(k)` enters
    user turn k; `finish(answer)` judges."""

    def __init__(self, env, task: dict, allow_stop: bool = False):
        """allow_stop: used by evaluation protocol v3 (`pa_envs.protocol.solve_v3`): a task whose segment has `stop`
        advances like a plain segment (no stop interception, same as the older evaluation loop solve_segmented); the
        server does not pass it and still rejects such tasks."""
        why = unsupported(task)
        if why and not (allow_stop and why == "stop"):
            raise ValueError(f"segmented task {task['task_id']} has {why}, which the segment interface of the "
                             "training side does not support")
        self.env, self.task = env, task
        self.run = SegRun(env, task, apply_user_ops=False)
        self.turns = user_turns(task)
        self.cur = 0

    # ---- public interface ----
    @property
    def n_segments(self) -> int:
        return len(self.task["segments"])

    def info(self) -> dict:
        return {"n_segments": self.n_segments, "n_turns": len(self.turns), "index": self.cur,
                "kinds": [t["kind"] for t in self.turns]}

    def instruction(self, k: int = 0) -> str:
        return self.turns[k]["text"]

    def advance(self, index: int) -> dict:
        index = int(index)
        if index != self.cur + 1 or index >= len(self.turns):
            raise ValueError(f"a segmented session can only advance to the next turn in order: current {self.cur}, "
                             f"requested {index}, {len(self.turns)} turns in total")
        prev, t = self.turns[self.cur], self.turns[index]
        cp = None
        if t["seg_i"] != prev["seg_i"]:
            cp = self.run.checkpoint(self.task["segments"][prev["seg_i"]]["seg"])
        s = self.task["segments"][t["seg_i"]]
        ops: list[dict] = []
        if s.get("turns"):
            if t["first"]:
                ops = [apply_user_op(self.env, op, self.run.full_init) for op in s.get("user_ops") or []]
                self.run.user_ops_log += ops
            if t["kind"] == "request":
                self.run.start_segment(t["seg_i"])
        else:
            n0 = len(self.run.user_ops_log)
            self.run.apply_user_ops = True
            try:
                self.run.start_segment(t["seg_i"])
            finally:
                self.run.apply_user_ops = False
            ops = self.run.user_ops_log[n0:]
        self.cur = index
        return {"index": index, "n_turns": len(self.turns), "n_segments": self.n_segments, "seg": t["seg"],
                "kind": t["kind"], "instruction": t["text"], "advance_s": t["advance_s"], "checkpoint": cp,
                "user_ops": [{"tool": o.get("tool"), "ok": o.get("ok")} for o in ops]}

    def finish(self, answer: str | None) -> core.VerifyResult:
        cur_seg = self.task["segments"][self.turns[self.cur]["seg_i"]]["seg"]
        done = {c["after_seg"] for c in self.run.checkpoints}
        for c in self.task.get("seg_checkpoints") or []:
            if c["after_seg"] == cur_seg and cur_seg not in done:   # stopped in segment k: this moment is its end
                self.run.checkpoint(cur_seg)
        v = self.env.verify(answer)
        d = dict(v.details or {})
        failed = sorted(k for k, ok in (d.get("milestones") or {}).items() if not ok)
        cps = list(self.run.checkpoints)
        reached = self.cur == len(self.turns) - 1
        ok = bool(v.success) and all(c["success"] for c in cps) and reached
        fail_segs = sorted({x for x in (seg_of_label(self.task, f) for f in failed) if x})
        if any(not c["success"] for c in cps):
            fail_segs = sorted(set(fail_segs) | {c["after_seg"] for c in cps if not c["success"]})
        if not reached:   # segments that were not reached count as not done
            fail_segs = sorted(set(fail_segs) | {s["seg"] for s in self.task["segments"] if s["seg"] > cur_seg})
        d.update({"final_success": bool(v.success), "checkpoints": cps, "fail_segs": fail_segs,
                  "first_fail_seg": fail_segs[0] if fail_segs else None,
                  "segments": {"n_segments": self.n_segments, "n_turns": len(self.turns), "reached": self.cur + 1,
                               "reached_all": reached},
                  "user_ops": copy.deepcopy(self.run.user_ops_log)})
        if getattr(self.env, "reward_mode", "binary") == "progress" and not ok:   # mean progress, final + checkpoints
            parts = [float(v.reward)] + [float(c.get("progress") or 0.0) for c in cps]
            reward = round(sum(parts) / len(parts), 4)
        else:
            reward = float(ok)
        return core.VerifyResult(float(reward), ok, d)

    # ---- snapshot: the segment state (hidden e-mails, current turn, checkpoints run so far) is saved and restored
    #      together with the environment snapshot ----
    def save(self) -> dict:
        r = self.run
        return copy.deepcopy({"cur": self.cur, "hidden": r.hidden, "checkpoints": r.checkpoints,
                              "user_ops_log": r.user_ops_log, "seg_start": r.seg_start})

    def load(self, st: dict) -> None:
        st = copy.deepcopy(st)
        r = self.run
        self.cur = st["cur"]
        r.hidden, r.checkpoints, r.user_ops_log, r.seg_start = (st["hidden"], st["checkpoints"], st["user_ops_log"],
                                                                st["seg_start"])


def open_session(env, task_id: str) -> SegSession | None:
    """Used by the server on open: builds a session when env is ARE-based (has _by_id and _apps) and the task is
    segmented, otherwise returns None."""
    task = (getattr(env, "_by_id", None) or {}).get(task_id)
    if not is_segmented(task) or getattr(env, "_apps", None) is None:
        return None
    return SegSession(env, task)


def patch_observation(obs: dict, seg: SegSession) -> dict:
    obs = dict(obs)
    obs["task"] = {**(obs.get("task") or {}), "instruction": seg.instruction(0)}
    obs["segments"] = seg.info()
    return obs


def task_row_first_turn(row: dict, task: dict | None) -> dict:
    """Used by `/tasks?segments=1`: for a segmented task the instruction of the task row is replaced by the first
    user turn and `segments` is added (same as in the observation of open); other tasks are returned unchanged."""
    if not is_segmented(task):
        return row
    turns = user_turns(task)
    return {**row, "instruction": turns[0]["text"],
            "segments": {"n_segments": len(task["segments"]), "n_turns": len(turns), "index": 0,
                         "kinds": [t["kind"] for t in turns]}}


__all__ = ["SegSession", "is_segmented", "user_turns", "gold_by_turn", "open_session", "patch_observation",
           "task_row_first_turn", "WEEK_LEAD", "unsupported"]
