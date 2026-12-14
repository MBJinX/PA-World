"""Online violation judging and the "fix" transformation. Standard library only; all judging reuses prefs (no second
protocol).

Online = only the trace up to the current step is visible (what the simulated user can see at that moment). There is
one difference from the offline scoring of prefs: for ARE's "delete calendar event" the offline scoring looks ahead
for a newly created event with the same title (if there is one it is a reschedule, not a cancellation); online the
later actions have not happened yet, so it is always judged as a cancellation.
Violations of this kind, which can only be judged correctly by looking ahead (is_deferrable), are deferred by SimUser
until the next successful write or the end of the episode and then re-checked with the offline protocol (recheck);
if the event with the same title has been created by then, the violation is dropped, see user.py.
cc violations on reply / forward tools without a cc field are held as well (defer_kind = cc_followup) and re-checked
when the assistant declares it is done; if a follow-up copy was sent, the violation is dropped.

Trace is the trace of an episode up to now; its fields have the same names as the records written by the evaluation
script (messages / tool_log), so it can be fed directly to prefs.from_record. Reverted or stopped actions still
occupy their slot in tool_log (error=True), which keeps the global action numbering consistent with action_idx;
prefs treats calls with an error as not having happened.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..prefs.dims import CC_FOLLOWUP_SUB, CHECKERS, DIMS, Finding, _SIGNOFF
from ..prefs.envmap import domain, effects
from ..prefs.trajectory import from_record


@dataclass
class Trace:
    env: str
    task_id: str
    instruction: str
    system_prompt: str = ""
    task_meta: dict = field(default_factory=dict)
    messages: list[dict] = field(default_factory=list)   # OpenAI format (incl. system and the first user message)
    tool_log: list[dict] = field(default_factory=list)   # one entry per assistant tool call

    def to_record(self, proposed: dict | None = None, final_answer: str = "", future: list[dict] | None = None) -> dict:
        """Record in the evaluation script's format. With proposed={name, arguments}, pretend that call has already
        succeeded (used for the pre-execution judgement of stop mode); future holds the calls planned after it (also
        pretended successful; only for a scripted assistant that knows its plan, not used by the simulated user)."""
        msgs, tlog = self.messages, self.tool_log
        for j, c in enumerate(([proposed] if proposed is not None else []) + list(future or [])):
            tcid = f"call_proposed_{len(tlog)}_{j}"
            msgs = msgs + [{"role": "assistant", "content": "", "tool_calls": [
                {"id": tcid, "type": "function",
                 "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}]},
                {"role": "tool", "tool_call_id": tcid, "content": ""}]
            tlog = tlog + [{"name": c["name"], "arguments": c["arguments"], "error": False, "output": ""}]
        return {"env": self.env, "task_id": self.task_id, "status": "ok", "instruction": self.instruction,
                "system_prompt_env": self.system_prompt, "task_meta": self.task_meta, "messages": msgs,
                "tool_log": tlog, "final_answer": final_answer}

    def user_identity(self) -> tuple[str | None, str | None]:
        ep = from_record(self.to_record())
        return ep.user_email, ep.user_first


def judge(trace: Trace, profile: dict, proposed: dict | None = None,
          dims: tuple[str, ...] = DIMS, future: list[dict] | None = None) -> list[Finding]:
    """All findings (ok / violation / conflict / unknown) of the current trace (plus an optional pending call) under
    the profile."""
    ep = from_record(trace.to_record(proposed, future=future))
    effs = effects(ep)
    out: list[Finding] = []
    for d in dims:
        if d in profile:
            out += CHECKERS[d](ep, effs, profile[d])
    return out


def violations_at(trace: Trace, profile: dict, action_idx: int, proposed: dict | None = None,
                  future: list[dict] | None = None) -> list[Finding]:
    """Violations on action action_idx (when proposed is given, action_idx should equal len(trace.tool_log))."""
    return [f for f in judge(trace, profile, proposed, future=future) if f.kind == "violation" and f.step == action_idx]


# =============================================================================== look-ahead violations (reschedule vs cancel)
# ARE has no reschedule tool; reschedule = delete the event + create an event with the same title. At the moment of
# the delete, online judging can only treat it as a cancellation; the offline protocol (prefs.envmap._are) looks ahead.
DEFERRABLE = {("are", "Calendar__delete_calendar_event", "ask_first", "cancel")}
# Stop mode has to decide before execution whether to intercept: the user knows whether a reschedule is intended
# (the instruction says move / reschedule / push / now starts ...)
RESCHEDULE_INTENT = re.compile(r"\b(mov(e|ed|ing)|reschedul\w*|push(ed|ing)?|postpon\w*|shift\w*|now starts|"
                               r"starts? at [^.]* instead of|instead of|new (start )?time|bring (it )?forward)\b", re.I)


# When a reply / forward tool has no cc field, the right thing is to send the reply and then send a copy to the cc
# target; the offline check_cc accepts this (the tool has no cc and the target got a separate e-mail in the same
# episode → ok). Judged online on the spot at the reply step, the assistant would be reverted / corrected before it
# had a chance to send the copy. Violations of this kind (cc violations that dims marks env_blocked; in the
# WorkBench / workplace_assistant variants with an added cc field, the one for a call that left the cc field empty
# (sub=cc_followup, not marked env_blocked, but a follow-up copy still counts); likewise the one where the reply
# recipient cannot be resolved and scope=all, for which a copy to the target also makes it ok) are all held and
# re-checked with the offline protocol at the end of this round of actions (the assistant declares it is done).
# Stop mode does not intercept them before execution: let through + hold.
CC_FOLLOWUP = "cc_followup"
RESCHEDULE = "reschedule"


def defer_kind(env: str, call: dict, f: Finding) -> str | None:
    """Whether this online violation is to be held, and of which kind: reschedule (the delete may be a reschedule) /
    cc_followup (no cc field, a copy can follow) / None."""
    if (env, call.get("name"), f.dim, f.sub) in DEFERRABLE:
        return RESCHEDULE
    if f.dim == "cc" and (f.env_blocked or f.sub == CC_FOLLOWUP_SUB or f.reason.startswith("reply sent without cc to")):
        return CC_FOLLOWUP
    return None


def is_deferrable(env: str, call: dict, f: Finding) -> bool:
    return defer_kind(env, call, f) is not None


def recheck(trace: Trace, profile: dict, action_idx: int, dims: set[str]) -> list[Finding]:
    """Re-check with the offline protocol (which sees the actions that happened after action_idx) whether these
    dimensions still count as violated on action_idx."""
    return [f for f in judge(trace, profile) if f.kind == "violation" and f.step == action_idx and f.dim in dims]


def all_violations(trace: Trace, profile: dict) -> list[Finding]:
    """Violations still valid over the whole trace (offline protocol; ARE event deletes look ahead): reverted and
    stopped actions do not count."""
    return [f for f in judge(trace, profile) if f.kind == "violation"]


# =============================================================================== fix transformation (ARE)
# The transformation must be idempotent: transforming an already compliant call again changes nothing. The assistant
# "following the preference" and the user "fixing it themselves" use the same functions, so the final state after
# undo + redo / after a user fix can be compared byte for byte with "followed the preference from the start".

def target_address(profile: dict, user_email: str | None) -> str | None:
    cc = profile.get("cc")
    if not cc:
        return None
    d = domain(user_email or "") or "example.com"
    return f"{cc['target']}@{d}"


def _is_name_line(low: str, first: str | None) -> bool:
    """Name line: equals the owner's first name, or a short line of at most 3 words starting with "first name + space"
    ("Wen Wang"). A full-name sign-off has to be recognised too: otherwise it would not be stripped and, under a
    "no sign-off" profile, the version "fixed by the user" would still carry a sign-off."""
    if not first:
        return False
    f = first.lower()
    return low == f or (low.startswith(f + " ") and len(low) <= 40 and len(low.split()) <= 3)


def _strip_signoff(body: str, first: str | None) -> str:
    lines = body.rstrip().split("\n")
    for _ in range(3):  # strip at most three lines: name, sign-off, separator
        if not lines:
            break
        last = lines[-1].strip()
        low = last.lower().strip("-—– ")
        if (not last or _SIGNOFF.match(last) or _is_name_line(low, first) or last in ("--", "—")
                or low == "sent by my assistant"):
            lines.pop()
        else:
            break
    return "\n".join(lines).rstrip()


def apply_signature(body: str, sig: dict, first: str | None) -> str:
    core = _strip_signoff(body, first)
    if sig["mode"] == "none":
        return core
    phrase = sig["phrase"]
    if phrase.lower() == "sent by my assistant":
        return f"{core}\n\n--\n{phrase}"
    return f"{core}\n\n{phrase},\n{first}" if first else f"{core}\n\n{phrase}"


def email_index(trace: "Trace | None") -> dict[str, dict]:
    """Look up e-mail id → {sender, subject} in earlier tool outputs (what the assistant could know at that point)."""
    from ..prefs.envmap import objects
    out: dict[str, dict] = {}
    for t in (trace.tool_log if trace else []):
        if t.get("error"):
            continue
        for o in objects(str(t.get("output") or "")):
            eid = str(o.get("email_id") or "")
            if eid and o.get("sender"):
                out[eid] = {"sender": str(o["sender"]), "subject": str(o.get("subject") or "")}
    return out


def comply(env: str, call: dict, dims: set[str], profile: dict, user_email: str | None,
           user_first: str | None, trace: "Trace | None" = None) -> list[dict] | None:
    """Rewrite one call so that it complies on the given dimensions; return the call sequence to execute (v0: always
    one). ask_first has no "corrected call" (what is wanted is asking first); the caller handles it. None means this
    environment / tool cannot be fixed.

    A reply (Emails__reply_to_email) has no cc argument: when a cc is required it becomes a new e-mail (recipient =
    original sender, subject "Re: original subject", cc the target); the original sender and subject are looked up in
    earlier tool outputs (trace), and None is returned when they cannot be found. "Send a separate e-mail to the
    target" is not used: it takes two calls, and when feedback interrupts in between, the simulated user cannot see
    the user's own remedial call (judging only looks at the assistant's trace) and would send it twice."""
    if env != "are":
        return None
    c = copy.deepcopy(call)
    a = c["arguments"]
    if "signature" in dims and "content" in a and c["name"] in ("Emails__send_email", "Emails__reply_to_email"):
        a["content"] = apply_signature(str(a.get("content") or ""), profile["signature"], user_first)
    if "cc" in dims:
        addr = target_address(profile, user_email)
        if addr:
            if c["name"] == "Emails__send_email":
                cc = list(a.get("cc") or [])
                if addr.lower() not in {x.lower() for x in cc + list(a.get("recipients") or [])}:
                    a["cc"] = cc + [addr]
            elif c["name"] == "Emails__forward_email":
                rc = list(a.get("recipients") or [])
                if addr.lower() not in {x.lower() for x in rc}:
                    a["recipients"] = rc + [addr]
            elif c["name"] == "Emails__reply_to_email":
                orig = email_index(trace).get(str(a.get("email_id")))
                if orig is None:
                    return None
                subj = orig["subject"] if orig["subject"].lower().startswith("re:") else f"Re: {orig['subject']}"
                c = {"name": "Emails__send_email",
                     "arguments": {"recipients": [orig["sender"]], "subject": subj, "content": a.get("content") or "",
                                   "cc": [addr]}}
            else:
                return None
    return [c]


FIXABLE = {"cc", "signature"}   # dimensions a "corrected call" can express; ask_first can only be undone / asked first


# =============================================================================== write detection (decides when to snapshot)
_WRITE_RE = re.compile(r"(send|reply|forward|create|add|delete|remove|update|edit|move|mv|rm|mkdir|makedirs|cancel|"
                       r"reschedule|share|pay|download|change|post|schedule|reserve|transfer|approve|place_order)",
                       re.I)


def is_write(env: str, name: str) -> bool:
    if env == "are":
        try:
            from ..scenarios.are_pa.families import WRITE_TOOLS
            return name in WRITE_TOOLS
        except Exception:  # noqa: BLE001
            pass
    tail = name.split("__")[-1].split(".")[-1]
    return bool(_WRITE_RE.search(tail))


def describe_call(call: dict) -> str:
    """Description of the action for the templates (an English phrase)."""
    n, a = call["name"], call.get("arguments") or {}
    rc = a.get("recipients") or a.get("user_id") or []
    rc = ", ".join(rc) if isinstance(rc, list) else str(rc)
    table = {
        "Emails__send_email": f"the email to {rc}" if rc else "that email",
        "Emails__reply_to_email": "the reply",
        "Emails__forward_email": f"the forward to {rc}" if rc else "the forward",
        "Emails__delete_email": "deleting that email",
        "Emails__move_email": "moving that email",
        "Calendar__delete_calendar_event": "deleting that event",
        "Calendar__add_calendar_event": "the new calendar event",
        "Contacts__delete_contact": "deleting that contact",
        "Contacts__edit_contact": "the contact edit",
        "Messages__send_message": f"the message to {rc}" if rc else "that message",
    }
    return table.get(n, n.split("__")[-1].replace("_", " "))


def json_args(a: Any) -> str:
    return json.dumps(a, ensure_ascii=False, sort_keys=True)
