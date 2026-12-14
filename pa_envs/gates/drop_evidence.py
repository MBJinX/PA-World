"""Automatic exception to gate 2's rule "checks may only be added, never removed".

The original rule: compared with the parent task / with the state before a patch, the number of checks may only
grow, never shrink (so that "fixing a task" cannot mean "deleting checks to make it easier"). In practice this
blocks a real need: the paraphrase probe finds that the judge checks an intermediate value the task instruction
never asked for, and the only fix is to delete that regex. The rule is therefore: **removing a check requires
automatic evidence**. All four items below must hold; each is verified by code, and a human explanation is not
accepted:

    audit_not_required   Machine evidence that "the task instruction does not require this check": a
                         drop_unrequired positive example from the probe (the judge rejected a text that omits
                         the value) and the value is not named anywhere in the task instruction
                         (gate_paraphrase.fact_named is false); or the gate 4 audit quotes the label of the same
                         check and says the task instruction does not require it.
    gold_replay_pass     After the removal gold still gets full marks (removing a check cannot break the judging
                         of the reference solution, so this always holds; it is kept as a hard threshold).
    negatives_blocked    After the removal the no-op still scores 0, and none of the paraphrase probe's negative
                         examples (negated sentence / swapped fact) gets through, i.e. removing the check did not
                         make the judge more lenient.
    version_record       A version record is kept: which check changed, the grounds, the source file, the time.

The caller collects the evidence in the shape produced by `evidence_for_drops`; `verify_drops` returns
(allowed?, verification result per item). When gate 2 (gates.gate.static_checks / gates.gate_harden.check_patch)
receives verified evidence it no longer records checks_decreased / fewer_checks; it records
`checks_decreased_allowed:<number removed>` instead and requires the caller to write the evidence into the task's
meta.check_drops.
"""
from __future__ import annotations

from typing import Any

REQUIRED = ("audit_not_required", "gold_replay_pass", "negatives_blocked", "version_record")


def evidence_for_drops(drops: list[dict], *, gold_ok: bool, noop_ok: bool, probe_after: dict,
                       audit_quotes: dict[str, str] | None = None, source: str = "", created: str = "") -> dict:
    """Build one evidence record. drops: each item is {label, regex, fact?, named_in_instruction?, how?} (the
    drop_expect patches of gate_paraphrase). gold_ok: the gold replay still gets full marks after the removal;
    noop_ok: the no-op still scores 0 after the removal; probe_after: the probe_task result re-run after the
    removal."""
    quotes = audit_quotes or {}
    not_required = []
    for d in drops:
        why = None
        probe_drop = str(d.get("how") or "").startswith("drop_unrequired") or (d.get("op") == "drop_expect" and d.get("fact"))
        if d.get("named_in_instruction") is False and probe_drop:
            why = f"probe:drop_unrequired:{d.get('fact') or d.get('how')} (the task instruction does not name this value; a correct paraphrase that omits it was rejected by this regex)"
        elif d.get("label") in quotes:
            why = f"audit:{quotes[d['label']][:200]}"
        not_required.append({"label": d.get("label"), "regex": d.get("regex"), "fact": d.get("fact"), "why": why})
    loose = [{"label": t["label"], "how": n.get("how"), "text": n["text"][:200]}
             for t in (probe_after or {}).get("targets") or [] for n in t["too_loose"]]
    return {"drops": drops,
            "audit_not_required": not_required,
            "gold_replay_pass": bool(gold_ok),
            "negatives_blocked": bool(noop_ok) and not loose,
            "negatives_still_loose": loose,
            "version_record": {"source": source, "created": created,
                               "changes": [{"label": d.get("label"), "regex": d.get("regex")} for d in drops]}}


def verify_drops(evidence: dict | None, n_dropped: int = 0) -> tuple[bool, dict]:
    """Allow the removal only when all four items hold. Returns (ok, result per item)."""
    e = evidence or {}
    res: dict[str, Any] = {}
    nr = e.get("audit_not_required") or []
    res["audit_not_required"] = bool(nr) and all(x.get("why") for x in nr) and len(nr) >= max(1, n_dropped)
    res["gold_replay_pass"] = e.get("gold_replay_pass") is True
    res["negatives_blocked"] = e.get("negatives_blocked") is True
    vr = e.get("version_record") or {}
    res["version_record"] = bool(vr.get("source")) and bool(vr.get("changes"))
    res["missing"] = [k for k in REQUIRED if not res.get(k)]
    return not res["missing"], res
