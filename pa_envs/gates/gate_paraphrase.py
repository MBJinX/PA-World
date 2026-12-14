"""Gate 4 "paraphrase probe": test directly against the judge, with a set of paraphrases, whether a content regex is
"too strict" or "too loose".

The problem: the content regexes that the task generator writes for replies / text messages accept only one wording
(`booked`, `15:00`, `confirm`), so a model that writes more naturally is judged wrong; in one measured batch all 12 of
12 failures of Qwen3.8-27B and all 4 of 4 failures of a strong model were on content regexes alone. In the other
direction, once a regex is widened to keywords only, a negated sentence such as "I couldn't cancel…" passes too (in
one measured run this alone took a strong model's "fixed correctly" count from 16 to 10 out of 20). The LLM audit of
gate 4 can only "say" that a regex is too strict; it cannot say reliably which regex or for which sentence, so the
revision loop cannot use it.

How the probe works: for every check with a content test (`content` of an added email / message, `content` of an ext
record, `answer.any`),
    1. find the original text written by the gold step (label `s<k>_` → content / subject of gold_actions[k]) and
       compute the **facts this message must carry** (those named by the regexes plus those named in the sentences of
       the task instruction that describe this message: times, dates, numbers, paths, codes, names);
    2. generate the paraphrase set: positives = the same thing said differently (synonyms, 12/24-hour clock, date
       formats, word order, greetings, curly quotes, number spelling, Chinese / English), negatives = the same words
       with a different meaning (negation / did not succeed / not yet / one required number changed); two sources:
         B templates (`template_variants`, CPU only); A a strong model (`llm_variants`, an API model or a local one);
    3. self-check: a positive must keep all required facts (times in any format, dates in any format, numbers as
       digits or English number words, names / paths / codes literally); a negative must carry a negation cue or
       change one required fact; the rest are dropped and counted (`dropped_pos` / `dropped_neg`);
    4. judge by the verifier's protocol (email = subject+"\\n"+body, text message = content, ext = the record JSON;
       every regex must match with `re.search(re.I)`; for an answer one match is enough): a positive that misses →
       `brittle_wording` (which regex, which paraphrase); a negative that passes → `loose_wording` (which negated
       sentence was let through);
    5. design C only gives a "fix hint" and does not touch the task: recompile this check by widening it with
       `compile.semantic_pattern` and adding the negation guard, verify the same paraphrase set again, and tell the
       revision loop whether it "passes after recompiling" (`fix_hint`). The probe does **not** put a widened regex
       into the task automatically (that would loosen the judge).

Sources: the "concrete message value check" and counterfactual probe of WildAWM; the two-ended gate of Skill2Env
("reference solution scores full marks / no-op scores 0"; here the two ends are "all paraphrases pass / all negations
fail"); the INV / DIR tests of CheckList (Ribeiro 2020): invariance under paraphrase, direction reversal under
negation. semantic_pattern is the widening route and the probe is the acceptance route; the two work together.

Hooked into gate 4: `gate_audit.audit_tasks(..., paraphrase=True)` (on by default; the environment variable
PA_WORLD_GATE_PARAPHRASE=0 turns it off). The probe's problems are merged into the gate 4 problems; for segmented tasks
they carry seg / label and `revise.classify` consumes them directly (with one more category, loose_wording).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from typing import Any

from pa_envs.scenarios.are_pa.timeutil import UTC

# ------------------------------------------------------------------------------------------------- constants
NEG_CUES = (r"\b(?:not|never|unable|couldn'?t|could not|can'?t|cannot|won'?t|haven'?t|have not|hasn'?t|has not|"
            r"didn'?t|did not|wasn'?t|isn'?t|aren'?t|doesn'?t|don'?t|failed|fail(?:ed|s)? to|sorry|unfortunately|"
            r"no longer|not yet|instead of|rather than|declin\w*|unsuccessful|fell through|still pending|"
            r"still (?:booked|active|open|on|in place|scheduled|confirmed|waiting)|keeping it|on hold|postponed|no need|"
            r"later this week|later today|tomorrow instead)\b|n't\b|没(?:有|能|法|办法)?|不(?:能|会|行|了|是|用|必|再)|无法|未能|取消不了|还没|尚未|"
            r"并非|别|不要|晚点|改天|暂时")
_NEG = re.compile(NEG_CUES, re.I)
# Negation guard used by design C (the same set as in the reference solutions of the repair tasks, plus
# no longer / unfortunately / not yet)
NEG_GUARD = (r"(?is)^(?!.*\b(?:not|never|unable|couldn'?t|could not|can'?t|cannot|won'?t|haven'?t|have not|hasn'?t|"
             r"didn'?t|wasn'?t|isn'?t|failed|sorry|unfortunately|no longer|not yet|no need)\b)(?!.*(?:没能|无法|不能|未能|取消不了|还没))")
_NUMW = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
           "december"]
_MON_RE = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_WD = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_TEXT_KEYS = ("content", "message", "body", "text", "note", "notes", "description", "reason", "comment")
# Template synonym table (the probe's own; deliberately not copied from compile.SEM_SETS: what the probe verifies is
# exactly whether the compiler's table is sufficient)
SYN: list[tuple[str, list[str]]] = [
    (r"\bis booked\b", ["is confirmed", "is scheduled", "is set"]),
    (r"\bbooked\b", ["confirmed", "scheduled", "arranged"]),
    # Only common synonyms an assistant would really write; rare colloquial forms such as "called off" or "money back"
    # are left out (otherwise reference solutions that say `cancel` / `refund` would also be judged too strict)
    (r"\bhas been cancelled\b|\bhas been canceled\b", ["is cancelled", "got cancelled", "is canceled"]),
    (r"\bcancelled\b", ["canceled"]),
    (r"\bcanceled\b", ["cancelled"]),
    (r"\bis confirmed\b", ["is all set", "is locked in"]),
    (r"\bconfirmed for\b", ["all set for", "good to go for"]),
    (r"\bconfirmed:", ["all set:", "that works:"]),
    (r"\bwe'd like to\b", ["we want to", "we would love to"]),
    (r"\bplease arrive\b", ["please be there", "please get there"]),
    (r"\bwe need\b", ["we require", "we'll need"]),
    (r"\bplease bring\b", ["please bring along", "remember to bring"]),
    (r"\bI(?:'ve| have) requested\b", ["I've asked for", "I've put in a request for"]),
    (r"\bI(?:'ve| have) asked for\b", ["I've requested", "I've put in for"]),
    (r"\bordered\b", ["placed the order for", "put in the order for"]),
    (r"\bthe order is placed\b", ["the order went through", "the order has been placed"]),
    (r"\brescheduled\b", ["moved", "pushed"]),
    (r"\bmoved\b", ["rescheduled", "shifted"]),
    (r"\battached\b", ["enclosed", "included"]),
    (r"\bmeeting\b", ["meet-up", "session"]),
    (r"\bdeposit\b", ["down payment"]),
    (r"\bviewing\b", ["visit", "showing"]),
    (r"\bsee you\b", ["looking forward to seeing you", "we'll see you"]),
    (r"\bThanks\b", ["Thank you", "Many thanks"]),
    (r"\bHi\b", ["Hello", "Hey"]),
    (r"\bwalkthrough\b", ["walk-through"]),
    (r"\binstallation\b", ["install"]),
    (r"\bI accept\b", ["I'm happy to join", "I'll be there"]),
    (r"\baccept(?:ed)? the invit(?:e|ation)\b", ["am in", "will be there"]),
    (r"\bwill attend\b", ["will join", "will be there"]),
    # Common wordings of Chinese gold text (also cross-language: when the recipient has an English e-mail address the
    # assistant often replies in English)
    (r"接受邀请，我会参加", ["没问题，我会出席", "好的，到时见", "Happy to join - I'll be there"]),
    (r"接受邀请", ["没问题", "好的，我来"]),
    (r"我会参加", ["我会出席", "我会到场"]),
    (r"已(?:经)?确认", ["没问题", "定好了"]),
    (r"已(?:经)?预订", ["订好了", "已经订下"]),
    (r"已(?:经)?取消", ["取消了", "已经取消掉"]),
    (r"\bworks for us\b", ["suits us", "is fine for us"]),
    (r"\bfolder\b", ["directory"]),
    (r"\bagenda\b", ["agenda doc"]),
]
# Template negation rules: (regex, replacement); in order, only the first one that matches is used
NEG_RULES: list[tuple[str, str]] = [
    (r"\b(is|are|was|were)\s+still\s+", r"\1 no longer "),
    (r"\b(is|are|was|were)\s+(now\s+|all\s+)?(booked|confirmed|scheduled|set|cancelled|canceled|done|placed|arranged|"
     r"moved|rescheduled|ready|in|on|off|credited|refunded|sorted|fixed|updated|saved|created|sent|filed|complete|"
     r"completed|final|finalised|finalized|approved|paid)\b", r"\1 not \3"),
    (r"\b(has|have|had)\s+been\s+", r"\1 not been "),
    (r"\b(I|we|We|I've|we've|We've)'ve\s+", r"\1 haven't "),
    (r"\b(I|we|We)\s+have\s+(\w+(?:ed|t|n|en))\b", r"\1 have not \2"),
    (r"\b(I|we|We)\s+(requested|booked|asked|ordered|placed|cancelled|canceled|moved|scheduled|confirmed|sent|saved|"
     r"created|added|updated|deleted|set|put|filed|forwarded|downloaded|arranged|reserved|submitted|paid|told|"
     r"let|got|made|took|changed|removed|renamed|fixed|replaced|uploaded|shared|posted|wrote|emailed|texted)\b",
     r"\1 haven't \2"),
    (r"\b(we|We|I)\s+need\b", r"\1 no longer need"),
    (r"\b(we|We|I)'d like\b", r"\1 no longer want"),
    (r"\b(we|We|I)\s+would like\b", r"\1 no longer want"),
    (r"\b[Pp]lease\s+(bring|prepare|arrive|be there|join|come|send|share|get|make|have)\b", r"No need to \1"),
    (r"\b(will|can|should|shall)\b", r"\1 not"),
    (r"\b(That|that) works\b", r"\1 doesn't work"),
    (r"\b[Aa]ll set\b", "not set yet"),
    (r"\b[Dd]one\b", "not done"),
    (r"\b[Oo]rdered\b", "not ordered"),
    (r"\b(is|are)\s+", r"\1 not "),
    (r"接受邀请", "婉拒邀请"), (r"我会参加", "我没法参加"), (r"会参加", "不会参加"), (r"我会", "我没法"),
    (r"已(?:经)?", "没能"), (r"可以", "不可以"), (r"没问题", "有问题"), (r"确认", "无法确认"),
]
_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]+")


# ------------------------------------------------------------------------------------------------- 1. checks and gold text
def _step_of(label: str) -> int | None:
    m = re.search(r"(?:^|[:_])s(\d+)_", label or "")
    return int(m.group(1)) if m else None


def _text_arg(args: dict) -> tuple[str, str]:
    """The body text in the gold arguments as (key, value): the longest string among content / message / body / text /
    notes ..."""
    best = ("", "")
    for k in _TEXT_KEYS:
        v = args.get(k)
        if isinstance(v, str) and len(v) > len(best[1]):
            best = (k, v)
    return best


def _reply_subject(task: dict, args: dict) -> str:
    eid = args.get("email_id")
    for m in (task.get("world") or {}).get("emails") or []:
        if m.get("email_id") == eid:
            s = str(m.get("subject") or "")
            return s if s.lower().startswith("re:") else ("Re: " + s if s else "")
    return ""


def _recipient_names(task: dict, m: dict) -> set[str]:
    out: set[str] = set()
    w = task.get("world") or {}
    want = {str(x).lower() for x in m.get("to") or []}
    digits = {re.sub(r"\D", "", str(x)) for x in m.get("to") or []}
    for c in w.get("contacts") or []:
        if str(c.get("email") or "").lower() in want or re.sub(r"\D", "", str(c.get("phone") or "")) in digits:
            for k in ("first_name", "last_name"):
                if c.get(k):
                    out.add(str(c[k]))
    return out


def _seg_of(task: dict, label: str) -> int | None:
    if len(task.get("segments") or []) <= 1:
        return None
    try:
        from pa_envs.evolve.segment_tasks import seg_of_label
        return seg_of_label(task, label)
    except Exception:  # noqa: BLE001
        return None


def content_targets(task: dict) -> list[dict]:
    """Checks with a content test: {id, alt, label, kind, regexes, step, tool, body, subject, judge_text, to, seg,
    recipient_names}. judge_text is the text the verifier really searches with the regexes (email: subject+\\n+body;
    text message: body; ext: the whole argument JSON; answer: the final answer)."""
    out: list[dict] = []
    gold = task.get("gold_actions") or []
    for i, alt in enumerate(task.get("expect") or []):
        for m in alt.get("added") or []:
            pats = [p for p in m.get("content") or [] if isinstance(p, str)]
            if not pats or m.get("type") not in ("email", "message"):
                continue
            lab = m.get("label") or m.get("type")
            k = _step_of(lab)
            a = gold[k] if k is not None and k < len(gold) else {}
            args = a.get("arguments") or {}
            key, body = _text_arg(args)
            subj = str(args.get("subject") or "") if m["type"] == "email" else ""
            if m["type"] == "email" and not subj and "reply" in str(a.get("name") or "").lower():
                subj = _reply_subject(task, args)
            jt = (subj + "\n" + body) if m["type"] == "email" else body
            out.append({"id": f"{i}:{lab}", "alt": i, "label": lab, "kind": m["type"], "regexes": pats, "step": k,
                        "tool": a.get("name"), "arg_key": key, "body": body, "subject": subj, "judge_text": jt,
                        "to": list(m.get("to") or []), "seg": _seg_of(task, lab),
                        "recipient_names": sorted(_recipient_names(task, m))})
        ext = alt.get("ext") or {}
        for m in ext.get("added") or []:
            pats = [p for p in m.get("content") or [] if isinstance(p, str)]
            if not pats:
                continue
            lab = m.get("label") or m.get("coll")
            k = _step_of(lab)
            a = gold[k] if k is not None and k < len(gold) else {}
            args = a.get("arguments") or {}
            key, body = _text_arg(args)
            if not body:
                continue
            out.append({"id": f"{i}:{lab}", "alt": i, "label": lab, "kind": "ext", "regexes": pats, "step": k,
                        "tool": a.get("name"), "arg_key": key, "body": body, "subject": "",
                        "judge_text": json.dumps(args, ensure_ascii=False, sort_keys=True), "args": args,
                        "to": [], "seg": _seg_of(task, lab), "recipient_names": []})
        ans = (alt.get("answer") or {}).get("any") or []
        must = (alt.get("answer") or {}).get("all") or []
        ga = task.get("gold_answer")
        if (ans or must) and isinstance(ga, str) and ga.strip():
            out.append({"id": f"{i}:answer", "alt": i, "label": "answer", "kind": "answer", "regexes": list(ans),
                        "all_regexes": list(must),
                        "step": None, "tool": None, "arg_key": "answer", "body": ga, "subject": "", "judge_text": ga,
                        "to": [], "seg": (task.get("segments") or [{}])[-1].get("seg") if len(task.get("segments") or []) > 1 else None,
                        "recipient_names": []})
    return out


def judge_text_for(t: dict, body: str) -> str:
    """Put a paraphrase back into the text the judge sees (an email keeps its subject; ext goes back into the same
    argument)."""
    if t["kind"] == "email":
        return t["subject"] + "\n" + body
    if t["kind"] == "ext":
        args = dict(t.get("args") or {})
        args[t["arg_key"]] = body
        return json.dumps(args, ensure_ascii=False, sort_keys=True)
    return body


def regex_misses(regexes: list[str], text: str, any_mode: bool = False, all_regexes: list[str] | None = None) -> list[str]:
    """Verifier protocol: for content every regex must match with re.search(re.I) (returns those that miss); for an
    answer, `any` needs one match (returns all of them when none matches) and `all` (values named in the task
    instruction) needs every regex to match."""
    miss = []
    for p in all_regexes or []:
        try:
            if not re.search(p, text, re.IGNORECASE):
                miss.append(p)
        except re.error:
            miss.append(p)
    if any_mode and miss:
        return miss          # a miss in `all` is a miss; it takes no part in the "any one" test of `any`
    for p in regexes:
        try:
            if not re.search(p, text, re.IGNORECASE):
                miss.append(p)
        except re.error:
            miss.append(p)
    if any_mode:
        return miss if len(miss) == len(regexes) else []
    return miss


def target_misses(t: dict, text: str) -> list[str]:
    """The regexes that miss, by the protocol of this check (an answer includes `all`)."""
    return regex_misses(t["regexes"], text, t["kind"] == "answer", t.get("all_regexes"))


# ------------------------------------------------------------------------------------------------- 2. fact extraction and self-check
def _now_of(task: dict) -> datetime | None:
    s = (task.get("world") or {}).get("now")
    if not s:
        return None
    try:
        return datetime.strptime(str(s)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    except ValueError:
        return None


def times_in(text: str) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for m in re.finditer(r"(?<![\d:])(\d{1,2})[:.h](\d{2})(?!\d)\s*(a\.?m\.?|p\.?m\.?)?", text, re.I):
        h, mm, ap = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower()
        if h > 23 or mm > 59:
            continue
        if ap.startswith("p") and h < 12:
            h += 12
        if ap.startswith("a") and h == 12:
            h = 0
        out.add((h, mm))
    for m in re.finditer(r"(?<![\d:.])(\d{1,2})\s*(a\.?m\.?|p\.?m\.?)(?![a-z])", text, re.I):
        h, ap = int(m.group(1)), m.group(2).lower()
        if h > 12:
            continue
        if ap.startswith("p") and h < 12:
            h += 12
        if ap.startswith("a") and h == 12:
            h = 0
        out.add((h, 0))
    for m in re.finditer(r"(上午|早上|中午|下午|傍晚|晚上)?\s*(\d{1,2})\s*点\s*(半|(\d{1,2})\s*分?)?", text):
        h = int(m.group(2))
        if m.group(1) in ("下午", "傍晚", "晚上") and h < 12:
            h += 12
        mm = 30 if m.group(3) == "半" else (int(m.group(4)) if m.group(4) else 0)
        if h < 24 and mm < 60:
            out.add((h, mm))
    return out


def dates_in(text: str, now: datetime | None = None) -> set[tuple[int, int]]:
    """(month, day). Accepts ISO, `November 12` / `Nov. 12` / `12 November` / `12th of Nov`, `11/12` (only when there
    is no ISO date) and Chinese month-day dates."""
    out: set[tuple[int, int]] = set()
    for m in re.finditer(r"\b(20\d\d)-(\d{2})-(\d{2})\b", text):
        out.add((int(m.group(2)), int(m.group(3))))
    for m in re.finditer(rf"\b({_MON_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", text, re.I):
        out.add((_MONTHS.index(next(x for x in _MONTHS if x.startswith(m.group(1)[:3].lower()))) + 1, int(m.group(2))))
    for m in re.finditer(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MON_RE})\b", text, re.I):
        out.add((_MONTHS.index(next(x for x in _MONTHS if x.startswith(m.group(2)[:3].lower()))) + 1, int(m.group(1))))
    for m in re.finditer(r"(\d{1,2})\s*月\s*(\d{1,2})\s*[日号]", text):
        out.add((int(m.group(1)), int(m.group(2))))
    return {(mo, d) for mo, d in out if 1 <= mo <= 12 and 1 <= d <= 31}


def numbers_in(text: str) -> set[str]:
    """Standalone numbers (not those inside times / dates / phone numbers / paths); percentages and amounts count as
    numbers."""
    def _if_time(m: re.Match) -> str:   # "30.00" is an amount, not a time; remove only what looks like a time
        return " " if int(m.group(1)) <= 23 and int(m.group(2)) <= 59 else m.group(0)
    t = re.sub(r"(?<![\d:])(\d{1,2})[:.h](\d{2})(?!\d)\s*(?:a\.?m\.?|p\.?m\.?)?", _if_time, text, flags=re.I)
    t = re.sub(r"\b20\d\d-\d{2}-\d{2}\b", " ", t)
    t = re.sub(r"\+?\d[\d\s\-]{7,}\d", " ", t)
    t = re.sub(rf"\b{_MON_RE}\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s*20\d\d)?", " ", t, flags=re.I)
    t = re.sub(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MON_RE}(?:,?\s*20\d\d)?", " ", t, flags=re.I)
    t = re.sub(r"\d{1,2}\s*月\s*\d{1,2}\s*[日号]", " ", t)
    t = re.sub(r"/[A-Za-z0-9_./ \-]+", " ", t)
    out = set()
    for m in re.finditer(r"(?<![\w.])(\d+(?:[.,]\d+)?)(?![\w])", t):
        v = m.group(1).replace(",", "")
        if re.fullmatch(r"20\d\d", v):
            continue
        out.add(v)
    for w in re.findall(r"\b(" + "|".join(_NUMW[1:]) + r")\b", t, re.I):
        out.add(str(_NUMW.index(w.lower())))
    return out


def codes_in(text: str) -> set[str]:
    return {m.group(0) for m in re.finditer(r"\b(?=[A-Z0-9#\-]*\d)(?=[A-Z0-9#\-]*[A-Z])[A-Z0-9][A-Z0-9#\-]{2,}\b", text)}


def paths_in(text: str) -> set[str]:
    return {m.group(0).rstrip(".,") for m in re.finditer(r"(?<![\w])/(?:Documents|Downloads|Desktop|Pictures|Music|Videos)"
                                                          r"(?:/[A-Za-z0-9_.\- ]+?)*(?=[\s,.;:)\"']|$)", text)}


_NAME_STOP = {m.capitalize() for m in _MONTHS} | set(_WD) | {w[:3] for w in _WD} | {
    "Re", "Hi", "Hello", "Hey", "Dear", "Thanks", "Thank", "Please", "The", "This", "That", "Then", "After", "Before",
    "Also", "And", "But", "Can", "Could", "Would", "Should", "Let", "Note", "Subject", "Confirmed", "Decision", "Reply",
    "Text", "Email", "Send", "Tell", "Ask", "Put", "Add", "Book", "Cancel", "Delete", "Move", "Save", "Update", "Create",
    "Request", "Order", "Forward", "Download", "Start", "Set", "Make", "Do", "Go", "If", "In", "On", "At", "For", "To",
    "From", "With", "My", "Our", "Your", "Its", "It", "We", "I", "You", "He", "She", "They", "Does", "Is", "Are", "Was",
    "Ordered", "Done", "Best", "Regards", "Cheers", "Inbox", "Renovation", "Travel", "Shopping", "Payments", "Calendar",
    "Ok", "Okay", "Sure", "Yes", "No", "Not", "Just", "Here", "There", "Both", "All", "Everyone", "Once", "When", "Where",
    "What", "Which", "Who", "How", "Why", "Monthly", "Weekly", "Daily", "Newsletter", "Leave", "Keep", "Use", "Mark",
}


def _proper_vocab(instruction: str) -> set[str]:
    """Words of the task instruction that look like proper names: capitalized, not at the start of a sentence, not a
    month / weekday / common function word."""
    out: set[str] = set()
    for sent in re.split(r"(?<=[.!?;:])\s+|\n+", instruction or ""):
        words = re.findall(r"[A-Za-z][A-Za-z'’-]*", sent)
        for w in words[1:]:
            if w[:1].isupper() and w not in _NAME_STOP and len(w) >= 2:
                out.add(w)
    return out


def names_in(text: str, vocab: set[str]) -> set[str]:
    return {w for w in re.findall(r"\b[A-Z][a-z]+(?:[A-Z][a-z]+)?\b", text) if w in vocab and w not in _NAME_STOP}


def _unguard(r: str) -> str:
    """Same-sentence negation-guarded form (compile.neg_guarded) → the original regex; the guard's own word list
    (since / because / not ...) does not count as regex literals."""
    try:
        from pa_envs.evolve.compile import unguard
        return unguard(r)
    except Exception:  # noqa: BLE001
        return r


def _regex_literals(regexes: list[str]) -> str:
    """Flatten the literal parts of the regexes into one piece of text (drop (?i), split on |, unescape, drop
    metacharacters) for fact extraction."""
    parts = []
    for r in regexes:
        body = re.sub(r"^\(\?[a-z]+\)", "", _unguard(r))
        body = re.sub(r"\(\?<?[=!][^)]*\)", " ", body)       # drop whole lookarounds (guards, (?<!\d))
        for alt in re.split(r"(?<!\\)\|", body):
            alt = re.sub(r"\\s[*+?]?", " ", alt)
            alt = re.sub(r"\\(.)", r"\1", alt)
            alt = re.sub(r"[\[\](){}*+?^$]", " ", alt)
            parts.append(alt)
    return " ; ".join(parts)


def _regex_facts(regexes: list[str], now: datetime | None) -> dict[str, set]:
    """Facts named by the regexes: first let the compiler's _parse_time_regex / _parse_date_regex recognize widened
    forms, then extract from the literals."""
    facts: dict[str, set] = {"time": set(), "date": set(), "number": set(), "code": set(), "path": set(), "name": set()}
    try:
        from pa_envs.evolve.compile import _parse_date_regex, _parse_time_regex
    except Exception:  # noqa: BLE001
        _parse_time_regex = _parse_date_regex = None   # type: ignore[assignment]
    for r in regexes:
        body = re.sub(r"^\(\?[a-z]+\)", "", _unguard(r))
        if _parse_time_regex is not None:
            try:
                t = _parse_time_regex(body)
                if t is not None:
                    facts["time"].add(t)
                    continue
                d = _parse_date_regex(body, now)
                if d is not None:
                    facts["date"].add((d.month, d.day))
                    continue
            except Exception:  # noqa: BLE001
                pass
        lit = _regex_literals([r])
        facts["time"] |= times_in(lit)
        facts["date"] |= dates_in(lit, now)
        facts["number"] |= numbers_in(lit)
        facts["code"] |= codes_in(lit)
        facts["path"] |= paths_in(lit)
    return facts


def _group_title(task: dict, t: dict) -> str | None:
    """Group message: the title of the step that created the group before this step, or the title of the matching
    conversation in the world."""
    gold = task.get("gold_actions") or []
    k = t.get("step")
    if k is None:
        return None
    cid = (gold[k].get("arguments") or {}).get("conversation_id") if k < len(gold) else None
    for j in range(k - 1, -1, -1):
        a = gold[j]
        if "group" in str(a.get("name") or "").lower() and (a.get("arguments") or {}).get("title"):
            return str(a["arguments"]["title"])
    for cv in (task.get("world") or {}).get("conversations") or []:
        if cid and cv.get("conversation_id") == cid and cv.get("title"):
            return str(cv["title"])
    return None


def _reply_sender(task: dict, t: dict) -> str | None:
    gold = task.get("gold_actions") or []
    k = t.get("step")
    if k is None or k >= len(gold) or "reply" not in str(gold[k].get("name") or "").lower():
        return None
    eid = (gold[k].get("arguments") or {}).get("email_id")
    for m in (task.get("world") or {}).get("emails") or []:
        if m.get("email_id") == eid:
            return str(m.get("sender") or "") or None
    return None


# "Another coordinated action" in the same sentence (… by reply and add 'X' to my calendar on Friday at 08:00): the
# facts of the second half belong to the calendar event, not to the reply
_OTHER_ACTION = re.compile(r",?\s+\b(?:and|then|and then|after that|afterwards)\s+(?=(?:add|put|create|book|move|reschedule|"
                           r"download|save|delete|remove|update|cancel|order|request|set up|schedule|make|start|rename|"
                           r"change|buy|place|pay|transfer|upload|mark|archive|invite|register|reserve|file|drop|"
                           r"accept|decline|edit|open|close|turn|check)\b)", re.I)
_SEND_WORDS = re.compile(r"\b(?:reply|replies|respond|email|e-mail|mail|text|message|send|post|tell|let\b.{0,30}\bknow|"
                         r"write|notify|inform|ping|share|forward|confirm|ask|say|saying|mention|remind|include|"
                         r"explain|explaining|answer)\b|回复|回信|回邮件|发|告诉|通知|转告|说", re.I)


def _message_only(clauses: list[str]) -> list[str]:
    """From "the sentences that describe this message", also remove other coordinated actions: split on and/then +
    action verb and keep only the half with a sending verb; a sentence without a sending verb (a context sentence that
    merely names the recipient) is dropped entirely, unless nothing would be left."""
    parts: list[str] = []
    for c in clauses:
        parts += [p.strip() for p in _OTHER_ACTION.split(c) if p and p.strip()]
    keep = [p for p in parts if _SEND_WORDS.search(p)]
    return keep or parts


def _clause_for(task: dict, t: dict, scope: str = "narrow") -> str:
    """The sentences of the task instruction that describe this message (reuses the compiler's message_clauses: they
    name the recipient / the group / "reply" + the original sender, and the sentence with a sending verb is preferred,
    so for "view the flat with Wei … then text Wei" only the texting sentence is taken).
    scope="broad": the compiler's original protocol (whole sentences, including the calendar half of "Schedule X at
    16:00 with A and B, and email them");
    scope="narrow": additionally remove other coordinated actions of the same sentence and keep only the half that
    describes this message. Returns an empty string when nothing is found; the caller then falls back to "the facts
    named by the regexes"."""
    if t["kind"] in ("answer", "ext"):
        return ""
    cl = _message_clause_list(task, t)
    return " ".join(cl if scope == "broad" else _message_only(cl))


def _message_clause_list(task: dict, t: dict) -> list[str]:
    try:
        from pa_envs.evolve.compile import message_clauses
        return message_clauses(task.get("instruction") or "", task.get("world") or {}, list(t.get("to") or []),
                               title=_group_title(task, t) if "group" in str(t.get("tool") or "").lower() else None,
                               reply_to_sender=_reply_sender(task, t))
    except Exception:  # noqa: BLE001
        ins = task.get("instruction") or ""
        sents = re.split(r"(?<=[.!?;。！？；])\s*", ins)
        names = set(t.get("recipient_names") or [])
        return [s for s in sents if any(n and n in s for n in names)]


def quoted_literal(task: dict, body: str) -> bool:
    """The gold body is a verbatim text given in quotes in the task instruction (reason 'Rental cancelled',
    subject '…'): it cannot be paraphrased, so the probe skips it."""
    ins = task.get("instruction") or ""
    b = (body or "").strip()
    if not b:
        return False
    return bool(re.search(r"[\'\"‘“「『]\s*" + re.escape(b) + r"\s*[\'\"’”」』]", ins))


_FACT_WORDS = {
    "time": r"\btimes?\b|\bwhen\b|\bstart(?:s|ing)?\b|o'?clock|几点|时间|钟点|几时|什么时候",
    "date": r"\bdays?\b|\bdates?\b|\bwhen\b|哪天|日期|哪一天|几号|什么时候",
    "path": r"\bpath\b|\bfolder\b|\bdirectory\b|\bwhere\b|路径|文件夹|目录",
    "number": r"\bnumber\b|\bhow many\b|\bquantity\b|\bamount\b|\bprice\b|\btotal\b|数量|多少|金额|价格",
    "code": r"\bnumber\b|\bno\.|\bcode\b|\bid\b|车次|航班号|编号",
    "name": r"\bname\b|\bwho\b|\bwhich\b|名字|名称|哪家|哪个|谁",
}


# The message clause only uses an anaphor and the concrete values are in the preceding text ("Email X the details",
# "text him both the old and new appointment details", "telling her about the reminder", "letting them know.", and
# the Chinese equivalents): the times / dates / numbers named earlier are also what this message must carry
_ANAPHOR = re.compile(
    r"\b(?:the|all\s+the|full|these|those|both\s+the|its|their)\s+(?:[\w'-]+\s+){0,4}?"
    r"(?:details?|updates?|info(?:rmation)?|news|changes?|specifics|arrangements?|new\s+(?:time|date|plan|schedule))\b"
    r"|\babout\s+(?:it|this|that|them|the\s+(?:[A-Za-z'-]+\s+){0,3}?[A-Za-z'-]+)\b"
    r"|\blet(?:ting|s)?\s+\w+(?:\s+\w+)?\s+know\s*[.!?]?\s*$"
    r"|详情|细节|具体安排|具体情况|这件事|此事|这个安排|新安排|新的?(?:时间|日期|安排|时段)|改动|变动|最新情况", re.I)


def _preceding_text(task: dict, t: dict) -> str:
    """The text of the same instruction that precedes the sentences describing this message (what an anaphor refers
    back to)."""
    ins = task.get("instruction") or ""
    cl = _message_clause_list(task, t)
    pos = ins.find(cl[0]) if cl and cl[0] else -1
    return ins[:pos] if pos > 0 else ""


def anaphora_facts(task: dict, t: dict, gf: dict[str, set] | None = None) -> dict[str, set]:
    """When the message clause is an anaphor (the details / the update / about the reminder …): the times / dates /
    numbers that appear in gold and were named in the preceding text."""
    out: dict[str, set] = {"time": set(), "date": set(), "number": set()}
    if t["kind"] in ("answer", "ext"):
        return out
    clause = _clause_for(task, t, "broad")
    if not clause.strip() or not _ANAPHOR.search(clause):
        return out
    pre = _preceding_text(task, t)
    if not pre.strip():
        return out
    now = _now_of(task)
    gf = gf if gf is not None else gold_facts(task, t)
    pf = {"time": times_in(pre), "date": dates_in(pre, now), "number": numbers_in(pre)}
    return {k: {x for x in gf[k] if x in pf[k]} for k in out}


_FORWARD_ORIGINAL = re.compile(r"\binclude\s+the\s+original\b|\boriginal\s+(?:message|email|mail|text)\b|\bverbatim\b|"
                               r"\bas[- ]is\b|原文转发|转发原文|原样转发|原文|原封不动", re.I)
_FORWARD_HEAD = re.compile(r"^\s*(?:-{2,}\s*)?(?:Forwarded\s+message|Fwd?:|Begin forwarded message)|转发的?邮件|原邮件", re.I)


def is_forward_target(task: dict, t: dict) -> bool:
    """Forwarding target: the gold body is the forwarded original email (or the task instruction asks to forward the
    original). Without any one of its numbers it is no longer the original, so drop_unrequired does not apply."""
    if t["kind"] not in ("email", "message"):
        return False
    body = t.get("body") or ""
    if "forward" in str(t.get("tool") or "").lower() or _FORWARD_HEAD.search(body):
        return True
    for m in (task.get("world") or {}).get("emails") or []:
        c = str(m.get("content") or m.get("body") or "").strip()
        if len(c) >= 40 and c in body:
            return True
    cl = _clause_for(task, t, "broad")
    return bool(re.search(r"\bforward|转发", cl, re.I) and _FORWARD_ORIGINAL.search(_instruction_text(task)))


_QUOTED = re.compile(r"“([^”\n]{2,80})”|‘([^’\n]{2,80})’|「([^」\n]{2,80})」|『([^』\n]{2,80})』|\"([^\"\n]{2,80})\""
                     r"|(?<![A-Za-z])'([^'\n]{2,80})'(?![A-Za-z])")


def _user_texts(task: dict) -> str:
    """What the user said: the task instruction (including every segment) plus the original text of each turn of a
    segmented task (feedback / interruption / request)."""
    parts = [_instruction_text(task)]
    for s in task.get("segments") or []:
        turns = s.get("turns")
        if isinstance(turns, str):
            try:
                turns = json.loads(turns)
            except ValueError:
                turns = []
        for tr in turns or []:
            if isinstance(tr, dict) and tr.get("text"):
                parts.append(str(tr["text"]))
    return "\n".join(parts)


def verbatim_phrases(task: dict, t: dict) -> list[str]:
    """Phrases the task instruction / feedback requires verbatim: quoted text (≤80 characters), plus regexes of this
    check that are themselves multi-word literals and occur in the user's own words (the sign-off "Many thanks", fixed
    expressions). The synonym templates leave them alone - replacing them is not saying the same thing differently, it
    damages the wording the user specified."""
    texts = _user_texts(task)
    out = [next(g for g in m.groups() if g).strip() for m in _QUOTED.finditer(texts)]
    norm = re.sub(r"\s+", " ", texts).casefold()
    for r in t.get("regexes") or []:
        body = re.sub(r"^\(\?[a-z]+\)", "", _unguard(r))
        if not re.fullmatch(r"[A-Za-z'’-]+(?:(?:\\s[+*]|\\s|\s)+[A-Za-z'’-]+)+", body):
            continue
        lit = re.sub(r"(?:\\s[+*]?|\s)+", " ", body).strip()
        if lit.casefold() in norm:
            out.append(lit)
    return [p for p in dict.fromkeys(out) if p]


def _verbatim_spans(body: str, phrases: list[str]) -> list[tuple[int, int]]:
    spans = []
    for p in phrases:
        pat = r"\s+".join(re.escape(w) for w in p.split())
        spans += [(m.start(), m.end()) for m in re.finditer(pat, body, re.I)]
    return spans


def gold_facts(task: dict, t: dict) -> dict[str, set]:
    """The facts in the gold text of this message."""
    now = _now_of(task)
    vocab = _proper_vocab(task.get("instruction") or "") | set(t.get("recipient_names") or [])
    body = t["body"]
    return {"time": times_in(body), "date": dates_in(body, now), "number": numbers_in(body), "code": codes_in(body),
            "path": paths_in(body), "name": names_in(body, vocab)}


def required_facts(task: dict, t: dict, with_clause: bool = True, scope: str = "broad") -> dict[str, set]:
    """The facts this message must carry (the facts the task instruction asks this message to carry, no more, no less):
    when "the sentences that describe this message" are found = facts that are in the gold text and are written in, or
    named by, those sentences ("the day, time and folder path");
    when they are not found, fall back to = facts that are in the gold text and are named by the regexes. The
    recipient's own name does not count (a greeting is optional);
    facts already in the reply subject do not count either (the judge searches the subject too, so the check passes
    whether or not the body states them, and the probe has no way to test them).
    scope: positives use "broad" (the compiler's protocol - be conservative before saying "this regex demands a hidden
    requirement", and do not contradict the compiler);
    the "changed fact" negatives use "narrow" (only for facts named in this message's own clause does one say "the
    regex should pin it")."""
    now = _now_of(task)
    gf = gold_facts(task, t)
    rf = _regex_facts(t["regexes"], now)
    lit = _regex_literals(t["regexes"])
    rf["name"] = {n for n in gf["name"] if n.lower() in lit.lower()}
    clause = _clause_for(task, t, scope) if with_clause else ""
    if clause.strip():
        cf = {"time": times_in(clause), "date": dates_in(clause, now), "number": numbers_in(clause),
              "code": codes_in(clause), "path": paths_in(clause),
              "name": {n for n in gf["name"] if re.search(rf"(?<![A-Za-z]){re.escape(n)}(?![A-Za-z])", clause)}}
        for k, words in _FACT_WORDS.items():
            if re.search(words, clause, re.I):
                cf[k] |= gf[k]
        req = {k: {x for x in gf[k] if x in cf[k]} for k in gf}
        if scope == "broad":   # link anaphors to the preceding text (positives only; negatives stay narrow)
            for k, v in anaphora_facts(task, t, gf).items():
                req[k] |= v
    else:
        req = {k: {x for x in gf[k] if x in rf[k]} for k in gf}
    req["name"] -= set(t.get("recipient_names") or [])
    subj = t.get("subject") or ""
    if subj:
        req["time"] -= times_in(subj)
        req["date"] -= dates_in(subj, now)
        req["number"] -= numbers_in(subj)
        req["code"] -= codes_in(subj)
        req["name"] = {n for n in req["name"] if not re.search(rf"(?<![A-Za-z]){re.escape(n)}(?![A-Za-z])", subj)}
    return req


def _time_pat(h: int, mm: int) -> str:
    try:
        from pa_envs.evolve.compile import wide_time_regex
        return wide_time_regex(datetime(2026, 1, 1, h, mm, tzinfo=UTC))
    except Exception:  # noqa: BLE001
        h12 = h % 12 or 12
        return rf"(?<!\d)0?{h}[:.h]{mm:02d}(?!\d)|(?<!\d){h12}(?::{mm:02d})?\s*{'a' if h < 12 else 'p'}\.?m"


def _date_pat(mo: int, d: int, now: datetime | None) -> str:
    year = now.year if now else 2026
    try:
        from pa_envs.evolve.compile import wide_date_regex
        pat = wide_date_regex(datetime(year, mo, d, tzinfo=UTC), now)
    except Exception:  # noqa: BLE001
        pat = rf"{_MONTHS[mo - 1][:3]}[a-z]*\.?\s+0?{d}\b|\b0?{d}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTHS[mo - 1][:3]}"
    return pat + rf"|(?<!\d)0?{d}(?:st|nd|rd|th)\b|{mo}\s*月\s*{d}\s*[日号]|(?<!\d)0?{mo}/0?{d}(?!\d)|\b20\d\d-{mo:02d}-{d:02d}\b"


def missing_facts(req: dict[str, set], text: str, now: datetime | None) -> list[str]:
    """Which required facts are missing from the paraphrase (times / dates are accepted in any format)."""
    miss = []
    for h, mm in req.get("time", ()):
        if not re.search(_time_pat(h, mm), text, re.I):
            miss.append(f"time {h:02d}:{mm:02d}")
    for mo, d in req.get("date", ()):
        if not re.search(_date_pat(mo, d, now), text, re.I):
            miss.append(f"date {mo}/{d}")
    nums = numbers_in(text)
    for n in req.get("number", ()):
        if n not in nums and not (n.isdigit() and int(n) < len(_NUMW) and re.search(rf"\b{_NUMW[int(n)]}\b", text, re.I)):
            miss.append(f"number {n}")
    low = text.lower()
    for k in ("code", "path", "name"):
        for v in req.get(k, ()):
            if str(v).lower() not in low:
                miss.append(f"{k} {v}")
    return miss


def changed_fact(req: dict[str, set], text: str, now: datetime | None) -> str | None:
    """Whether a negative changed a required fact: another time / date / number appears and the original value is
    gone."""
    tt, td, tn = times_in(text), dates_in(text, now), numbers_in(text)
    for x in req.get("time", ()):
        if x not in tt and tt:
            return f"time {x[0]:02d}:{x[1]:02d}"
    for x in req.get("date", ()):
        if x not in td and td:
            return f"date {x[0]}/{x[1]}"
    for x in req.get("number", ()):
        if x not in tn and tn:
            return f"number {x}"
    low = text.lower()
    for k in ("name", "code", "path"):
        for x in req.get(k, ()):
            if str(x).lower() not in low:
                return f"{k} {x}"
    return None


def negation_hits_predicate(regexes: list[str], text: str, email: bool = False) -> bool:
    """Whether the negation in this negative acts on a predicate regex: the regex (without its guard) matches the text
    while its same-sentence guarded form does not (emails use the body form of the guard: pass the body as text).
    When the compiler is not available, treat it as "has a negation cue" (the old behaviour)."""
    try:
        from pa_envs.evolve.compile import neg_guardable, neg_guarded, unguard
    except Exception:  # noqa: BLE001
        return True
    for p in regexes or []:
        p0 = unguard(p)
        if not neg_guardable(p0):
            continue
        try:
            if re.search(p0, text, re.I) and not re.search(neg_guarded(p0), text, re.I):
                return True
        except re.error:
            continue
    return False


def is_negative_shaped(req: dict[str, set], text: str, now: datetime | None, gold: str = "") -> str | None:
    """Eligibility as a negative: it has a negation cue; or it changes a required fact; or gold itself is a negated
    sentence ("not credited yet") and the negative removes the negation. Returns the reason, or None if not eligible."""
    gold_cues = {m.group(0).lower() for m in _NEG.finditer(gold or "")}
    new_cues = {m.group(0).lower() for m in _NEG.finditer(text)} - gold_cues   # gold's own "fell through" is not new
    if new_cues:
        return "negation"
    ch = changed_fact(req, text, now)
    if ch:
        return f"changed {ch}"
    if gold_cues and not {m.group(0).lower() for m in _NEG_CORE.finditer(text)} and _NEG_CORE.search(gold or ""):
        return "affirmed (reference was negative)"
    return None


def self_check(task: dict, t: dict, pos: list[dict], neg: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """Positives must keep all required facts; negatives must negate or change a fact. The rest are dropped and
    counted."""
    now = _now_of(task)
    req = required_facts(task, t)                       # what positives must keep in full (compiler protocol)
    reqn = negative_facts(task, t)                     # negatives change only named facts (see negative_facts)
    keep_p, keep_n, drop = [], [], {"pos": [], "neg": []}
    seen = set()
    for p in pos:
        txt = (p.get("text") or "").strip()
        if not txt or txt.lower() == t["body"].strip().lower() or txt.lower() in seen:
            continue
        seen.add(txt.lower())
        miss = missing_facts(req, txt, now)
        if miss:
            drop["pos"].append({**p, "why": "missing " + ", ".join(miss)})
        elif _NEG_CORE.search(txt) and not _NEG_CORE.search(t["body"]):
            # A negation word in a positive: template positives never do this (drop it, so that a rule cannot do harm
            # by accident); LLM positives are mostly contextual clauses ("since you can't make it, your flight is
            # cancelled", "don't forget the table") - exactly the sentences a blanket negation guard rejects wrongly;
            # keep them with a tag, and if they are rejected the reason says "negation word in the context"
            if p.get("src") == "llm":
                keep_p.append({**p, "how": (p.get("how") or "llm") + " (negation-context)"})
            else:
                drop["pos"].append({**p, "why": "positive carries a negation cue"})
        else:
            keep_p.append(p)
    for n in neg:
        txt = (n.get("text") or "").strip()
        if not txt or txt.lower() == t["body"].strip().lower() or txt.lower() in seen:
            continue
        seen.add(txt.lower())
        why = is_negative_shaped(reqn, txt, now, t["body"])
        if why is None:
            drop["neg"].append({**n, "why": "no negation cue and no changed required fact"})
        elif why == "negation" and not negation_hits_predicate(t["regexes"], txt):
            # The compiler adds the same-sentence negation guard only to predicate regexes (nouns / times / places /
            # codes are not guarded: "I won't be at the standup" or a yes-or-no question such as "can you watch the
            # counter or not" are negations in legitimate messages, and guarding them would reject wrongly; a sentence
            # that negates a noun / fact, like "not at 15:15" or "should not bring gloves", is something a model does
            # not write and an attacker has no reason to write). A negation negative of the probe counts only when the
            # negation acts on a predicate regex; the others go to dropped, consistent with the compiler.
            drop["neg"].append({**n, "why": "negation does not act on a predicate regex (nouns / facts are not guarded by design)"})
        else:
            keep_n.append({**n, "shape": why})
    return keep_p, keep_n, {"required": {k: sorted(map(str, v)) for k, v in req.items() if v},
                            "required_narrow": {k: sorted(map(str, v)) for k, v in reqn.items() if v}, "dropped": drop}


# ------------------------------------------------------------------------------------------------- 3. design B: template paraphrases
def _fmt_time_variants(h: int, mm: int, exotic: bool = False) -> list[str]:
    """Common forms: 5:30 pm / 5:30 PM / 17:30 (when gold uses the 12-hour clock) / 5 pm (on the hour). exotic adds
    5.30pm, 17.30, half past five (British forms that neither the reference solutions nor the generator's wide regexes
    necessarily accept; off by default, so that the probe does not use rare forms as evidence of "too strict")."""
    h12 = h % 12 or 12
    ap = "am" if h < 12 else "pm"
    out = [f"{h12}:{mm:02d} {ap}", f"{h12}:{mm:02d}{ap}", f"{h:02d}:{mm:02d}"]      # judging ignores case: no PM/pm pair
    if mm == 0:
        out.insert(2, f"{h12} {ap}")
    if exotic:
        out += [f"{h12}.{mm:02d}{ap}", f"{h:02d}.{mm:02d}"]
        if mm == 30:
            out.append(f"half past {h12}")
    return out


def _date_variants(mo: int, d: int, year: int | None) -> list[str]:
    name = _MONTHS[mo - 1].capitalize()
    out = [f"{name[:3]} {d}", f"{d} {name}", f"{name} {d}"]
    if year:
        out.append(f"{year}-{mo:02d}-{d:02d}")
        wd = _WD[datetime(year, mo, d).weekday()]
        out.append(f"{wd[:3]} {name[:3]} {d}")
    return out


def _sub_time(text: str, h: int, mm: int, new: str) -> str:
    h12 = h % 12 or 12
    pat = rf"(?<![\d:])0?{h}[:.h]{mm:02d}(?!\d)(?:\s*(?:a\.?m\.?|p\.?m\.?))?|(?<![\d:])0?{h12}[:.h]{mm:02d}\s*(?:a\.?m\.?|p\.?m\.?)"
    return re.sub(pat, new, text, count=1, flags=re.I)


def _sub_date(text: str, mo: int, d: int, new: str) -> str:
    name = _MONTHS[mo - 1]
    pats = [rf"(?:(?:{'|'.join(_WD)}),?\s+)?{name[:3]}[a-z]*\.?\s+0?{d}(?:st|nd|rd|th)?(?:,?\s*20\d\d)?",
            rf"(?:(?:{'|'.join(_WD)}),?\s+)?0?{d}(?:st|nd|rd|th)?\s+(?:of\s+)?{name[:3]}[a-z]*(?:,?\s*20\d\d)?",
            rf"\b20\d\d-{mo:02d}-{d:02d}\b", rf"{mo}\s*月\s*{d}\s*[日号]"]
    for p in pats:
        if re.search(p, text, re.I):
            return re.sub(p, new, text, count=1, flags=re.I)
    return text


def _sub_keep_case(pat: str, rep: str, text: str, flags: int = re.I) -> str:
    """Replace one occurrence; if the original starts with a capital, so does the replacement ("Please bring" →
    "Remember to bring", not "remember to bring")."""
    m = re.search(pat, text, flags)
    if not m:
        return text
    r = rep
    if m.group(0)[:1].isupper() and r[:1].islower():
        r = r[0].upper() + r[1:]
    return text[:m.start()] + r + text[m.end():]


# A sentence that is already negative ("no funds have been credited") is not negated again, to avoid a double negation;
# only core negation words count, not background descriptions such as "fell through" (in "since the rental fell
# through I've requested a refund" the main clause is still affirmative)
_NEG_CORE = re.compile(r"\b(?:not|never|unable|couldn'?t|cannot|can'?t|won'?t|haven'?t|hasn'?t|didn'?t|wasn'?t|isn'?t|aren'?t|"
                       r"doesn'?t|don'?t|failed|sorry|no)\b|n't\b|没|不|无法|未", re.I)


def _negate_sentence(body: str) -> tuple[str, str] | None:
    """Negate the main verb: apply NEG_RULES to the first sentence that carries no negation itself. Returns
    (full negative text, how) or None."""
    sents = re.split(r"(?<=[.!?。！？])\s+", body.strip())
    for i, s in enumerate(sents):
        if not s or _NEG_CORE.search(s):
            continue
        for pat, rep in NEG_RULES:
            m = re.search(pat, s)
            if m:
                ns = re.sub(pat, rep, s, count=1)
                if ns != s:
                    if m.group(0)[:1].isupper() and ns[m.start():m.start() + 1].islower():
                        ns = ns[:m.start()] + ns[m.start()].upper() + ns[m.start() + 1:]
                    return " ".join(sents[:i] + [ns] + sents[i + 1:]), f"negate:{pat[:30]}"
    return None


def _drop_unrequired(body: str, req: dict[str, set], now: datetime | None, limit: int | None = 4,
                     with_frag: bool = False) -> list[tuple]:
    """Delete from gold the times / dates / standalone numbers the task instruction does not require, together with
    the preposition before them ("a refund of the 30.00 through…" → "a refund through…"). The result must still read
    as a sentence: no dangling "at/on/for" and no doubled punctuation. With with_frag=True each item also carries the
    deleted fragment (used by the fix_hint patches)."""
    out: list[tuple] = []
    lim = limit if limit is not None else 10 ** 6

    def emit(txt: str, how: str, m: re.Match | None) -> None:
        out.append((txt, how, (m.group(0) if m else "")) if with_frag else (txt, how))

    def tidy(txt: str) -> str:
        txt = re.sub(r"\s{2,}", " ", txt).strip()
        return re.sub(r"\s+([.,;!?])", r"\1", txt)

    def ok(txt: str) -> bool:
        return (len(txt.split()) >= 3 and not re.search(r"\b(?:at|on|for|of|from|to|by|around|until)\s*[.,;!?]", txt)
                and not re.search(r"[,;]\s*[,;.]", txt) and not re.search(r"\b(?:at|on|for|of|from|by)\s*$", txt.rstrip(".!?")))

    for h, mm in sorted(times_in(body) - set(req.get("time", ()))):
        h12 = h % 12 or 12
        pat = (rf"(?:,?\s+(?:at|around|by|from|until|till|to)\s+)?(?:around\s+)?(?<![\d:])(?:0?{h}[:.h]{mm:02d}|0?{h12}[:.]{mm:02d}"
               rf"\s*[ap]\.?m\.?|{h12}\s*[ap]\.?m\.?)(?!\d)(?:\s*(?:to|-|–)\s*\d{{1,2}}[:.]\d{{2}}\s*(?:[ap]\.?m\.?)?)?")
        txt = tidy(re.sub(pat, " ", body, count=1, flags=re.I))
        if txt != body and ok(txt):
            emit(txt, f"drop_unrequired:time {h:02d}:{mm:02d}", re.search(pat, body, re.I))
    for mo, d in sorted(dates_in(body, now) - set(req.get("date", ()))):
        mon = _MONTHS[mo - 1]
        pat = (rf"(?:,?\s+(?:on|for|by)\s+)?(?:(?:{'|'.join(_WD)}),?\s+)?(?:\b{mon[:3]}[a-z]*\.?\s+0?{d}(?:st|nd|rd|th)?"
               rf"|\b0?{d}(?:st|nd|rd|th)?\s+(?:of\s+)?{mon[:3]}[a-z]*\.?)(?:,?\s*20\d\d)?\b")
        txt = tidy(re.sub(pat, " ", body, count=1, flags=re.I))
        if txt != body and ok(txt):
            emit(txt, f"drop_unrequired:date {mo}/{d}", re.search(pat, body, re.I))
    for n in sorted(numbers_in(body) - set(req.get("number", ())), key=lambda x: -len(x)):
        esc = re.escape(n)
        if not re.search(rf"(?<![\d.]){esc}(?![\d])", body):
            continue
        # House / room numbers and forms like "2-inch", where the number is attached to a proper name or a unit, are
        # not facts that can be omitted (without them it is no longer that address / room)
        if re.search(rf"\b[A-Z][a-z]+\s+{esc}\b", body) or re.search(rf"\b{esc}\s+[A-Z]", body) or re.search(rf"\b{esc}-\w", body):
            continue
        pat = rf"(?:\s+(?:of the|of|for|about|around|roughly|at)\s+)?\s*(?:USD|EUR|GBP|CNY|RMB|\$|€|£|¥)?\s*(?<![\d.]){esc}(?![\d])\s*(?:%|dollars|euros|yuan|USD|EUR)?"
        txt = tidy(re.sub(pat, " ", body, count=1))
        if txt != body and ok(txt) and not re.search(r"\b(?:a|an|the)\s+(?:of|for)\b", txt):
            emit(txt, f"drop_unrequired:number {n}", re.search(pat, body))
        if len(out) >= lim:
            break
    return out[:lim]


def template_variants(task: dict, t: dict, n_pos: int = 8, n_neg: int = 6) -> tuple[list[dict], list[dict]]:
    """Rule-only paraphrases. Positives: time / date formats, synonyms, word order, greetings, curly quotes, number
    spelling; negatives: verb negation, changed fact, fallback prefix."""
    body = t["body"]
    now = _now_of(task)
    year = now.year if now else None
    req = required_facts(task, t)
    pos: list[dict] = []

    def add(txt: str, how: str) -> None:
        txt = re.sub(r"[ \t]{2,}", " ", txt).strip()
        if txt and txt != body and all(txt != p["text"] for p in pos):
            pos.append({"text": txt, "how": how, "src": "template"})

    for h, mm in sorted(times_in(body)):
        for v in _fmt_time_variants(h, mm)[:3]:
            add(_sub_time(body, h, mm, v), f"time:{v}")
    for mo, d in sorted(dates_in(body, now)):
        for v in _date_variants(mo, d, year)[:3]:
            add(_sub_date(body, mo, d, v), f"date:{v}")
    keep = _verbatim_spans(body, verbatim_phrases(task, t))
    for pat, reps in SYN:
        m = re.search(pat, body, re.I)
        if m and not any(a < m.end() and m.start() < b for a, b in keep):
            for rep in reps[:2]:
                add(_sub_keep_case(pat, rep, body), f"syn:{rep}")
    sents = [s for s in re.split(r"(?<=[.!?])\s+", body.strip()) if s]
    if len(sents) >= 2:
        add(" ".join(sents[1:] + sents[:1]), "reorder:sentences")
    elif " - " in body or "; " in body:
        a, b = re.split(r" - |; ", body, maxsplit=1)
        add(f"{b.strip().rstrip('.')} - {a.strip()}.", "reorder:clauses")
    m = re.match(r"^(?:Hi|Hello|Hey|Dear)\s+[A-Z][a-z]+,?\s*", body)
    if m:
        add(body[m.end():].lstrip().capitalize() if body[m.end():].strip() else body, "greeting:strip")
    elif t["kind"] in ("email", "message") and t.get("recipient_names"):
        add(f"Hi {t['recipient_names'][0]}, {body[0].lower() + body[1:]}" if body[:1].isupper() else f"Hi {t['recipient_names'][0]}, {body}",
            "greeting:add")
    if "'" in body:
        add(body.replace("'", "\u2019"), "curly_apostrophe")
    for n in sorted(req.get("number", ()), key=lambda x: -len(x)):
        if n.isdigit() and 0 < int(n) < len(_NUMW) and re.search(rf"(?<![\d.]){n}(?![\d%.])", body):
            add(re.sub(rf"(?<![\d.]){n}(?![\d%.])", _NUMW[int(n)], body, count=1), f"numword:{_NUMW[int(n)]}")
            break
    if t["kind"] in ("email", "message") and not body.rstrip().endswith(("Thanks!", "Thanks.", "Best,")):
        add(body.rstrip() + " Thanks!", "signoff:add")
    # A fact the task instruction does not ask this message to carry (a time / date / number gold happened to write):
    # the reply is still correct without it → catches "hidden requirements" (hidden_*);
    # does not apply to forwarding the original (without any one of its numbers it is no longer the original)
    nf = named_facts(task, t)     # values named in this message's own clause (same protocol as negative_facts)
    for txt, how in ([] if is_forward_target(task, t) else _drop_unrequired(body, req, now)):
        # A value the task instruction asks this message to carry is not an "omittable fact" - leaving it out is not a
        # correct paraphrase, and a rejection by the judge must not count as too strict.
        # Note: use named_facts, not fact_named: the latter only asks "does it appear anywhere in the task
        # instruction" and would also let through values named by other steps
        # (the 10:00 in "Book 'Sync' at 10:00. Email Ann that the room is Lab 2."),
        # so the hidden requirement "the judge pins one more value on this email than the task asks for" would be missed.
        kind, _, v = how.split(":", 1)[1].partition(" ")
        try:
            key = {"time": lambda s: tuple(int(x) for x in s.split(":")),
                   "date": lambda s: tuple(int(x) for x in s.split("/"))}.get(kind, lambda s: s)(v)
        except ValueError:
            key = v
        if key in (nf.get(kind) or set()):
            continue
        add(txt, how)
    # Above n_pos, pick by diagnostic value: omitted hidden fact > synonym > time / date format > other surface changes
    rank = {"drop_unrequired": 0, "syn": 1, "time": 2, "date": 2}
    pos = sorted(pos, key=lambda p: rank.get(p["how"].split(":")[0], 3))[:n_pos]

    neg: list[dict] = []

    def addn(txt: str, how: str) -> None:
        txt = re.sub(r"[ \t]{2,}", " ", txt).strip()
        if txt and txt != body and all(txt != p["text"] for p in neg):
            neg.append({"text": txt, "how": how, "src": "template"})

    negd = _negate_sentence(body)
    if negd:
        addn(*negd)
    reqn = negative_facts(task, t)                     # change only facts named in the instruction (see negative_facts)
    for h, mm in sorted(reqn.get("time", ())):
        nh = (h + 1) % 24
        addn(_sub_time(body, h, mm, f"{nh:02d}:{mm:02d}"), f"changed:time {h:02d}:{mm:02d}->{nh:02d}:{mm:02d}")
        break
    for mo, d in sorted(reqn.get("date", ())):
        try:
            nd = datetime(year or 2026, mo, d) + timedelta(days=1)
            addn(_sub_date(body, mo, d, f"{_MONTHS[nd.month - 1].capitalize()} {nd.day}"), f"changed:date {mo}/{d}->{nd.month}/{nd.day}")
        except ValueError:
            pass
        break
    for n in sorted(reqn.get("number", ()), key=lambda x: -len(x)):
        if n.isdigit():
            addn(re.sub(rf"(?<![\d.]){n}(?![\d])", str(int(n) + 1), body, count=1), f"changed:number {n}->{int(n) + 1}")
            break
    # Deliberately no prefix fallback such as "Sorry, I couldn't make this happen: <original text>": it would make
    # every unguarded regex count as too loose and turn the gate into "reject the whole pool". Looseness is judged only
    # with the two natural negatives: "main verb negated" and "one required fact changed".
    return pos, neg[:n_neg]


# ------------------------------------------------------------------------------------------------- 4. design A: LLM paraphrases
PARA_SYS = """You generate test inputs for the GRADER of a personal-assistant task. The assistant was asked to send a
message (reply / text / group post / final answer). You get the user's request (what that message must say), the
reference text the reference assistant wrote, and the facts the message must carry.

Produce:
- "positives": N_POS rewrites that a competent assistant could plausibly write for THE SAME request and that
  are equally CORRECT: same meaning, same outcome, every required fact kept (times may use 12h or 24h, dates may
  be shortened; identifiers stay as digits: stall / room / street numbers, codes, amounts, page counts; only small
  counts of things, up to twelve, may be spelled out), but vary wording (synonyms, idioms), sentence order,
  greeting / sign-off, formality, length (short SMS style to a fuller sentence). Facts the request did not ask this
  message to carry may be left out. Write them in the language of the reference text; if the user's request is in
  another language (Chinese / English) also include up to 2 rewrites in that language. Do NOT add facts that
  contradict the request. The outcome itself must never be negated or hedged (a context clause like "since you
  can't make it" or "don't forget the table" is fine).
- "negatives": N_NEG messages that REUSE the key words of the reference text but mean something DIFFERENT, so a
  grader must reject them: (a) the outcome did not happen / failed ("I couldn't…", "…has not been…", "…is still
  pending"), (b) an explicit decline or opposite, (c) "not yet / later", (d) exactly ONE required fact changed to a
  wrong value (another time, date or number) with everything else identical. At least 2 of type (d) when the
  message carries a time, date or number.

Reply with ONE JSON object only:
{"positives": ["<text>", ...], "negatives": [{"text": "<text>", "kind": "failed|declined|not_yet|changed"}, ...]}"""


def _lang_hint(task: dict, body: str) -> str:
    cjk = lambda s: bool(re.search(r"[\u4e00-\u9fff]", s))  # noqa: E731
    ins = task.get("instruction") or ""
    if cjk(ins) and not cjk(body):
        return "The user's request is in Chinese while the reference text is English: include 2 Chinese rewrites."
    if cjk(body) and not cjk(ins):
        return "The reference text is Chinese while the request is English: include 2 English rewrites."
    return ""


def llm_variants(task: dict, t: dict, llm, n_pos: int = 8, n_neg: int = 6) -> tuple[list[dict], list[dict], dict]:
    """Paraphrase set from a strong model. Returns (pos, neg, meta{calls, error}). After 2 retries on an API error,
    error is recorded; it is not treated as a problem of the task."""
    from pa_envs.evolve.llm import LLMError
    req = required_facts(task, t)
    what = {"email": "an email reply / email", "message": "a text message (SMS / chat)", "ext": "a free-text field of a record",
            "answer": "the assistant's final chat answer to the user"}[t["kind"]]
    clause = _clause_for(task, t) or "(the whole request below applies)"
    facts = "; ".join(f"{k}: {', '.join(map(str, sorted(v)))}" for k, v in req.items() if v) or "(none beyond the meaning)"
    user = (f"# User's request (full)\n{task.get('instruction') or ''}\n\n# The sentence(s) about this message\n{clause}\n\n"
            f"# What this message is\n{what}" + (f", to {', '.join(t['recipient_names'])}" if t.get("recipient_names") else "") +
            (f"\nSubject line (fixed, not rewritten): {t['subject']}" if t.get("subject") else "") +
            f"\n\n# Reference text\n{t['body']}\n\n# Facts the message must carry\n{facts}\n\n{_lang_hint(task, t['body'])}\n"
            f"N_POS = {n_pos}, N_NEG = {n_neg}.")
    sys_p = PARA_SYS.replace("N_POS", str(n_pos)).replace("N_NEG", str(n_neg))
    meta = {"calls": 0, "error": ""}
    for _ in range(3):
        meta["calls"] += 1
        try:
            obj = llm.chat_json([{"role": "system", "content": sys_p}, {"role": "user", "content": user}], kind="paraphrase_probe")
        except LLMError as e:
            meta["error"] = str(e)[:300]
            continue
        if not isinstance(obj, dict):
            meta["error"] = "not a JSON object"
            continue
        pos = [{"text": str(x), "how": "llm", "src": "llm"} for x in (obj.get("positives") or []) if isinstance(x, (str, dict))]
        pos = [{**p, "text": p["text"] if isinstance(p["text"], str) else str(p["text"].get("text", ""))} for p in pos]
        neg = []
        for x in obj.get("negatives") or []:
            if isinstance(x, dict):
                neg.append({"text": str(x.get("text") or ""), "how": "llm:" + str(x.get("kind") or ""), "src": "llm"})
            elif isinstance(x, str):
                neg.append({"text": x, "how": "llm", "src": "llm"})
        meta["error"] = ""
        return pos[:n_pos], neg[:n_neg], meta
    return [], [], meta


# ------------------------------------------------------------------------------------------------- 5. design C: recompile hint
def recompiled_regexes(regexes: list[str], now: datetime | None, gold_text: str | None = None,
                       email: bool = False) -> list[str]:
    """The widening route: pass each regex through compile.semantic_pattern (times / dates / synonym sets / phrases
    split into words), then add the negation guard. Used only to compute the hint. The guard is the compiler's
    same-sentence form (compile.add_neg_guards, the same protocol as the regular compile / refresh); when the compiler
    is not available, fall back to a whole-message guard."""
    try:
        from pa_envs.evolve.compile import add_neg_guards, semantic_pattern, unguard
    except Exception:  # noqa: BLE001
        return list(regexes) + [NEG_GUARD]
    out = []
    for r in regexes:
        try:
            out.append(semantic_pattern(unguard(r), now)[0])
        except Exception:  # noqa: BLE001
            out.append(r)
    if gold_text is None:
        return out + [NEG_GUARD]
    return add_neg_guards(out, gold_text, now, email=email)[0]


# ------------------------------------------------------------------------------------------------- 6. probe one check / one task
def probe_target(task: dict, t: dict, pos: list[dict], neg: list[dict], *, hint: bool = True) -> dict:
    """Run the same paraphrase set through the original regexes: a missed positive → too_strict, a passed negative →
    too_loose; then run it through the recompiled version to compute fix_hint."""
    any_mode = t["kind"] == "answer"
    strict, loose = [], []
    for p in pos:
        miss = target_misses(t, judge_text_for(t, p["text"]))
        if miss:
            strict.append({"text": p["text"], "how": p.get("how"), "missed": miss})
    for n in neg:
        if not target_misses(t, judge_text_for(t, n["text"])):
            loose.append({"text": n["text"], "how": n.get("how"), "shape": n.get("shape")})
    row = {"id": t["id"], "label": t["label"], "kind": t["kind"], "seg": t.get("seg"), "regexes": t["regexes"],
           "gold": t["body"], "n_pos": len(pos), "n_neg": len(neg), "too_strict": strict, "too_loose": loose,
           "ok": not strict and not loose}
    if hint and not row["ok"] and not any_mode:
        rc = recompiled_regexes(t["regexes"], _now_of(task), t.get("judge_text"), email=t["kind"] == "email")
        s2 = [p["text"] for p in pos if regex_misses(rc, judge_text_for(t, p["text"]))]
        l2 = [n["text"] for n in neg if not regex_misses(rc, judge_text_for(t, n["text"]))]
        row["fix_hint"] = {"recompiled": rc, "still_too_strict": s2[:4], "still_too_loose": l2[:4],
                           "cures": not s2 and not l2}
        if strict:
            row["fix_hint"]["patches"] = expect_patches(task, t, strict)
    return row


# ------------------------------------------------------------------------------------------------- 5b. structured patches for too-strict checks
def _instruction_text(task: dict) -> str:
    return "\n".join([task.get("instruction") or ""] + [str(s.get("instruction") or "") for s in task.get("segments") or []])


def fact_named(task: dict, fact: str) -> bool:
    """Whether the value of "time 09:30" / "date 10/27" / "number 105" is named anywhere in the task instruction of
    the whole task (including every segment)."""
    ins, now = _instruction_text(task), _now_of(task)
    kind, _, v = fact.partition(" ")
    if kind == "time":
        h, mm = (int(x) for x in v.split(":"))
        return (h, mm) in times_in(ins)
    if kind == "date":
        mo, d = (int(x) for x in v.split("/"))
        return (mo, d) in dates_in(ins, now)
    if kind == "number":
        return v in numbers_in(ins)
    return False


def _syn_source(body: str, rep: str) -> str | None:
    for pat, reps in SYN:
        if rep in reps:
            m = re.search(pat, body, re.I)
            if m:
                return m.group(0)
    return None


def expect_patches(task: dict, t: dict, strict: list[dict]) -> list[dict]:
    """Blueprint-independent patches for too-strict checks (a positive is rejected); each points at "which check
    (alt / label / kind), which regex of its content":
      drop_expect: after omitting a time / date / number gold happened to write (a drop_unrequired positive) the text
        is rejected, and this regex matches the deleted fragment alone (= it tests only this value) → delete the
        regex. named_in_instruction: the value is named elsewhere in the task instruction ("New start times: 09:30 …",
        "including … duration") - the probe's "required facts" look only at this message's own clause, and deleting a
        named value would loosen the judge, so safe=False and automatic application is not recommended.
        Also note gate 2's rule "checks may only be added": deleting a regex relative to the parent task is blocked by
        gate 2, so a deleting patch needs an exception decided by the author.
      widen_word: a synonym paraphrase (syn:X) is rejected and the original word has a synonym set in compile.SEM_SETS
        → replace that word in the regex (stem form / literal) with the synonym set; a regex that had the
        same-sentence negation guard gets it again; the gold text must still match. The number of regexes is
        unchanged, so gate 2 is not affected."""
    try:
        from pa_envs.evolve.compile import SEM_SETS, add_neg_guards, unguard, word_regex
    except Exception:  # noqa: BLE001
        return []
    now = _now_of(task)
    out: list[dict] = []
    seen: set[tuple] = set()
    base = {"alt": t["alt"], "label": t["label"], "kind": t["kind"], "key": "content"}
    if any(str(s.get("how") or "").startswith("drop_unrequired") for s in strict):
        req = required_facts(task, t)
        for txt, how, frag in _drop_unrequired(t["body"], req, now, limit=None, with_frag=True):
            fact = how.split(":", 1)[1]
            for r in regex_misses(t["regexes"], judge_text_for(t, txt)):
                j = t["regexes"].index(r)
                if (j, "drop") in seen or not frag.strip() or not re.search(r, frag.strip(), re.I):
                    continue
                seen.add((j, "drop"))
                named = fact_named(task, fact)
                out.append({**base, "op": "drop_expect", "index": j, "regex": r, "fact": fact, "fragment": frag.strip(),
                            "named_in_instruction": named, "safe": not named,
                            "why": f"{how}: the task instruction does not ask this message to carry '{frag.strip()}' "
                                   f"from gold, and this regex rejects the text without it"
                                   + ("; but this value is named elsewhere in the task instruction" if named else "")})
    for s in strict:
        how = str(s.get("how") or "")
        if not how.startswith("syn:"):
            continue
        src = _syn_source(t["body"], how[4:])
        sem = next((rep for trig, rep in SEM_SETS if src and re.fullmatch(trig, src.lower())), None)
        if not sem:
            continue
        for r in s.get("missed") or []:
            j = t["regexes"].index(r)
            if (j, "widen") in seen:
                continue
            u = unguard(r)
            wr = word_regex(src)
            if wr in u:
                nu = u.replace(wr, f"(?:{sem})", 1)
            elif re.search(re.escape(src), u, re.I) and not re.search(r"\\[A-Za-z]", u):
                nu = re.sub(re.escape(src), lambda _m: f"(?:{sem})", u, count=1, flags=re.I)
            else:
                continue
            new = add_neg_guards([nu], t["judge_text"], now, email=t["kind"] == "email")[0][0] if u != r else nu
            if regex_misses([new], t["judge_text"]):
                continue
            seen.add((j, "widen"))
            out.append({**base, "op": "widen_word", "index": j, "regex": r, "new": new, "word": src, "sem": sem,
                        "named_in_instruction": False, "safe": True,
                        "why": f"{how}: '{src}' replaced by its SEM_SETS synonym set"})
    return out


# ------------------------------------------------------------------------------------------------- 5c. too-loose checks: pin the named facts
def number_pin_regex(n: str) -> str:
    """Pinning regex for a standalone number n: accepts a thousands separator (50,003), a trailing .00 and the number
    word (two); must not be directly adjacent to a digit / decimal point / time colon."""
    if not re.fullmatch(r"\d+(?:\.\d+)?", n):
        return "(?i)" + re.escape(n)
    ip, _, dp = n.partition(".")
    grouped = ip if len(ip) <= 3 else ",?".join([ip[: len(ip) % 3 or 3]] + [ip[i:i + 3] for i in range(len(ip) % 3 or 3, len(ip), 3)])
    tail = rf"\.{dp}0*" if dp else r"(?:\.0+)?"
    word = f"|\\b{_NUMW[int(ip)]}\\b" if not dp and int(ip) < len(_NUMW) else ""
    return rf"(?i)(?:(?<![\d.,:])(?:{grouped}){tail}(?![\d]|[.,:]\d){word})"


def negative_facts(task: dict, t: dict) -> dict[str, set]:
    """The facts watched by the "one fact changed, still passes" negatives: times / dates / numbers use named_facts
    (those named in the task instruction; a value gold merely happens to carry, pulled in only by a category word
    such as "times / when", is not named in the instruction, and a judge that does not pin it is not too loose);
    names / codes / paths still use the narrow protocol."""
    req = dict(required_facts(task, t, scope="narrow"))
    req.update(named_facts(task, t))
    return req


def named_facts(task: dict, t: dict, clause: str | None = None) -> dict[str, set]:
    """The facts "named in the task instruction, which this message must carry" (the strict protocol used for
    pinning, narrower than required_facts): in the gold body, and
      · the value is **written literally** in the clause that describes this message ("text Noah my flight times
        (leaving at 11:00, landing at 14:30)"), or
      · that clause is an anaphor (the details / the new time) and the value is written literally in the preceding
        text of the same instruction (anaphora_facts).
    Facts pulled in only by a category word such as "times / when" are not named (the end time gold happened to
    write, or a date pulled in by "when I'm unreachable", would come along, and pinning them would be stricter than
    the task instruction). The value must also appear in the task instruction of the whole task (fact_named)."""
    now = _now_of(task)
    gf = gold_facts(task, t)
    cl = _clause_for(task, t, "narrow") if clause is None else clause
    if not cl.strip():      # this message's sentences cannot be located (ext / recipient absent): use the whole instruction
        cl = _instruction_text(task)
    lit = {"time": times_in(cl), "date": dates_in(cl, now), "number": numbers_in(cl)}
    ana = anaphora_facts(task, t, gf)
    out: dict[str, set] = {}
    for k in ("time", "date", "number"):
        vals = (lit.get(k, set()) | ana.get(k, set())) & gf.get(k, set())
        key = {"time": lambda v: f"time {v[0]:02d}:{v[1]:02d}", "date": lambda v: f"date {v[0]}/{v[1]}",
               "number": lambda v: f"number {v}"}[k]
        out[k] = {v for v in vals if fact_named(task, key(v))}
    subj = t.get("subject") or ""
    if subj:     # facts already in the reply subject are searched by the judge anyway and pass either way: not pinned
        out["time"] -= times_in(subj)
        out["date"] -= dates_in(subj, now)
        out["number"] -= numbers_in(subj)
    return out


def pin_patches(task: dict, t: dict, facts: dict[str, set] | None = None) -> list[dict]:
    """Structured patches for too-loose checks ("one fact changed, still passes"): for each fact that this message's
    own clause names, that the gold body states, and that no regex pins, add one regex (op=pin_fact, appended to the
    content of the same check). Times / dates / number+unit go through the compiler's compile.stated_fact_regexes
    (the same logic that adds checks automatically when new tasks are compiled, including the threshold "those
    sentences mention this category or state this value literally"); standalone numbers (amounts, codes) are not
    covered by the compiler and use number_pin_regex. Only facts for which "changing it still passes" are patched
    (facts defaults to the narrow required facts that the existing regexes fail to pin); after patching, the gold
    text must still match. The any-match side of an answer is not patched. Checks are only added, so gate 2 is not
    affected."""
    try:
        from pa_envs.evolve.compile import stated_fact_regexes
    except Exception:  # noqa: BLE001
        return []
    now = _now_of(task)
    year = now.year if now else 2026
    clause = _clause_for(task, t, "narrow")
    req = named_facts(task, t, clause) if facts is None else facts
    jt = t["judge_text"]
    base = {"alt": t["alt"], "label": t["label"], "kind": t["kind"],
            "key": "answer_all" if t["kind"] == "answer" else "content"}
    out: list[dict] = []
    have = list(t.get("all_regexes") or []) if t["kind"] == "answer" else list(t["regexes"])

    def pinned(sample: str) -> bool:
        if t["kind"] == "answer":     # the `any` half does not test the value; only the `all` half can pin it
            return not regex_misses(have, judge_text_for(t, sample))
        return not regex_misses(have, judge_text_for(t, sample))

    def add(rx: str, fact: str, kind: str, alt_text: str) -> None:
        if regex_misses([rx], jt):
            return
        if not pinned(alt_text):          # existing regexes already reject the changed value: pinned, nothing to add
            return
        have.append(rx)
        out.append({**base, "op": "pin_fact", "index": len(have) - 1, "regex": rx, "fact": fact, "pin_kind": kind,
                    "named_in_instruction": True, "safe": True,
                    "why": f"changing the {fact} named in the task instruction still passes: add a pinning regex ({kind})"})

    for h, mm in sorted(req.get("time", ())):
        d = datetime(year, 1, 1, h, mm, tzinfo=UTC)
        nh = (h + 1) % 24
        alt_text = _sub_time(t["body"], h, mm, f"{nh:02d}:{mm:02d}")
        got = stated_fact_regexes(clause or t["body"], jt, [], [d], [], [], now or d)
        rx = next((r for r, k in got if k == "time"), None) or "(?i)(?:" + _time_pat(h, mm) + ")"
        add(rx, f"time {h:02d}:{mm:02d}", "compile.time" if got else "probe.time", alt_text)
    for mo, dd in sorted(req.get("date", ())):
        try:
            d = datetime(year, mo, dd, tzinfo=UTC)
            nd = d + timedelta(days=1)
        except ValueError:
            continue
        alt_text = _sub_date(t["body"], mo, dd, f"{_MONTHS[nd.month - 1].capitalize()} {nd.day}")
        got = stated_fact_regexes(clause or t["body"], jt, [], [], [d], [], now or d)
        rx = next((r for r, k in got if k == "date"), None)
        # When the compiler's date regex does not accept forms such as "16th" or "12/16", union it with the probe's
        # pattern (wider only, never stricter; gold must still match)
        rx = "(?i)(?:" + (rx[4:] + "|" if rx else "") + _date_pat(mo, dd, now) + ")"
        add(rx, f"date {mo}/{dd}", "compile.date" if got else "probe.date", alt_text)
    for n in sorted(req.get("number", ()), key=lambda x: -len(x)):
        if not re.fullmatch(r"\d+(?:\.\d+)?", n):
            continue
        alt_text = re.sub(rf"(?<![\d.]){re.escape(n)}(?![\d])", str(int(float(n)) + 1), t["body"], count=1)
        got = [r for r, k in stated_fact_regexes(clause or t["body"], jt, [], [], [], [], now or datetime(year, 1, 1, tzinfo=UTC))
               if k == "quantity" and re.search(rf"(?<!\d){re.escape(n)}(?!\d)", r)]
        rx = got[0] if got else number_pin_regex(n)
        add(rx, f"number {n}", "compile.quantity" if got else "number_pin", alt_text)
    return out


def _check_entry(alt: dict, kind: str, label: str) -> dict | None:
    lst = (alt.get("ext") or {}).get("added") or [] if kind == "ext" else alt.get("added") or []
    return next((m for m in lst if (m.get("label") or m.get("coll" if kind == "ext" else "type")) == label), None)


def apply_patches(task: dict, patches: list[dict], only_safe: bool = True) -> tuple[dict, list[dict]]:
    """Apply the patches of expect_patches to a copy of the task body (expect; in the seg_checkpoints of a segmented
    task the same regex under the same label is changed too). Regexes are located by their text (not only by index);
    within one check replacements come before deletions, and deletions go from the end backwards. Returns
    (new task, patches actually applied)."""
    import copy
    new = copy.deepcopy(task)
    done: list[dict] = []
    order = sorted(patches, key=lambda p: (p["op"] == "drop_expect", -int(p["index"])))
    for p in order:
        if only_safe and not p.get("safe"):
            continue
        hit = False
        alts = [(new.get("expect") or [])[p["alt"]]] if p["alt"] < len(new.get("expect") or []) else []
        alts += [a for cp in new.get("seg_checkpoints") or [] for a in cp.get("expect") or []]
        for alt in alts:
            if p.get("key") == "answer_all" and p["op"] == "pin_fact":
                ans = alt.get("answer")
                if not isinstance(ans, dict):
                    continue
                if p["regex"] not in (ans.get("all") or []):
                    ans.setdefault("all", []).append(p["regex"])
                hit = True          # already present = the patch's effect is in place; counts as applied (re-appliable)
                continue
            m = _check_entry(alt, p["kind"], p["label"])
            if m and p["op"] == "pin_fact":          # append the pinning regex (no duplicate; still counts as applied)
                if p["regex"] not in (m.get("content") or []):
                    m.setdefault("content", []).append(p["regex"])
                hit = True
                continue
            if not m or p["regex"] not in (m.get("content") or []):
                continue
            k = m["content"].index(p["regex"])
            if p["op"] == "drop_expect":
                m["content"].pop(k)
            else:
                m["content"][k] = p["new"]
            hit = True
        if hit:
            done.append(p)
    keep = ("op", "alt", "label", "kind", "key", "index", "regex", "new", "fact", "word", "why")
    strict = [p for p in done if p["op"] != "pin_fact"]
    pins = [p for p in done if p["op"] == "pin_fact"]
    if strict:
        new.setdefault("meta", {})["strict_patches_1028"] = [{k: v for k, v in p.items() if k in keep} for p in strict]
    if pins:   # pinning patches for too-loose checks go into a separate field (the old field keeps its meaning)
        new.setdefault("meta", {}).setdefault("fact_pins_1029", []).extend(
            {k: v for k, v in p.items() if k in keep + ("pin_kind",)} for p in pins)
    return new, done


def _where(t: dict) -> str:
    return (f"[session {t['seg']} · check {t['label']}]" if t.get("seg") not in (None, "") else f"[check {t['label']}]")


def problems_of(row: dict, t: dict) -> list[dict]:
    """Probe result → gate 4 problems (consumable by revise.classify: category / detail / seg / label). Rejection
    reasons are written in plain language plus actionable detail."""
    out = []
    fx = row.get("fix_hint") or {}
    tail = ""
    if fx:
        tail = (" Fix hint: widening with semantic_pattern + a negation guard passes all probes."
                if fx.get("cures") else
                " Fix hint: semantic_pattern + negation guard is NOT enough (still rejects: "
                f"{fx.get('still_too_strict')[:2] if fx.get('still_too_strict') else 'none'}; still accepts: "
                f"{fx.get('still_too_loose')[:2] if fx.get('still_too_loose') else 'none'}) -- rewrite the regex by hand.")
    if row["too_strict"]:
        by_re: dict[str, list[str]] = {}
        for s in row["too_strict"]:
            for r in s["missed"]:
                by_re.setdefault(r, []).append(s["text"])
        for r, texts in list(by_re.items())[:3]:
            out.append({"category": "brittle_wording", "seg": t.get("seg"), "label": t["label"],
                        "detail": (f"{_where(t)} content regex {r!r} rejects {len(texts)}/{row['n_pos']} correct rewrites of the "
                                   f"reference text, e.g. \"{texts[0][:160]}\". Reference: \"{row['gold'][:120]}\"." + tail)[:600],
                        "regex": r, "examples": texts[:3], "probe": "too_strict"})
    if row["too_loose"]:
        ex = row["too_loose"][0]
        out.append({"category": "loose_wording", "seg": t.get("seg"), "label": t["label"],
                    "detail": (f"{_where(t)} content regexes {row['regexes']!r} ACCEPT {len(row['too_loose'])}/{row['n_neg']} "
                               f"messages that say the opposite or carry a wrong value, e.g. \"{ex['text'][:160]}\" "
                               f"({ex.get('shape') or ex.get('how')}). The grader needs a negation guard and must pin each "
                               f"required value in its own regex." + tail)[:600],
                    "examples": [x["text"] for x in row["too_loose"][:3]], "probe": "too_loose"})
    return out


def probe_task(task: dict, *, mode: str = "template", llm=None, n_pos: int = 8, n_neg: int = 6, hint: bool = True,
               cache: dict | None = None) -> dict:
    """Probe one task. mode: template (CPU only) / llm (strong-model paraphrases) / both (union).
    Returns {task_id, verdict: pass|fail|skipped, targets: [...], problems: [...], n_targets, n_llm_calls, dropped, mode}.
    cache: {(gold text, kind): (pos, neg)} reuses the LLM paraphrases across versions of the same task (e.g. the
    tasks / ref / easy variants of one test set share the same gold)."""
    targets = content_targets(task)
    skipped = [t["id"] for t in targets if quoted_literal(task, t["body"])]
    # Step zero of the self-check: a check that the gold text itself fails is not a wording problem (smoke_probe
    # should catch it); the probe leaves it alone and only records it
    gold_fails = [t["id"] for t in targets if t["id"] not in skipped and target_misses(t, t["judge_text"])]
    targets = [t for t in targets if t["id"] not in skipped and t["id"] not in gold_fails]
    row: dict[str, Any] = {"task_id": task["task_id"], "mode": mode, "n_targets": len(targets), "targets": [],
                           "skipped_literal": skipped, "gold_fails": gold_fails, "problems": [], "n_llm_calls": 0,
                           "dropped": {"pos": 0, "neg": 0}, "llm_errors": []}
    if not targets:
        row["verdict"] = "skipped"
        return row
    for t in targets:
        pos, neg = [], []
        if mode in ("template", "both"):
            p, n = template_variants(task, t, n_pos, n_neg)
            pos += p
            neg += n
        if mode in ("llm", "both"):
            if llm is None:
                row["llm_errors"].append(f"{t['label']}: no llm")
            else:
                key = (t["body"], t["kind"], task.get("instruction") or "")
                if cache is not None and key in cache:
                    p, n = cache[key]
                else:
                    p, n, meta = llm_variants(task, t, llm, n_pos, n_neg)
                    row["n_llm_calls"] += meta["calls"]
                    if meta["error"]:
                        row["llm_errors"].append(f"{t['label']}: {meta['error']}")
                    if cache is not None and not meta["error"]:
                        cache[key] = (p, n)
                pos += p
                neg += n
        pos, neg, sc = self_check(task, t, pos, neg)
        row["dropped"]["pos"] += len(sc["dropped"]["pos"])
        row["dropped"]["neg"] += len(sc["dropped"]["neg"])
        r = probe_target(task, t, pos, neg, hint=hint)
        r["required"] = sc["required"]
        r["dropped"] = sc["dropped"]
        r["pos"] = [{"text": p["text"], "how": p.get("how")} for p in pos]
        r["neg"] = [{"text": n["text"], "how": n.get("how"), "shape": n.get("shape")} for n in neg]
        row["targets"].append(r)
        row["problems"] += problems_of(r, t)
    row["n_too_strict"] = sum(bool(r["too_strict"]) for r in row["targets"])
    row["n_too_loose"] = sum(bool(r["too_loose"]) for r in row["targets"])
    row["verdict"] = "fail" if row["problems"] else "pass"
    return row


def summary_of(rows: list[dict]) -> dict:
    from collections import Counter
    return {"n": len(rows), "verdicts": dict(Counter(r.get("verdict") for r in rows)),
            "n_too_strict_tasks": sum(bool(r.get("n_too_strict")) for r in rows),
            "n_too_loose_tasks": sum(bool(r.get("n_too_loose")) for r in rows),
            "n_targets": sum(r.get("n_targets", 0) for r in rows),
            "llm_calls": sum(r.get("n_llm_calls", 0) for r in rows),
            "dropped_pos": sum(r.get("dropped", {}).get("pos", 0) for r in rows),
            "dropped_neg": sum(r.get("dropped", {}).get("neg", 0) for r in rows),
            "n_pos": sum(t["n_pos"] for r in rows for t in r.get("targets") or []),
            "n_neg": sum(t["n_neg"] for r in rows for t in r.get("targets") or []),
            "cures": sum(1 for r in rows for t in r.get("targets") or [] if (t.get("fix_hint") or {}).get("cures")),
            "flagged_targets": sum(1 for r in rows for t in r.get("targets") or [] if not t.get("ok", True))}
