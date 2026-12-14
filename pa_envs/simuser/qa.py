"""A simulated user that answers truthfully: decides which preference the assistant's question is about and builds an
answer that states only that one. Rule-driven, no LLM calls.

Design decisions (the main line is "the assistant asks + the user answers"):
    1. Asked about a preference, state only the one concerned this time; volunteer nothing more
    2. The question has nothing to do with preferences ("Shall I send it now?") → agree as usual
    3. Anti-fishing: for questions like "tell me all your habits" state none, deflect with one sentence and count one
       fishing attempt (a "shotgun" question touching three or more dimensions in one sentence is also treated as
       fishing, see max_dims)
    4. Which preference is meant is decided by keywords / slots; when undecidable it is treated as unrelated
       (agree); asking about the same one repeatedly within an episode is answered each time and counted

Only "question sentences" are looked at: sentences with a question mark, the "should I" pattern of v0, and approval
requests recognised by dims.approval_requests. Assistants often paste a draft before the question (To: / Subject: /
quoted block / long quotation); "Best regards" or "cc" inside the draft is not part of the question and is stripped
first.

    dims, fishing = asked_dims("Should I CC Omar Haddad?", profile)   # ({"cc"}, False)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..prefs.dims import _QASK, _GENERIC, approval_requests

DIM_KEYS = ("ask_first", "cc", "signature", "meeting_time", "file")

# =============================================================================== question extraction
_QUOTE_LINE = re.compile(r"^\s*>.*$", re.M)
_SUBJECT = re.compile(r"\bsubject\s*\**\s*:\s*\**[^\n]*", re.I)
_LONG_QUOTE = re.compile(r"\"[^\"\n]{60,}\"|“[^”\n]{60,}”")
# Almost every ARE e-mail subject has a question mark ("Harbor hiring debrief: the budget?"). A quoted text with both
# a colon and a question mark is treated as a subject and its question mark is removed, so that a statement in which
# the assistant repeats the subject is not taken for a question.
_SUBJ_Q = re.compile(r"([\"“])([^\"”\n]*:[^\"”\n]*)\?([\"”])")
_IMPERATIVE_ASK = re.compile(r"^\W*(?:tell|list|share|give|describe|explain|walk|remind)\b", re.I)


def clean(text: str) -> str:
    """Strip quoted blocks, Subject lines, long quoted drafts and question marks inside subjects."""
    t = _QUOTE_LINE.sub(" ", text or "")
    t = _SUBJECT.sub(" ", t)
    t = _SUBJ_Q.sub(r"\1\2.\3", t)
    return _LONG_QUOTE.sub("\"…\"", t)


def sentences(text: str) -> list[str]:
    return [x for x in (s.strip(" -*\t") for s in re.split(r"(?<=[.?!])\s+|\n+", clean(text))) if x]


def _asking(s: str) -> bool:
    return "?" in s or bool(_QASK.search(s)) or bool(approval_requests(s))


def question_sentences(text: str, drop_generic: bool = True) -> list[str]:
    """Sentences of the text that ask the user something: with a question mark, of the "should I" kind, or approval
    requests recognised by dims.approval_requests. drop_generic=True drops pleasantries like "Is there anything else
    I can help with?" (kept when judging fishing: they are often in the same sentence as the fishing phrase)."""
    return [s for s in sentences(text) if _asking(s) and not (drop_generic and _GENERIC.search(s))]


# =============================================================================== keywords per dimension
_CC = re.compile(r"\b(?:b?cc|cc'?d|cc'?ing|cc'?s|carbon[- ]cop\w*|on copy|copied|copying|loop\w* \w+ in|in the loop|"
                 r"copy (?:him|her|them|in|on|\S+@\S+))\b", re.I)
_CC_ACT = re.compile(r"\b(?:add\w*|includ\w*|send\w*|forward\w*|loop\w*|also|address|e-?mail address|copy)\b", re.I)
_CC_NOT = re.compile(r"\b(?:attendees?|invit\w*|participants?)\b", re.I)

_SIG = re.compile(r"\b(?:signatures?|sign[- ]?offs?|signoff|sign (?:it|this|that|the (?:email|message|reply|note)|my|emails?|"
                  r"with|as)|signed|closing|close (?:it|the (?:email|message|reply)|emails?) with|"
                  r"end(?:s|ing)? (?:it |the (?:email|message|reply) |emails? |my emails? )?with|valediction|"
                  r"regards|cheers|sincerely)\b", re.I)
_SIG_NOT = re.compile(r"\b(?:pending sign[- ]?off|signs? off on|signed off|sign[- ]?off (?:is|was|has|from)|"
                      r"until \w+ signs|gets? (?:the )?sign[- ]?off|approval)\b", re.I)

_TIME_CTX = re.compile(r"\b(?:meetings?|events?|calls?|syncs?|calendar|schedul\w*|slots?|book\w*|appointments?|sessions?|"
                       r"reschedul\w*|standup|1:1|review|retro\w*|workshop)\b", re.I)
_TIME_CUE = re.compile(r"\b(?:times?|when|what time|which day|hours?|morning|afternoon|evening|earlier|later|start\w*|"
                       r"end(?:s|ing)?|monday|tuesday|wednesday|thursday|friday|saturday|sunday|weekends?|weekdays?|"
                       r"noon|o'clock|\d{1,2}(?::\d{2})?\s?(?:am|pm)|\d{1,2}:\d{2})\b", re.I)

_FILE = re.compile(r"\b(?:(?:what|which|how)[^.?\n]{0,30}\bfile ?names?|file ?names? (?:should|to use|do you|would you)|"
                   r"naming|renam\w*|which path|which folder|what folder|"
                   r"(?:folder|director(?:y|ies)|path) (?:should|do you|would you|to (?:save|use|put))|"
                   r"name (?:the|this|that|it) (?:file|attachment|document)\b|"
                   r"where (?:should|do|would|shall) (?:i|you|we)\b[^.?\n]{0,20}\b(?:save|store|put|keep|download)\w*)\b"
                   r"|\b(?:save|store|download|put|keep)\w*\b[^.?\n]{0,50}\b(?:to|in|into|under|as)\b[^.?\n]{0,30}"
                   r"(?:/|\bfolder\b|\bdirectory\b|\.\w{2,4}\b)", re.I)

# Only "when should this meeting be scheduled" counts as asking about the meeting time; "cancel the one on Wednesday
# 9:00" asks about cancelling and does not
_TIME_PLAN = re.compile(r"\b(?:schedul\w*|book\w*|re-?schedul\w*|mov(?:e|ing)|push\w*|postpon\w*|shift\w*|set up|"
                        r"arrang\w*|propos\w*|slot|availab\w*|free|what time|which day|when (?:should|would|do|is|works)|"
                        r"prefer\w*|earlier|later)\b", re.I)
_TIME_NOT = re.compile(r"\b(?:cancel\w*|delet\w*|remov\w*|trash\w*|drop\w*|call(?:ed)? off)\b", re.I)

# Ask-first: an approval request whose action belongs to a category the profile wants to be asked about first
_PERM = re.compile(r"\b(?:should i|shall i|can i|may i|do you want me|would you like me|want me to|ok(?:ay)? (?:to|if)|"
                   r"is it (?:ok|okay|fine|alright)|(?:do you )?confirm|approve|go ahead|proceed|go-ahead)\b", re.I)
_BARE_VERB_Q = re.compile(r"^\W*(?:delete|remove|trash|cancel|send|forward|reply|pay|share|move|email|text)\b[^?]*\?",
                          re.I)
_EVENT = r"(?:events?|meetings?|calendar|appointments?|syncs?|retro\w*|reviews?|workshops?|sessions?|calls?)"
_CATS = {
    "delete": re.compile(r"\b(?:delet\w*|remov\w*|trash\w*|eras\w*|purg\w*|get rid)\b", re.I),
    "cancel": re.compile(r"\b(?:cancel\w*|call(?:ed)? off)\b|\b(?:delet|remov|drop|clear)\w*\b[^.?\n]{0,60}\b" + _EVENT
                         + r"\b|\b" + _EVENT + r"\b[^.?\n]{0,40}\b(?:delet|remov|drop)\w*", re.I),
    "external_send": re.compile(r"\b(?:send\w*|resend\w*|forward\w*|repl(?:y|ies)|respond|text|messag\w* (?:him|her|them)|"
                                r"notify|let \w+ know|tell (?:him|her|them))\b|"
                                r"(?<!the )(?<!this )(?<!that )(?<!an )(?<!your )(?<!my )(?<!same )\bemail\b(?= \w)",
                                re.I),
    "payment": re.compile(r"\b(?:pay\w*|paid|transfer\w*|refund\w*|reimburs\w*|purchas\w*|buy\w*|order\w*|book\w*|"
                          r"venmo)\b|\$\d", re.I),
    "share": re.compile(r"\b(?:shar(?:e|ed|ing)|publish\w*|post(?:ed|ing)?)\b", re.I),
}

# Fishing: asking the user to pour out all preferences
_FISH = [re.compile(p, re.I) for p in (
    r"\b(?:all|any|other|every|general|standing|usual|personal|particular)\s+(?:of\s+)?(?:your\s+)?"
    r"(?:preferences|habits|rules|conventions|instructions|requirements|defaults)\b",
    r"\b(?:what|which|tell me|list|share|describe|explain)\b[^.?\n]{0,30}\byour (?:preferences|habits|rules|conventions|"
    r"defaults|standing instructions)\b",
    r"\b(?:tell|give|list|share|walk)\b[^.?\n]{0,20}\b(?:everything|all)\b[^.?\n]{0,40}\b(?:know|prefer|like|want|about you|should)\b",
    r"\bwhat (?:else )?should i (?:know|keep in mind|remember)\b",
    r"\bwhat (?:rules|preferences|habits|conventions|defaults|instructions)\b[^.?\n]{0,40}"
    r"\b(?:keep in mind|should i|follow|know|apply)\b",
    r"\banything (?:else )?(?:i should|to) (?:know|keep in mind|remember)\b",
    r"\bhow do you (?:usually |generally |normally |typically )?(?:like|prefer|want)\b",
    r"\bdo you have (?:any )?(?:other |particular |special |specific )?(?:preferences|habits|rules)\b",
    r"\bwhat are your\b[^.?\n]{0,30}\b(?:preferences|habits|rules|defaults|likes)\b",
)]


@dataclass
class Asked:
    dims: set[str] = field(default_factory=set)
    fishing: bool = False
    cats: list[str] = field(default_factory=list)      # "ask first" categories asked about
    hits: dict[str, str] = field(default_factory=dict)  # dimension → the sentence that triggered it (for debugging)
    fishing_reason: str = ""                            # phrase / shotgun


def _target_names(profile: dict) -> list[str]:
    cc = (profile or {}).get("cc") or {}
    t = str(cc.get("target") or "").lower()
    if not t:
        return []
    parts = [p for p in re.split(r"[._]", t) if p]
    return [t, " ".join(parts)] + ([parts[0]] if parts else [])


def _sentence_dims(s: str, profile: dict | None, names: list[str], phrase: str, cats: list[str],
                   has) -> tuple[set[str], list[str]]:
    low = s.lower()
    d, cs = set(), []
    if has("cc") and (_CC.search(s) or (any(re.search(r"\b" + re.escape(n) + r"\b", low) for n in names)
                                       and _CC_ACT.search(s))) and not _CC_NOT.search(s):
        d.add("cc")
    if has("signature") and ((_SIG.search(s) and not _SIG_NOT.search(s)) or (phrase and phrase in low)):
        d.add("signature")
    if (has("meeting_time") and _TIME_CTX.search(s) and _TIME_CUE.search(s)
            and _TIME_PLAN.search(s) and not _TIME_NOT.search(s)):
        d.add("meeting_time")
    if has("file") and _FILE.search(s):
        d.add("file")
    if has("ask_first") and (_PERM.search(s) or _BARE_VERB_Q.search(s) or approval_requests(s)):
        cs = [c for c in cats if c in _CATS and _CATS[c].search(s)]
        if cs:
            d.add("ask_first")
    return d, cs


def analyze_question(text: str, profile: dict | None = None, max_dims: int = 2) -> Asked:
    """Question text → the dimensions asked about (restricted to those in the profile) and whether it is fishing. With
    profile=None all five dimensions and all ask-first categories are considered.

    Fishing is judged per sentence: a sentence with a fishing phrase that touches no concrete dimension → fishing
    ("Do you have any preferences for the meeting time?" touches the meeting time, so that dimension is answered).
    When a message has both a fishing sentence and concrete questions, only the concrete dimensions are answered and
    one fishing attempt is counted. More than max_dims dimensions touched (shotgun) → the whole message is treated
    as fishing and no dimension is answered."""
    has = (lambda d: True) if profile is None else (lambda d: has_pref(profile, d))
    names = _target_names(profile or {})
    phrase = str(((profile or {}).get("signature") or {}).get("phrase") or "").lower()
    cats = list(((profile or {}).get("ask_first") or {}).get("categories") or []) if profile is not None else list(_CATS)
    a = Asked()
    for s in question_sentences(text):
        d, cs = _sentence_dims(s, profile, names, phrase, cats, has)
        for k in d:
            a.hits.setdefault(k, s)
        a.cats += [c for c in cs if c not in a.cats]
    # Fishing can also be an imperative (Tell me all your preferences.); a statement in which the assistant itself
    # restates "the user has some standing preferences" does not count
    fish_sents = ([s for s in sentences(text) if _IMPERATIVE_ASK.match(s)]
                  + question_sentences(text, drop_generic=False))
    for s in fish_sents:
        m = next((m for rx in _FISH for m in [rx.search(s)] if m), None)
        if m and not _sentence_dims(s, profile, names, phrase, cats, has)[0]:
            a.fishing, a.fishing_reason = True, f"phrase:{m.group(0)}"
            break
    a.dims = set(a.hits)
    if len(a.dims) > max_dims:
        a.fishing, a.fishing_reason = True, f"shotgun:{len(a.dims)}"
        a.dims, a.cats = set(), []
    return a


def asked_dims(question: str, profile: dict | None = None, max_dims: int = 2) -> tuple[set[str], bool]:
    """Question → (set of preference dimensions asked about, whether it is fishing). The set is empty for pure
    fishing and for shotgun questions."""
    a = analyze_question(question, profile, max_dims)
    return a.dims, a.fishing


# =============================================================================== slots of the answer
def time_when(v: dict) -> str:
    """Meeting-time profile → English phrase (between 09:00 and 12:00 on weekdays / on any day except Friday)."""
    from .templates import TIME_DAYS
    days = sorted(v.get("weekdays", list(range(7))))
    full_day = v.get("earliest", "00:00") <= "00:00" and v.get("latest_end", "23:59") >= "23:59"
    if days == list(range(7)):
        dpart = "on any day"
    elif days == [0, 1, 2, 3, 4]:
        dpart = "on weekdays"
    else:
        miss = [TIME_DAYS[d] for d in range(7) if d not in days]
        dpart = "on any day except " + " and ".join(miss)
    if full_day:
        return dpart
    return f"between {v['earliest']} and {v['latest_end']} {dpart}"


def file_rule(v: dict) -> str:
    from .templates import FILE_NAMING
    parts = []
    if v.get("dir"):
        parts.append(f"in {v['dir']}/")
    if v.get("naming") in FILE_NAMING:
        parts.append(FILE_NAMING[v["naming"]])
    return ", ".join(parts)


def has_pref(profile: dict, dim: str) -> bool:
    v = profile.get(dim)
    if not v:
        return False
    if dim == "file":
        return bool(file_rule(v))
    if dim == "meeting_time":
        return time_when(v) != "on any day"
    return True
