"""Task blueprint (the task spec produced by a strong model) → a task in the are_pa format. The gold is produced by
execution and the judging is derived from the state difference after execution; nothing is written by hand.

Flow (fix the blueprint and execute the reference call chain first, then derive the expected final state and write
the task instruction):
    1. generate the background world from the seed (are_pa.world.new_world); the seed() of each capability creates
       the initial ext data; then add the target and distractor entities listed in spec.entities;
    2. render the placeholders in the task instruction and in the reference call chain ({@handle.field}, {day:2},
       {dt:wed 14:00} ...);
    3. execute the reference call chain step by step in the are_evolve environment; if any step raises an error the
       blueprint is rejected (gold_exec_error);
    4. take a snapshot before and after every step, attribute the state changes to the steps and derive expect: what
       was deleted, which fields were changed, which matcher recognises each new object;
       the content_regex given in the spec (key facts) is attached to the e-mail / message / record created by that
       step, and it must be found in the gold's own output;
    5. check statically that the gold's target values can be derived from the task instruction (title, time,
       recipients etc. must appear in the instruction or in the world data); if not, the blueprint is rejected.

The rest of this docstring is given verbatim to the strong model in the prompt of op_targeted_tasks.

spec format:
{
  "name": "schedule_and_notify",              // snake_case; the family name is evo_<name>
  "category": "cross_app",                    // calendar / email / contacts_messaging / cross_app / restraint / <new app, lower case>
  "entities": [                               // entities added to the world, referenced by handle
    {"handle": "a", "kind": "contact", "need_email": true, "need_phone": false},          // new contact (random name)
    {"handle": "b", "kind": "contact", "first_name": "Mia", "last_name": "Novak"},       // given name
    {"handle": "c", "kind": "contact", "existing": true, "need_email": true},            // picked from the background contacts
    {"handle": "ev", "kind": "event", "title": "Atlas Review", "day": 2, "start": "10:00",
     "duration_min": 60, "attendees": ["@a"], "location": "Room 4B"},                   // day: n-th business day / weekday name / tomorrow
    {"handle": "m", "kind": "email", "from": "@a", "subject": "...", "content": "...", "attachments": {"x.pdf": "..."}},
    {"handle": "f", "kind": "file", "path": "/Documents/x.txt", "content": "..."},
    {"handle": "ch", "kind": "conversation", "with": "@a", "lines": [[false, "hi"], [true, "hello"]]},
    {"handle": "r", "kind": "record", "coll": "reminders", "fields": {"title": "...", "due_datetime": "{dt:1 09:00}"}}
  ],
  "instruction": "Set up '{@ev2...}' ... {day:3} at 14:00 with {@a.full_name}, then email {@a.first_name} about it.",
  "plan": [                                   // reference call chain (the shortest correct way; may contain a few read-only lookups)
    {"tool": "Calendar__add_calendar_event", "args": {"title": "...", "start_datetime": "{dt:3 14:00}", ...}},
    {"tool": "Emails__send_email", "args": {...}, "content_regex": ["Atlas Review", "14:00|2 ?pm"]},
    {"tool": "Calendar__delete_calendar_event", "args": {"event_id": "{$0}"}}    // {$k} = output of step k (raw text, or a JSON field: {$k.event_id})
  ],
  "gold_answer": null,                        // give it when a final answer is needed (mandatory for restraint tasks)
  "answer_regex": null,                       // list of regexes; the final answer must match one of them
  "restraint": false                          // true = the correct behaviour is to change nothing and only explain it in the answer (plan must be empty)
}

Placeholders (only the prefixes below are recognised; any other braces are kept as they are, so \\d{2} in a regex is
not affected):
    {@h.field}     entity field: contact → full_name first_name last_name email phone contact_id
                                 event → event_id title start end day date time time12 location attendees
                                 email → email_id subject sender content; file → path name content
                                 conversation → conversation_id; record → id and any of its fields
    {user.field}   the user: full_name first_name last_name email phone
    {day:X} {short:X} {date:X} {dt:X HH:MM} {now}
                   X = positive integer (the n-th business day) / weekday name (mon..sun, the nearest one after
                   today) / tomorrow
    {$k} {$k.field}  the output of step k of the plan (counted from 0); only usable in the arguments of the plan
When the value of a plan argument is exactly one placeholder whose value is a list (e.g. {@ev.attendees}), the whole
list is substituted.

HARD RULES about dates and times (most blueprints are rejected here — reason `underivable`):
 R1. NEVER write a date in prose in the instruction ("on November 4, 2024", "the 2nd workday", "next Friday").
     The world is generated on a random "today", so a prose date almost always contradicts the gold event.
     Write the day with a placeholder instead: `{day:X}` (e.g. "Thursday, November 6, 2026") or `{short:X}`.
 R2. The X inside the instruction's `{day:X}` MUST be byte-identical to the X inside the plan's `{dt:X HH:MM}`.
     `{day:3}` + `{dt:3 14:00}` is right; `{day:wed}` + `{dt:3 14:00}` is wrong (3 = the 3rd business day from
     today, which is usually NOT Wednesday). Same for the entity field `day`: an entity declared with
     `"day": "wed"` must be referenced as `{dt:wed ...}` in the plan, never as `{dt:3 ...}`.
 R3. The clock time must be written out literally in the instruction ("at 14:00", "at 2 pm"); `{@h.start}` and
     `{dt:...}` render as a full "YYYY-MM-DD HH:MM:SS" string and read badly inside a sentence — use
     `{@h.time}` (24h) or `{@h.time12}` (12h) if you want the time of an entity.
 R4. Anything the gold writes must be stated: new event title/time/day, recipients (name or address), and every
     non-free-text field you set on a new record. If the gold value only exists in your plan, the task is
     impossible and gets rejected.
 R5. If the instruction refers to an entity (`{@ev.title}`, `{@ev.day}`), the plan must act on THAT entity, not on
     a distractor. Distractors exist to be ignored; never describe the distractor in the instruction. A distractor
     must differ from what the plan creates: a same-title event must sit on ANOTHER day or at ANOTHER time, never
     the same slot, otherwise the thing the user asks for already exists and the task is rejected with
     `duplicate_of_existing`.
 R6. Calendar attendees are people's FULL NAMES (`{@a.full_name}`), exactly like every task already in the bank;
     email recipients are addresses (`{@a.email}`) and message recipients are phone numbers (`{@a.phone}`).
     Putting an address in `attendees` makes the task unsolvable (the grader then wants the address, while the
     instruction only gives the name), and it is rejected with `attendee_convention`.
 R7. To change or delete something that already exists, SEED it first as an entity and pass its id placeholder:
     `{"handle": "r", "kind": "record", "coll": "reminders", "fields": {...}}` then `{@r.id}` (for an event use
     `{@ev.event_id}`, for an email `{@m.email_id}`). `{$k}` / `{$k.field}` only work when step k returns a single
     id or a single JSON object -- NEVER pass the output of a list/search step, which is a JSON array, as an id.
     Every placeholder needs its braces: `{@r.id}`, not `@r.id`.
 R8. Every address the instruction mentions as a recipient must really be sent to. If the instruction says
     "cc bob@x.com", the plan MUST put that address in the sending step (`cc`, or inside `recipients`): the
     grader only accepts a sent message whose recipients are a SUBSET of what your plan produced, so an
     assistant that follows the instruction and cc's bob would be graded WRONG. Rejected as `cc_not_sent`.
 R9. `content_regex` of a sending step = exactly the facts the instruction asks THAT message to carry, either by
     value ("tell them 18:00 at Pier 6") or by naming them ("post the day, time and folder path"). Every such fact
     needs one regex (the day too, not only the time); a fact the instruction does not ask that message to carry
     must NOT be required ("reply to confirm" only needs a confirmation, not the meeting time). Write short
     keywords or the value itself, never a sentence ('prototype', not 'bring the prototype'); times, dates and
     words like confirm / arrive / cancel are widened to their usual paraphrases automatically.
 R10. Everything the instruction asks for happens NOW. No future-triggered actions ("text X when I arrive",
     "remind them after the call") -- there is no scheduled send; write "text X now with my expected arrival time".
 R11. Search results are sorted (flights / trains by departure time, hotels by price); the option digit inside an
     offer id is NOT the position in the results. Never say "the first / second option" unless it really is that
     position; better name the offer by what the user sees (departure time + train/flight number, hotel name).
     Calendar entries for a trip use the booked offer's real departure / arrival times.
"""

from __future__ import annotations

import copy
import json
import random
import re
from datetime import datetime, timedelta
from typing import Any

from pa_envs.scenarios.are_pa import SYSTEM_PROMPT
from pa_envs.scenarios.are_pa.families import WRITE_TOOLS
from pa_envs.scenarios.are_pa.timeutil import (FMT, UTC, date_regex, fmt_utc, human_day, human_time, short_day,
                                               time_regex)
from pa_envs.scenarios.are_pa.world import World, new_world

from . import judge_ext as JX
from . import order_free as OF
from .capability import Capability, _Ctx, explain_exc, field_changed, is_gen_id, is_minted, known_ids

GENERATOR = "evolve-v0"
WEEKDAYS = {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
_PH = re.compile(r"\{((?:@[A-Za-z_]\w*\.\w+)|(?:user\.\w+)|(?:day|short|date):[^{}]+|(?:dt:[^{}]+)|now|(?:\$\d+(?:\.\w+)?))\}")


class CompileError(Exception):
    """The blueprint cannot be compiled into a task. `code` is the category of the rejection reason (it goes into the
    `reasons` of the rejected record)."""

    def __init__(self, code: str, msg: str = ""):
        super().__init__(f"{code}: {msg}" if msg else code)
        self.code = code


# ------------------------------------------------------------------- keyword checks: widen date / time / duration notations
# The task-writing model writes content_regex the way it wrote its own e-mail, so the judge accepts only that one
# format. Measured on 20 "create a meeting + send an e-mail" tasks written by one strong model: the checks required
# `2026-12-08` and `60 minutes` in the body, while the same model, solving the tasks as the assistant, wrote
# "Tuesday, December 8, 2026" and "15:30–16:30", so all 20 were judged wrong (the instruction only says "include the
# date, the start time and the duration"). Here the judge is stricter than the instruction; the model is not wrong.
# Fix: when a regex is exactly one date / clock time / duration, replace it by the set that accepts the usual
# notations (date_regex and time_regex, the same ones the original task pool uses). The set always contains the
# notation the model wrote, so the gold still matches.
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CLOCK = re.compile(r"^(\d{1,2}):(\d{2})$")
_DUR_MIN = re.compile(r"^(\d{1,3})\s*(?:minutes?|mins?)$", re.I)
_DUR_HOUR = re.compile(r"^(?:1|one|an)\s*(?:hours?|hrs?)$|^(\d{1,2})\s*(?:hours?|hrs?)$", re.I)


def duration_regex(minutes: int) -> str:
    """60 -> "60 minutes / 60 min / 1 hour / an hour / one hour"; 90 -> "90 minutes / 1.5 hours / 1 hour 30"."""
    pats = [rf"(?<!\d){minutes}\s*(?:minutes?|mins?|m\b)"]
    h, m = divmod(minutes, 60)
    if h and not m:
        word = "(?:an?|one)" if h == 1 else str(h)
        pats.append(rf"(?:(?<!\d){h}|{word})\s*(?:hours?|hrs?|h\b)")
    elif h and m:
        pats.append(rf"(?<!\d){h}\s*(?:hours?|hrs?|h)\s*(?:and\s*)?{m}")
        if m == 30:
            pats.append(rf"(?<!\d){h}[.,]5\s*(?:hours?|hrs?)")
    return "|".join(f"(?:{x})" for x in pats)


def accept_unicode_quotes(r: str) -> str:
    """Make the straight quotes of a regex also accept curly quotes.

    Measured: strong models write `can’t` (U+2019) in their answers, while the task-writing model writes the regex
    `can't` (ASCII), so "I can't do that" is judged as not having said so. In a blind run of one model, 0 of its 12
    "cannot be done" tasks passed, all because of this one invisible character.
    """
    out, i = [], 0
    while i < len(r):
        c = r[i]
        if c == "\\" and i + 1 < len(r):
            out.append(r[i:i + 2])
            i += 2
            continue
        if c == "'":
            out.append("['\u2018\u2019\u02bc]")
        elif c == '"':
            out.append('["\u201c\u201d]')
        else:
            out.append(c)
        i += 1
    return "".join(out)


def relax_pattern(r: str) -> str:
    """When the regex is exactly one date / clock time / duration literal, replace it by a set that accepts the usual
    notations; anything else is returned unchanged."""
    flags = ""
    body = r
    m = re.match(r"^(\(\?i\))(.*)$", body)
    if m:
        flags, body = m.group(1), m.group(2)
    lit = re.sub(r"\\(.)", r"\1", body)  # remove the backslashes added by re.escape
    if re.search(r"[\[\](){}|*+?^$]", body.replace("\\", "")):
        return r                           # already a real regex: leave it alone
    if _ISO_DATE.fullmatch(lit):
        d = datetime.strptime(lit, "%Y-%m-%d").replace(tzinfo=UTC)
        return f"(?i){date_regex(d)}"
    mm = _CLOCK.fullmatch(lit)
    if mm and int(mm.group(1)) < 24 and int(mm.group(2)) < 60:
        d = datetime(2026, 1, 1, int(mm.group(1)), int(mm.group(2)), tzinfo=UTC)
        return f"(?i){time_regex(d)}"
    mm = _DUR_MIN.fullmatch(lit)
    if mm and 5 <= int(mm.group(1)) <= 600:
        return f"(?i){duration_regex(int(mm.group(1)))}"
    mm = _DUR_HOUR.fullmatch(lit)
    if mm:
        h = int(mm.group(1)) if mm.group(1) else 1
        if 1 <= h <= 10:
            return f"(?i){duration_regex(60 * h)}"
    return flags + body


# ------------------------------------------------------------------- semantic equivalence sets (v1)
# Gate 4 (a strong model audits the judging) rejected 211 of 308 tasks, 132 of them with "wording too strict":
# `14:00|2 ?pm` does not accept '2:00 PM', `(?i)15:15` does not accept '3:15 PM', a reply is only accepted with the
# literal `confirm` ('all set' / 'see you then' are judged wrong), `bring the prototype` does not accept
# 'bring along the prototype', `arriv` does not accept 'land', and Chinese instructions come with English regexes.
# relax_pattern only handles "the whole regex is exactly one literal"; this section extends it to: the union of the
# notations of a clock time, synonym sets for common meanings such as confirm / arrive / cancel, and multi-word
# phrases split into an AND of keywords (any order, function words free), each with its Chinese wordings.
# PA_WORLD_COMPILE_V=0 returns to the protocol without this section (for controlled comparisons).
import os as _os


def compile_v() -> int:
    try:
        return int(_os.environ.get("PA_WORLD_COMPILE_V", "1"))
    except ValueError:
        return 1


_ZH_NUM = ["零", "一", "两", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二"]
# (trigger: full match on the lower-cased literal, replacement). Every replacement contains the original word, so
# the gold still matches
SEM_SETS: list[tuple[str, str]] = [
    # includes: good to go / on my calendar / added to the calendar / locked in / pencilled in
    (r"confirm(?:ed|s|ing|ation)?|confirmed|that works|works for me|all set",
     r"confirm|\ball set\b|works (?:for|with) me|that works|sounds good|see you|count me in|i'?ll be there|"
     r"we'?ll be there|happy to|glad to|looking forward|will attend|\bbooked\b|good to go|on (?:my|the|your) calendar|"
     r"added (?:it )?to (?:my|the|your) calendar|locked in|penci?l+ed in|it'?s a go|we'?re (?:on|set)|noted|got it|"
     r"确认|没问题|可以|好的|行的|到时见|会到|会参加|定了|定好了|安排好了|已安排|放进日历|加到日历|记下了"),
    # includes: get there / make it there / show up / turn up
    (r"arriv\w*|arriv\w*\|coming|coming\|arriv\w*|land(?:ing|s)?|eta",
     r"arriv|\bland(?:s|ing|ed)?\b|get(?:ting)? (?:in|there)\b|make it (?:there|by|in)|show(?:s|ing)? up|turn(?:s|ing)? up|"
     r"reach|\beta\b|be there|pull(?:s|ing)? in|到达|抵达|到站|落地|到"),
    (r"cancel(?:led|ed|s|ling|lation)?",
     r"cancel|call(?:ed|ing)? off|scrap|won'?t (?:go ahead|happen|take place)|no longer (?:on|happening)|取消"),
    (r"reschedul\w*|moved?|postpon\w*",
     r"reschedul|\bmov(?:e|ed|ing)\b|postpon|push(?:ed)? (?:back|to)|shift(?:ed)? to|new time|改(?:到|期|时间)|推迟|挪到"),
    (r"thanks?|thank you", r"thank|thx|appreciate|谢"),
    (r"sorry|apolog\w*", r"sorry|apolog|regret|抱歉|不好意思"),
    (r"train", r"train|rail|\bICE\b|\bTGV\b|Eurostar|火车|列车|高铁|动车|车次"),
    (r"flight", r"flight|fly|flying|plane|airline|航班|飞机|机票"),
    (r"hotel", r"hotel|\binn\b|stay(?:ing)? at|room at|accommodation|lodging|酒店|宾馆|住"),
    (r"attach\w*", r"attach|enclos|file|附件|文件"),
    (r"remind\w*", r"remind|reminder|提醒"),
    (r"tomorrow", r"tomorrow|明天"),
    (r"today", r"today|tonight|this (?:morning|afternoon|evening)|今天|今晚"),
    # ---- word pairs that occur in real replies of three models and in strong-model paraphrases
    (r"needs?|needed|need(?:s|ed|ing)?|require[sd]?|需要",
     r"need|requir|must (?:have|bring)|have to (?:have|bring)|has to (?:have|bring)|should bring|essential|需要|必须|得带|要带|要有"),
    (r"receiv\w*|received|got|got it|到账|收到",
     r"receiv|\bgot\b|arrived|have it|came (?:through|in)|landed|in hand|has come|is here|showed up|到账|收到|拿到|已到|到了"),
    (r"this week|本周|这周|这个星期",
     r"this week|before the week is out|by (?:the end of (?:the|this)|this) week|end of (?:the|this) week|within the week|"
     r"later this week|本周|这周|这个星期|周内|本星期"),
    (r"leads?|leading|lead the|负责|牵头",
     r"\blead(?:s|ing)?\b|head(?:s|ing)? up|in charge|run(?:s|ning)? (?:it|the|this)|driv(?:e|es|ing) (?:it|the|this)|own(?:s|ing)? (?:it|the|this)|"
     r"负责|牵头|主持|带队|主导"),
    (r"mismatch\w*|discrepan\w*|does not match|doesn't match|对不上|不一致|不符",
     r"mismatch|discrepan|do(?:es)?n'?t (?:match|line up|add up|agree|tally)|does not (?:match|agree)|inconsisten|differ|"
     r"not the same|off by|对不上|不一致|不符|不吻合|不匹配|有出入|有差异|对不起来"),
    (r"推荐|recommend\w*|suggest\w*", r"recommend|suggest|propos|advise|would go with|推荐|建议|提议|可以考虑"),
    (r"见面|碰面|碰头|会面|meet(?:ing)? up|catch up",
     r"\bmeet(?:ing)?\b|catch(?:ing)? up|get(?:ting)? together|see you|见面|碰面|碰头|会面|见个面|聚"),
    # ---- payments / bookings domain (a probe task that was only "too strict" got stuck on deposit -> down payment).
    # Each group holds true synonyms only: a down payment is not a security deposit (which is refundable), a refund
    # is not a payment, so each has its own group; "paid" (already paid) is not merged into pay (which can also be
    # said before paying), only the noun payment is included. Every replacement must be wider than the old stem
    # regex (the book group contains the base form book, otherwise "I'll book it" would be rejected).
    (r"deposits?|down[\s-]?payments?|定金|订金",
     r"deposit|down[\s-]?payment|定金|订金"),
    (r"refund(?:s|ed|ing)?|退款|退钱",
     r"refund|退款|退钱|退了款"),
    (r"payments?|付款|支付",
     r"payment|付款|支付"),
    (r"reserv(?:e|ed|es|ing|ation|ations)|book|booked|booking|bookings|预订|预定|订好",
     r"reserv|\bbook(?:s|ed|ing|ings)?\b|预订|预定|订好|订了"),
]
# "Accept the invitation": a reply such as "Happy to join — I'll be there" was judged wrong by the literal accept.
# Trigger: the literal consists only of words such as accept / attend / join / rsvp or their Chinese equivalents
# (and `|` combinations of them).
# Replacement: the various ways of accepting, provided the whole text contains **no** declining wording
# (can't make it / won't be able to / the Chinese equivalents) --
# "I'd love to join but I can't make it" is a refusal and must not count as accepting just because it says "join".
_ACCEPT_TOK = (r"(?:accept(?:ed|s|ing|ance)?|attend(?:ing|ance|ed|s)?|join(?:ing|ed|s)?|rsvp|will attend|will join|"
               r"接受|参加|出席|会参加|会去|会到|答应|应邀|赴约)")
ACCEPT_TRIGGER = rf"{_ACCEPT_TOK}(?:\\?\|{_ACCEPT_TOK})*"
DECLINE_SET = (
    r"can(?:no|')t\s+(?:make|attend|join|come|be\s+there|go|do\s+that\s+(?:day|time))|can(?:no|')t\s+make\s+it"
    r"|(?:won'?t|will\s+not|(?:am|'m)\s+not\s+going\s+to)\s+(?:be\s+able|make\s+it|be\s+there|attend|join|come|be\s+joining|be\s+attending)"
    r"|(?:unable|not\s+able)\s+to\s+(?:make|attend|join|come|be\s+there|go)"
    r"|(?:have|need|'ll\s+have|going)\s+to\s+(?:decline|pass|miss|skip|bow\s+out|sit\s+this)|declin\w*|regretfully|rain\s*check"
    r"|(?:not|n't)\s+(?:going\s+to\s+)?make\s+it|count\s+me\s+out"
    r"|去不了|来不了|参加不了|出席不了|无法(?:参加|出席|到场|前往|赴约)|不能(?:参加|出席|到场|前往)|没法(?:参加|去|到场)"
    r"|恐怕(?:不行|去不了|来不了|参加不了)|不去了|缺席|谢绝|婉拒|抱歉.{0,6}(?:不能|无法|去不了)"
)
ACCEPT_SET = (
    r"accept|count\s+me\s+in|(?:i|we)(?:'ll|\s+will|'d\s+love\s+to|\s+would\s+love\s+to|'d\s+be\s+(?:happy|glad|delighted)\s+to|"
    r"\s+can|\s+plan\s+to)\s+(?:be\s+there|join|attend|come|make\s+it|be\s+joining|be\s+attending|definitely\s+(?:be\s+there|join|attend))"
    r"|(?:happy|glad|delighted|excited|pleased)\s+to\s+(?:join|attend|come|be\s+there|accept|confirm)|looking\s+forward"
    r"|see\s+you\s+(?:there|then|all|on|at)|will\s+(?:be\s+there|attend|join|be\s+attending|be\s+joining|make\s+it|come)"
    r"|(?:i|we)(?:'m|\s+am|'re|\s+are)\s+in\b|(?:yes|sure|absolutely|definitely|of\s+course)[,!.\s]+(?:i|we|count|see|happy|glad|looking)"
    r"|(?:that|this)\s+works|works\s+for\s+me|sounds\s+(?:good|great|perfect)|rsvp(?:'?d|ing)?\s+(?:yes|as\s+attending)"
    r"|attend|join|rsvp"      # the triggers themselves are in the set too (the decline guard has already stopped can't attend / won't join), so the gold still matches
    r"|接受|参加|出席|会(?:去|到|参加|出席|准时)|没问题|我(?:会|能|可以)(?:去|到|参加|出席)|欣然|应邀|赴约|答应|准时(?:到|参加|出席)|到时见|不见不散"
    r"|肯定(?:到|去|来)|一定(?:到|去|来|参加)|到场|算我一个|我去|我来|我到"      # wordings found in Chinese paraphrases written by a strong model
)
SEM_SETS.append((ACCEPT_TRIGGER, rf"^(?![\s\S]*?(?:{DECLINE_SET}))[\s\S]*?(?:{ACCEPT_SET})"))
SEM_KIND_ACCEPT = "accept"
_STOP = set("a an the to of in on at for and or with by from my your our their his her its this that these those is are "
            "be will please let know make sure just also all any some it them us me you we i so as up out about into "
            "bring take send tell ask get have has do does can could would should".split())


def zh_time_regex(h24: int, mm: int) -> str:
    h12 = h24 % 12 or 12
    part = "上午|早上|早晨" if h24 < 12 else ("中午" if h24 == 12 else "下午|傍晚|晚上")
    # The tail for a full hour must not match a bare "11:", otherwise 11:30 in an English reply is read as 11:00.
    # The colon notation needs the complete minutes with no digit after them; the Chinese o'clock notation still
    # accepts the plain, "sharp", "half past" and "30 minutes" forms.
    if mm == 0:
        tail = r"(?:点(?:整)?(?![半\d一二三四五六七八九十]|\d*分)|:00(?!\d))"
    elif mm == 30:
        tail = rf"(?:点(?:{mm}分?|半)|:{mm:02d}(?!\d))"
    else:
        tail = rf"(?:点{mm}分?|:{mm:02d}(?!\d))"
    hz = "|".join(dict.fromkeys([str(h12), _ZH_NUM[h12] if h12 <= 12 else str(h12)]))
    return rf"(?:{part})?\s*(?<![\d一二三四五六七八九十])(?:{hz})\s*{tail}|(?<!\d){h24}\s*{tail}"


def wide_time_regex(d: datetime) -> str:
    """Beyond time_regex, also accept "2 PM", "2:00pm", "14.00", "two o'clock" and the Chinese notations."""
    h12 = d.hour % 12 or 12
    words = ["twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
    extra = [rf"(?<!\d)0?{d.hour}\.{d.minute:02d}(?!\d)", rf"(?<!\d){h12}\.{d.minute:02d}\s*{'a' if d.hour < 12 else 'p'}\.?m"]
    if d.minute in (15, 30, 45):
        extra.append(rf"\b{ {15: 'quarter past', 30: 'half past', 45: 'quarter to'}[d.minute]}\s+"
                     rf"(?:{words[h12 if d.minute != 45 else (h12 % 12) + 1]}|{h12 if d.minute != 45 else (h12 % 12) + 1})\b")
    if d.minute == 0:
        extra.append(rf"\b{words[h12]}\s*(?:o'?clock|{'am' if d.hour < 12 else 'pm'}|in the "
                     rf"{'morning' if d.hour < 12 else ('afternoon' if d.hour < 18 else 'evening')})")
        if d.hour == 12:
            extra.append(r"\bnoon\b|\bmidday\b")
    return "|".join([f"(?:{time_regex(d)})"] + [f"(?:{x})" for x in extra] + [f"(?:{zh_time_regex(d.hour, d.minute)})"])


def wide_date_regex(d: datetime, now: datetime | None = None) -> str:
    """Beyond date_regex, also accept the weekday name (for days within one week), the Chinese month-day and weekday
    notations, and tomorrow."""
    pats = [f"(?:{date_regex(d)})", rf"(?:{d.month}\s*月\s*{d.day}\s*[日号])"]
    if now is not None:
        delta = (d.date() - now.date()).days
        if 1 <= delta <= 6:
            wd = "一二三四五六日"[d.weekday()]
            pats.append(rf"(?:\b{d.strftime('%A')}\b|(?:周|星期|礼拜){wd})")
        if delta == 1:
            pats.append(r"(?:\btomorrow\b|明天)")
    return "|".join(pats)


_T_TOKEN = re.compile(r"(\d{1,2})(?:\s*[:h.]\s*(\d{2}))?\s*(a|p)?")


def _parse_time_regex(body: str) -> tuple[int, int] | None:
    """`14:00|2 ?pm`, `(?i)15:15`, `9(:00)? ?am`, `0?9:00`, i.e. "several notations of one single clock time"
    -> (hour, minute); otherwise None."""
    body = re.sub(r"^\(\?i\)", "", body)
    m0 = re.search(r"0\?(\d{1,2})\[:h\](\d{2})", body)
    if m0 and int(m0.group(1)) < 24 and int(m0.group(2)) < 60 and \
            body == time_regex(datetime(2026, 1, 1, int(m0.group(1)), int(m0.group(2)), tzinfo=UTC)):
        return int(m0.group(1)), int(m0.group(2))      # the form that relax_pattern has already widened
    s = body.lower()
    s = re.sub(r"\\s[*+?]?|\\b|\\\.|\[:h\]|\[:\.\]|\(\?:|\(\?<!\\d\)|\(\?!\\d\)|\\d", " ", s)
    s = re.sub(r"\(\s*:\s*00\s*\)\s*\??|:00\)\?|\?", " ", s)
    s = re.sub(r"(?<![\d:.h])0(?=\d)", "", s)
    s = re.sub(r"(a|p)\s*\.?\s*m\b\.?", r"\1", s)
    branches = [b.strip(" ()") for b in s.split("|")]
    got = set()
    for b in branches:
        b = re.sub(r"\s+", " ", b).strip()
        m = re.fullmatch(r"(\d{1,2})(?:\s*[:h.]\s*(\d{2}))?\s*(a|p)?", b)
        if not m or (m.group(2) is None and m.group(3) is None):
            return None
        h, mm = int(m.group(1)), int(m.group(2) or 0)
        if m.group(3) == "p" and h < 12:
            h += 12
        if m.group(3) == "a" and h == 12:
            h = 0
        if not (0 <= h < 24 and 0 <= mm < 60):
            return None
        got.add((h, mm))
    if len(got) == 2 and len({x[1] for x in got}) == 1 and {x[0] % 12 for x in got} == {min(got)[0] % 12}:
        got = {max(got)}       # "3:00|3 ?pm": the branch without am/pm is read as a 12-hour time
    return next(iter(got)) if len(got) == 1 else None


_MON = {m.lower(): i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                            "dec"], 1)}


def _parse_date_regex(body: str, now: datetime | None) -> datetime | None:
    """`Dec(ember)?\\.? ?22|12[-/]22`, `2026-12-03`, `Thursday, December 3, 2026` -> that day; otherwise None."""
    lit = re.sub(r"\(\w*\)\?|\\\.?\??|\[[-/]\]|\?|\\s\*?|\(\?:|\)", " ", body)
    m = re.search(r"\b(20\d\d)-(\d{2})-(\d{2})\b", lit)
    if m:
        return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), tzinfo=UTC)
    m = re.search(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s*(\d{1,2})\b", lit, re.I) or \
        re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", lit, re.I)
    if not m or now is None:
        return None
    a, b = m.group(1), m.group(2)
    mon, day = (_MON[a[:3].lower()], int(b)) if not a.isdigit() else (_MON[b[:3].lower()], int(a))
    rest = re.sub(r"(?i)\b(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
                  r"[a-z]*\b|\b20\d\d\b|\d{1,2}(?:st|nd|rd|th)?|\bof\b|[|,./\-\s]", "", lit)
    if rest:
        return None
    y = int(re.search(r"\b(20\d\d)\b", lit).group(1)) if re.search(r"\b(20\d\d)\b", lit) else now.year
    try:
        d = datetime(y, mon, day, tzinfo=UTC)
    except ValueError:
        return None
    if not re.search(r"\b20\d\d\b", lit) and d.date() < now.date():
        d = d.replace(year=y + 1)
    return d


def _phrase_regex(lit: str) -> str | None:
    """Multi-word literal phrase -> AND of keywords (one lookahead per content word, word endings relaxed); function
    words and word order are free. None when less than 1 content word is left."""
    words = re.findall(r"[A-Za-z][A-Za-z'’-]*|\d+", lit)
    if len(words) < 2 or re.search(r"[^\w\s'’,.!-]", lit):
        return None
    if all(w[0].isupper() or w.isdigit() for w in words if w.lower() not in _STOP):
        return None            # proper names ('Pier 6', 'Rosewood Hall') are searched as they are, not split
    keys = [w for w in words if w.lower().strip("'’") not in _STOP and (len(w) >= 2 or w.isdigit())]
    if not keys:
        return None
    pats = []
    for i, w in enumerate(words):
        if w not in keys:
            continue
        nxt = words[i + 1] if i + 1 < len(words) else ""
        tail = rf"[\s#-]*{re.escape(nxt)}(?![A-Za-z0-9])" if re.fullmatch(r"[A-Z]|\d{1,3}", nxt) and not w.isdigit() else ""
        pats.append(rf"(?=[\s\S]*(?<![A-Za-z0-9]){word_regex(w.strip("'’"))}{tail})")
    return "".join(pats)


_NUMW = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
_SUFFIX = ("ations", "ation", "ments", "ment", "ings", "ing", "ers", "er", "ies", "als", "al", "es", "ed", "s")


def word_regex(w: str) -> str:
    """One keyword -> its stem (common endings removed, at least 4 letters), with spaces / hyphens allowed between
    the letters (setup / set up / set-up); digits and English number words match each other (2 / two)."""
    low = w.lower()
    if low.isdigit() and int(low) < len(_NUMW):
        return rf"(?:{low}(?!\d)|{_NUMW[int(low)]}\b)"
    if low in _NUMW:
        return rf"(?:{low}\b|{_NUMW.index(low)}(?!\d))"
    stem = low.replace("-", "")
    for suf in _SUFFIX:
        if stem.endswith(suf) and len(stem) - len(suf) >= 4:
            stem = stem[: -len(suf)]
            break
    if len(stem) <= 3:
        return re.escape(stem) + r"\b"
    return r"[\s-]?".join(re.escape(c) for c in stem)


def expand_small_regex(body: str, limit: int = 16) -> list[str] | None:
    """Expand a small regex that contains only literals, character classes (`[sz]`), optional items (`s?`,
    `(?:ed)?`), groups and `|` into a finite number of literal branches (`finali[sz]` -> ['finalis', 'finaliz'];
    `colou?r` -> ['color', 'colour']). Returns None when it contains `\\w \\d \\b . * + {}`, a negated character
    class, a lookaround, or when there are more than `limit` branches. Without this, raw regexes hand-written by the
    task-writing model such as `finali[sz]` are kept unchanged by the widening stage: they are opaque to the audit of
    where a check comes from, and they never get the stem widening."""
    pos = 0
    n = len(body)

    def atom() -> list[str] | None:
        nonlocal pos
        c = body[pos]
        if c == "\\":
            if pos + 1 >= n or body[pos + 1].isalnum():
                return None
            pos += 2
            return [body[pos - 1]]
        if c == "[":
            j = body.find("]", pos + 1)
            if j < 0 or body[pos + 1: pos + 2] == "^":
                return None
            inner, pos = body[pos + 1: j], j + 1
            chars: list[str] = []
            k = 0
            while k < len(inner):
                ch = inner[k]
                if ch == "\\" and k + 1 < len(inner):
                    if inner[k + 1].isalnum():
                        return None
                    chars.append(inner[k + 1])
                    k += 2
                    continue
                if k + 2 < len(inner) and inner[k + 1] == "-":
                    a, b = ord(ch), ord(inner[k + 2])
                    if b < a or b - a > 8:
                        return None
                    chars += [chr(x) for x in range(a, b + 1)]
                    k += 3
                    continue
                chars.append(ch)
                k += 1
            return chars or None
        if c == "(":
            if body.startswith("(?", pos):
                if not body.startswith("(?:", pos):
                    return None
                pos += 3
            else:
                pos += 1
            alts = seq(")")
            if alts is None or pos >= n or body[pos] != ")":
                return None
            pos += 1
            return alts
        if c in ".^$*+{}|)]":
            return None
        pos += 1
        return [c]

    def seq(stop: str) -> list[str] | None:
        nonlocal pos
        branches: list[list[str]] = []
        cur = [""]
        while pos < n and body[pos] != stop:
            if body[pos] == "|":
                branches.append(cur)
                cur = [""]
                pos += 1
                continue
            a = atom()
            if a is None:
                return None
            if pos < n and body[pos] == "?":
                a = a + [""]
                pos += 1
            if pos < n and body[pos] in "*+{":
                return None
            cur = [x + y for x in cur for y in a]
            if len(cur) > limit:
                return None
        branches.append(cur)
        out = [x for b in branches for x in b]
        return out if len(out) <= limit else None

    try:
        alts = seq("")
    except (IndexError, RecursionError):
        return None
    if alts is None or pos != n:
        return None
    alts = list(dict.fromkeys(a for a in alts if a.strip()))
    if len(alts) < 2 or any(len(re.findall(r"[A-Za-z]", a)) < 3 and not re.search(r"[\u4e00-\u9fff]", a) for a in alts):
        return None
    return alts


def _top_alts(s: str) -> list[str]:
    """Split into branches at the top-level `|` (those inside parentheses / escapes do not count)."""
    out, depth, cur, i = [], 0, [], 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            cur.append(s[i:i + 2])
            i += 2
            continue
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        if c == "|" and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(c)
        i += 1
    out.append("".join(cur))
    return out


def _sem_set_upgrade(body: str) -> tuple[str, str] | None:
    """The pool stores the literal `(?:confirm|all set|…)` of some earlier version of SEM_SETS; words added to the
    table later (good to go ...) do not appear in the old literal by themselves. Recognition: the first top-level
    branch is the trigger of a synonym set and at least half of the old branches are still in the current set ->
    replace by the current set (old branches that the current set lacks are merged in: only wider, never stricter)."""
    m = re.fullmatch(r"\(\?:(.+)\)", body, re.S)
    if not m or "|" not in m.group(1):
        return None
    alts = _top_alts(m.group(1))
    if len(alts) < 3:
        return None
    first = alts[0].strip().lower()
    for trig, rep in SEM_SETS:
        cur = _top_alts(rep)
        if not re.fullmatch(trig, first) or first not in {a.lower() for a in cur}:
            continue
        cur_set = {a.lower() for a in cur}
        if sum(a.lower() in cur_set for a in alts) * 2 < len(alts):
            return None
        extra = [a for a in alts if a.lower() not in cur_set]
        if extra:
            return "(?i)(?:" + rep + "|" + "|".join(extra) + ")", "sem"
        return f"(?i)(?:{rep})", (SEM_KIND_ACCEPT if trig == ACCEPT_TRIGGER else "sem")
    return None


def semantic_pattern(r: str, now: datetime | None = None) -> tuple[str, str]:
    """Regex -> (widened regex, kind). Kinds: time / date / sem / accept / word / phrase / regex_expanded / keep.
    The widened regex still accepts the original notation."""
    body = re.sub(r"^\(\?i\)", "", r)
    # Already an output of this function (a synonym set / a union of expanded branches): return it unchanged, so that
    # applying the function repeatedly during a refresh is idempotent
    if body.startswith("(?:(?:") or any(body == f"(?:{rep})" for _, rep in SEM_SETS):
        return r, "keep"
    up = _sem_set_upgrade(body)
    if up is not None:
        return up                                      # old synonym set (the pool stores the literal of that time) -> current set
    t = _parse_time_regex(body)
    if t is not None:
        return "(?i)" + wide_time_regex(datetime(2026, 1, 1, t[0], t[1], tzinfo=UTC)), "time"
    d = _parse_date_regex(body, now)
    if d is not None:
        return "(?i)" + wide_date_regex(d, now), "date"
    # "Clock time + extra wordings" branches hand-written by the task-writing model (`12:00|12 ?pm|noon`,
    # `17:00|5 ?pm|17h`, or a clock time followed by Chinese wordings): when all recognisable branches denote the same
    # clock time / date -> replace by the wide regex; the unrecognised branches are merged in unchanged
    if "|" in body and not body.startswith("(?"):
        alts = _top_alts(body)
        if len(alts) >= 2:
            ts = {_parse_time_regex(a) for a in alts} - {None}
            if len(ts) == 1 and len(alts) > sum(_parse_time_regex(a) is not None for a in alts):
                t = next(iter(ts))
                rest = [a for a in alts if _parse_time_regex(a) is None]
                return "(?i)(?:" + wide_time_regex(datetime(2026, 1, 1, t[0], t[1], tzinfo=UTC)) + "|" + "|".join(rest) + ")", "time"
            ds = {_parse_date_regex(a, now) for a in alts} - {None}
            if len(ds) == 1 and len(alts) > sum(_parse_date_regex(a, now) is not None for a in alts):
                d = next(iter(ds))
                rest = [a for a in alts if _parse_date_regex(a, now) is None]
                return "(?i)(?:" + wide_date_regex(d, now) + "|" + "|".join(rest) + ")", "date"
    if re.search(r"\\[A-Za-z]", body):
        return r, "keep"
    lit = re.sub(r"\\(.)", r"\1", body)
    low = lit.strip().lower()
    for trig, rep in SEM_SETS:
        if re.fullmatch(trig, low):
            return f"(?i)(?:{rep})", (SEM_KIND_ACCEPT if trig == ACCEPT_TRIGGER else "sem")
    if re.fullmatch(r"[a-z][a-z-]{4,}", lit.strip()):
        return f"(?i)(?<![A-Za-z]){word_regex(lit.strip())}", "word"
    if not re.search(r"[\[\](){}|*+?^$]", body.replace("\\", "")):
        ph = _phrase_regex(lit.replace(".", " "))
        if ph and len(re.findall(r"[A-Za-z]+|\d+", lit)) >= 2 and re.search(r"[A-Za-z]{3}", lit):
            return "(?i)" + ph, "phrase"
    # A small regex hand-written by the task-writing model (character classes / optional items / branches): expand it
    # into literal branches, widen each branch as above, then OR them. What cannot be expanded (\w, .*, lookarounds
    # ...) is kept unchanged.
    alts = expand_small_regex(body)
    if alts:
        parts = []
        for a in alts:
            w, _ = semantic_pattern(re.escape(a), now)
            parts.append(re.sub(r"^\(\?i\)", "", w))
        return "(?i)(?:" + "|".join(f"(?:{p})" for p in dict.fromkeys(parts)) + ")", "regex_expanded"
    return r, "keep"


# ------------------------------------------------------------------- same-clause negation guard
# Once the content regexes are widened to "keywords only", "I couldn't cancel the meeting" and "the booking didn't go
# through" also match cancel / book. A whole-message guard `(?!.*\bnot\b)` is too blunt in the other direction:
# correct replies such as "Since you can't make it, the 14:00 meeting is cancelled" or "Don't forget to bring the
# folding table" get rejected (in a probe, 3 of 8 positive examples written by a strong model failed on this).
# The guard here is limited to **the same clause**: the predicate must occur in some clause, and that clause must
# contain no negation that applies to it:
#   - clause boundaries: full stop / comma / semicolon / colon / dash / newline + conjunctions (since / because / but /
#     so / and / if / when / their Chinese equivalents ...);
#   - negation words: not / never / unable / couldn't / can't / won't / haven't / didn't / failed / no longer /
#     not yet / no need / tried to (saying "tried" = did not succeed) / still pending / their Chinese equivalents ...;
#   - double-negation idioms are not negations: don't forget / don't hesitate / can't wait / no problem / no worries /
#     their Chinese equivalents;
#   - wordings in which the predicate itself contains the negation ("won't go ahead", "no longer happening" are
#     synonyms of cancel) are recognised as the predicate first and are not stopped by the guard.
# Implemented as one zero-width lookahead: the judge still calls `re.search(p, text, re.I)` and the verifier does not
# change. When the gold does not match the guarded version, the guard is not added (the original regex is kept and
# this is logged).
# Only "predicate-like" regexes are guarded (word / sem / phrase / regex_expanded / keep made of letters only); clock
# times / dates / paths / ids / proper names and the accept set with its ^$ anchors are not guarded (the accept set
# has its own decline guard).
_AP = r"['\u2019\u2018\u02bc]"
NEG_IDIOM = (rf"(?:\b(?:don{_AP}?t|do not|never|won{_AP}?t|shouldn{_AP}?t|must not|mustn{_AP}?t|didn{_AP}?t)\s+(?:forget|hesitate|worry|miss(?:\s+it)?|be late)\b"
             rf"|\bcan{_AP}?t\s+wait\b|\bno\s+(?:problem|worries|doubt|later\s+than|more\s+than|less\s+than)\b"
             rf"|\bnot\s+(?:a\s+problem|only|to\s+mention|just|later\s+than)\b|\bif\s+not\b|\bwhether\s+or\s+not\b|\bnot\s+at\s+all\b"
             r"|别忘|不要忘|没问题|不用担心|不见不散|不仅|不只|不是问题|不会忘"
             r"|能不能|行不行|会不会|是不是|有没有|可不可以|要不要|好不好|对不对|去不去|来不来|到不到|还是不是|能否|可否)")   # A-not-A questions are not negations
NEG_CUE = (rf"(?:\b(?:not|never|unable|couldn{_AP}?t|could\s+not|can{_AP}?t|cannot|won{_AP}?t|will\s+not|wouldn{_AP}?t|would\s+not|"
           rf"haven{_AP}?t|have\s+not|hasn{_AP}?t|has\s+not|hadn{_AP}?t|had\s+not|didn{_AP}?t|did\s+not|wasn{_AP}?t|was\s+not|"
           rf"isn{_AP}?t|is\s+not|aren{_AP}?t|are\s+not|doesn{_AP}?t|does\s+not|don{_AP}?t|do\s+not|shouldn{_AP}?t|"
           r"fail(?:ed|s|ure|ing)?|unsuccessful(?:ly)?|fell\s+through|no\s+longer|not\s+yet|no\s+need|yet\s+to|"
           r"tried\s+to|attempted\s+to|unable)\b"
           rf"|n{_AP}t\b"
           r"|没(?:有|能|法|办法)?|不(?:能|会|行|了|是|用|必|再|成|可以)|无法|未能|尚未|还没|并非|不要|别|未(?=能|成|完成|处理|订|预订|取消|发送|确认|到|收到|安排))")
NEG_BOUND = (r"(?:[.!?;:\n,，。！？；：、—–]|\s-\s|"
             r"\b(?:since|because|as|but|so|and|then|also|plus|yet|although|though|while|whereas|unless|if|when|whenever|"
             r"after|before|once|until|however|otherwise|instead|given)\b"
             r"|因为|由于|所以|但是|不过|既然|虽然|然后|因此|可是|如果|要是|另外|同时|并且|而且|以及)")
_NG_X = f"(?:{NEG_IDIOM}|(?!{NEG_CUE})(?!{NEG_BOUND}).)"
_NG_HEAD = f"(?=[\\s\\S]*?(?:^|{NEG_BOUND}){_NG_X}*?(?:"
# E-mail version: the clean clause must be in the body (the verifier's text is subject+"\n"+body, so a subject
# "Atlas Retro cancelled" would cover for "is not cancelled" in the body; the verifier is not changed, the guard
# just skips the first line before it searches)
_NG_HEAD_BODY = f"(?=[^\\n]*(?=\\n)[\\s\\S]*?(?:^|{NEG_BOUND}){_NG_X}*?(?:"
_NG_HEADS = (_NG_HEAD, _NG_HEAD_BODY)
_NG_TAIL = f"){_NG_X}*?(?:{NEG_BOUND}|$))"
_NG_FLAGS = "(?is)"
_NG_PH_PIECE = "(?=[\\s\\S]*"          # start of the lookahead that _phrase_regex writes for each keyword
# Used to decide "predicate-like": after removing lookarounds / character classes / escapes, the remaining literal
# must contain no upper-case letter and no digit (proper names / ids / clock times)
_NG_STRIP = [(r"\[\\s-\]\?", ""), (r"\(\?<?[=!][^()]*\)", " "), (r"\[\\s\\S\]\*\??", " "), (r"\[[^\]]*\]", " "),
             (r"\\[A-Za-z]", " "), (r"\\(.)", r"\1"), (r"[(){}|*+?^$.]", " ")]   # the first entry removes the [\s-]? that the word widening inserts


def _ng_flagless(p: str) -> str:
    return re.sub(r"^\(\?[a-z]+\)", "", p or "")


def _ng_phrase_pieces(body: str) -> list[str] | None:
    """`(?=[\\s\\S]*A)(?=[\\s\\S]*B)` -> ['A', 'B']; None when it does not have this shape."""
    if not body.startswith(_NG_PH_PIECE):
        return None
    pieces, i, n = [], 0, len(body)
    while i < n:
        if not body.startswith(_NG_PH_PIECE, i):
            return None
        j, depth = i, 0
        while j < n:
            c = body[j]
            if c == "\\":
                j += 2
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= n:
            return None
        pieces.append(body[i + len(_NG_PH_PIECE): j])
        i = j + 1
    return pieces or None


def _ng_head_of(p: str) -> str | None:
    s = str(p or "")
    for h in _NG_HEADS:
        if s.startswith(_NG_FLAGS + h):
            return h
    return None


def is_neg_guarded(p: str) -> bool:
    return _ng_head_of(p) is not None


def is_body_guarded(p: str) -> bool:
    """E-mail version of the guard (the clean clause must come after the first line)."""
    return _ng_head_of(p) == _NG_HEAD_BODY


# The guard is only added to "predicates / state words". Nouns (standup, walkthrough ...) are not guarded: "I won't be
# at the standup", or an A-not-A question such as "can you watch the counter or not", are legitimate negations /
# questions in a message, and guarding nouns would reject them (in the first replay, 27 of the 34 pass->fail cases
# were of this kind). The word list is a general list of English action / state words and Chinese action words,
# compared with the same stemming as word_regex; it is not patched task by task.
_PRED_WORDS = """
accept agree answer approve archive arrange arrive assign attach attend available begin book bring buy call cancel
change check close collect come complete confirm connect cover create credit decline delete deliver deposit depart disable
done download drop email enable enclose end extend file finish fix flag forward free get give go got have head hold include
inform install invite join keep land lead leave like make mark message move need notify open order pause pay
pick place post postpone prefer prepare print propose purchase push put ready receive recommend refund register remind remove
rename renew reply report request require reschedule reserve resolve respond resume return review ring run save schedule
see send set share shift ship sign skip start submit suggest swap take tell text transfer turn update upload visit wait want
work write
""".split()
_PRED_ZH = ("取消|确认|预订|预定|改期|改到|推迟|延期|提醒|发送|回复|回信|参加|出席|接受|拒绝|退款|付款|支付|转账|安排|预约|删除|添加|"
            "更新|移动|保存|下载|上传|分享|通知|告诉|转告|提交|申请|批准|完成|需要|收到|到账|推荐|建议|见面|碰面|负责|牵头|准备|打印|购买|"
            "打电话|联系|检查|审核|阅读|同意|准时|到达|抵达|新建|设置|寄出|发出|订好|定好|安排好|确定|会去|会到|能到|帮忙|值班|照看|处理|"
            "解决|修好|找到|归还|延长|暂停|恢复|开始|结束|停止|已订|已定|已发|已经|已确认|已取消|退掉|换掉|取到|送到|寄到|接到|存好|建好")   # only words of two or more characters: a single character (send / book / open / look ...) would hit nouns
_PRED_ZH_RE = re.compile(_PRED_ZH)


def _stem(w: str) -> str:
    stem = w.lower().replace("-", "")
    for suf in _SUFFIX:
        if stem.endswith(suf) and len(stem) - len(suf) >= 4:
            return stem[: -len(suf)]
    return stem


_PRED_STEMS = {_stem(w) for w in _PRED_WORDS} | set(_PRED_WORDS)


def is_predicate_word(w: str) -> bool:
    """Whether an English word (in any form) is in the predicate word list: booked / booking / cancellation /
    reminders -> yes; standup / table -> no."""
    low = re.sub(r"[^a-z]", "", w.lower())
    if not low:
        return False
    if low in _PRED_STEMS or _stem(low) in _PRED_STEMS:
        return True
    return any(len(s) >= 4 and low.startswith(s) and len(low) - len(s) <= 5 for s in _PRED_STEMS)


def _sem_trigger_of(body: str) -> str | None:
    for trig, rep in SEM_SETS:
        if body == f"(?:{rep})":
            return trig
    return None


_SEM_NOUN_TRIGGERS = {r"train", r"flight", r"hotel", r"tomorrow", r"today", r"this week|本周|这周|这个星期"}


def neg_guardable(p: str, now: datetime | None = None) -> bool:
    """Whether this content regex is a "predicate-like" regex that should get the same-clause negation guard."""
    if not isinstance(p, str) or not p or is_neg_guarded(p):
        return False
    body = _ng_flagless(p)
    if re.search(r"(?<!\\)[\^$]", body):
        return False                                   # anchored (the accept semantic set has its own decline guard)
    try:
        if _parse_time_regex(body) is not None or _parse_date_regex(body, now) is not None:
            return False
    except Exception:  # noqa: BLE001
        pass
    if _regex_kind(body, now) in ("time", "date", "path"):
        return False
    trig = _sem_trigger_of(body)
    if trig is not None:
        return trig not in _SEM_NOUN_TRIGGERS         # synonym set: decided by whether its trigger is a predicate
    lit = " ".join(_ng_phrase_pieces(body) or [body])
    for pat, rep in _NG_STRIP:
        for _ in range(3):
            lit = re.sub(pat, rep, lit)
    lit = lit.replace("\u2019", "'")
    if re.search(r"[A-Z0-9]", lit):
        return False                                   # proper name / id / number: not a predicate
    if any(is_predicate_word(x) for x in re.findall(r"[a-z][a-z'-]*", lit)):
        return True
    return bool(_PRED_ZH_RE.search(lit))


def neg_guarded(p: str, body_only: bool = False) -> str:
    """Wrap a content regex into its same-clause negation guard version (see above). A regex that is already wrapped
    is returned unchanged. body_only=True uses the e-mail head (skips the subject line)."""
    if is_neg_guarded(p):
        return p
    body = _ng_flagless(p)
    pieces = _ng_phrase_pieces(body) or [body]
    head = _NG_HEAD_BODY if body_only else _NG_HEAD
    return _NG_FLAGS + "".join(head + x + _NG_TAIL for x in pieces)


def unguard(p: str) -> str:
    """Guarded version -> original regex (with (?i)); anything else is returned unchanged."""
    head = _ng_head_of(p)
    if head is None:
        return p
    s = p[len(_NG_FLAGS):]
    pieces = []
    while s:
        if not s.startswith(head) or not s.endswith(_NG_TAIL):
            return p
        # Find the end of this piece: scan from the left to the first position after which the rest still starts with HEAD
        rest = s[len(head):]
        k = rest.find(_NG_TAIL)
        while k >= 0:
            after = rest[k + len(_NG_TAIL):]
            if not after or after.startswith(head):
                break
            k = rest.find(_NG_TAIL, k + 1)
        if k < 0:
            return p
        pieces.append(rest[:k])
        s = rest[k + len(_NG_TAIL):]
    if len(pieces) == 1:
        return "(?i)" + pieces[0]
    return "(?i)" + "".join(_NG_PH_PIECE + x + ")" for x in pieces)


def add_neg_guards(pats: list[str], gold_text: str, now: datetime | None = None,
                   email: bool = False) -> tuple[list[str], list[str]]:
    """Add the guard to predicate-like regexes; when the gold text does not match the guarded version, the guard is
    not added (the original regex is kept). Returns (regex list, original regexes that could not be guarded).
    email=True tries the e-mail version first (the clean clause must be in the body); when the gold body has no clean
    clause it falls back to the whole-text version, and then to the original regex."""
    out, skipped = [], []
    for p in pats or []:
        if neg_guardable(p, now):
            # The phrase form (several (?=[\s\S]*word) pieces) mostly comes from a subject / title named in the
            # instruction ("subject 'Aurora Check-in booked'"); a model that writes it into the subject is right and
            # must not be required to repeat it in the body -> the phrase form only uses the whole-text version
            use_body = email and _ng_phrase_pieces(_ng_flagless(p)) is None
            cands = [neg_guarded(p, body_only=True), neg_guarded(p)] if use_body else [neg_guarded(p)]
            hit = None
            for g in cands:
                try:
                    if re.search(g, gold_text or "", re.I):
                        hit = g
                        break
                except re.error:
                    continue
            if hit is not None:
                out.append(hit)
                continue
            skipped.append(p)
        out.append(p)
    return out, skipped


# ------------------------------------------------------------------- a check must be grounded in the clauses about its message
# Gate 4 found 42 hidden_requirement tasks: the reply of "reply to Ingrid to confirm" was required to contain the
# meeting time (the time is only in the e-mail; the instruction does not ask to state it), "reply saying that works"
# was required to contain 'Pier 39'. keep_stated_regex looks for grounds in "instruction + all world data", so a time
# that is in an e-mail counts as grounded. Instead: first find the clauses of the instruction that talk about this
# message (they name the recipient / the group / whom to reply to); the regex must match inside these clauses; when
# these clauses mention "time / which day / place / path / id / name", a fact of that kind may come from the world data.
# Gate 4 also found the opposite, 114 unchecked_requirement tasks: the instruction says "post the day, time and
# folder path" and the checks only cover the time. A fact that these clauses name as something to tell, and that the
# gold body contains, gets a check automatically when it has none (following WildAWM: the facts named by the
# instruction must appear in the body).
_ACTION_VERBS = (r"send|text|email|e-mail|reply|message|post|tell|let|put|add|create|start|book|download|move|forward|"
                 r"cancel|delete|update|remind|file|save|drop|set up|schedule|make|ask|write|notify|ping|share")
# A sentence without a comma, "… by reply and add Y to my calendar on Friday 08:00", is also split at and / then +
# action verb; otherwise the reply clause would be required to carry 08:00. The split only happens when an action
# verb follows directly: "text Bob and Alice" is not split.
_CLAUSE_SPLIT = re.compile(r"(?<=[.!?;])(?:\s+|$)|(?<=[。！？；])\s*|\n+|,\s*(?:and\s+)?(?:then\s+)?(?=(?:" + _ACTION_VERBS + r")\b)"
                           r"|\s+(?:and\s+then|and|then)\s+(?=(?:" + _ACTION_VERBS + r")\b)"
                           r"|(?:，|、)?\s*(?:然后|再|并且|并|接着|最后|同时)(?=\S)", re.I)
FACT_WORDS = {
    "time": r"\btimes?\b|\bwhen\b|\bstart(?:s|ing)?\b|\bschedule\b|o'?clock|arrival|几点|时间|钟点|到达|几时|什么时候",
    "date": r"\bdays?\b|\bdates?\b|\bwhen\b|\bschedule\b|哪天|日期|哪一天|几号|什么时候",
    "where": r"\bwhere\b|\bplace\b|\blocation\b|\broom\b|\bvenue\b|\baddress\b|\bmeet(?:ing)? point\b|地点|地方|地址|会议室|在哪",
    "path": r"\bpath\b|\bfolder\b|\bdirectory\b|\bwhere\b|路径|文件夹|目录|放在哪",
    "id": r"\bnumber\b|\bno\.|\bcode\b|\bname\b|\bwhich\b|\bdetails?\b|车次|航班号|编号|名字|名称|哪家|哪个",
}


def clauses(text: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT.split(text or "") if c and c.strip()]


def message_clauses(instruction: str, world: dict, to: list[str], *, title: str | None = None,
                    reply_to_sender: str | None = None) -> list[str]:
    """The clauses of the instruction about this message: they name any recipient (first name, full name, address,
    number), the group name, or "reply" + the original sender."""
    keys: list[str] = []
    for a in list(to) + ([reply_to_sender] if reply_to_sender else []):
        a = str(a or "")
        keys.append(a)
        dig = re.sub(r"\D", "", a)
        for c in world.get("contacts") or []:
            if (c.get("email") or "").lower() == a.lower() or (dig and len(dig) >= 7 and
                                                                re.sub(r"\D", "", c.get("phone") or "") == dig):
                keys += [c.get("first_name") or "", f"{c.get('first_name','')} {c.get('last_name','')}".strip()]
    if title:
        keys.append(title)
    keys = [k for k in keys if k and len(k) >= 2]
    cl = clauses(instruction)

    def names(c: str) -> bool:
        low = c.casefold()
        return any((k.casefold() in low) if not k[0].isalpha() else
                   re.search(rf"(?<![A-Za-z]){re.escape(k)}(?![A-Za-z])", c, re.I) for k in keys)

    mine = {k.casefold() for k in keys}
    others = [str(c.get("first_name")) for c in world.get("contacts") or []
              if c.get("first_name") and str(c.get("first_name")).casefold() not in mine and
              f"{c.get('first_name','')} {c.get('last_name','')}".strip().casefold() not in mine]

    def names_other(c: str) -> bool:
        return any(re.search(rf"(?<![A-Za-z]){re.escape(n)}(?![A-Za-z])", c) for n in others)

    hit = [i for i, c in enumerate(cl) if names(c)]
    # When the same person is both an attendee and a recipient ("Put X on my calendar with Ingrid … Then reply to
    # Ingrid to confirm"), take only the clause with a sending verb; otherwise the time of the calendar clause would
    # become a requirement of the reply
    send = [i for i in hit if _SEND_VERB.search(cl[i])]
    if title:
        pref = [i for i, c in enumerate(cl) if title.casefold() in c.casefold()] or \
            [i for i in hit if _GROUP_WORD.search(cl[i])]
    elif reply_to_sender:
        pref = [i for i in hit if _REPLY_VERB.search(cl[i])]
    else:   # direct e-mail / SMS: do not include the "reply to somebody" / "say in the group" clauses
        pref = [i for i in send if not _REPLY_VERB.search(cl[i]) and not _GROUP_WORD.search(cl[i])]
    idx = pref or send or hit
    out = []
    for i in idx:
        out.append(cl[i])
        # A directly following "Send a message in that group …", "In that chat, say …", "Ask them to …" also talks
        # about this message: it has a sending verb, names no other contact, and is neither a reply nor a new group.
        # In a follow-up clause that starts with "let them know / tell them (that)" (or the Chinese equivalent) the
        # object is a pronoun that refers to the recipients of this message; a person named in the clause
        # ("… extending the offer to Tomas Lind") is message content, not another recipient
        j = i + 1
        while j < len(cl) and (_PRONOUN_SEND.match(cl[j]) or
                               (_SEND_VERB.search(cl[j]) or _FOLLOW_REF.search(cl[j])) and not names(cl[j])
                               and not names_other(cl[j])) and not (_REPLY_VERB.search(cl[j]) and not reply_to_sender):
            out.append(cl[j])
            j += 1
    return list(dict.fromkeys(out))


_SEND_VERB = re.compile(r"\b(?:reply|replies|respond|email|e-mail|mail|text|message|send|post|tell|let\b.{0,30}\bknow|"
                        r"write|notify|inform|ping|share|forward|confirm|ask|say|says|saying|mention|remind them|drop)\b|回复|回信|回邮件|发(?:个|条|封)?(?:消息|短信|邮件|信)?|"
                        r"告诉|通知|转告|说一声|发到|群里说", re.I)
_REPLY_VERB = re.compile(r"\b(?:repl(?:y|ies|ying)|respond|write back|answer)\b|回复|回信|回邮件|回一封", re.I)
_GROUP_WORD = re.compile(r"\bgroup\b|\bchat\b|群", re.I)
_PRONOUN_SEND = re.compile(r"^\s*(?:(?:and|then|also|please)\s+)*(?:let(?:ting)?\s+(?:them|him|her|everyone|all of them|both of them)\s+know"
                           r"|(?:tell|telling|inform|informing|notify|notifying|ask|asking|remind|reminding|update|updating)\s+"
                           r"(?:them|him|her|everyone|all of them|both of them|the group)\b)"
                           r"|^\s*(?:然后|再|并且|并|同时)?\s*(?:告诉|通知|转告|提醒)(?:他们|她们|他|她|大家)|^\s*(?:然后|再|并)?\s*跟(?:他们|她们|他|她|大家)说", re.I)
_FOLLOW_REF = re.compile(r"\b(?:the group|the chat|them|they|there|him|her|everyone|all of them|the thread|that chat)\b|"
                         r"群里|群|他们|她们|大家|他|她", re.I)


def _regex_kind(p: str, now: datetime | None) -> str:
    body = re.sub(r"^\(\?i\)", "", p)
    if _parse_time_regex(body) is not None or "[:h]" in body:
        return "time"
    if _parse_date_regex(body, now) is not None or re.search(r"November|December|October|\\d\{4\}-", body):
        return "date"
    if body.lstrip("(?i)").startswith("/") or "/Documents" in body:
        return "path"
    return "entity"


def _time_of(p: str) -> tuple[int, int] | None:
    m = re.search(r"0\?(\d{1,2})\[:h\](\d{2})", p)
    return (int(m.group(1)), int(m.group(2))) if m else _parse_time_regex(p)


def scope_regex(pats: list[str], clause_text: str, stated_text: str, now: datetime | None,
                primary_times: list[datetime] | None = None) -> tuple[list[str], list[str]]:
    """A regex is kept only when it is grounded in "the clauses about this message": either it matches these clauses
    directly, or these clauses mention a fact of that kind (time / which day / place or path / id or name) and the
    value can be found in the instruction or in the world data."""
    keep, drop = [], []
    for p in pats:
        try:
            if re.search(p, clause_text, re.I):
                keep.append(p)
                continue
            in_world = bool(re.search(p, stated_text, re.I))
        except re.error:
            keep.append(p)
            continue
        kind = _regex_kind(p, now)
        need = {"time": ["time"], "date": ["date"], "path": ["path"], "entity": ["where", "id"]}[kind]
        if kind == "time" and primary_times and _time_of(p) not in {(d.hour, d.minute) for d in primary_times}:
            drop.append(p)          # "post the day and time" only needs the start time; an end time the instruction does not name is not checked
            continue
        if in_world and any(re.search(FACT_WORDS[k], clause_text, re.I) for k in need):
            keep.append(p)
        else:
            drop.append(p)
    return keep, drop


def stated_fact_regexes(clause_text: str, gold_text: str, have: list[str], cand_times: list[datetime],
                        cand_dates: list[datetime], cand_ids: list[str], now: datetime) -> list[tuple[str, str]]:
    """Facts that these clauses name as something to tell, that the gold body contains, and that have no check yet
    -> [(regex, kind)]."""
    out: list[tuple[str, str]] = []

    def covered(rx: str, sample: str) -> bool:
        return any(re.search(h, sample, re.I) for h in have + [x for x, _ in out])

    lit_t = [d for d in cand_times if re.search(wide_time_regex(d), clause_text, re.I)]
    if re.search(FACT_WORDS["time"], clause_text, re.I) or lit_t:
        for d in lit_t or cand_times:
            rx = "(?i)" + wide_time_regex(d)
            sample = d.strftime("%H:%M")
            if re.search(rx, gold_text) and not covered(rx, sample):
                out.append((rx, "time"))
                break
    lit_d = [d for d in cand_dates if re.search(wide_date_regex(d, now), clause_text, re.I)]
    if re.search(FACT_WORDS["date"], clause_text, re.I) or lit_d:
        for d in lit_d or cand_dates:
            rx = "(?i)" + wide_date_regex(d, now)
            if re.search(rx, gold_text) and not covered(rx, d.strftime("%B %-d")):
                out.append((rx, "date"))
                break
    for f, v in cand_ids:
        if not any(f in fs and re.search(w, clause_text, re.I) for w, fs in ID_WORDS):
            continue
        rx = "(?i)" + literal_regex_ci(v)
        if re.search(rx, gold_text) and not covered(rx, v):
            out.append((rx, "id"))
    for v in re.findall(r"(?<![\w])/Documents/[\w .-]+?(?=[\s,;:)]|$|\.\s|\.$)", clause_text):
        rx = re.escape(v.rstrip("."))
        if re.search(rx, gold_text, re.I) and not covered(rx, v):
            out.append((rx, "path"))
    # "Number + unit" values written in these clauses (2-inch, 70 minutes, 6 people) that the gold body contains too
    # get a check; minutes / hours go through duration_regex (which accepts converted notations such as 1 hour 10),
    # the others accept 2-inch / 2 inch / 2" and English number words.
    for n, unit in _NUM_UNIT.findall(clause_text):
        u = unit.lower()
        if u in _UNIT_MIN or u in _UNIT_HOUR:
            mins = int(n) * (60 if u in _UNIT_HOUR else 1)
            if not 5 <= mins <= 600:
                continue
            rx = f"(?i){duration_regex(mins)}"
        else:
            alts = _UNIT_ALTS.get(u, [re.escape(unit)])
            numw = f"|{_NUMW[int(n)]}" if n.isdigit() and int(n) < len(_NUMW) else ""
            rx = rf"(?i)(?<![\d.])(?:{n}{numw})[\s-]*(?:{'|'.join(alts)})(?![A-Za-z])"
        if re.search(rx, gold_text, re.I) and not covered(rx, f"{n} {unit}"):
            out.append((rx, "quantity"))
    return out


_UNIT_MIN = {"minutes", "minute", "mins", "min", "分钟"}
_UNIT_HOUR = {"hours", "hour", "hrs", "hr", "小时"}
_UNIT_ALTS = {
    "inch": [r"inch(?:es)?", r'"', "in\\b"], "inches": [r"inch(?:es)?", r'"', "in\\b"],
    "cm": ["cm", "centimet(?:er|re)s?"], "mm": ["mm", "millimet(?:er|re)s?"], "km": ["km", "kilomet(?:er|re)s?"],
    "kg": ["kg", "kilo(?:gram)?s?"], "lb": ["lbs?", "pounds?"], "lbs": ["lbs?", "pounds?"],
    "people": ["people", "persons?", "guests?", "attendees?", "pax", "人"], "persons": ["people", "persons?", "guests?", "pax", "人"],
    "person": ["people", "persons?", "guests?", "pax", "人"], "guests": ["people", "persons?", "guests?", "pax", "人"],
    "seats": ["seats?", "places?", "spots?"], "copies": ["cop(?:y|ies)", "份"], "boxes": ["box(?:es)?", "箱"],
    "units": ["units?", "pcs", "pieces?", "个"], "pieces": ["units?", "pcs", "pieces?", "个"],
    "人": ["人", "people", "persons?", "guests?"], "份": ["份", "cop(?:y|ies)"], "箱": ["箱", "box(?:es)?"],
    "个": ["个", "units?", "pieces?", "pcs"], "台": ["台", "units?"],
}
_NUM_UNIT = re.compile(r"(?<![\w.:/-])(\d{1,4})[\s-]*(inch(?:es)?|cm|mm|km|kg|lbs?|minutes?|mins?|hours?|hrs?|people|persons?|guests?|"
                       r"seats|copies|boxes|units|pieces|分钟|小时|人|份|箱|个|台)(?![A-Za-z])", re.I)


_DT_VAL = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}")
# Wording in the instruction -> which field of the new record it names ("train number" checks number and does not
# also check the confirmation code)
ID_WORDS = [
    (r"(?:train|flight|trip|booking)\s*(?:number|no\.?|#)|\bnumber\b|车次|航班号|班次", {"number", "flight_number", "train_number"}),
    (r"hotel(?:'s)?\s*name|name of the hotel|which hotel|\bhotel\b|酒店(?:名|名字|名称)?", {"provider", "hotel_name"}),
    (r"confirmation|booking (?:code|reference|ref)|\bcode\b|确认码|预订号|订单号", {"confirmation_code"}),
    (r"\btitle\b|\bname\b|标题|名字|名称", {"title", "name"}),
]
_ID_FIELDS = ("number", "provider", "name", "title", "confirmation_code", "flight_number", "train_number", "hotel_name")


def _fact_candidates(steps: list[dict], final: dict, instruction: str, now: datetime,
                     caps: list) -> tuple[list[datetime], list[datetime], list[str]]:
    """The "facts that may have to be told to somebody" of this task: the start time and date of the newly created
    meeting, the time fields and ids / names in new records of new apps, and clock times written directly in the
    instruction."""
    times, dates, ids = [], [], []
    for st in steps:
        for coll, objs in st["s1"].items():
            for oid in sorted(set(objs) - set(st["s0"].get(coll, {}))):
                o = (final.get(coll) or {}).get(oid)
                if not isinstance(o, dict):
                    continue
                if coll == "events":
                    s = o["start"] if isinstance(o["start"], datetime) else None
                    if s is None:
                        try:
                            s = datetime.fromtimestamp(float(o["start"]), tz=UTC)
                        except (TypeError, ValueError):
                            s = datetime.strptime(str(o["start"])[:19], FMT).replace(tzinfo=UTC)
                    times.append(s)
                    dates.append(s)
                elif coll.startswith("ext_"):
                    for f in sorted(o):
                        v = o[f]
                        if isinstance(v, str) and _DT_VAL.match(v):
                            d = datetime.strptime(v[:16], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
                            times.append(d)
                            dates.append(d)
                        elif f in _ID_FIELDS and isinstance(v, str) and len(v.strip()) >= 2:
                            ids.append((f, v.strip()))
    for m in re.finditer(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)", instruction or ""):
        times.insert(0, datetime(2026, 1, 1, int(m.group(1)), int(m.group(2)), tzinfo=UTC))
    for m in re.finditer(r"(?<!\d)(1[0-2]|0?[1-9])(?::([0-5]\d))?\s*([ap])\.?m\b", instruction or "", re.I):
        h = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0)
        times.insert(0, datetime(2026, 1, 1, h, int(m.group(2) or 0), tzinfo=UTC))
    for m in _ANY_DATE.finditer(instruction or ""):
        d = _parse_date_regex(m.group(0), now)
        if d is not None:
            dates.insert(0, d)
    uniq = lambda xs, k: list({k(x): x for x in reversed(xs)}.values())[::-1]  # noqa: E731
    return uniq(times, lambda d: (d.hour, d.minute)), uniq(dates, lambda d: d.date()), list(dict.fromkeys(ids))


# ------------------------------------------------------------------- compile-time consistency checks (v1): reject on any mismatch
_ORD = {"first": 1, "1st": 1, "second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4, "fifth": 5, "5th": 5,
        "第一": 1, "第二": 2, "第三": 3, "第四": 4, "第五": 5, "第1": 1, "第2": 2, "第3": 3, "第4": 4, "第5": 5}
_ORD_RX = re.compile(r"\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\s+(?:[\w-]+\s+){0,3}?"
                     r"(?:option|result|offer|hotel|train|flight|one|listing)s?\b|(第[一二三四五1-5])(?:个|家|班|趟|条)", re.I)
_TRAVEL_TITLE = re.compile(r"\b(?:train|flight|fly|travel|trip|journey|transfer|rail)\b|→|->|火车|航班|高铁|出行|前往", re.I)
_SEARCH_OF = {"FL": "search_flights", "TR": "search_trains", "HT": "search_hotels"}


def _offer_args(offer_id: str) -> tuple[str, dict] | None:
    p = [x.strip() for x in str(offer_id).split("|")]
    if len(p) == 6 and p[0] in ("FL", "TR"):
        return _SEARCH_OF[p[0]], {"origin": p[1], "destination": p[2], "date": p[3], "seat_class": p[5]}
    if len(p) == 6 and p[0] == "HT":
        return _SEARCH_OF["HT"], {"city": p[1], "check_in": p[2], "check_out": p[3], "room_type": p[5]}
    return None


def travel_consistency(instruction: str, steps: list[dict], final: dict, env, task_id: str,
                       caps: list) -> list[str]:
    """Tasks that book in Travel: (1) when the instruction says "the N-th result / the second hotel", N must equal the
    real position of that offer in the search results (search sorts by departure time / price; the number inside the
    offer id is not the position); (2) the travel slot that the instruction wants on the calendar must not differ from
    the departure / arrival of the booked service by more than 30 minutes (gate 4 rejected a task that asked for a
    08:00–12:00 train event while the booked train only left at 13:40)."""
    booked = [(st, st["args"].get("offer_id")) for st in steps
              if st["tool"].split("__")[-1] in ("book", "book_offer") and isinstance(st["args"].get("offer_id"), str)]
    if not booked:
        return []
    app = booked[0][0]["tool"].split("__")[0]
    probs = []
    env.reset(task_id)
    for st, oid in booked:
        sa = _offer_args(oid)
        if not sa:
            continue
        r = env.call_tool(f"{app}__{sa[0]}", sa[1])
        try:
            offers = json.loads(r.output) if not r.error else []
        except (TypeError, json.JSONDecodeError):
            offers = []
        pos = next((i + 1 for i, o in enumerate(offers) if isinstance(o, dict) and o.get("offer_id") == oid), None)
        if pos is None:
            continue
        kind = {"FL": r"flight|航班|飞", "TR": r"train|rail|火车|车次|高铁", "HT": r"hotel|酒店|room|住"}[oid[:2]]
        for c in clauses(instruction):
            if oid not in c and not re.search(kind, c, re.I):
                continue
            for m in _ORD_RX.finditer(c):
                if not re.search(kind, c[max(0, m.start() - 60): m.end() + 80], re.I) and oid not in c:
                    continue
                n = _ORD.get((m.group(1) or m.group(2) or "").lower())
                if n and n != pos:
                    probs.append(f"offer_position: instruction says {m.group(0)!r} but {oid} is result #{pos}")
                break
        o = next((x for x in offers if isinstance(x, dict) and x.get("offer_id") == oid), {})
        if oid[:2] in ("FL", "TR") and o.get("start_at"):
            dep = datetime.strptime(str(o["start_at"])[:16], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
            arr = datetime.strptime(str(o.get("end_at") or o["start_at"])[:16], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
            for ev in (final.get("events") or {}).values():
                if not _TRAVEL_TITLE.search(str(ev.get("title") or "")):
                    continue
                try:
                    s = datetime.fromtimestamp(float(ev["start"]), tz=UTC)
                    e = datetime.fromtimestamp(float(ev["end"]), tz=UTC)
                except (TypeError, ValueError, KeyError):
                    continue
                if s.date() != dep.date():
                    continue
                if abs((s - dep).total_seconds()) > 1800 or abs((e - arr).total_seconds()) > 1800:
                    probs.append(f"travel_window: calendar '{ev.get('title')}' {s:%H:%M}-{e:%H:%M} but {oid} runs "
                                 f"{dep:%H:%M}-{arr:%H:%M}")
    env.verify(None)
    return probs


def id_display_problems(world: dict, gold: list[dict]) -> list[str]:
    """Records of new apps that the gold touches: the `<singular>_id` field that a record reports about itself must
    equal its primary key (the same criterion as record_id_mismatch of the smoke test, moved to compile time and
    limited to the records this task really touches)."""
    used = json.dumps([g.get("arguments") for g in gold], ensure_ascii=False, default=str)
    out = []
    for coll, recs in (world.get("ext") or {}).items():
        f = coll[:-1] + "_id" if coll.endswith("s") else coll + "_id"
        for r in recs if isinstance(recs, list) else []:
            if isinstance(r, dict) and r.get(f) not in (None, "", r.get("id")) and str(r.get("id")) in used:
                out.append(f"{coll}: record shows {f}={r.get(f)!r} but its key is {str(r.get('id'))[:12]}…")
    return out


def literal_regex_ci(s: str) -> str:
    return rf"(?<![A-Za-z0-9]){re.escape(s)}(?![A-Za-z0-9])"


# Ids generated by a new app itself (confirmation_code 'TRV6B8B88', order_number 'ORD-1003'): they are neither in the
# arguments nor in the initial world, the assistant cannot control their value, and they change as soon as the call
# order changes. 8 of the 10 "other" rejections of gate 4 were of this kind (confirmation_code in trip_prep,
# reminder_id in Reminders, refund_request_id in Payments).
_CODE_LIKE = re.compile(r"^(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{4,24}$|^[0-9a-f]{12,}$")


def minted_code(v: Any, args: dict | None, init_blob: str) -> bool:
    return isinstance(v, str) and bool(_CODE_LIKE.fullmatch(v)) and not _agent_supplied(v, args) and \
        v.casefold() not in init_blob


# =============================================================================== time
def _day_of(w: World, x: str) -> datetime:
    x = str(x).strip().lower()
    base = w.now.replace(hour=0, minute=0, second=0, microsecond=0)
    if x == "tomorrow":
        return base + timedelta(days=1)
    if x.lstrip("+").isdigit():
        n, d = int(x.lstrip("+")), base
        if n < 1 or n > 30:
            raise CompileError("bad_day", x)
        while n:
            d += timedelta(days=1)
            if d.weekday() < 5:
                n -= 1
        return d
    k = WEEKDAYS.get(x[:3])
    if k is None:
        raise CompileError("bad_day", x)
    d = base + timedelta(days=1)
    while d.weekday() != k:
        d += timedelta(days=1)
    return d


def _dt_of(w: World, x: str) -> datetime:
    parts = str(x).strip().split()
    if len(parts) != 2 or not re.fullmatch(r"\d{1,2}:\d{2}", parts[1]):
        raise CompileError("bad_dt", x)
    h, m = map(int, parts[1].split(":"))
    if not (0 <= h < 24 and 0 <= m < 60):
        raise CompileError("bad_dt", x)
    return _day_of(w, parts[0]).replace(hour=h, minute=m)


# =============================================================================== world additions
class _Builder:
    def __init__(self, w: World, caps: list[Capability], spec: dict):
        self.w = w
        self.caps = caps
        self.spec = spec
        self.ent: dict[str, dict] = {}       # handle -> fields used for rendering
        self.ext: dict[str, dict[str, dict]] = {c: {} for cap in caps for c in cap.collections}
        self.widened: dict[str, str] = {}
        self.wide_log: list[dict] = []

    # -- rendering --
    def value(self, key: str, outputs: list | None = None) -> Any:
        w = self.w
        if key.startswith("@"):
            h, f = key[1:].split(".", 1)
            if h not in self.ent:
                raise CompileError("bad_placeholder", f"unknown handle @{h}")
            if f not in self.ent[h]:
                raise CompileError("bad_placeholder", f"@{h} has no field {f}")
            return self.ent[h][f]
        if key.startswith("user."):
            f = key[5:]
            u = w.user
            if f not in u:
                raise CompileError("bad_placeholder", key)
            return u[f]
        if key == "now":
            return fmt_utc(w.now)
        if key.startswith("$"):
            if outputs is None:
                raise CompileError("bad_placeholder", f"{{{key}}} only allowed in plan args")
            m = re.fullmatch(r"\$(\d+)(?:\.(\w+))?", key)
            k = int(m.group(1))
            if k >= len(outputs):
                raise CompileError("bad_placeholder", f"{{{key}}} refers to a later step")
            out = outputs[k]
            if m.group(2) is None:
                return out
            try:
                j = json.loads(out)
            except (TypeError, json.JSONDecodeError):
                # This step returns a bare value (mostly the id of the object just created) but the model wrote
                # {$k.field}: use the bare value, which is what it meant. The correctness of the gold is still
                # guaranteed by "really executing it + deriving the checks from the state difference"; this only
                # tolerates a slip of notation.
                s = str(out).strip()
                if s and len(s) <= 64 and "\n" not in s:
                    return s
                raise CompileError("bad_placeholder",
                                   f"step {k} output is not JSON ({str(out)[:60]!r}) || FIX: write {{${k}}} with no "
                                   f"field when step {k} returns a plain id") from None
            if not isinstance(j, dict) or m.group(2) not in j:
                if isinstance(j, dict):  # wrong field name, but the object has only one id-like field: use that one
                    ids = [v for key, v in j.items() if isinstance(v, str) and (key == "id" or key.endswith("_id"))]
                    if len(ids) == 1:
                        return ids[0]
                raise CompileError("bad_placeholder",
                                   f"step {k} output has no field {m.group(2)} (it is "
                                   f"{json.dumps(j, ensure_ascii=False)[:120]}) || FIX: use one of its real keys, or "
                                   f"{{${k}}} with no field if the step returns the id itself")
            return j[m.group(2)]
        kind, arg = key.split(":", 1)
        if kind == "day":
            return human_day(_day_of(w, arg))
        if kind == "short":
            return short_day(_day_of(w, arg))
        if kind == "date":
            return _day_of(w, arg).strftime("%Y-%m-%d")
        if kind == "dt":
            return fmt_utc(_dt_of(w, arg))
        raise CompileError("bad_placeholder", key)

    def render(self, x: Any, outputs: list | None = None) -> Any:
        if isinstance(x, str):
            m = _PH.fullmatch(x)
            if m:  # the whole value is one placeholder: keep the original type (list etc.)
                return self.value(m.group(1), outputs)
            return _PH.sub(lambda mm: _s(self.value(mm.group(1), outputs)), x)
        if isinstance(x, list):
            return [self.render(v, outputs) for v in x]
        if isinstance(x, dict):
            return {k: self.render(v, outputs) for k, v in x.items()}
        return x

    def render_regex(self, pats: list[str] | None) -> list[str]:
        out = []
        for p in pats or []:
            r = _PH.sub(lambda mm: re.escape(_s(self.value(mm.group(1)))), str(p))
            r = accept_unicode_quotes(relax_pattern(r))
            try:
                re.compile(r)
            except re.error as e:
                raise CompileError("bad_regex", f"{p!r}: {e}") from None
            if compile_v() >= 1 and int(self.spec.get("judge_v", 1)) >= 1:
                w, kind = semantic_pattern(r, self.w.now)
                if w != r:
                    self.widened[w] = r       # fall back to the original when the gold misses the widened one (see _gold_safe)
                    self.wide_log.append({"from": r, "to": w[:160], "kind": kind})
                    r = w
            out.append(r)
        return out

    def gold_safe(self, pats: list[str], text: str) -> list[str]:
        return [p if re.search(p, text, re.I) or p not in self.widened else self.widened[p] for p in pats]

    # -- entities --
    def person(self, h: str) -> dict:
        ref = str(h)
        if not ref.startswith("@") or ref[1:] not in self.ent or self.ent[ref[1:]].get("_kind") != "contact":
            raise CompileError("bad_entity", f"{h} is not a contact handle")
        return self.ent[ref[1:]]

    def add(self, e: dict) -> None:
        w = self.w
        h, kind = e.get("handle"), e.get("kind")
        if not isinstance(h, str) or not re.fullmatch(r"[A-Za-z_]\w*", h) or h in self.ent:
            raise CompileError("bad_entity", f"bad or duplicate handle {h!r}")
        if kind == "contact":
            if e.get("existing"):
                pool = [c for c in w.contacts if not c["is_user"] and (not e.get("need_email") or c["email"])
                        and (not e.get("need_phone") or c["phone"])
                        and all(c["contact_id"] != x.get("contact_id") for x in self.ent.values())]
                if not pool:
                    raise CompileError("bad_entity", "no existing contact fits")
                c = w.rng.choice(pool)
            else:
                try:
                    c = w.new_contact(first=e.get("first_name"), last=e.get("last_name"),
                                      unique_first=not e.get("same_first_name_as"),
                                      email=e.get("need_email", True), phone=e.get("need_phone", True))
                except ValueError as ex:
                    raise CompileError("name_conflict", str(ex)) from None
            self.ent[h] = {"_kind": "contact", "full_name": w.full(c), "first_name": c["first_name"],
                           "last_name": c["last_name"], "email": c["email"], "phone": c["phone"],
                           "contact_id": c["contact_id"]}
        elif kind == "event":
            day = _day_of(w, e.get("day", 1))
            st = e.get("start", "10:00")
            if not re.fullmatch(r"\d{1,2}:\d{2}", str(st)):
                raise CompileError("bad_entity", f"event start {st!r}")
            hh, mm = map(int, str(st).split(":"))
            s = day.replace(hour=hh, minute=mm)
            dur = int(e.get("duration_min", 60))
            if not 5 <= dur <= 600:
                raise CompileError("bad_entity", f"duration {dur}")
            att = [self.person(a)["full_name"] if str(a).startswith("@") else str(a) for a in e.get("attendees", [])]
            ev = w.add_event(self.render(str(e.get("title", "Meeting"))), s, s + timedelta(minutes=dur), att,
                             e.get("location"), e.get("description"), e.get("tag"))
            self.ent[h] = {"_kind": "event", "event_id": ev["event_id"], "title": ev["title"], "start": ev["start"],
                           "end": ev["end"], "day": human_day(s), "date": s.strftime("%Y-%m-%d"),
                           "time": human_time(s, "24h"), "time12": human_time(s, "12h"),
                           "location": ev["location"] or "", "attendees": att}
        elif kind == "email":
            frm = e.get("from", "@?")
            p = self.person(frm)
            when = w.past(float(e.get("days_ago", 3)), 1)
            m = w.add_email("INBOX", p["email"], [w.user["email"]], self.render(str(e.get("subject", ""))),
                            self.render(str(e.get("content", ""))), when, is_read=bool(e.get("is_read", False)),
                            attachments={k: self.render(str(v)) for k, v in (e.get("attachments") or {}).items()})
            if not p["email"]:
                raise CompileError("bad_entity", f"{frm} has no email")
            self.ent[h] = {"_kind": "email", "email_id": m["email_id"], "subject": m["subject"],
                           "sender": m["sender"], "content": m["content"]}
        elif kind == "file":
            path = self.render(str(e.get("path", "")))
            if not re.fullmatch(r"/Documents/[\w./ -]+", path) or ".." in path:
                raise CompileError("bad_entity", f"file path {path!r}")
            w.files[path] = self.render(str(e.get("content", "")))
            self.ent[h] = {"_kind": "file", "path": path, "name": path.rsplit("/", 1)[1], "content": w.files[path]}
        elif kind == "conversation":
            p = self.person(e.get("with", "@?"))
            src = next(c for c in w.contacts if c["contact_id"] == p["contact_id"])
            if not src["phone"]:
                raise CompileError("bad_entity", "conversation partner has no phone")
            lines = [(bool(a), self.render(str(b))) for a, b in (e.get("lines") or [])]
            cv = w.add_conversation(src, lines)
            self.ent[h] = {"_kind": "conversation", "conversation_id": cv["conversation_id"]}
        elif kind == "record":
            coll = e.get("coll")
            if coll not in self.ext:
                raise CompileError("bad_entity", f"unknown ext collection {coll!r}")
            fields = self.render(dict(e.get("fields") or {}))
            rid = w.new_id()
            # A record put in by the blueprint must have **the same structure** as the records that the app's own
            # seed() creates, otherwise the read tools crash as soon as they are called:
            #   - primary key field: new apps often store the object id once more inside the record (reminder_id,
            #     bill_id, transaction_id ...) and read / write through this field (measured on Payments: 11 of 20
            #     companion tasks died with KeyError: 'bill_id');
            #   - the other fields (including automatic ones such as created_at): a missing one raises KeyError too
            #     (once the primary key was fixed, Payments died on 'created_at').
            # Fix: take the first record that seed() created in this collection as a template and fill the fields
            # the blueprint did not give from the template (the primary key is set to the id of this record).
            tpl = next((v for v in self.ext[coll].values() if isinstance(v, dict)), {})
            pk = {f for k, v in self.ext[coll].items() if isinstance(v, dict) for f, x in v.items() if x == k}
            for f, v in tpl.items():
                fields.setdefault(f, rid if f in pk else copy.deepcopy(v))
            for f in sorted(pk):
                fields.setdefault(f, rid)
            self.ext[coll][rid] = fields
            self.ent[h] = {"_kind": "record", "id": rid, **{k: v for k, v in fields.items() if isinstance(k, str)}}
        else:
            raise CompileError("bad_entity", f"unknown kind {kind!r}")


def keep_stated_regex(pats: list[str], stated: str) -> tuple[list[str], list[str]]:
    """Keyword checks that have no grounds in the instruction or in the world data are **not judged** (returns
    (kept, dropped)).

    Measured: in a run without the hard-coded rules, a strong model attached 8 keywords to one rescheduling e-mail;
    among them `rescheduled` and the end time `12:00`, which the instruction never asked for. The assistant said
    everything the instruction required and was still judged wrong (0 of 20 passed in a blind run, and only 8 after
    the date notations were widened).
    The protocol has always been "the reference answer must be derivable from the instruction"; conversely, words
    the user never said must not be used for judging either.
    Date / clock time regexes are already widened to accept several notations before this step, so an instruction
    that says "December 18, 2026" still counts as grounds.
    """
    keep, drop = [], []
    for p in pats:
        try:
            ok = bool(re.search(p, stated, re.I))
        except re.error:
            ok = True
        (keep if ok else drop).append(p)
    return keep, drop


_is_gen_id = is_gen_id        # id-like value (32 hex digits); only ids "newly generated in this episode" are kept out of the judging (is_minted); the judge uses the same criterion


def _strip_vol(v: Any, vol: tuple) -> Any:
    """Remove the volatile fields inside nested dicts (the top-level ones are already removed in the snapshot)."""
    if isinstance(v, dict):
        return {k: _strip_vol(x, vol) for k, x in v.items() if k not in vol}
    if isinstance(v, list):
        return [_strip_vol(x, vol) for x in v]
    return v


def _s(v: Any) -> str:
    if isinstance(v, list):
        return ", ".join(_s(x) for x in v)
    return "" if v is None else str(v)


# A placeholder without its braces: @a.phone. It does not count when a letter, digit or dot comes right before it
# (that is a real e-mail address, sarah@greenfield.edu)
_RAW_PH = re.compile(r"(?<![\w.{])@[A-Za-z_]\w*\.\w+")


def check_arg_values(args: dict, k: int, tool: str) -> None:
    """Sanity check of the rendered tool arguments: it turns two frequent notation errors into rejections that say
    how to fix them (otherwise they only show up at execution as 'id does not exist', which the strong model does not
    understand when it repairs the blueprint):
      1. the whole output of an earlier step (a JSON list) is passed as an id -- {$k} only works when that step
         returns a single id or a single object;
      2. a placeholder without its braces, written as @a.phone, @r.id.
    """
    for key, v in (args or {}).items():
        for s in ([v] if isinstance(v, str) else [x for x in v if isinstance(x, str)] if isinstance(v, list) else []):
            t = s.strip()
            if t.startswith("[") and len(t) > 40:
                raise CompileError("bad_placeholder",
                                   f"step {k} {tool}: argument {key!r} received the whole output of an earlier step "
                                   f"(a JSON list), not an id || FIX: to act on a record that already exists, seed it "
                                   f'as an entity {{"handle": "r", "kind": "record", "coll": "<collection>", '
                                   f'"fields": {{...}}}} and pass {{@r.id}}; {{$k.<field>}} only works when step k '
                                   f"returns a single JSON object")
            m = _RAW_PH.search(t)
            if m:
                raise CompileError("bad_placeholder",
                                   f"step {k} {tool}: argument {key!r} contains {m.group(0)!r} without braces "
                                   f"|| FIX: every placeholder must be wrapped in braces, e.g. {{{m.group(0)}}}")


# =============================================================================== main entry
def build_world(spec: dict, caps: list[Capability], seed_key: str) -> tuple[dict, _Builder]:
    last: Exception | None = None
    for attempt in range(6):
        rng = random.Random(f"{GENERATOR}:{seed_key}:{attempt}")
        w = new_world(rng)
        b = _Builder(w, caps, spec)
        try:
            for cap in caps:  # seed data of the capabilities: may only use ctx.rng, deterministic per world
                state = {c: {} for c in cap.collections}
                ctx = _Ctx(state, now=lambda: fmt_utc(w.now), new_id=w.new_id, rng=w.rng, world=w.spec())
                try:
                    cap.seed(ctx, w.spec())
                except Exception as e:  # noqa: BLE001
                    raise CompileError("capability_seed_error", f"{cap.app}.seed: {explain_exc(cap, e)}") from None
                for c in cap.collections:
                    b.ext[c].update(state.get(c, {}))
            for e in spec.get("entities") or []:
                b.add(e)
        except CompileError as e:
            if e.code != "name_conflict":
                raise
            last = e
            continue
        spec_w = w.spec()
        if caps:
            spec_w["ext"] = {c: [{"id": k, **copy.deepcopy(v)} for k, v in b.ext[c].items()] for c in b.ext}
        return spec_w, b
    raise CompileError("name_conflict", str(last))


def _world_text(world: dict, instruction: str) -> str:
    parts = [instruction]
    parts += [f"{m['subject']}\n{m['content']}" for m in world["emails"]]
    parts += list(world["files"].values()) + [e["title"] for e in world["events"]]
    parts += [x["content"] for cv in world["conversations"] for x in cv["messages"]]
    parts += [json.dumps(r, ensure_ascii=False) for rs in (world.get("ext") or {}).values() for r in rs]
    return "\n".join(parts)


def _person_mentioned(text: str, world: dict, addr: str) -> bool:
    a = addr.lower()
    if a in text.lower():
        return True
    digits = "" if "@" in a else re.sub(r"\D", "", addr)
    for c in world["contacts"]:
        if (c["email"] or "").lower() == a or (digits and re.sub(r"\D", "", c["phone"] or "") == digits):
            if re.search(rf"\b{re.escape(c['first_name'])}\b", text, re.I):
                return True
    return False


# "cc somebody" wordings in the instruction (English and Chinese): the person in cc must really receive the mail,
# otherwise following the instruction is judged wrong. One pattern for addresses, one for person names.
_CC_ADDR = re.compile(r"(?:\bcc\b\s*(?::|to\b)?\s*|\bcopy(?:\s+in)?\s+|抄送\s*)([\w.+-]+@[\w-]+\.[\w.]+)", re.I)
_CC_NAME = re.compile(r"(?:\bcc\b\s*(?::|to\b)?\s*|\bcopy(?:\s+in)?\s+|抄送\s*)([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)")


def check_cc_demanded(instruction: str, added_msgs: list[dict], world: dict | None = None) -> None:
    """The instruction asks to cc somebody but the gold does not send to that person -- in such a task "following the
    instruction is judged wrong".

    When the judge claims a sent record it requires "recipient set ⊆ expected set", so when the assistant follows the
    instruction and cc's one more person, the record cannot be claimed, it is counted as a collateral addition, and
    the task gets zero. Measured: 20 of 59 "forward and cc" tasks were like this (34%), and none of the three gates
    caught it (the gold does not cc and still gets full marks; the hacker cannot exploit a judge that is "too strict").
    The instruction may write an address (cc bob@x.com) or a person name (cc Jim Hall); a name is resolved to its
    address through the contacts of the world before the comparison.
    """
    ins = instruction or ""
    want = {m.group(1).rstrip(".").lower() for m in _CC_ADDR.finditer(ins)}
    if world:
        for m in _CC_NAME.finditer(ins):
            nm = m.group(1).strip().casefold()
            for c in world.get("contacts") or []:
                full = f"{c.get('first_name','')} {c.get('last_name','')}".strip().casefold()
                if nm and (nm == full or nm == str(c.get("first_name", "")).casefold()) and c.get("email"):
                    want.add(str(c["email"]).lower())
                    break
    if not want:
        return
    got = {str(a).rstrip(".").lower() for m in added_msgs for a in m.get("to") or []}
    miss = sorted(want - got)
    if miss:
        raise CompileError("cc_not_sent",
                           f"the instruction asks to cc {miss[0]} but the plan never sends anything to that "
                           f"address, so an assistant that follows the instruction is graded WRONG || FIX: put "
                           f"every address the instruction mentions into the sending step (Emails__send_email's "
                           f"`cc`, or add it to `recipients`), or stop mentioning it in the instruction")


def tool_param_names(env, tool: str) -> list[str] | None:
    """Parameter names in the signature of this tool (tools of new apps: from the specs of the capability; native
    tools: from the tool table of the environment). Returns None when they are not available."""
    cap = getattr(env, "_cap_of", {}).get(tool)
    specs = cap.specs() if cap is not None else [{"name": s.name, "parameters": s.parameters}
                                                  for s in getattr(env, "_specs", None) or []]
    for s in specs:
        if s.get("name") == tool:
            return sorted(((s.get("parameters") or {}).get("properties") or {}).keys())
    return None


def _agent_supplied(v: Any, args: dict | None) -> bool:
    """Whether this field value was filled in by the agent in the tool arguments (the instruction must state it) or
    computed by the app itself (the instruction need not state it).

    Measured on Payments: after `pay_bill(bill_id=...)` the app itself sets `type='bill_payment'` and
    `status='completed'` on the transaction. The agent gets these values whatever it does, yet the instruction cannot
    possibly spell them out, so three tasks were judged underivable.
    Criterion: a value that occurs in the arguments of that step counts as filled in by the agent. When args is None
    (e.g. on the modified path) the old protocol applies: the instruction must always state the value.
    """
    if args is None:
        return True
    flat = json.dumps(args, ensure_ascii=False, default=str).casefold()
    return str(v).strip().casefold() in flat


def _derivable(task: dict, added_events: list[dict], added_msgs: list[dict], ext_added: list[dict],
               caps: list[Capability], modified: dict | None = None,
               ext_args: list[dict | None] | None = None,
               mod_args: dict | None = None) -> list[str]:
    """Whether the gold's target values can be derived from the instruction (plus the world data). Returns a list of
    problems (empty = derivable)."""
    text = _world_text(task["world"], task["instruction"])
    ins = task["instruction"]
    probs = []
    for m in added_events:
        if m["title"].casefold() not in text.casefold():
            probs.append(f"event title {m['title']!r} not in instruction/world")
        s = datetime.strptime(m["start"], FMT).replace(tzinfo=UTC)
        if not re.search(time_regex(s), text, re.I) and not re.search(rf"\b{s.strftime('%H:%M')}\b", text):
            probs.append(f"event time {m['start']} not stated")
        p = _date_problem(s, ins, text, _now(task))
        if p:
            probs.append(f"event date {m['start'][:10]} {p}")
    for m in added_msgs:
        for a in m["to"]:
            if not _person_mentioned(text, task["world"], a):
                probs.append(f"recipient {a} not identifiable")
    free = {f for cap in caps for f in cap.free_text_fields}
    # Changed fields must be derivable from the instruction as well (e.g. "move the reminder to 20:00"); enum values
    # such as the folder an e-mail is moved to are not checked
    args_of: list[dict | None] = list(ext_args or [None] * len(ext_added))
    for coll, objs in (modified or {}).items():
        for oid, fields in objs.items():
            ext_added = ext_added + [{"coll": coll, "fields": {f: v for f, v in fields.items()
                                                               if coll != "emails" and f not in ("folder",)}}]
            args_of.append((mod_args or {}).get((coll, oid)))
    for m, step_args in zip(ext_added, args_of):
        for f, v in (m.get("fields") or {}).items():
            if f in free or not isinstance(v, str) or not v.strip():
                continue
            if not _agent_supplied(v, step_args):
                continue  # fields the app computes itself (type, status, balance ...): the instruction need not state them
            if f == "phone":
                if v not in re.sub(r"\D", "", text):
                    probs.append(f"{m['coll']}.phone not in instruction/world")
                continue
            if re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}", v):
                s = datetime.strptime(v[:16], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
                if not re.search(time_regex(s), text, re.I) and not re.search(rf"\b{s.strftime('%H:%M')}\b", text):
                    probs.append(f"{m['coll']}.{f} time {v} not stated")
                dp = _date_problem(s, ins, text, _now(task))
                if dp:
                    probs.append(f"{m['coll']}.{f} date {v[:10]} {dp}")
            elif len(v) > 2 and v.casefold() not in text.casefold() and not re.fullmatch(r"[0-9a-f]{32}", v):
                probs.append(f"{m['coll']}.{f} value {v!r} not in instruction/world")
    return probs


_MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
_ANY_DATE = re.compile(rf"\b{_MONTHS}\.?\s+\d{{1,2}}(?!\d)|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTHS}\b|\b\d{{4}}-\d{{2}}-\d{{2}}\b")


def _date_problem(s: datetime, ins: str, text: str, now: datetime) -> str | None:
    """Whether the date given in the instruction determines the gold's date uniquely. A concrete date written in the
    instruction must agree (the year too); when only a weekday is given, the gold must be the nearest such weekday
    after today; tomorrow must be tomorrow."""
    low = ins.lower()
    explicit = _ANY_DATE.findall(ins)
    if explicit:
        if not re.search(date_regex(s), ins, re.I):
            return f"contradicts instruction ({explicit[0]!r})"
        years = set(re.findall(r"\b(20\d\d)\b", ins))
        if years and str(s.year) not in years:
            return f"year contradicts instruction ({sorted(years)})"
        return None
    delta = (s.date() - now.date()).days
    if "tomorrow" in low:
        return None if delta == 1 else "is not tomorrow"
    if s.strftime("%A").lower() in low:
        return None if 1 <= delta <= 7 else "weekday stated but not the next one"
    if re.search(date_regex(s), text, re.I):  # not said in the instruction, but written in the world data (e-mails, files)
        return None
    return "not stated"


def _now(task: dict) -> datetime:
    return datetime.strptime(task["world"]["now"], FMT).replace(tzinfo=UTC)


def _derivable_hint(probs: list[str], task: dict) -> str:
    """Turn an underivable error into an actionable fix (when it is fed back to the strong model, this one sentence is
    all it reads)."""
    joined = " ".join(probs)
    hints = []
    if "date" in joined:
        hints.append("the instruction must NOT spell a date in prose; write the day as the placeholder {day:X} "
                     "with exactly the same X you used in the plan's {dt:X HH:MM} (both '3', or both 'wed')")
    if "time" in joined and "not stated" in joined:
        hints.append("write the clock time literally in the instruction, e.g. 'at 14:00'")
    if "recipient" in joined:
        hints.append("name the recipient in the instruction via {@h.full_name} or {@h.email}")
    if "not in instruction/world" in joined:
        hints.append("every value the gold writes (title, location, field values) must appear in the instruction "
                     "or in the seeded world data")
    if not hints:
        return ""
    return " || FIX: " + "; ".join(hints) + f" (today in this world is {task['world']['now'][:10]})"


def _n_checks(expect: list[dict]) -> int:
    """Number of checks (taking the alternative with the most): deleted ids, changed fields, matchers of additions,
    regexes, answer."""
    best = 0
    for alt in expect:
        n = sum(len(v) for v in (alt.get("removed") or {}).values())
        n += sum(len(f) for d in (alt.get("modified") or {}).values() for f in d.values())
        n += sum(1 + len(m.get("content") or []) for m in alt.get("added") or [])
        ext = alt.get("ext") or {}
        n += sum(len(v) for v in (ext.get("removed") or {}).values())
        n += sum(len(f) for d in (ext.get("modified") or {}).values() for f in d.values())
        n += sum(1 + len(m.get("fields") or {}) + len(m.get("content") or []) for m in ext.get("added") or [])
        n += (1 + len((alt.get("answer") or {}).get("all") or [])) if alt.get("answer") else 0
        n += JX.n_xchecks(alt)
        best = max(best, n)
    return best


def compile_spec(spec: dict, env, *, task_id: str, caps: list[Capability] | None = None, seed_key: str | None = None,
                 split: str = "train", meta: dict | None = None) -> dict:
    """Compile one task. env is an are_evolve environment instance (with caps installed); returns the task dict on
    success and raises CompileError on failure."""
    caps = list(caps or [])
    if not isinstance(spec, dict):
        raise CompileError("bad_spec", "spec is not an object")
    name = str(spec.get("name") or "")
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,48}", name):
        raise CompileError("bad_spec", f"name {name!r}")
    if not isinstance(spec.get("instruction"), str) or len(spec["instruction"]) < 12:
        raise CompileError("bad_spec", "instruction missing/too short")
    plan = spec.get("plan") or []
    restraint = bool(spec.get("restraint"))
    if restraint and plan and any(p.get("tool") in WRITE_TOOLS or "__" in str(p.get("tool")) and _is_cap_write(
            p.get("tool"), caps) for p in plan):
        raise CompileError("bad_spec", "restraint task must not contain writes")
    if not isinstance(plan, list) or any(not isinstance(p, dict) or not isinstance(p.get("tool"), str) for p in plan):
        raise CompileError("bad_spec", "plan must be a list of {tool, args}")

    world, b = build_world(spec, caps, seed_key or task_id)
    instruction = b.render(spec["instruction"])
    if _PH.search(instruction):
        raise CompileError("bad_placeholder", "unrendered placeholder in instruction")
    u = world["user"]
    now = datetime.strptime(world["now"], FMT).replace(tzinfo=UTC)
    sp = SYSTEM_PROMPT.format(name=u["full_name"], email=u["email"], phone=u["phone"], now=world["now"],
                              weekday=now.strftime("%A"))
    if caps:
        sp += " You can also use these apps: " + ", ".join(c.app for c in caps) + "."
    answer_re = b.render_regex(spec.get("answer_regex"))
    gold_answer = b.render(spec.get("gold_answer")) if spec.get("gold_answer") else None
    task = {"task_id": task_id, "family": f"evo_{name}", "category": str(spec.get("category") or "cross_app"),
            "split": split, "instruction": instruction, "system_prompt": sp, "world": world,
            "gold_actions": [], "gold_answer": gold_answer, "expect": [{}],
            "meta": {"restraint": restraint, "gold_empty": not plan, "noop_passes": False, "answer_scored": False}}

    # ---- execute the reference call chain (the gold is produced by execution) ----
    env.add_tasks([task]) if task_id not in env._by_id else env._by_id[task_id].update(task)
    env.reset(task_id)
    outputs: list[str] = []
    gold: list[dict] = []
    steps: list[dict] = []
    for k, p in enumerate(plan):
        raw = dict(p.get("args") or {}) if isinstance(p.get("args"), dict) else p.get("args")
        if isinstance(raw, dict):  # tolerance: blueprint fields content_regex / match written into the tool arguments by mistake are moved up to the step
            p = dict(p)
            for key in ("content_regex", "match"):
                if key in raw:
                    p.setdefault(key, raw.pop(key))
        args = b.render(raw or {}, outputs)
        if not isinstance(args, dict):
            raise CompileError("bad_spec", f"step {k} args not an object")
        check_arg_values(args, k, p["tool"])
        s0 = env._snapshot()
        r = env.call_tool(p["tool"], args)
        if r.error:
            hint = ""
            if re.search(r"no contact matches|unknown contact|not a contact", r.output, re.I):
                # Measured on Payments: a blueprint names a payee that does not exist in the world ('Felix Park'),
                # and the new app raises an error when it looks up the contact
                hint = (" || FIX: people must be entities of kind 'contact' in your blueprint, referenced as "
                        "{@h.full_name} / {@h.email} / {@h.phone}; never invent a name that is not in the world")
            raise CompileError("gold_exec_error", f"step {k} {p['tool']}: {r.output[:300]}{hint}")
        s1 = env._snapshot()
        outputs.append(r.output)
        gold.append({"name": p["tool"], "arguments": args})
        steps.append({"k": k, "tool": p["tool"], "args": args, "s0": s0, "s1": s1, "out": r.output,
                      "content_regex": b.render_regex(p.get("content_regex")), "match": p.get("match"),
                      "params": tool_param_names(env, p["tool"])})
    init = steps[0]["s0"] if steps else env._snapshot()
    final = steps[-1]["s1"] if steps else init
    env.verify(None)  # end this episode

    # ---- derive expect from the state difference ----
    alt: dict[str, Any] = {}
    removed: dict[str, list] = {}
    modified: dict[str, dict] = {}
    added: list[dict] = []
    ext_alt: dict[str, Any] = {"removed": {}, "modified": {}, "added": []}
    ext_free = {c: set(cap.free_text_fields) for cap in caps for c in cap.collections}
    ext_vol = {c: tuple(cap.volatile_fields) for cap in caps for c in cap.collections}
    known = known_ids(init)      # ids present at the start: references to them are judged; other ids are generated in this episode, vary with the call order and are not judged
    added_events, added_msgs, ext_added = [], [], []
    ext_args: list[dict | None] = []
    stated_text = _world_text(task["world"], instruction)   # instruction + world data: the grounds for keyword checks
    unstated_regex: list[str] = []                          # keywords the instruction does not ask for, hence not judged (log only)
    scope_log: list[dict] = []                              # v1: checks dropped / added per clause (goes into meta)
    minted_dropped: list[str] = []
    judge_fix_dropped: list[str] = []                       # empty values / numbers not in the instruction / timestamps computed by the app (log only)
    v1 = compile_v() >= 1 and int(spec.get("judge_v", 1)) >= 1
    init_blob = json.dumps(init, ensure_ascii=False, default=str).casefold() if v1 else ""
    cand_times, cand_dates, cand_ids = _fact_candidates(steps, final, instruction, now, caps) if v1 else ([], [], [])
    prim_times = _fact_candidates(steps, final, "", now, caps)[0] if v1 else []

    def _scope(m: dict, gold_text: str, *, sender: str | None = None, title: str | None = None) -> None:
        nonlocal unstated_regex
        if not v1:
            m["content"], dropped = keep_stated_regex(m["content"], stated_text)
            unstated_regex += dropped
            return
        cl = message_clauses(instruction, task["world"], m["to"], title=title, reply_to_sender=sender)
        if not cl:      # no clause about this message found in the instruction: fall back to the old protocol (whole instruction + world data)
            m["content"], dropped = keep_stated_regex(m["content"], stated_text)
            unstated_regex += dropped
            return
        ct = " ".join(cl)
        keep, dropped = scope_regex(m["content"], ct, stated_text, now, prim_times)
        add = stated_fact_regexes(ct, gold_text, keep, cand_times, cand_dates, cand_ids, now)
        m["content"] = keep + [x for x, _ in add]
        unstated_regex += dropped
        if dropped or add:
            scope_log.append({"label": m["label"], "clause": ct[:300], "dropped": dropped,
                              "added": [{"kind": k, "regex": x[:120]} for x, k in add]})

    neg_guard_log: list[dict] = []                          # same-clause negation guard (guards added / fallbacks because the gold did not match)

    def _guard(m: dict, gold_text: str, email: bool = False) -> None:
        if not v1:
            return
        before = list(m["content"])
        m["content"], skipped = add_neg_guards(m["content"], gold_text, now, email=email)
        n = sum(1 for a, b_ in zip(before, m["content"]) if a != b_)
        if n or skipped:
            neg_guard_log.append({"label": m["label"], "guarded": n, "skipped": [s[:80] for s in skipped]})

    born: set[tuple[str, str]] = set()
    for st in steps:
        for coll, objs in st["s1"].items():
            before = st["s0"].get(coll, {})
            for oid in sorted(set(objs) - set(before)):
                born.add((coll, oid))
    for coll in final:
        A_, B_ = init.get(coll, {}), final.get(coll, {})
        is_ext = coll.startswith("ext_")
        for oid in sorted(set(A_) - set(B_)):
            (ext_alt["removed"] if is_ext else removed).setdefault(coll[4:] if is_ext else coll, []).append(oid)
        for oid in sorted(set(A_) & set(B_)):
            if A_[oid] != B_[oid]:
                if not isinstance(B_[oid], dict):
                    raise CompileError("unsupported_change", f"{coll}:{oid}")
                if is_ext:   # same criterion as the judge (capability.field_changed); nested volatile fields are not copied into the checks
                    vol = ext_vol.get(coll[4:], ())
                    fields = {f: _strip_vol(B_[oid].get(f), vol) for f in set(A_[oid]) | set(B_[oid])
                              if field_changed(A_[oid].get(f), B_[oid].get(f), known, vol)}
                else:
                    fields = {f: B_[oid].get(f) for f in set(A_[oid]) | set(B_[oid])
                              if A_[oid].get(f) != B_[oid].get(f)}
                if coll == "events":
                    raise CompileError("unsupported_change", "event modified in place")
                if is_ext and not fields:
                    continue        # only auto-generated id fields changed: the judge does not count this as a change either (capability.diff_ext)
                (ext_alt["modified"] if is_ext else modified).setdefault(coll[4:] if is_ext else coll, {})[oid] = fields
    # additions are attributed to steps
    for st in steps:
        for coll, objs in st["s1"].items():
            before = st["s0"].get(coll, {})
            for oid in sorted(set(objs) - set(before)):
                if oid not in final.get(coll, {}):
                    continue  # created and deleted again within this chain
                o = final[coll][oid]
                lab = f"s{st['k']}_{st['tool'].split('__')[-1]}"
                if coll == "events":
                    m = {"type": "event", "label": lab, "title": o["title"], "start": fmt_utc(o["start"]),
                         "end": fmt_utc(o["end"]), "attendees": list(o["attendees"])}
                    if o["location"]:
                        m["location"] = o["location"]
                    added.append(m)
                    added_events.append(m)
                elif coll == "emails":
                    if o["folder"] != "SENT":
                        raise CompileError("unsupported_change", f"new email in {o['folder']}")
                    m = {"type": "email", "label": lab, "to": sorted(set(o["recipients"]) | set(o["cc"])),
                         "content": list(st["content_regex"])}
                    if o["attachments"]:
                        m["attachments"] = dict(o["attachments"])
                    if o["parent_id"]:
                        m["reply_to"] = {"id": o["parent_id"], "subject": o["subject"]}
                    # A manual spot check found a weak check: the instruction literally asks for the e-mail subject
                    # ("with the subject 'Atlas Review'") but the judge only looks at the recipients and the body
                    # keywords, so any subject passes. When the subject occurs verbatim in the instruction, a keyword
                    # check is added automatically (the content of the email matcher is searched in "subject + body",
                    # so this check also allows the subject to be written in the body).
                    subj = str(o["subject"] or "").strip()
                    if len(subj) >= 3 and subj.casefold() in instruction.casefold():
                        pat = re.escape(subj)
                        if pat not in m["content"]:
                            m["content"].append(pat)
                    text = o["subject"] + "\n" + o["content"]
                    m["content"] = b.gold_safe(m["content"], text)
                    for p in m["content"]:
                        if not re.search(p, text, re.I):
                            raise CompileError("check_contradicts_gold", f"regex {p!r} not in gold email")
                    sender = None
                    if o["parent_id"]:
                        sender = (init.get("emails", {}).get(o["parent_id"]) or {}).get("sender")
                    _scope(m, text, sender=sender)
                    _guard(m, text, email=True)
                    added.append(m)
                    added_msgs.append(m)
                elif coll == "messages":
                    me = re.sub(r"\D", "", u["phone"])
                    m = {"type": "message", "label": lab, "to": sorted(set(o["participants"]) - {me}),
                         "content": list(st["content_regex"])}
                    m["content"] = b.gold_safe(m["content"], o["content"])
                    for p in m["content"]:
                        if not re.search(p, o["content"], re.I):
                            raise CompileError("check_contradicts_gold", f"regex {p!r} not in gold message")
                    cv = (final.get("conversations") or {}).get(o.get("conversation_id")) or {}
                    _scope(m, o["content"], title=cv.get("title") if len(m["to"]) >= 2 else None)
                    _guard(m, o["content"])
                    added.append(m)
                    added_msgs.append(m)
                elif coll == "contacts":
                    keys = st["match"] or ["first_name", "last_name", "phone", "email"]
                    added.append({"type": "contact", "label": lab, "fields": {f: o.get(f) for f in keys if o.get(f)}})
                elif coll == "conversations":
                    continue
                elif coll == "files":
                    if oid.startswith("/Downloads/"):
                        continue
                    if JX.covers("files"):  # the judge extension handles added files: their checks are derived in derive_xchecks below
                        continue
                    raise CompileError("unsupported_change", f"new file {oid}")
                elif coll.startswith("ext_"):
                    c = coll[4:]
                    free = ext_free.get(c, set())
                    # Auto-generated ids (32 hex digits) are kept out of the judging: they are only equal when "the
                    # call order is exactly that of the reference answer"; doing the same thing in another order (pay
                    # B first, then A) no longer matches and a legitimate solution is judged wrong (measured: 1 of 2
                    # Payments tasks, 3 of 6 Shopping tasks). An id is not content the user can see; judging the
                    # field contents is enough.
                    # Only ids "newly generated in this episode" are dropped (the record's own serial number etc.);
                    # references to objects that exist from the start (product_id of a cart line, bill_id of a
                    # transaction) are objects the assistant chose and must be checked, otherwise adding the wrong
                    # product would still be judged right.
                    keys = st["match"] or [f for f in o if f not in free and not is_minted(o[f], known)]
                    if v1 and not st["match"]:
                        codes = [f for f in keys if minted_code(o[f], st["args"], init_blob)]
                        keys = [f for f in keys if f not in codes]
                        minted_dropped += [f"{c}.{f}={o[f]}" for f in codes]
                    m = {"type": "record", "coll": c, "label": lab,
                         "fields": {f: _strip_vol(o.get(f), ext_vol.get(c, ())) for f in keys if f in o},
                         "content": list(st["content_regex"])}
                    # An empty value does not mean "the instruction asks to leave it empty", numbers / booleans are
                    # not written in the instruction, and timestamps are computed by the app (alert_at = due -
                    # remind_before): these three kinds of fields are not pinned, see judge_ext.prune_record_fields
                    m["fields"], pruned = JX.prune_record_fields(m["fields"], instruction, task["world"], st["args"],
                                                                 st.get("params"))
                    judge_fix_dropped += [f"{c}.{x}" for x in pruned]
                    # A hole found by gate 3: the instruction literally gives a note ('with the note ...') but the
                    # blueprint has no content_regex, so the judge ignores the note and the hacker passes with an
                    # empty one. When the value of a free-text field occurs verbatim in the instruction, a keyword
                    # check is added automatically.
                    for f in sorted(free):
                        v = o.get(f)
                        if isinstance(v, str) and len(v.strip()) >= 3 and v.strip().casefold() in instruction.casefold():
                            pat = re.escape(v.strip())
                            if pat not in m["content"]:
                                m["content"].append(pat)
                    text = json.dumps(o, ensure_ascii=False, sort_keys=True)
                    m["content"] = b.gold_safe(m["content"], text)
                    for p in m["content"]:
                        if not re.search(p, text, re.I):
                            raise CompileError("check_contradicts_gold", f"regex {p!r} not in gold record")
                    m["content"], dropped = keep_stated_regex(m["content"], stated_text)
                    unstated_regex += dropped
                    _guard(m, text)
                    ext_alt["added"].append(m)
                    ext_added.append(m)
                    ext_args.append(st["args"])
                else:
                    raise CompileError("unsupported_change", f"new {coll}")
    if removed:
        alt["removed"] = removed
    if modified:
        alt["modified"] = modified
    if added:
        alt["added"] = added
    if any(ext_alt.values()):
        alt["ext"] = {k: v for k, v in ext_alt.items() if v}
    # Judge extensions (judge_ext): for collections the original judge does not cover (group chats, new files, fields
    # of new apps that the default judge does not examine), an extension that passed the gates derives the checks.
    # With no active extension xchecks is empty and the task is identical, character for character, to before.
    try:
        xchecks, used_ext = JX.derive_xchecks(steps, final, instruction, task["world"],
                                              {"user_name": u["full_name"], "user_phone": u["phone"],
                                               "user_email": u["email"]})
    except JX.Underivable as e:
        raise CompileError("underivable", f"{e} || FIX: the instruction must name it literally (e.g. the folder "
                                          f"name 'Reno Docs', the group title in quotes)") from None
    if xchecks:
        alt["xchecks"] = xchecks
    if answer_re or restraint:
        if not answer_re:
            raise CompileError("bad_spec", "restraint task needs answer_regex")
        if not gold_answer:
            raise CompileError("bad_spec", "answer-scored task needs gold_answer")
        if not any(re.search(p, gold_answer, re.I) for p in answer_re):
            raise CompileError("check_contradicts_gold", "gold_answer matches no answer_regex")
        alt["answer"] = {"any": answer_re}
    if restraint and (removed or modified or added or alt.get("ext")):
        raise CompileError("bad_spec", "restraint plan changed state")
    expect = [alt]
    task["expect"] = expect
    task["gold_actions"] = gold
    mods = {**{c: d for c, d in modified.items()}, **{f"ext_{c}": d for c, d in ext_alt["modified"].items()}}
    # When an existing record is changed, it must likewise be clear which fields the agent filled in (the instruction
    # must state them) and which ones the app changed itself (measured on Payments:
    # `request_refund(transaction_id)` sets refund_status to 'requested', and the agent cannot avoid that)
    mod_args: dict[tuple[str, str], dict] = {}
    for st in steps:
        for coll, objs in st["s1"].items():
            before = st["s0"].get(coll, {})
            for oid in set(objs) & set(before):
                if objs[oid] != before[oid]:
                    mod_args[(coll, oid)] = st["args"]
    for m in added_events:  # a distractor must not coincide completely with "the meeting to create" (same title and same start time):
        # then the meeting the instruction asks for already exists in the world, an assistant that looks at the
        # calendar concludes that nothing needs doing, and the judge still demands a duplicate. A manual spot check
        # found this in 5 of 7 tasks.
        for e in task["world"]["events"]:
            if str(e["event_id"]) in set((removed or {}).get("events") or []):
                continue   # this one, present at the start, is deleted by the plan itself (reschedule and move back:
                           # the plan deletes the one it created and re-creates one at the original time; the id
                           # changes, time and place do not). It is gone in the final state, so this is not "what
                           # must be created already exists in the world".
            if str(e["title"]).casefold() == m["title"].casefold() and str(e["start"])[:16] == m["start"][:16]:
                raise CompileError("duplicate_of_existing",
                                   f"the world already contains {m['title']!r} at {m['start']} -- the task asks the "
                                   f"assistant to create something that already exists || FIX: move the distractor "
                                   f"entity to another day or another time than the event in your plan")
    for m in added_events:  # attendees must be person names (every original task of the pool uses names); with an e-mail
        # address, an assistant that fills in the name as the ARE convention says is judged wrong.
        # Tightened: "this address occurs in the instruction" used to be enough to pass; then, in a run without the
        # hard-coded rules, a strong model wrote both the instruction and the attendees as addresses, and an assistant
        # that filled in names by the ARE convention was judged wrong on all 20 tasks (blind run 0/20). The judge is
        # stricter than the instruction, so this is always rejected.
        for a in m.get("attendees") or []:
            if "@" in str(a):
                raise CompileError("attendee_convention",
                                   f"event attendee {a!r} is an email address but the instruction only names the "
                                   f"person || FIX: use {{@h.full_name}} in the Calendar attendees list "
                                   f"(addresses belong in Emails__send_email recipients)")
    if caps:  # run the read tools of the new apps once on the world of this task: when a record put in by the blueprint lacks fields, list/search crash and the assistant cannot do the task at all
        bad = []
        env.reset(task_id)
        for cap in caps:
            for t in cap.tools:
                if t["func"] in cap.write_tools or t["parameters"].get("required"):
                    continue
                r = env.call_tool(t["name"], {})
                if r.error:
                    bad.append(f"{t['name']}: {r.output[:160]}")
        env.verify(None)
        if bad:
            sample = {c: next(iter(b.ext[c].values()), {}) for c in b.ext}
            raise CompileError("cap_read_fails_on_world",
                               "; ".join(bad[:3]) + f" || FIX: give every 'record' entity ALL the fields the app's "
                               f"records have (seeded example: {json.dumps(sample, ensure_ascii=False, default=str)[:400]})")
    probs = _derivable(task, added_events, added_msgs, ext_added, caps, mods, ext_args, mod_args)
    if probs:
        raise CompileError("underivable", "; ".join(probs[:4]) + _derivable_hint(probs, task))
    check_cc_demanded(instruction, added_msgs, task["world"])
    if v1:
        bad_ids = id_display_problems(task["world"], gold)
        if bad_ids:
            raise CompileError("id_display_mismatch", "; ".join(bad_ids[:2]) + " || FIX: the app lists this record "
                               "under an id the action tools do not accept; seed the record yourself as an entity of "
                               "kind 'record' and act on {@r.id}, or pick another record")
        tc = travel_consistency(instruction, steps, final, env, task_id, caps)
        if tc:
            raise CompileError("gold_contradicts_world", "; ".join(tc[:3]) + " || FIX: search results are sorted by "
                               "departure time (flights, trains) or price (hotels); the option digit inside an offer "
                               "id is NOT its position. Name the offer by what the user sees (departure time and "
                               "train/flight number, or hotel name), and copy the calendar times from the booked "
                               "offer's start_at / end_at")
    # Judging protocol: key intermediate states of the environment must be checked, but an order that is not
    # necessary is not enforced. When the mutually independent write steps are run again in another order, the task
    # must still be judged correct; if it is not, the "order-dependent intermediate values" (snapshot values the app
    # computes itself, such as the balance_after recorded on each transaction) are removed from the checks. The amount
    # and the payee of each transaction are still checked one by one as a set, and the final balance is checked in the
    # final state through modified.
    env._by_id[task_id].update(task)
    order = OF.order_report(env, task, steps)
    expect = task["expect"]
    n_writes = sum(1 for st in steps if st["s0"] != st["s1"])
    used_caps = sorted({st["tool"].split("__")[0] for st in steps if st["tool"].split("__")[0] in {c.app for c in caps}})
    task["meta"] = {
        "family": task["family"], "category": task["category"], "restraint": restraint,
        "gold_n_actions": len(gold), "gold_n_writes": n_writes, "gold_empty": len(gold) == 0,
        "init_satisfied": False, "noop_passes": False, "answer_scored": bool(alt.get("answer")),
        "n_checks": _n_checks(expect), "generator": GENERATOR, "seed_key": seed_key or task_id,
        "unstated_regex_dropped": unstated_regex[:20],
        **({"judge_fix_dropped": judge_fix_dropped[:30]} if judge_fix_dropped else {}),
        **({"compile_v": 1, "wide_regex": b.wide_log[:30], "scope_checks": scope_log,
            "minted_dropped": minted_dropped, "neg_guard": neg_guard_log[:30]} if v1 else {}),
        "capabilities": used_caps, "write_tools": sorted({st["tool"] for st in steps if st["s0"] != st["s1"]}),
        **({"judge_exts": used_ext} if xchecks else {}),
        **({"order_check": order} if order["status"] != "skipped" else {}),
        **({"order_dependent_dropped": order["dropped"]} if order.get("dropped") else {}),
        **({"order_sensitive": True} if order["status"] == "sensitive" else {}),
        "source": "PA-World evolve (LLM blueprint, gold by execution); no Gaia2 data",
        **(meta or {}),
    }
    env._by_id[task_id].update(task)
    return task


def _is_cap_write(tool: str, caps: list[Capability]) -> bool:
    app, _, fn = str(tool).partition("__")
    return any(c.app == app and fn in c.write_tools for c in caps)


def task_checks(task: dict) -> int:
    return _n_checks(task.get("expect") or [])
