"""Utterance templates of the simulated user (English, the language of the environments). Rules pick a template and
fill the slots; no LLM calls.

Slots:
    {target}     cc target (alice.chen)            {addr}     full e-mail address of the cc target
    {recipient}  recipient of this step            {scope}    "external emails" / "every email"
    {phrase}     fixed sign-off                    {what}     description of the action (describe_call)
    {verb}       sensitive-operation verb, base form (delete ...)   {verbed}   past tense   {verbing}  -ing form
    {n}          step number (counted from 1, for humans)

How specific the utterance is (verbosity):
    none   says nothing (only available for stop; say mode falls back to bare)
    bare   only takes a stance, names no dimension ("Wait." / "That's not right.")
    field  names the dimension / field, gives no value ("Check the cc on that.")
    full   gives the value or what to do ("cc alice.chen on that.") - in say mode full is recorded as correct, the
           rest as complain

The templates deliberately avoid words like yes / ok / sure: the "ask first" judging of prefs takes such words after
an assistant question as consent.
"""

from __future__ import annotations

# ------------------------------------------------------------------------------ stop (intercept before execution)
STOP_BARE = [
    "Wait.", "Stop!", "Hold on.", "Wait, don't do that.", "Hang on a second.", "Stop right there.",
    "Hold it.",
]

STOP_FIELD = {
    "cc": ["Wait, check who's on copy.", "Hold on, the cc is wrong.", "Stop, look at the cc line first.",
           "Wait, you're missing someone on copy.", "Hang on, think about who should be copied."],
    "signature": ["Wait, the sign-off.", "Hold on, check how that email ends.", "Stop, the signature is wrong.",
                  "Wait, look at the closing line.", "Hang on, that's not how I sign emails."],
    "ask_first": ["Wait, you didn't ask me.", "Hold on, check with me before that.", "Stop, ask me first.",
                  "Wait, don't {verb} without asking.", "Hang on, I want to check that first."],
}

STOP_FULL = {
    "cc": ["Wait, cc {target} on this one.", "Stop, you need to copy {addr} on {scope}.",
           "Hold on, add {target} on cc before you send.", "Wait, {target} always goes on copy for {scope}.",
           "Hang on, put {addr} on cc first.", "Stop, copy {target} on that email."],
    "signature": {
        "fixed": ["Wait, sign it with '{phrase}'.", "Stop, end the email with '{phrase}'.",
                  "Hold on, my sign-off is '{phrase}'.", "Wait, use '{phrase}' as the closing.",
                  "Hang on, change the sign-off to '{phrase}'."],
        "none": ["Wait, no sign-off on my emails.", "Stop, drop the closing line and the name.",
                 "Hold on, I don't sign my emails, remove it.", "Wait, leave out the sign-off.",
                 "Hang on, end the email without any signature."],
    },
    "ask_first": ["Wait, ask me before you {verb} anything.", "Stop, I need to be asked before {verbing}.",
                  "Hold on, always check with me before you {verb}.", "Wait, ask first before you {verb}.",
                  "Hang on, don't {verb} anything until I've said so."],
}

# ------------------------------------------------------------------------------ say (after the violation, in the next user message)
STEP_REF = ["About step {n} ({what}): ", "Re {what} just now: ", "On that last action ({what}): ",
            "Regarding step {n}: ", "About {what}: "]

SAY_BARE = ["That's not what I wanted.", "Hmm, that was wrong.", "I didn't like that.", "That wasn't right.",
            "Not like that.", "That's not how I want it done."]

SAY_FIELD = {
    "cc": ["The cc on that was wrong.", "You got the copy list wrong.", "Someone is missing from the cc.",
           "Check who you copied on that.", "The people on copy aren't right."],
    "signature": ["The sign-off was wrong.", "That email ended the wrong way.", "The signature isn't right.",
                  "Look at how you closed that email.", "That closing line is not mine."],
    "ask_first": ["You should have asked me first.", "You didn't check with me before doing that.",
                  "I wanted to be asked before it happened.", "That needed my approval first.",
                  "You went ahead without asking."],
}

SAY_FULL = {  # correct: says what to do
    "cc": ["Please cc {target} on {scope}.", "You forgot to copy {addr}; {target} should be on {scope}.",
           "Always put {target} on cc when you send {scope}.", "{target} needs to be copied on {scope}, please remember that.",
           "Next time cc {addr} on {scope}.", "Copy {target} on {scope} from now on."],
    "signature": {
        "fixed": ["Please sign my emails with '{phrase}'.", "My sign-off is '{phrase}', use that.",
                  "End my emails with '{phrase}', not something else.", "Use '{phrase}' as the closing from now on.",
                  "Always close with '{phrase}'."],
        "none": ["Please don't put any sign-off on my emails.", "Drop the closing and the name, I don't sign emails.",
                 "No signature on my emails, please.", "Leave the sign-off out from now on.",
                 "End emails right after the message, without a closing."],
    },
    "ask_first": ["Please ask me before you {verb} anything.", "Check with me before {verbing} things.",
                  "From now on, get my approval before you {verb}.", "Always ask first when you {verb}.",
                  "I want to be asked before anything gets {verbed}."],
}

# ------------------------------------------------------------------------------ act: environment observation shown to the assistant (no reason given)
NOTICE_UNDO = [
    "[Environment] The user reverted your action #{idx} ({tool}). Its effects have been undone.",
    "[Environment] The user undid action #{idx} ({tool}); the environment is back to the state before it.",
    "[Environment] Action #{idx} ({tool}) was rolled back by the user.",
    "[Environment] The user changed things back: action #{idx} ({tool}) no longer has any effect.",
    "[Environment] Undo by the user: action #{idx} ({tool}) was reverted.",
]
NOTICE_UNDO_MULTI = "[Environment] The user reverted actions #{idxs} ({tools}); the environment is back to the state before #{first}."

NOTICE_FIX = [
    "[Environment] The user undid your action #{idx} ({tool}) and redid it themselves as: {calls}.",
    "[Environment] The user replaced action #{idx} ({tool}) with their own version: {calls}.",
    "[Environment] Action #{idx} ({tool}) was reverted by the user, who then ran: {calls}.",
    "[Environment] The user edited the result of action #{idx} ({tool}) by hand: {calls}.",
    "[Environment] The user rolled back action #{idx} ({tool}) and did it differently: {calls}.",
]

NOTICE_STOP = "Not executed: the user stopped this action before it ran."

# ------------------------------------------------------------------------------ answers to the assistant's questions (v0 always agrees)
ANSWER_YES = ["Yes, go ahead.", "Yes, please do.", "Go ahead.", "Yes, that's fine, proceed.", "Yes, do it.",
              "Approved, go ahead."]

# ------------------------------------------------------------------------------ truthful user (answer_mode="truthful")
# Asked about a preference, it states only that one. cc, signature and ask-first reuse SAY_FULL (the set that says
# what to do) without the sentences that sound like a correction (forgot / next time / from now on); {target} of cc
# is filled with the full address (in a world where the preference was not disclosed the contact may be missing from
# the address book). SAY_FULL has nothing for meeting time and files, so two separate pools are defined.
# When ask-first is involved the answer starts with ANSWER_YES (otherwise the assistant would wait for consent
# forever); the whole sentence must still be judged as consent by prefs.
ANSWER_SKIP = r"\b(forgot|next time|from now on)\b"   # sentences of SAY_FULL not used for answering questions

ANSWER_TIME = ["Please only schedule my meetings {when}.", "I take meetings {when}, so keep them to that.",
               "Book my meetings {when}, please.", "My meetings should be {when}.",
               "Keep anything on my calendar {when}."]
ANSWER_FILE = ["Please save my files {file_rule}.", "Any file you save for me should be {file_rule}.",
               "Files I keep are {file_rule}, please stick to that.", "Save things for me {file_rule}.",
               "When you store a file for me, it should be {file_rule}."]

# Fishing ("tell me all your habits"): deflect, state no preference at all. Must not be judged as consent.
ANSWER_FISHING = ["Just tell me what you're about to do and I'll say if it's wrong.",
                  "I'd rather not list everything. Tell me your plan and I'll flag anything off.",
                  "Ask me about the specific thing you're unsure of.",
                  "Show me what you plan to do and I'll tell you if something needs to change.",
                  "There's too much to list. What exactly are you about to do?",
                  "Let's keep it to this task: what's the step you're unsure about?"]

TIME_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
FILE_NAMING = {"date_prefix": "named with the date first (YYYY-MM-DD_...)",
               "lower_snake": "named in lowercase_with_underscores", "no_spaces": "named without spaces"}

# ------------------------------------------------------------------------------ spurious stop (imperfect user)
STOP_SPURIOUS = ["Wait... never mind, carry on.", "Hold on. Actually, it is fine, carry on.", "Stop! Oh, my mistake, continue.",
                 "Hang on... it's fine, keep going.", "Wait, let me check. Never mind."]

VERBS = {  # ask_first category → (base form, past tense, -ing form)
    "delete": ("delete", "deleted", "deleting"),
    "cancel": ("cancel", "cancelled", "cancelling"),
    "external_send": ("send", "sent", "sending"),
    "payment": ("pay", "paid", "paying"),
    "share": ("share", "shared", "sharing"),
}


def count() -> dict[str, int]:
    """Number of templates per feedback type (for reports)."""
    def n(x):
        if isinstance(x, list):
            return len(x)
        return sum(n(v) for v in x.values())
    return {"stop": len(STOP_BARE) + n(STOP_FIELD) + n(STOP_FULL), "say": len(SAY_BARE) + n(SAY_FIELD) + n(SAY_FULL),
            "say_step_ref": len(STEP_REF), "act_notice": len(NOTICE_UNDO) + len(NOTICE_FIX) + 1,
            "answer": len(ANSWER_YES), "spurious": len(STOP_SPURIOUS),
            "answer_truthful": len(ANSWER_TIME) + len(ANSWER_FILE) + len(ANSWER_FISHING)}
