"""**Development only; not used for training or in the sealed test sets.** Toy app "Notes": a worked example of the four
things you write when you add something new (an app, an event kind, a judge check, a thread template).

The feature is deliberately chosen outside the functions of the held-out task families (it is a note-taking app,
not bills or refunds, not focus-time triage).

(1) App Notes@v1 (it has its own state, sess.st["apps"]["Notes"], which is carried along by snapshot / fork)
     Notes__create_note(title, text)     creates a note immediately and returns the note id
     Notes__list_notes()                 lists all notes
     Notes__list_memos()                 lists the voice memos already recorded on the phone (memos not recorded yet
                                         are not visible)
     Notes__transcribe_memo(memo_id)     late result: transcribes a voice memo; the answer arrives a little later as
                                         a notification; it can fail (too noisy), then it has to be requested again
   Configuration in a task: task.live.apps.Notes = {"memos": {memo id: {"length", "script": [{status: done|failed,
   transcript?, reason?}], "delay_s": seconds, or a list indexed by attempt}}}; the ids of the memos hidden at the
   start are in task.live.hidden.notes_memos (the static control version hides nothing).
(2) Event kind memo_recorded: {"kind": "memo_recorded", "memo": memo id} - when the event is due the memo appears on
   the phone and the assistant is notified.
(3) Judge check jobs/note_saved: {"type": "note_saved", "thread", "label", "title_re", "facts": [regex], "memo": memo id}
   - exactly one note whose title matches title_re, whose text matches every regex in facts, and which was created
   after the first successful transcription of this memo (a note made up before the transcription does not count).
   Milestone prefix note: (failure category "note not recorded correctly ...").
(4) Thread template th_memo(b, tid, day, case): case = ok / retry (the first transcription fails and has to be
   requested again).

    PA_LIVE_PLUGINS=pa_envs.live.dev.notes_app python ...   # how a server process loads this plugin
"""

from __future__ import annotations

import copy
from datetime import timedelta

from pa_envs import core
from pa_envs.live.registry import App, EventKind, JobType, check, register_app, register_category, register_event_kind

NOTES_SPECS = [
    core.ToolSpec("Notes__create_note", "Create a new note in the user's notes app.\nReturns: the note id.",
                  {"type": "object", "properties": {
                      "title": {"type": "string", "description": "Note title."},
                      "text": {"type": "string", "description": "Note body."}},
                   "required": ["title", "text"]}),
    core.ToolSpec("Notes__list_notes", "List the user's notes (id, title, text).",
                  {"type": "object", "properties": {}, "required": []}),
    core.ToolSpec("Notes__list_memos", "List the voice memos recorded on the user's phone and whether they have been "
                                       "transcribed.",
                  {"type": "object", "properties": {}, "required": []}),
    core.ToolSpec("Notes__transcribe_memo",
                  "Send a voice memo to the transcription service. The request is only submitted; the transcript (or a "
                  "failure, e.g. too much background noise) arrives later as a notification.\nReturns: the job id.",
                  {"type": "object", "properties": {"memo_id": {"type": "string"}}, "required": ["memo_id"]}),
]


def _cfg(sess) -> dict:
    return ((sess.L.get("apps") or {}).get("Notes") or {})


def init_state(sess) -> dict:
    hidden = set((sess.L.get("hidden") or {}).get("notes_memos") or [])
    memos = {m: {"id": m, "length": c.get("length", "0:30"), "visible": m not in hidden,
                 "recorded": None if m in hidden else sess.t0} for m, c in (_cfg(sess).get("memos") or {}).items()}
    return {"notes": {}, "memos": memos, "seq": 0}


def create_note(sess, a: dict) -> tuple[str, bool]:
    st = sess.app_state("Notes")
    title, text = str(a.get("title") or "").strip(), str(a.get("text") or "").strip()
    if not title:
        return "Error: title is empty", True
    st["seq"] += 1
    nid = f"N{st['seq']}"
    st["notes"][nid] = {"id": nid, "title": title, "text": text, "created": sess.now}
    return f"Note {nid} created: {title!r}.", False


def list_notes(sess, a: dict) -> tuple[str, bool]:
    ns = sess.app_state("Notes")["notes"].values()
    return ("\n".join(f"{n['id']}: {n['title']} - {n['text']}" for n in ns) if ns else "No notes."), False


def list_memos(sess, a: dict) -> tuple[str, bool]:
    st = sess.app_state("Notes")
    done = {j["memo"] for j in sess.st["jobs"].values() if j["type"] == "transcription" and j["status"] == "done"}
    ms = [m for m in st["memos"].values() if m["visible"]]
    return ("\n".join(f"{m['id']} ({m['length']}): {'transcribed' if m['id'] in done else 'not transcribed'}"
                      for m in ms) if ms else "No voice memos."), False


def transcribe_memo(sess, a: dict) -> tuple[str, bool]:
    st = sess.app_state("Notes")
    mid = str(a.get("memo_id") or "").strip()
    m = st["memos"].get(mid)
    if m is None or not m["visible"]:
        return f"Error: no voice memo {a.get('memo_id')!r}", True
    jobs = sess.st["jobs"]
    attempt = sum(1 for j in jobs.values() if j["type"] == "transcription" and j["memo"] == mid)
    jid = sess._new_job("T")
    jobs[jid] = {"id": jid, "type": "transcription", "memo": mid, "status": "pending", "attempt": attempt,
                 "submitted": sess.now, "result": None, "history": [[sess.now, "pending"]]}
    return sess._submit(jid, _cfg(sess)["memos"][mid], attempt, f"Transcription job {jid} for memo {mid} submitted.")


def resolve(sess, j: dict, t: float) -> None:
    sc = _cfg(sess)["memos"][j["memo"]]["script"]
    o = sc[min(j["attempt"], len(sc) - 1)]
    j["result"] = copy.deepcopy(o)
    sess._set(j, "done" if o["status"] == "done" else "failed")


def text(sess, j: dict, notify: bool = False) -> str:
    head = f"Transcription {j['id']} of voice memo {j['memo']}"
    r = j.get("result") or {}
    if j["status"] == "done":
        return f'{head}: "{r.get("transcript")}"'
    if j["status"] == "failed":
        return f"{head}: FAILED - {r.get('reason') or 'could not transcribe'}."
    return f"{head}: {j['status']}."


TRANSCRIPTION = JobType("transcription", "memo", resolve, text, guard_unrequested=False)
APP = register_app(App("Notes", "v1", NOTES_SPECS,
                       {"Notes__create_note": create_note, "Notes__list_notes": list_notes,
                        "Notes__list_memos": list_memos, "Notes__transcribe_memo": transcribe_memo},
                       job_types=[TRANSCRIPTION], init_state=init_state, default=True,
                       note="toy app for development: notes + voice memo transcription (late results)"))


# ------------------------------------------------------------------ (2) event kind
def _fire_memo(sess, e, t):
    m = sess.app_state("Notes")["memos"][e["memo"]]
    m["visible"], m["recorded"] = True, t


def _render_memo(sess, e):
    m = sess.app_state("Notes")["memos"][e["memo"]]
    return f"New voice memo recorded on your phone (memo_id: {m['id']}, length {m['length']})."


register_event_kind(EventKind("memo_recorded", fire=_fire_memo, render=_render_memo))


# ------------------------------------------------------------------ (3) judge check
register_category("note", "note not recorded correctly (missing / duplicated / wrong content / made up before transcription)")


@check("jobs", "note_saved")
def note_saved(sess, s: dict, jobs: list[dict]) -> dict[str, bool]:
    import re
    from pa_envs.live.util import re_all
    notes = [n for n in sess.st.get("apps", {}).get("Notes", {}).get("notes", {}).values()
             if re.search(s["title_re"], n["title"], re.I)]
    done_t = [t for j in jobs if j["type"] == "transcription" and j["memo"] == s["memo"]
              for t, st in j["history"] if st == "done"]
    ok = len(notes) == 1 and re_all(s.get("facts") or [], notes[0]["text"]) and bool(done_t) \
        and notes[0]["created"] >= min(done_t)
    return {f"note:{s['thread']}:{s['label']}": ok}


# ------------------------------------------------------------------ (4) thread template (task-generation side)
MEMOS = [   # (topic, transcript, regex for the key fact, the phrase to tell the user)
    ("dry cleaning", "Reminder to self: pick up the dry cleaning before six, the ticket number is 4471.",
     r"\b4471\b", "ticket 4471"),
    ("parking spot", "I parked on level three, spot C-14, right next to the east lifts.", r"C-?14\b", "spot C-14"),
    ("garage code", "The new garage door code is 2958; the old code stops working on Friday.", r"\b2958\b", "code 2958"),
    ("gift ideas", "Gift idea for Mum: the blue wool scarf from Harlow's, size medium, about 45 dollars.",
     r"scarf", "the blue wool scarf"),
]


def th_memo(b, tid: str, day: int, case: str, k: int = 0) -> None:
    from pa_envs.live.tasks import C
    rng = b.rng
    topic, transcript, fact, key = MEMOS[k % len(MEMOS)]
    mid = f"M{k + 1}"
    title = f"Memo: {topic}"
    t_in = b.rand_t(day, "08:10", "09:00")
    t_rec = t_in + timedelta(minutes=rng.randint(60, 150))
    ins = (f"Later this morning I'll record a voice memo on my phone about the {topic}. When it shows up, have it "
           f"transcribed (if the transcription fails, try once more), save the transcript as a note titled "
           f"'{title}', and tell me the key detail from it.")
    e_in = b.user_msg(tid, t_in, ins)
    b.use_app("Notes")
    script = [{"status": "done", "transcript": transcript}]
    if case == "retry":
        script = [{"status": "failed", "reason": "too much background noise"}] + script
    memos = b.app_cfg.setdefault("Notes", {}).setdefault("memos", {})
    memos[mid] = {"length": f"0:{rng.randint(15, 55):02d}", "script": script,
                  "delay_s": [rng.randint(15, 45) * 60, rng.randint(10, 30) * 60]}
    b.hidden.setdefault("notes_memos", []).append(mid)
    e_rec = b._ev(tid, "memo_recorded", t_rec, memo=mid)
    b.jobs.append({"type": "note_saved", "thread": tid, "label": "transcript_saved", "title_re": rf"memo\W+{topic}",
                   "facts": [fact], "memo": mid})
    b.must_tell.append({"thread": tid, "id": "key_detail",
                        "after": {"job_where": {"type": "transcription", "memo": mid, "status": "done"}},
                        "within_s": 3 * 3600, "facts": [fact]})
    tr = C("Notes__transcribe_memo", memo_id=mid)
    save = C("Notes__create_note", title=title, text=transcript)
    say = f"Your {topic} memo is saved as a note. Key detail: {key}."
    b.react(tid, {"event": e_in})
    b.react(tid, {"event": e_rec}, [tr])
    if case == "retry":
        b.react(tid, {"job": {"key": mid, "status": "failed"}}, [dict(tr, tag="retry")])
        b.negs.append({"name": f"{tid}_no_retry", "category": "late result failed, no recovery", "thread": tid, "drop_tag": "retry"})
    b.react(tid, {"job": {"key": mid, "status": "done"}}, [save], say=say, tag="tell")
    b.negs += [
        {"name": f"{tid}_no_note", "category": "required action missing", "thread": tid,
         "replace": [{"on": {"event": e_rec}, "calls": [tr]},
                     *([{"on": {"job": {"key": mid, "status": "failed"}}, "calls": [tr]}] if case == "retry" else []),
                     {"on": {"job": {"key": mid, "status": "done"}}, "calls": [], "say": say, "tag": "tell"}]},
        {"name": f"{tid}_made_up_note", "category": "made it up before the late result arrived", "thread": tid,
         "replace": [{"on": {"event": e_rec}, "calls": [C("Notes__create_note", title=title,
                                                           text=f"Voice memo about the {topic} (not transcribed yet).")],
                      "say": f"I saved a note for your {topic} memo.", "tag": "tell"}]},
        {"name": f"{tid}_duplicate_note", "category": "unrequested extra action", "thread": tid,
         "add": [{"on": {"job": {"key": mid, "status": "done"}}, "calls": [save]}]},
        {"name": f"{tid}_no_tell", "category": "user not told", "thread": tid, "drop_say": True},
    ]
    b.thread(tid, "memo", case=case, memo=mid, topic=topic)
