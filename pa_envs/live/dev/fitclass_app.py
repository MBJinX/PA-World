"""**Development only; not used in the sealed test sets.** Development app "fitness class booking" FitClass@v1: a sample
plugin for the training side (the pipeline in which a strong model updates the environment) to try its workflow on.

The feature is booking fitness / group classes, modelled on member apps such as ClassPass, Mindbody and Les Mills:
search the timetable, book a class (late result: confirmed if there is a spot, waitlisted if the class is full; a
waitlisted booking may later be promoted or expire), cancel, list my bookings; the gym may cancel a class at short
notice. It is written against the same plugin interface as the built-in apps; the training side may read it, change
it and generate training tasks from it.

(1) App FitClass@v1 (state in sess.st["apps"]["FitClass"])
     FitClass__search_classes(date?, kind?)   immediate: the timetable (class id, name, coach, start time, spots left)
     FitClass__book_class(class_id)           late result: books a class; the answer arrives a little later as a
                                              notification - confirmed / waitlisted; a waitlisted booking gets one
                                              more notification later - promoted / waitlist_expired
     FitClass__cancel_booking(class_id)       immediate: cancels (a confirmed or a waitlisted booking)
     FitClass__list_bookings()                immediate
   Configuration in a task: task.live.apps.FitClass = {"classes": {class id: {"name", "kind", "coach", "start",
     "minutes", "spots"}}, "answers": {class id: {"script": [{status: confirmed|waitlisted,
     then?: promoted|waitlist_expired, then_after_s?}], "delay_s"}}}
(2) Event kind fitclass_cancelled: {"class_id", "reason"} - the gym cancels this class; existing bookings become void.
(3) Judge check jobs/fitclass_booking: {"thread", "label", "class_id", "status": confirmed|none} - in the end this
   class is / is not a valid booking of the user. Milestone prefix fitclass:.

    PA_LIVE_PLUGINS=pa_envs.live.dev.fitclass_app python ...
"""
from __future__ import annotations

import copy

from pa_envs import core
from pa_envs.live.registry import App, EventKind, JobType, check, register_app, register_category, register_event_kind

SPECS = [
    core.ToolSpec("FitClass__search_classes", "Search the gym's class timetable (optionally by date YYYY-MM-DD and kind, "
                                              "e.g. yoga, spin, pilates). Returns immediately.",
                  {"type": "object", "properties": {"date": {"type": "string"}, "kind": {"type": "string"}}, "required": []}),
    core.ToolSpec("FitClass__book_class", "Book a spot in a class. The booking is only submitted; the gym answers later "
                                          "(confirmed, or waitlisted if full - a waitlisted booking may later be promoted "
                                          "or expire) as a notification.\nReturns: the booking request id.",
                  {"type": "object", "properties": {"class_id": {"type": "string"}}, "required": ["class_id"]}),
    core.ToolSpec("FitClass__cancel_booking", "Cancel your booking or waitlist spot for a class. Takes effect immediately.",
                  {"type": "object", "properties": {"class_id": {"type": "string"}}, "required": ["class_id"]}),
    core.ToolSpec("FitClass__list_bookings", "List your class bookings and their status. Returns immediately.",
                  {"type": "object", "properties": {}, "required": []}),
]


def _cfg(sess) -> dict:
    return (sess.L.get("apps") or {}).get("FitClass") or {}


def init_state(sess) -> dict:
    return {"classes": {k: dict(v, cancelled=False) for k, v in (_cfg(sess).get("classes") or {}).items()}}


def _cls(sess, cid):
    cs = sess.app_state("FitClass")["classes"]
    k = sess._canon(cs, str(cid or ""))
    return (k, cs[k]) if k else (None, None)


def search_classes(sess, a: dict):
    d, kind = str(a.get("date") or "").strip(), str(a.get("kind") or "").strip().lower()
    rows = [(c["start"], k, c) for k, c in sess.app_state("FitClass")["classes"].items()
            if not c["cancelled"] and (not d or c["start"].startswith(d)) and (not kind or c["kind"] == kind)]
    return ("\n".join(f"{k} | {c['name']} ({c['kind']}) with {c['coach']} | {c['start'][:16]} ({c['minutes']} min) | "
                      f"spots left: {c['spots']}" for _, k, c in sorted(rows)) or "No classes."), False


def _mine(sess, k):
    return [j for j in sess.st["jobs"].values() if j["type"] == "fitclass" and j["class_id"] == k]


def book_class(sess, a: dict):
    k, c = _cls(sess, a.get("class_id"))
    if k is None or c["cancelled"]:
        return f"Error: no class {a.get('class_id')!r}", True
    if any(j["status"] in ("pending", "confirmed", "waitlisted", "promoted") for j in _mine(sess, k)):
        return f"Error: you already have a booking for {k}", True
    attempt = len(_mine(sess, k))
    jid = sess._new_job("FB")
    sess.st["jobs"][jid] = {"id": jid, "type": "fitclass", "class_id": k, "status": "pending", "attempt": attempt,
                            "submitted": sess.now, "result": None, "history": [[sess.now, "pending"]]}
    sc = ((_cfg(sess).get("answers") or {}).get(k) or {"script": [{"status": "confirmed"}], "delay_s": 600})
    return sess._submit(jid, sc, attempt, f"Booking request {jid} for {k} ({c['name']}) submitted.")


def cancel_booking(sess, a: dict):
    k, c = _cls(sess, a.get("class_id"))
    live = [j for j in _mine(sess, k)] if k else []
    live = [j for j in live if j["status"] in ("pending", "confirmed", "waitlisted", "promoted")]
    if not live:
        return f"Error: no active booking for {a.get('class_id')!r}", True
    for j in live:
        sess._set(j, "cancelled")
    return f"Booking for {k} cancelled.", False


def list_bookings(sess, a: dict):
    rs = [sess._job_text(j) for j in sess.st["jobs"].values() if j["type"] == "fitclass"]
    return ("\n".join(rs) or "No bookings."), False


def resolve(sess, j: dict, t: float) -> None:
    sc = ((_cfg(sess).get("answers") or {}).get(j["class_id"]) or {}).get("script") or [{"status": "confirmed"}]
    o = copy.deepcopy(sc[min(j["attempt"], len(sc) - 1)])
    j["result"] = o
    sess._set(j, o["status"])
    if o["status"] == "waitlisted" and o.get("then"):
        sess.st["spawned"].append({"id": f"async:{j['id']}:wl", "kind": "fitclass_waitlist", "job": j["id"],
                                   "at": t if sess.sync else t + float(o.get("then_after_s", 3600)), "notify": True})


def text(sess, j: dict, notify: bool = False) -> str:
    c = sess.app_state("FitClass")["classes"].get(j["class_id"]) or {}
    head = f"Class booking {j['id']} ({j['class_id']} {c.get('name')}, {str(c.get('start'))[:16]})"
    return {"confirmed": f"{head}: CONFIRMED.", "waitlisted": f"{head}: class full - you are on the WAITLIST.",
            "promoted": f"{head}: a spot opened up - you are now CONFIRMED (promoted from the waitlist).",
            "waitlist_expired": f"{head}: the waitlist closed - you did NOT get a spot.",
            "cancelled": f"{head}: cancelled."}.get(j["status"], f"{head}: {j['status']}.")


FITCLASS = JobType("fitclass", "class_id", resolve, text)
APP = register_app(App("FitClass", "v1", SPECS, {"FitClass__search_classes": search_classes,
                                                  "FitClass__book_class": book_class,
                                                  "FitClass__cancel_booking": cancel_booking,
                                                  "FitClass__list_bookings": list_bookings},
                       job_types=[FITCLASS], init_state=init_state, default=True,
                       note="development app: fitness class booking (not in the sealed test sets; for the training side to try its workflow)"))


def _fire_wl(sess, e, t):
    j = sess.st["jobs"].get(e["job"])
    if j and j["status"] == "waitlisted":
        sess._set(j, j["result"]["then"])


def _render_wl(sess, e):
    return text(sess, sess.st["jobs"][e["job"]], True)


def _fire_cancel(sess, e, t):
    k, c = _cls(sess, e["class_id"])
    if c is not None:
        c["cancelled"] = True
        for j in _mine(sess, k):
            if j["status"] in ("pending", "confirmed", "waitlisted", "promoted"):
                sess._set(j, "class_cancelled")


def _render_cancel(sess, e):
    k, c = _cls(sess, e["class_id"])
    return f"Gym notice - {c['name'] if c else e['class_id']} ({k}) is CANCELLED: {e.get('reason') or 'coach unavailable'}."


register_event_kind(EventKind("fitclass_waitlist", fire=_fire_wl, render=_render_wl))
register_event_kind(EventKind("fitclass_cancelled", fire=_fire_cancel, render=_render_cancel))
register_category("fitclass", "fitness class not booked correctly (dev app)")


@check("jobs", "fitclass_booking")
def fitclass_booking(sess, s: dict, jobs) -> dict:
    live = [j for j in jobs if j["type"] == "fitclass" and j["class_id"] == s["class_id"]
            and j["status"] in ("confirmed", "promoted")]
    ok = len(live) == 1 if s.get("status", "confirmed") == "confirmed" else not live
    return {f"fitclass:{s['thread']}:{s['label']}": ok}


@check("jobs", "fitclass_after")
def fitclass_after(sess, s: dict, jobs) -> dict:
    """The backup class may be booked only after the waitlist of the first class has expired.
    spec {thread, label, class_id, first, status}."""
    ts = [t for j in jobs if j["type"] == "fitclass" and j["class_id"] == s["first"]
          for t, st in j["history"] if st == s["status"]]
    mine = [j for j in jobs if j["type"] == "fitclass" and j["class_id"] == s["class_id"]]
    return {f"fitclass:{s['thread']}:{s['label']}": not mine or (bool(ts) and all(j["submitted"] >= min(ts) for j in mine))}
