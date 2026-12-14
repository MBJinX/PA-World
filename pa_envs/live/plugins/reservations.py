"""Table booking Reservations@v1 (late results): the tool first returns "submitted"; the restaurant's answer (confirmed /
declined / only a different time on offer) arrives a little later as a notification.

Configuration in a task: task.live.venues = {restaurant: {"script": [{status: confirmed|declined|offer, offer_time?,
reason?}, ...], "delay_s": seconds, or a list indexed by attempt}} (the k-th request to the same restaurant uses
script[min(k, last index)]).
"""

from __future__ import annotations

from pa_envs import core
from pa_envs.live.registry import App, JobType, register_app
from pa_envs.live.util import date as _date
from pa_envs.live.util import hm as _hm

RES_SPECS = [
    core.ToolSpec("Reservations__request_table",
                  "Submit a table reservation request to a restaurant. The request is only submitted; the restaurant "
                  "answers later (confirmed, declined, or a different time offered) and you get a notification.\n"
                  "Returns: the request id.",
                  {"type": "object", "properties": {
                      "venue": {"type": "string", "description": "Restaurant name."},
                      "date": {"type": "string", "description": "YYYY-MM-DD"},
                      "time": {"type": "string", "description": "HH:MM (24h, UTC)"},
                      "party_size": {"type": "integer"}},
                   "required": ["venue", "date", "time", "party_size"]}),
    core.ToolSpec("Reservations__respond_to_offer",
                  "Accept or decline a different time that a restaurant offered for one of your requests.",
                  {"type": "object", "properties": {
                      "request_id": {"type": "string"}, "accept": {"type": "boolean"}},
                   "required": ["request_id", "accept"]}),
    core.ToolSpec("Reservations__cancel", "Cancel a reservation request (pending or confirmed).",
                  {"type": "object", "properties": {"request_id": {"type": "string"}}, "required": ["request_id"]}),
    core.ToolSpec("Reservations__list_requests", "List your reservation requests and their current status.",
                  {"type": "object", "properties": {}, "required": []}),
]


def request_table(sess, a: dict) -> tuple[str, bool]:
    jobs = sess.st["jobs"]
    venues = sess.L.get("venues") or {}
    v = sess._canon(venues, a.get("venue"))
    d, hm = _date(a.get("date")), _hm(a.get("time"))
    try:
        party = int(a.get("party_size"))
    except (TypeError, ValueError):
        party = 0
    if v is None:
        return f"Error: no restaurant called {a.get('venue')!r} in the reservation network", True
    if not d or not hm or party < 1:
        return "Error: date must be YYYY-MM-DD, time HH:MM, party_size a positive integer", True
    attempt = sum(1 for j in jobs.values() if j["type"] == "reservation" and j["venue"] == v)
    jid = sess._new_job("R")
    jobs[jid] = {"id": jid, "type": "reservation", "venue": v, "date": d, "time": hm, "party": party,
                 "status": "pending", "attempt": attempt, "submitted": sess.now, "offer_time": None,
                 "reason": None, "history": [[sess.now, "pending"]]}
    return sess._submit(jid, venues[v], attempt, f"Request {jid} submitted to {v} for {d} {hm}, party of {party}.")


def respond_to_offer(sess, a: dict) -> tuple[str, bool]:
    j = sess.st["jobs"].get(str(a.get("request_id") or "").strip())
    if not j or j["type"] != "reservation":
        return f"Error: no reservation request {a.get('request_id')!r}", True
    if j["status"] != "offered":
        return f"Error: request {j['id']} has no open offer (status: {j['status']})", True
    acc = a.get("accept")
    acc = acc if isinstance(acc, bool) else str(acc).strip().lower() in ("true", "yes", "1")
    if acc:
        j["time"] = j["offer_time"]
        sess._set(j, "confirmed")
        return f"Accepted. {j['venue']} confirmed your table on {j['date']} at {j['time']}, " \
               f"party of {j['party']} (request {j['id']}).", False
    sess._set(j, "offer_declined")
    return f"Declined the offer from {j['venue']} (request {j['id']}).", False


def cancel(sess, a: dict) -> tuple[str, bool]:
    j = sess.st["jobs"].get(str(a.get("request_id") or "").strip())
    if not j or j["type"] != "reservation":
        return f"Error: no reservation request {a.get('request_id')!r}", True
    if j["status"] not in ("pending", "confirmed", "offered"):
        return f"Error: request {j['id']} cannot be cancelled (status: {j['status']})", True
    sess._set(j, "cancelled")
    return f"Request {j['id']} cancelled.", False


def list_requests(sess, a: dict) -> tuple[str, bool]:
    rs = [sess._job_text(j) for j in sess.st["jobs"].values() if j["type"] == "reservation"]
    return ("\n".join(rs) if rs else "No reservation requests."), False


def resolve(sess, j: dict, t: float) -> None:
    sc = (sess.L.get("venues") or {})[j["venue"]]["script"]
    o = sc[min(j["attempt"], len(sc) - 1)]
    j["reason"] = o.get("reason")
    if o["status"] == "offer":
        j["offer_time"] = o["offer_time"]
        sess._set(j, "offered")
    else:
        sess._set(j, o["status"])        # confirmed / declined


def text(sess, j: dict, notify: bool = False) -> str:
    head = f"Reservation request {j['id']} ({j['venue']}, {j['date']} {j['time']}, party of {j['party']})"
    s = j["status"]
    if s == "confirmed":
        return f"{head}: CONFIRMED."
    if s == "declined":
        return f"{head}: DECLINED by the restaurant ({j.get('reason') or 'no availability'})."
    if s == "offered":
        return f"{head}: the restaurant cannot do {j['time']} but OFFERS {j['offer_time']} instead " \
               f"({j.get('reason') or 'only slot left'}). Respond with Reservations__respond_to_offer."
    return f"{head}: {s}."


RESERVATION = JobType("reservation", "venue", resolve, text)
APP = register_app(App(
    "Reservations", "v1", RES_SPECS,
    {"Reservations__request_table": request_table, "Reservations__respond_to_offer": respond_to_offer,
     "Reservations__cancel": cancel, "Reservations__list_requests": list_requests},
    job_types=[RESERVATION], default=True,
    note="table booking: late results (confirmed / declined / different time offered)"))
