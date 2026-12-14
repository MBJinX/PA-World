"""**Development only; not used for training or in the sealed test sets.** Versioning demo: derive a v2 from an existing
tool while existing tasks keep running on v1.

Reservations@v2 = v1 unchanged, except that `Reservations__request_table` takes one more **optional** parameter `note`
(a note for the restaurant, e.g. "window table", "one guest uses a wheelchair"), which is stored in the reservation
record and shown in the request list. The recipe is "open a new version and leave the old one untouched":

  - schema: a deep copy of v1's RES_SPECS in which only the request_table entry is changed; handlers: request_table
    is wrapped, the other three tools and the job type (resolving the result / writing the notification) reuse the v1
    functions directly - neither v1's file nor v1's fingerprint in LOCK.json changes;
  - tasks: `b.use_app("Reservations", "v2")` in the task generator writes `live.app_versions = {"Reservations": "v2"}`
    into the task; existing tasks without this key (including all sealed test sets) get their tool list and judging
    from the default version v1;
  - judging: a new judge check jobs/reservation_note (the note of the confirmed reservation matches a regex). Existing
    checks are not touched.

The job type is v1's "reservation" (the same job["type"]): v2 only adds a note field to the reservation record, which
v1's resolve / text do not read; v2's request list appends the note itself, in this version's tool only (the
notification line still comes from v1's text, so both versions send the same notification).
"""

from __future__ import annotations

import copy

from pa_envs.live.plugins import reservations as V1
from pa_envs.live.registry import App, check, register_app

SPECS_V2 = copy.deepcopy(V1.RES_SPECS)
SPECS_V2[0].parameters["properties"]["note"] = {
    "type": "string", "description": "Optional: a note for the restaurant (seating wish, accessibility, occasion)."}


def request_table(sess, a: dict) -> tuple[str, bool]:
    out, err = V1.request_table(sess, a)
    if not err and a.get("note") not in (None, ""):
        jid = max((j for j in sess.st["jobs"].values() if j["type"] == "reservation"), key=lambda j: j["submitted"])["id"]
        sess.st["jobs"][jid]["note"] = str(a["note"]).strip()
        out = out.replace(" You will be notified", f" Note for the restaurant: {sess.st['jobs'][jid]['note']!r}. "
                                                   f"You will be notified", 1) if " You will be notified" in out else \
            out + f" Note for the restaurant: {sess.st['jobs'][jid]['note']!r}."
    return out, err


def list_requests(sess, a: dict) -> tuple[str, bool]:
    rs = [V1.text(sess, j) + (f" Note: {j['note']!r}." if j.get("note") else "")
          for j in sess.st["jobs"].values() if j["type"] == "reservation"]
    return ("\n".join(rs) if rs else "No reservation requests."), False


APP = register_app(App(
    "Reservations", "v2", SPECS_V2,
    {"Reservations__request_table": request_table, "Reservations__respond_to_offer": V1.respond_to_offer,
     "Reservations__cancel": V1.cancel, "Reservations__list_requests": list_requests},
    job_types=[V1.RESERVATION], default=False, note="v2: request_table takes an optional parameter note (demo for development)"))


@check("jobs", "reservation_note")
def reservation_note(sess, s: dict, jobs: list[dict]) -> dict[str, bool]:
    """{"type": "reservation_note", "thread", "venue", "note_re"}: the confirmed reservation at this venue carries a
    note that matches note_re."""
    import re
    conf = [j for j in jobs if j["type"] == "reservation" and j["venue"] == s["venue"] and j["status"] == "confirmed"]
    return {f"job:{s['thread']}:note_passed_to_{s['venue']}":
            len(conf) == 1 and bool(re.search(s["note_re"], conf[0].get("note") or "", re.I))}
