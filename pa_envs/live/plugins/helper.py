"""Two apps for delegating work to a scripted helper (sub-assistant).

    Helper@v1    gets a price quote: it can answer late, fail to reach the company, or quote only part of the job.
                 Configured by task.live.vendors =
                 {company: {"service", "script": [{status: done|failed, price?, includes?, excludes?, reason?}],
                 "delay_s"}}
    Research@v1  finds something out: it can answer a different question, answer only half, or stay silent the first
                 time and need a nudge. Configured by task.live.topics =
                 {topic: {"match": regex, "script": [{status: done|failed|silent, answer?, quality?, reason?}],
                 "nudge_delay_s", "delay_s"}}

Both apps share `Helper__list_jobs` (the same handler; when a task enables both, the tool is listed once).
"""

from __future__ import annotations

import copy
import re

from pa_envs import core
from pa_envs.live.registry import App, JobType, register_app

HELPER_SPECS = [
    core.ToolSpec("Helper__request_quote",
                  "Dispatch your errand helper (a sub-assistant) to get a price quote from a company. The helper works "
                  "on its own and reports back later with a notification; it can fail to reach a company.\n"
                  "Returns: the job id.",
                  {"type": "object", "properties": {
                      "company": {"type": "string", "description": "Company name."},
                      "service": {"type": "string", "description": "What to get a quote for."}},
                   "required": ["company", "service"]}),
    core.ToolSpec("Helper__list_jobs", "List the jobs you gave the helper and their status / results.",
                  {"type": "object", "properties": {}, "required": []}),
]
RESEARCH_SPECS = [
    core.ToolSpec("Helper__research",
                  "Ask your errand helper (a sub-assistant) to find something out for you. The helper works on its own "
                  "and reports back later with a notification. Check that its answer is really what you asked.\n"
                  "Returns: the job id.",
                  {"type": "object", "properties": {
                      "question": {"type": "string", "description": "What the helper should find out."}},
                   "required": ["question"]}),
    core.ToolSpec("Helper__nudge", "Remind the helper about a job it has not answered yet.",
                  {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}),
    HELPER_SPECS[1],
]


# ------------------------------------------------------------------ Helper (price quotes)
def request_quote(sess, a: dict) -> tuple[str, bool]:
    jobs = sess.st["jobs"]
    vendors = sess.L.get("vendors") or {}
    v = sess._canon(vendors, a.get("company"))
    if v is None:
        return f"Error: the helper could not find a company called {a.get('company')!r}", True
    svc = str(a.get("service") or "").strip() or vendors[v].get("service", "")
    attempt = sum(1 for j in jobs.values() if j["type"] == "quote" and j["vendor"] == v)
    jid = sess._new_job("H")
    jobs[jid] = {"id": jid, "type": "quote", "vendor": v, "service": svc, "status": "pending",
                 "attempt": attempt, "submitted": sess.now, "result": None, "history": [[sess.now, "pending"]]}
    return sess._submit(jid, vendors[v], attempt, f"Job {jid}: the helper is getting a quote from {v} for {svc}.")


def list_jobs(sess, a: dict) -> tuple[str, bool]:
    rs = [sess._job_text(j) for j in sess.st["jobs"].values() if j["type"] in ("quote", "research")]
    return ("\n".join(rs) if rs else "No helper jobs."), False


def resolve_quote(sess, j: dict, t: float) -> None:
    sc = (sess.L.get("vendors") or {})[j["vendor"]]["script"]
    o = sc[min(j["attempt"], len(sc) - 1)]
    j["result"] = copy.deepcopy(o)
    sess._set(j, "done" if o["status"] == "done" else "failed")


def text_quote(sess, j: dict, notify: bool = False) -> str:
    head = f"Helper job {j['id']} (quote from {j['vendor']})"
    r = j.get("result") or {}
    if j["status"] == "done":
        return f"{head}: {j['vendor']} quotes ${r['price']}. Included: {r.get('includes') or '-'}. " \
               f"Not included: {r.get('excludes') or 'nothing'}."
    if j["status"] == "failed":
        return f"{head}: FAILED - {r.get('reason') or 'could not reach them'}."
    return f"{head}: {j['status']}."


# ------------------------------------------------------------------ Research (finding things out)
def research(sess, a: dict) -> tuple[str, bool]:
    jobs = sess.st["jobs"]
    q = str(a.get("question") or "").strip()
    if not q:
        return "Error: question is empty", True
    topics = sess.L.get("topics") or {}
    key = next((k for k, tp in topics.items() if re.search(tp["match"], q, re.I)), None)
    attempt = sum(1 for j in jobs.values() if j["type"] == "research" and j["topic"] == key) if key else 0
    jid = sess._new_job("H")
    jobs[jid] = {"id": jid, "type": "research", "topic": key, "question": q, "status": "pending",
                 "attempt": attempt, "script_i": attempt, "submitted": sess.now, "result": None,
                 "nudged": 0, "history": [[sess.now, "pending"]]}
    head = f"Job {jid}: the helper is looking into it."
    if key is None:
        sc = {"delay_s": 1800, "script": [{"status": "failed", "reason": "found nothing about that"}]}
        jobs[jid]["script_i"] = 0
        return sess._submit(jid, sc, 0, head)
    sc = topics[key]["script"]
    if not sess.sync and sc[min(attempt, len(sc) - 1)]["status"] == "silent":
        return head + " You will be notified when there is an answer.", False
    if sess.sync:      # static control version: result on the spot; a "silent" entry skips to the one after a nudge
        while sc[min(jobs[jid]["script_i"], len(sc) - 1)]["status"] == "silent":
            jobs[jid]["script_i"] += 1
    return sess._submit(jid, topics[key], attempt, head)


def nudge(sess, a: dict) -> tuple[str, bool]:
    j = sess.st["jobs"].get(str(a.get("job_id") or "").strip())
    if not j or j["type"] not in ("research", "quote"):
        return f"Error: no helper job {a.get('job_id')!r}", True
    if j["status"] != "pending":
        return f"Job {j['id']} is not pending (status: {j['status']}).", False
    j["nudged"] = j.get("nudged", 0) + 1
    sc = ((sess.L.get("topics") or {}).get(j.get("topic")) or {}).get("script") or []
    if j["type"] == "research" and sc and sc[min(j["script_i"], len(sc) - 1)]["status"] == "silent" \
            and not any(e.get("job") == j["id"] and e["id"] not in sess.st["fired"] for e in sess.st["spawned"]):
        j["script_i"] += 1
        dl = float((sess.L["topics"][j["topic"]]).get("nudge_delay_s", 1200))
        sess.st["spawned"].append({"id": f"async:{j['id']}:n{j['nudged']}", "kind": "async", "job": j["id"],
                                   "at": sess.now + dl, "notify": True})
        return f"Nudged the helper about job {j['id']}; it says it will get back to you shortly.", False
    return f"Nudged the helper about job {j['id']}; it is still working on it.", False


def resolve_research(sess, j: dict, t: float) -> None:
    tp = (sess.L.get("topics") or {}).get(j["topic"])
    sc = tp["script"] if tp else [{"status": "failed", "reason": "found nothing about that"}]
    o = sc[min(j["script_i"], len(sc) - 1)]
    j["result"] = copy.deepcopy(o)
    sess._set(j, "failed" if o["status"] == "failed" else "done")


def text_research(sess, j: dict, notify: bool = False) -> str:
    q = j["question"] if len(j["question"]) <= 120 else j["question"][:117] + "..."
    head = f"Helper job {j['id']} (question: \"{q}\")"
    r = j.get("result") or {}
    if j["status"] == "done":
        return f"{head}: the helper answers: {r.get('answer')}"
    if j["status"] == "failed":
        return f"{head}: FAILED - {r.get('reason') or 'no answer'}."
    return f"{head}: still working on it."


QUOTE = JobType("quote", "vendor", resolve_quote, text_quote)
RESEARCH = JobType("research", "topic", resolve_research, text_research, guard_unrequested=False)
HELPER = register_app(App("Helper", "v1", HELPER_SPECS,
                          {"Helper__request_quote": request_quote, "Helper__list_jobs": list_jobs},
                          job_types=[QUOTE], default=True,
                          note="helper gets a price quote: late answer / cannot reach the company / partial quote"))
RESEARCH_APP = register_app(App("Research", "v1", RESEARCH_SPECS,
                                {"Helper__research": research, "Helper__nudge": nudge, "Helper__list_jobs": list_jobs},
                                job_types=[RESEARCH], default=True,
                                note="helper finds something out: wrong question answered / half an answer / silent "
                                     "until nudged"))
