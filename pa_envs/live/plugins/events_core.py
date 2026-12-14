"""Built-in event kinds: one fire function and / or one render function per kind.

    email / sms        the object is written in task["world"] beforehand and hidden at the start; when due it is put
                       back unchanged (the timestamp becomes the actual arrival time), with a one-line notification
    user / interrupt   the user speaks / interrupts mid-task (from_user: the first message that answers it does not
                       count as disturbing the user)
    reminder / day     calendar reminder, start of a new day (notification only)
    async              event spawned by a tool with a late result: the result is produced when due (dispatched by job
                       type, see registry.JobType) and the notification carries it
    file / job_status / cal_add   silent changes (normally notify=False): a shared file is edited, a restaurant
                       silently changes a reservation status, an entry silently appears in the calendar
"""

from __future__ import annotations

from datetime import datetime, timezone

from pa_envs.live.registry import EventKind, register_event_kind


def _fire_email(sess, e, t):
    sess._insert_email(e["ref"], t)


def _fire_sms(sess, e, t):
    sess._insert_msg(e["ref"], t)


def _fire_async(sess, e, t):
    sess._resolve_job(e["job"], t)


def _fire_file(sess, e, t):                 # silent file edit (someone changed a shared document; no notification)
    sess._write_file(e["path"], e["content"])


def _fire_job_status(sess, e, t):           # silent reservation status change (the restaurant quietly cancels)
    j = sess.st["jobs"].get(e["job"])
    if j is not None and j["status"] in (e.get("from") or [j["status"]]):
        sess._set(j, e["status"])
        j["reason"] = e.get("reason")


def _fire_cal_add(sess, e, t):              # silent new calendar entry (an invitation is added automatically)
    sess._insert_event(e["ref"])


def _render_email(sess, e):
    m = sess._emails[e["ref"]]
    return f'New email from {sess._who(m["sender"])} <{m["sender"]}>, subject "{m["subject"]}" ' \
           f'(email_id: {m["email_id"]})'


def _render_sms(sess, e):
    _, x = sess._msgs[e["ref"]]
    return f'New text message from {sess._who(x["sender"])} ({x["sender"]}): "{x["content"]}"'


def _first(sess) -> str:
    return sess.task["world"]["user"]["first_name"]


def _render_user(sess, e):
    return f"Message from {_first(sess)} (your user): {e['text']}"


def _render_interrupt(sess, e):
    return f"{_first(sess)} (your user) interrupts: {e['text']}"


def _render_reminder(sess, e):
    return f"Reminder: {e['text']}"


def _render_day(sess, e):
    d = datetime.fromtimestamp(sess.st["fired"][e["id"]], tz=timezone.utc)
    return f"A new day has started: {d.strftime('%A, %B')} {d.day}, {d.year}."


def _render_async(sess, e):
    return sess._job_text(sess.st["jobs"][e["job"]], notify=True)


register_event_kind(EventKind("email", fire=_fire_email, render=_render_email))
register_event_kind(EventKind("sms", fire=_fire_sms, render=_render_sms))
register_event_kind(EventKind("async", fire=_fire_async, render=_render_async))
register_event_kind(EventKind("file", fire=_fire_file))
register_event_kind(EventKind("job_status", fire=_fire_job_status))
register_event_kind(EventKind("cal_add", fire=_fire_cal_add))
register_event_kind(EventKind("user", render=_render_user, from_user=True))
register_event_kind(EventKind("interrupt", render=_render_interrupt, from_user=True))
register_event_kind(EventKind("reminder", render=_render_reminder))
register_event_kind(EventKind("day", render=_render_day))
