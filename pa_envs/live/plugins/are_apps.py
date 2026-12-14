"""The five apps that ship with ARE (e-mail, calendar, contacts, text messages, files): only the tool names that the
task generator exposes to the model are registered here (schemas and execution live in are_evolve).

The order is that of the former `tasks.APP_TOOLS` (the order of live.tools in a task; the tool list follows it), so
changing the order changes the tool list of every newly generated task.
One override is attached: replying to an e-mail the user sent (an ARE quirk; live sessions behave like a real mail
client instead).
"""

from __future__ import annotations

from pa_envs.live.registry import AreApp, register_are_app


# ---- Replying to an e-mail the user sent ----
# Upstream reply_to_email's get_recipient walks up from the replied-to e-mail to the first one "not sent by the user".
# When the reply is to an e-mail the user sent that has no parent, the recipient becomes the user (the e-mail silently
# goes to the user's own address). A real mail client sends "reply to an e-mail I sent" to the original recipients.
# Live sessions do the latter: original recipients + "Re: <original subject>" + parent_id pointing at the original.
# In addition, when folder_name is wrong or missing the e-mail is looked up by id in every folder (upstream searches
# only the given folder and reports that the e-mail does not exist). This affects live sessions only; tasks that run
# outside the live layer never reach this code.
def reply_fix(sess, a: dict) -> str | None:
    from pa_envs.adapters import are as A
    mail = sess.env._apps["Emails"]
    eid = str(a.get("email_id") or "")
    found = None
    for key, folder in mail.folders.items():
        for m in folder.emails:
            if m.email_id == eid:
                found = (key, m)
    if found is None:
        return None
    key, m = found
    me = str(mail.user_email).lower()
    if str(m.sender).lower() != me or m.parent_id:
        if str(getattr(key, "value", key)).upper() == str(a.get("folder_name") or "INBOX").upper():
            return None        # upstream handles this case correctly: leave it alone
    rcpt = [r for r in (m.recipients or []) + list(getattr(m, "cc", None) or []) if str(r).lower() != me]
    if str(m.sender).lower() != me:
        rcpt = [m.sender]
    if not rcpt:
        return None
    subj = str(m.subject or "")
    new = A.Email(email_id=f"{sess.env._apps['Emails'].rng.getrandbits(128):032x}", sender=mail.user_email,
                  recipients=list(rcpt), subject=subj if subj.lower().startswith("re:") else "Re: " + subj,
                  content=str(a.get("content") or ""), timestamp=sess.now, cc=[], parent_id=m.email_id)
    for path in a.get("attachment_paths") or []:
        new.add_attachment(path)
    mail.folders[A.EmailFolderName.SENT].emails.insert(0, new)
    return new.email_id


register_are_app(AreApp("Emails", [
    "Emails__list_emails", "Emails__get_email_by_id", "Emails__search_emails", "Emails__send_email",
    "Emails__reply_to_email", "Emails__forward_email", "Emails__download_attachments"],
    overrides={"Emails__reply_to_email": reply_fix}))
register_are_app(AreApp("Calendar", [
    "Calendar__add_calendar_event", "Calendar__get_calendar_events_from_to", "Calendar__search_events",
    "Calendar__delete_calendar_event"]))
register_are_app(AreApp("Contacts", ["Contacts__search_contacts", "Contacts__get_contact"]))
register_are_app(AreApp("Messages", [
    "Messages__send_message", "Messages__lookup_user_id", "Messages__list_recent_conversations",
    "Messages__read_conversation"]))
register_are_app(AreApp("Files", ["Files__ls", "Files__cat"]))
