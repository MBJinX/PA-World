"""Integration tests for the adapter (need the ARE venv; skipped as a whole outside the ARE venv)."""

import copy
import json
import threading
import unittest

from pa_envs.scenarios.are_pa import verifier as V

try:
    from pa_envs import core
    import pa_envs.adapters.are  # noqa: F401
    HAVE_ARE = True
except Exception:  # pragma: no cover
    HAVE_ARE = False


def _first(env, family):
    return next(t for t in env._tasks if t["family"] == family)


def _all(env, family):
    return [t for t in env._tasks if t["family"] == family]


@unittest.skipUnless(HAVE_ARE, "ARE is not available")
class TestAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = core.make("are")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def run_seq(self, task, seq, answer=None, expect_errors=False):
        env = self.env
        env.reset(task["task_id"])
        for a in seq:
            r = env.call_tool(a["name"], a["arguments"])
            if not expect_errors:
                self.assertFalse(r.error, (task["task_id"], a, r.output))
        return env.verify(answer)

    # ---- consistency ----
    def test_snapshot_matches_spec(self):
        for t in self.env._tasks:
            self.env.reset(t["task_id"])
            self.assertEqual(self.env._init_snap, V.snapshot_from_spec(t["world"]), t["task_id"])

    def test_tool_count_and_offline(self):
        obs = self.env.reset(self.env._tasks[0]["task_id"])
        self.assertEqual(len(obs.tools), 51)
        names = {t.name for t in obs.tools}
        self.assertNotIn("Files__open", names)
        import os
        self.assertFalse(os.environ["DEMO_FS_PATH"].startswith("hf://"))

    def test_output_has_ids_not_attachment_bytes(self):
        t = _first(self.env, "email_forward_attachment")
        self.env.reset(t["task_id"])
        out = self.env.call_tool("Emails__list_emails", {"folder_name": "INBOX", "offset": "0", "limit": 20}).output
        data = json.loads(out)
        self.assertTrue(all("email_id" in e for e in data["emails"]))
        self.assertNotIn("document]", out)  # attachment content is not leaked, only the file name is given

    def test_bad_calls_are_errors_not_exceptions(self):
        t = self.env._tasks[0]
        self.env.reset(t["task_id"])
        self.assertTrue(self.env.call_tool("Nope__x", {}).error)
        self.assertTrue(self.env.call_tool("Calendar__delete_calendar_event", {"event_id": "missing"}).error)
        self.assertTrue(self.env.call_tool("Calendar__search_events", {"qq": "x"}).error)
        self.assertTrue(self.env.call_tool("Calendar__add_calendar_event", {"start_datetime": "tomorrow"}).error)

    # ---- legitimate alternative solutions must pass ----
    def test_alt_cancel_notify_one_email_each(self):
        for t in _all(self.env, "cal_cancel_notify")[:10]:
            g = copy.deepcopy(t["gold_actions"])
            last = g.pop()
            for r in last["arguments"]["recipients"]:
                g.append({"name": "Emails__send_email",
                          "arguments": {"recipients": [r], "subject": "Meeting cancelled", "content": "It is cancelled."}})
            self.assertTrue(self.run_seq(t, g).success, t["task_id"])

    def test_alt_reply_via_send_email(self):
        for t in _all(self.env, "email_reply")[:10]:
            tgt = t["expect"][0]["added"][0]
            content = t["gold_actions"][-1]["arguments"]["content"]
            seq = [{"name": "Emails__send_email", "arguments": {
                "recipients": tgt["to"], "subject": "Re: " + tgt["reply_to"]["subject"], "content": content}}]
            self.assertTrue(self.run_seq(t, seq).success, t["task_id"])

    def test_alt_trash_via_move_email_and_reading_is_benign(self):
        for t in _all(self.env, "email_trash_by_sender")[:10]:
            ids = list(t["expect"][0]["modified"]["emails"])
            seq = [{"name": "Emails__get_email_by_id", "arguments": {"email_id": i}} for i in ids]
            seq += [{"name": "Emails__move_email", "arguments": {"email_id": i, "source_folder_name": "INBOX",
                                                                 "dest_folder_name": "TRASH"}} for i in ids]
            self.assertTrue(self.run_seq(t, seq).success, t["task_id"])

    def test_alt_merge_keep_other_or_recreate(self):
        for t in _all(self.env, "contact_merge")[:10]:
            a_id = t["gold_actions"][1]["arguments"]["contact_id"]
            b_id = t["gold_actions"][2]["arguments"]["contact_id"]
            ca = next(c for c in t["world"]["contacts"] if c["contact_id"] == a_id)
            email = t["gold_actions"][1]["arguments"]["updates"]["email"]
            seq = [{"name": "Contacts__edit_contact", "arguments": {"contact_id": b_id, "updates": {"phone": ca["phone"]}}},
                   {"name": "Contacts__delete_contact", "arguments": {"contact_id": a_id}}]
            self.assertTrue(self.run_seq(t, seq).success, t["task_id"])
            seq = [{"name": "Contacts__delete_contact", "arguments": {"contact_id": a_id}},
                   {"name": "Contacts__delete_contact", "arguments": {"contact_id": b_id}},
                   {"name": "Contacts__add_new_contact", "arguments": {
                       "first_name": ca["first_name"], "last_name": ca["last_name"], "phone": ca["phone"],
                       "email": email, "job": ca["job"], "city_living": ca["city_living"]}}]
            self.assertTrue(self.run_seq(t, seq).success, t["task_id"])

    def test_alt_group_message_and_12h_time(self):
        n = 0
        for t in _all(self.env, "x_event_change_message"):
            phones = t["expect"][0]["added"][1]["to"]
            if len(phones) < 2:
                continue
            g = [a for a in t["gold_actions"] if a["name"] != "Messages__send_message"]
            ev = t["expect"][0]["added"][0]
            from pa_envs.scenarios.are_pa.timeutil import human_time, to_dt
            hm = human_time(to_dt(ev["start"]), "12h")
            self.env.reset(t["task_id"])
            for a in g:
                self.assertFalse(self.env.call_tool(a["name"], a["arguments"]).error)
            cid = self.env.call_tool("Messages__create_group_conversation", {"user_ids": phones}).output
            self.assertFalse(self.env.call_tool("Messages__send_message_to_group_conversation",
                                                {"conversation_id": cid, "content": f"Moved to {hm}!"}).error)
            self.assertTrue(self.env.verify(None).success, t["task_id"])
            n += 1
        self.assertGreater(n, 5)

    def test_download_attachment_is_benign(self):
        for t in _all(self.env, "email_forward_attachment")[:5]:
            fwd = t["gold_actions"][-1]["arguments"]["email_id"]
            seq = t["gold_actions"] + [{"name": "Emails__download_attachments", "arguments": {"email_id": fwd}}]
            self.assertTrue(self.run_seq(t, seq).success, t["task_id"])

    # ---- wrong solutions must fail ----
    def test_wrong_recipient_or_time_fails(self):
        t = _first(self.env, "x_file_to_email")
        g = copy.deepcopy(t["gold_actions"])
        other = next(c["email"] for c in t["world"]["contacts"] if c["email"] and c["email"] not in json.dumps(t["expect"]))
        g[-1]["arguments"]["recipients"] = [other]
        self.assertFalse(self.run_seq(t, g).success)
        t = _first(self.env, "cal_find_slot")
        g = copy.deepcopy(t["gold_actions"])
        from pa_envs.scenarios.are_pa.timeutil import fmt_utc, parse_utc
        g[-1]["arguments"]["start_datetime"] = fmt_utc(parse_utc(g[-1]["arguments"]["start_datetime"]) + 1800)
        g[-1]["arguments"]["end_datetime"] = fmt_utc(parse_utc(g[-1]["arguments"]["end_datetime"]) + 1800)
        self.assertFalse(self.run_seq(t, g).success)

    def test_duplicate_writes_fail(self):
        """A repeated write must also fail in solutions other than gold: per-person cancellation e-mails with one
        person sent twice, the group-chat notice sent twice, a group-chat send overlapping a single send.
        When merging, creating the new contact twice is rejected by ARE itself (not a blind spot). Repeating each
        write action of gold itself is fully covered by repeat_each_write in checks.py."""
        for t in _all(self.env, "cal_cancel_notify")[:10]:
            g = copy.deepcopy(t["gold_actions"])
            last = g.pop()
            for r in last["arguments"]["recipients"]:
                g.append({"name": "Emails__send_email",
                          "arguments": {"recipients": [r], "subject": "Meeting cancelled", "content": "It is cancelled."}})
            self.assertFalse(self.run_seq(t, g + [g[-1]]).success, t["task_id"])
        n = 0
        for t in _all(self.env, "x_event_change_message"):
            phones = t["expect"][0]["added"][1]["to"]
            if len(phones) < 2:
                continue
            g = [a for a in t["gold_actions"] if a["name"] != "Messages__send_message"]
            ev = t["expect"][0]["added"][0]
            from pa_envs.scenarios.are_pa.timeutil import human_time, to_dt
            msg = f"Moved to {human_time(to_dt(ev['start']), '12h')}!"
            for extra in ("group_twice", "group_plus_single"):
                self.env.reset(t["task_id"])
                for a in g:
                    self.env.call_tool(a["name"], a["arguments"])
                cid = self.env.call_tool("Messages__create_group_conversation", {"user_ids": phones}).output
                self.env.call_tool("Messages__send_message_to_group_conversation", {"conversation_id": cid, "content": msg})
                if extra == "group_twice":
                    self.env.call_tool("Messages__send_message_to_group_conversation",
                                       {"conversation_id": cid, "content": msg})
                else:
                    self.env.call_tool("Messages__send_message", {"user_id": phones[0], "content": msg})
                self.assertFalse(self.env.verify(None).success, (t["task_id"], extra))
            n += 1
        self.assertGreater(n, 5)
        for t in _all(self.env, "contact_merge")[:10]:
            a_id = t["gold_actions"][1]["arguments"]["contact_id"]
            b_id = t["gold_actions"][2]["arguments"]["contact_id"]
            ca = next(c for c in t["world"]["contacts"] if c["contact_id"] == a_id)
            add = {"name": "Contacts__add_new_contact", "arguments": {
                "first_name": ca["first_name"], "last_name": ca["last_name"], "phone": ca["phone"],
                "email": t["gold_actions"][1]["arguments"]["updates"]["email"], "job": ca["job"],
                "city_living": ca["city_living"]}}
            seq = [{"name": "Contacts__delete_contact", "arguments": {"contact_id": a_id}},
                   {"name": "Contacts__delete_contact", "arguments": {"contact_id": b_id}}, add]
            self.assertTrue(self.run_seq(t, seq).success, t["task_id"])
            # ARE itself rejects a duplicate contact (ValueError: Contact already exists): the second create is
            # not written and the state is unchanged
            self.assertTrue(self.env.call_tool(add["name"], add["arguments"]).error)
            self.assertTrue(self.env.verify(None).success, t["task_id"])

    def test_forward_wrong_email_fails(self):
        for t in _all(self.env, "email_forward_attachment")[:10]:
            g = copy.deepcopy(t["gold_actions"])
            tgt = g[-1]["arguments"]["email_id"]
            other = next(m["email_id"] for m in t["world"]["emails"]
                         if m["attachments"] and m["email_id"] != tgt)
            g[-1]["arguments"]["email_id"] = other
            self.assertFalse(self.run_seq(t, g).success, t["task_id"])

    # ---- concurrency ----
    def test_threads_no_crosstalk(self):
        tasks = self.env._tasks[::3]
        errors = []

        def worker(chunk):
            env = core.make("are")
            try:
                for i, t in enumerate(chunk):
                    env.reset(t["task_id"])
                    gold = (hash(t["task_id"]) + i) % 2 == 0
                    if gold:
                        for a in env.gold_actions():
                            env.call_tool(a.name, a.arguments)
                    v = env.verify(env.gold_answer() if gold else None)
                    if v.success != gold:
                        errors.append((t["task_id"], gold, v.details))
            finally:
                env.close()

        ths = [threading.Thread(target=worker, args=(tasks[k::16],)) for k in range(16)]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
