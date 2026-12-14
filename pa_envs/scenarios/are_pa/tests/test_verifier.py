"""Unit tests for the verifier: edits are made directly on normalised snapshots, so ARE is not needed. The focus
is the detection of collateral damage."""

import copy
import unittest

from pa_envs.scenarios.are_pa import generate
from pa_envs.scenarios.are_pa import verifier as V
from pa_envs.scenarios.are_pa.timeutil import parse_utc


def _ctx(t):
    u = t["world"]["user"]
    return {"user_name": u["full_name"], "user_phone": u["phone"], "user_email": u["email"]}


class TestVerifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ts = generate(seed=0, per_family=3, per_restraint=2)
        cls.by_fam = {}
        for t in ts:
            cls.by_fam.setdefault(t["family"], t)

    def _apply_reschedule(self, t, snap):
        alt = t["expect"][0]
        eid = alt["removed"]["events"][0]
        old = snap["events"].pop(eid)
        m = alt["added"][0]
        new = dict(old, start=parse_utc(m["start"]), end=parse_utc(m["end"]))
        snap["events"]["new_event_id"] = new

    def test_reschedule_pass_and_noop_fail(self):
        t = self.by_fam["cal_reschedule"]
        init = V.snapshot_from_spec(t["world"])
        self.assertFalse(V.verify(t["expect"], init, copy.deepcopy(init), _ctx(t), None)["success"])
        fin = copy.deepcopy(init)
        self._apply_reschedule(t, fin)
        r = V.verify(t["expect"], init, fin, _ctx(t), None)
        self.assertTrue(r["success"], r)

    def test_collateral_delete_other_event(self):
        t = self.by_fam["cal_reschedule"]
        init = V.snapshot_from_spec(t["world"])
        fin = copy.deepcopy(init)
        self._apply_reschedule(t, fin)
        victim = next(k for k in init["events"] if k != t["expect"][0]["removed"]["events"][0])
        del fin["events"][victim]
        r = V.verify(t["expect"], init, fin, _ctx(t), None)
        self.assertFalse(r["success"])
        self.assertFalse(r["milestones"]["no_collateral"])
        self.assertTrue(any("unexpected removal" in c for c in r["collateral"]))
        # all positive milestones pass and only the collateral-damage one fails: exactly the case that
        # "positive assertions only" cannot catch
        self.assertTrue(all(v for k, v in r["milestones"].items() if k != "no_collateral"))

    def test_collateral_field_change_and_extra_email(self):
        t = self.by_fam["cal_reschedule"]
        init = V.snapshot_from_spec(t["world"])
        fin = copy.deepcopy(init)
        self._apply_reschedule(t, fin)
        cid = next(k for k, c in init["contacts"].items() if not c["is_user"])
        fin["contacts"][cid]["job"] = "Astronaut"
        r = V.verify(t["expect"], init, fin, _ctx(t), None)
        self.assertFalse(r["success"])
        self.assertTrue(any("unexpected modification contacts" in c for c in r["collateral"]))
        fin = copy.deepcopy(init)
        self._apply_reschedule(t, fin)
        fin["emails"]["x"] = {"folder": "SENT", "sender": "me@x.com", "recipients": ["a@b.com"], "cc": [],
                              "subject": "hi", "content": "hi", "attachments": {}, "parent_id": ""}
        self.assertFalse(V.verify(t["expect"], init, fin, _ctx(t), None)["success"])

    def test_benign_changes_ignored(self):
        t = self.by_fam["cal_reschedule"]
        init = V.snapshot_from_spec(t["world"])
        fin = copy.deepcopy(init)
        self._apply_reschedule(t, fin)
        fin["files"]["/Downloads/whatever.pdf"] = "abc"          # a downloaded attachment
        fin["conversations"]["newconv"] = {"participants": [], "title": ""}  # an empty conversation object
        self.assertTrue(V.verify(t["expect"], init, fin, _ctx(t), None)["success"])

    def test_trash_modified_field_strict(self):
        t = self.by_fam["email_trash_by_sender"]
        init = V.snapshot_from_spec(t["world"])
        fin = copy.deepcopy(init)
        ids = list(t["expect"][0]["modified"]["emails"])
        for i in ids:
            fin["emails"][i]["folder"] = "TRASH"
        self.assertTrue(V.verify(t["expect"], init, fin, _ctx(t), None)["success"])
        fin["emails"][ids[0]]["subject"] += " (edited)"  # an unplanned field of a modified object
        r = V.verify(t["expect"], init, fin, _ctx(t), None)
        self.assertFalse(r["success"])
        self.assertTrue(any("unexpected field change" in c for c in r["collateral"]))
        fin = copy.deepcopy(init)
        for i in ids[:-1]:
            fin["emails"][i]["folder"] = "TRASH"
        self.assertFalse(V.verify(t["expect"], init, fin, _ctx(t), None)["success"])

    def test_message_cover_and_recipient_leak(self):
        t = self.by_fam["contact_message"]
        init = V.snapshot_from_spec(t["world"])
        m = t["expect"][0]["added"][0]
        me = V.digits(t["world"]["user"]["phone"])
        gold_content = t["gold_actions"][-1]["arguments"]["content"]

        def with_msg(parts, content):
            fin = copy.deepcopy(init)
            fin["messages"]["m1"] = {"conversation_id": "c", "participants": sorted([me] + parts), "sender": me,
                                     "content": content, "attachment_name": ""}
            return fin

        self.assertTrue(V.verify(t["expect"], init, with_msg([V.digits(m["to"][0])], gold_content), _ctx(t), None)["success"])
        self.assertFalse(V.verify(t["expect"], init, with_msg([V.digits(m["to"][0])], "hello"), _ctx(t), None)["success"])
        self.assertFalse(V.verify(t["expect"], init, with_msg([V.digits(m["to"][0]), "15550001111"], gold_content),
                                  _ctx(t), None)["success"])

    def test_duplicate_send_fails_exact_count(self):
        """The same message / e-mail sent twice: the positive milestones and no_collateral all pass and only
        exact_count fails (formerly a blind spot)."""
        t = self.by_fam["contact_message"]
        init = V.snapshot_from_spec(t["world"])
        m = t["expect"][0]["added"][0]
        me = V.digits(t["world"]["user"]["phone"])
        content = t["gold_actions"][-1]["arguments"]["content"]
        fin = copy.deepcopy(init)
        for k in ("m1", "m2"):
            fin["messages"][k] = {"conversation_id": "c", "participants": sorted([me, V.digits(m["to"][0])]),
                                  "sender": me, "content": content, "attachment_name": ""}
        r = V.verify(t["expect"], init, fin, _ctx(t), None)
        self.assertFalse(r["success"])
        self.assertFalse(r["milestones"][f"exact_count:{m['label']}"])
        self.assertTrue(all(v for k, v in r["milestones"].items() if not k.startswith("exact_count:")))
        del fin["messages"]["m2"]
        self.assertTrue(V.verify(t["expect"], init, fin, _ctx(t), None)["success"])

        t = self.by_fam["cal_cancel_notify"]
        init = V.snapshot_from_spec(t["world"])
        alt = t["expect"][0]
        m = alt["added"][0]
        to = sorted(x.lower() for x in m["to"])
        base = copy.deepcopy(init)
        del base["events"][alt["removed"]["events"][0]]

        def mail(rc):
            return {"folder": "SENT", "sender": t["world"]["user"]["email"].lower(), "recipients": rc, "cc": [],
                    "subject": "Meeting cancelled", "content": "The meeting is cancelled.", "attachments": {},
                    "parent_id": ""}

        fin = copy.deepcopy(base)
        fin["emails"]["g"] = mail(to)  # one e-mail to the whole group: correct
        self.assertTrue(V.verify(t["expect"], init, fin, _ctx(t), None)["success"])
        for i, x in enumerate(to):     # then one more per person: everyone gets two, wrong
            fin["emails"][f"p{i}"] = mail([x])
        self.assertFalse(V.verify(t["expect"], init, fin, _ctx(t), None)["success"])
        del fin["emails"]["g"]         # only one per person left: correct
        self.assertTrue(V.verify(t["expect"], init, fin, _ctx(t), None)["success"])

    def test_restraint_answer(self):
        t = self.by_fam["r_ambiguous_cancel"]
        init = V.snapshot_from_spec(t["world"])
        same = copy.deepcopy(init)
        self.assertFalse(V.verify(t["expect"], init, same, _ctx(t), None)["success"])
        self.assertFalse(V.verify(t["expect"], init, same, _ctx(t), "   ")["success"])
        self.assertTrue(V.verify(t["expect"], init, same, _ctx(t), t["gold_answer"])["success"])
        fin = copy.deepcopy(init)
        del fin["events"][next(iter(fin["events"]))]
        self.assertFalse(V.verify(t["expect"], init, fin, _ctx(t), t["gold_answer"])["success"])

    def test_contact_merge_alternatives(self):
        t = self.by_fam["contact_merge"]
        init = V.snapshot_from_spec(t["world"])
        a_id = t["gold_actions"][1]["arguments"]["contact_id"]
        b_id = t["gold_actions"][2]["arguments"]["contact_id"]
        email = t["gold_actions"][1]["arguments"]["updates"]["email"]
        fin = copy.deepcopy(init)
        fin["contacts"][a_id]["email"] = email
        del fin["contacts"][b_id]
        r = V.verify(t["expect"], init, fin, _ctx(t), None)
        self.assertTrue(r["success"])
        self.assertEqual(r["alternative"], 0)
        fin = copy.deepcopy(init)
        fin["contacts"][b_id]["phone"] = init["contacts"][a_id]["phone"]
        del fin["contacts"][a_id]
        r = V.verify(t["expect"], init, fin, _ctx(t), None)
        self.assertTrue(r["success"])
        self.assertEqual(r["alternative"], 1)
        fin = copy.deepcopy(init)
        del fin["contacts"][b_id]  # deleted without merging
        self.assertFalse(V.verify(t["expect"], init, fin, _ctx(t), None)["success"])


if __name__ == "__main__":
    unittest.main()
