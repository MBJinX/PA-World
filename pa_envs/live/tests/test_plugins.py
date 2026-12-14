"""Unit tests of the three plugin interfaces and the version mechanism.

    python -W ignore -m unittest pa_envs.live.tests.test_plugins -v
"""
from __future__ import annotations

import copy
import unittest

from pa_envs.live.registry import REG, App

OLD_APP_TOOLS = [   # verbatim tasks.APP_TOOLS of the first version: with the plugin interface the generator must list exactly the same ARE tools in the same order
    "Emails__list_emails", "Emails__get_email_by_id", "Emails__search_emails", "Emails__send_email",
    "Emails__reply_to_email", "Emails__forward_email", "Emails__download_attachments",
    "Calendar__add_calendar_event", "Calendar__get_calendar_events_from_to", "Calendar__search_events",
    "Calendar__delete_calendar_event",
    "Contacts__search_contacts", "Contacts__get_contact",
    "Messages__send_message", "Messages__lookup_user_id", "Messages__list_recent_conversations",
    "Messages__read_conversation",
    "Files__ls", "Files__cat",
]


class TestRegistry(unittest.TestCase):
    def test_lock_unchanged(self):
        """No locked version of a built-in plugin (source of tool schemas, handler functions, sub-tasks, events,
        checks) was edited in place or removed."""
        d = REG.lock_diff()
        self.assertEqual(d["changed"], [], "a locked version was edited in place: to change a tool / the judging, register a new version or a new type name")
        self.assertEqual(d["removed"], [])
        self.assertEqual(d["new"], [], "newly registered built-in versions are not in LOCK.json: python -m pa_envs.live.registry lock --write")

    def test_app_tools_and_categories(self):
        from pa_envs.live import tasks
        from pa_envs.live.judge import CATEGORY
        self.assertEqual(tasks.APP_TOOLS, OLD_APP_TOOLS)
        self.assertEqual(list(CATEGORY)[:12], ["tell", "quiet", "noise", "cp", "job", "interrupt",
                                                     "no_collateral", "state", "rule", "timed", "never", "hold"])

    def test_default_version_is_v1_and_pins(self):
        from pa_envs.live.dev import reservations_v2  # noqa: F401
        self.assertEqual(REG.default_version("Reservations"), "v1")
        L = {"tool_families": ["Helper", "Reservations"]}
        self.assertEqual(REG.versions_for(L), {"Helper": "v1", "Reservations": "v1"})
        self.assertEqual(REG.versions_for({**L, "app_versions": {"Reservations": "v2"}}),
                         {"Helper": "v1", "Reservations": "v2"})
        with self.assertRaises(KeyError):
            REG.get_app("Reservations", "v9")

    def test_registration_guards(self):
        from pa_envs.live.plugins import reservations as V1
        with self.assertRaises(ValueError):       # same name and version, different content
            REG.register_app(App("Reservations", "v1", copy.deepcopy(V1.RES_SPECS[:1]), {}))
        with self.assertRaises(ValueError):       # a second default version
            REG.register_app(App("Reservations", "v_test", copy.deepcopy(V1.RES_SPECS), {}, default=True))
        with self.assertRaises(KeyError):         # an unregistered check is no longer skipped silently
            REG.get_check("jobs", "no_such_check")

    def test_in_place_edit_is_caught(self):
        from pa_envs.live.plugins import reservations as V1
        old = V1.RES_SPECS[0].description
        try:
            V1.RES_SPECS[0].description = old + " x"
            self.assertIn("app:Reservations@v1", REG.lock_diff()["changed"])
        finally:
            V1.RES_SPECS[0].description = old
        self.assertEqual(REG.lock_diff()["changed"], [])


class TestDevPlugins(unittest.TestCase):
    """The toy development app (notes) and Reservations@v2: the tasks pass gate 1 and the counter-example tests; a v2
    task run as v1 does not pass judging."""

    @classmethod
    def setUpClass(cls):
        from pa_envs.live.dev import gen_dev
        cls.pairs = gen_dev.build_all()

    def test_gate(self):
        from pa_envs.gates.live_gate import gate_one
        for dyn, sta in self.pairs:
            for t in (dyn, sta):
                g = gate_one(t)
                self.assertEqual((g["g1"], g["g3"]), ("pass", "pass"), (t["task_id"], g["g1_why"], g["g3_why"]))

    def test_v2_task_pins_and_v1_fails(self):
        from pa_envs.evolve.registry import make_env
        from pa_envs.live import reference as R
        from pa_envs.live.judge import judge
        dyn = next(d for d, _ in self.pairs if d["task_id"].startswith("dev_plug/resv2"))
        self.assertEqual(dyn["live"]["app_versions"], {"Reservations": "v2"})
        notes = next(d for d, _ in self.pairs if d["task_id"].startswith("dev_plug/notes_ok"))
        self.assertNotIn("app_versions", notes["live"])     # a task that only uses default versions does not write this key
        t1 = copy.deepcopy(dyn)
        t1["live"].pop("app_versions")
        env = make_env([dyn, t1 | {"task_id": dyn["task_id"] + "_as_v1"}], include_pool=False)
        try:
            self.assertTrue(judge(R.run_policy(env, dyn))["success"])
            self.assertFalse(judge(R.run_policy(env, {**t1, "task_id": dyn["task_id"] + "_as_v1"}))["success"])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
