"""Time-zone regression (an earlier verifier went through the local time zone and silently misjudged).

ARE is UTC throughout. These tests switch the process time zone to UTC+8 / UTC-7 etc. and confirm that:
  1. parse_utc / fmt_utc do not depend on the local time zone and agree with ARE's CalendarApp._parse_datetime;
  2. the naive form datetime.strptime(s).timestamp() really is wrong in a non-UTC time zone (which shows that this
     test can catch that trap);
  3. snapshots and verifier results do not change with the time zone;
  4. (when ARE is available) running in-process in each time zone, gold passes everywhere and the no-op fails
     everywhere.
"""

import contextlib
import os
import time
import unittest
from datetime import datetime, timezone

from pa_envs.scenarios.are_pa import generate
from pa_envs.scenarios.are_pa import verifier as V
from pa_envs.scenarios.are_pa.timeutil import fmt_utc, parse_utc, time_regex

ZONES = ["UTC", "Asia/Shanghai", "America/Los_Angeles", "Pacific/Kiritimati", "Etc/GMT+12"]


@contextlib.contextmanager
def local_tz(name: str):
    old = os.environ.get("TZ")
    os.environ["TZ"] = name
    time.tzset()
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old
        time.tzset()


def _are_available() -> bool:
    try:
        import pa_envs.adapters.are  # noqa: F401
        return True
    except Exception:
        return False


S = "2026-10-10 15:00:00"
EXPECTED = datetime(2026, 10, 10, 15, 0, 0, tzinfo=timezone.utc).timestamp()


class TestTimeUtil(unittest.TestCase):
    def test_parse_and_format_independent_of_tz(self):
        for z in ZONES:
            with local_tz(z):
                self.assertEqual(parse_utc(S), EXPECTED, z)
                self.assertEqual(fmt_utc(EXPECTED), S, z)

    def test_naive_parsing_is_the_trap(self):
        with local_tz("Asia/Shanghai"):
            naive = datetime.strptime(S, "%Y-%m-%d %H:%M:%S").timestamp()
            self.assertEqual(EXPECTED - naive, 8 * 3600)  # the naive form is off by 8 hours: root cause of the old bug
        with self.assertRaises(ValueError):
            fmt_utc(datetime(2026, 1, 1))  # a naive datetime is rejected outright

    def test_time_regex(self):
        d = datetime(2026, 10, 10, 16, 0, tzinfo=timezone.utc)
        import re
        p = time_regex(d)
        for ok in ["16:00", "4pm", "4 PM", "4:00 p.m.", "at 4:00pm"]:
            self.assertRegex(ok, re.compile(p, re.I))
        for bad in ["14:00", "6pm", "4:00", "116:00"]:
            self.assertIsNone(re.search(p, bad, re.I), bad)
        d = datetime(2026, 10, 10, 9, 30, tzinfo=timezone.utc)
        p = time_regex(d)
        for ok in ["9:30", "09:30", "9:30 am"]:
            self.assertRegex(ok, re.compile(p, re.I))
        self.assertIsNone(re.search(p, "19:30", re.I))

    def test_snapshot_independent_of_tz(self):
        ts = generate(seed=0, per_family=2, per_restraint=1)
        ref = [V.snapshot_from_spec(t["world"]) for t in ts]
        for z in ZONES:
            with local_tz(z):
                self.assertEqual([V.snapshot_from_spec(t["world"]) for t in ts], ref, z)


@unittest.skipUnless(_are_available(), "ARE is not available (not inside the ARE venv)")
class TestTimezoneWithARE(unittest.TestCase):
    def test_matches_are_calendar_parser(self):
        from are.simulation.apps.calendar import _parse_datetime
        for z in ZONES:
            with local_tz(z):
                self.assertEqual(_parse_datetime(S), parse_utc(S), z)

    def test_gold_and_noop_under_each_tz(self):
        from pa_envs import core
        env = core.make("are")
        # take the first 4 of each family, which covers every family with time comparisons
        picked, seen = [], {}
        for t in env._tasks:
            if seen.get(t["family"], 0) < 4:
                picked.append(t)
                seen[t["family"]] = seen.get(t["family"], 0) + 1
        for z in ZONES:
            with local_tz(z):
                for t in picked:
                    env.reset(t["task_id"])
                    for a in env.gold_actions():
                        self.assertFalse(env.call_tool(a.name, a.arguments).error, (z, t["task_id"], a.name))
                    self.assertTrue(env.verify(env.gold_answer()).success, (z, t["task_id"]))
                    env.reset(t["task_id"])
                    self.assertFalse(env.verify(None).success, (z, t["task_id"]))
        env.close()


if __name__ == "__main__":
    unittest.main()
