"""Unit tests of live (event-driven "stretch of days"): determinism, snapshot / restore / fork, timing of an
interruption, on-the-spot results in the static version, full marks for the reference policy and 0 for the
counter-examples, the old path is unaffected.

    python -W ignore -m unittest pa_envs.live.tests.test_live -v
"""
from __future__ import annotations

import copy
import json
import unittest

from pa_envs.evolve.registry import make_env
from pa_envs.live import reference as R
from pa_envs.live import tasks as LT
from pa_envs.live.judge import judge
from pa_envs.live.runtime import LiveSession

CASES = [("live_desk", "L1", 0), ("live_desk", "L3", 1), ("live_days", "L2", 0), ("live_days", "L3", 2)]
_BUILT: dict = {}


def built(fam, tier, i):
    if (fam, tier, i) not in _BUILT:
        _BUILT[(fam, tier, i)] = LT.build_task(fam, tier, i)[:2]
    return copy.deepcopy(_BUILT[(fam, tier, i)])


def actions(log):
    return [x for x in log if x["type"] in ("call", "say", "wait", "poll")]


def fingerprint(sess) -> str:
    snap = sess.env._snapshot()
    keep = {k: v for k, v in sess.st.items() if k in ("fired", "jobs", "alarms", "done")}
    return json.dumps({"snap": snap, "st": keep, "now": sess.now,
                       "log": [{k: v for k, v in x.items() if k != "snap"} for x in sess.st["log"]]},
                      sort_keys=True, default=str)


class TestLive(unittest.TestCase):
    def test_reference_full_and_negatives_zero(self):
        cats = set()
        for c in CASES:
            dyn, sta = built(*c)
            env = make_env([dyn, sta], include_pool=False)
            for t in (dyn, sta):
                v = R.validate(env, t)
                self.assertTrue(v["ok"], (t["task_id"], v["problems"]))
                cats |= {x["category"] for k, x in v["results"].items() if k != "reference"}
            env.close()
        # At least 6 categories of counter-examples (user not told / messaged the user during quiet time / kept
        # following the old instruction after an interruption / late result failed, no recovery / a rule misapplied /
        # unrequested extra action)
        need = {"user not told", "messaged the user during quiet time", "kept following the old instruction after an interruption", "late result failed, no recovery",
                "unrequested extra action"}
        self.assertTrue(need <= cats, need - cats)
        self.assertTrue(any("rule" in c for c in cats))

    def test_determinism_same_actions_same_world(self):
        dyn, _ = built("live_days", "L3", 2)
        env = make_env([dyn], include_pool=False)
        a = R.run_policy(env, dyn)
        fa, ja = fingerprint(a), judge(a)
        b = R.run_policy(env, dyn)
        self.assertEqual(fa, fingerprint(b))
        self.assertEqual(ja, judge(b))
        c = R.replay_actions(env, dyn, a.st["log"])          # replay from the action log alone: same world, same judging result
        self.assertEqual(fingerprint(c), fa)
        self.assertEqual(judge(c), ja)
        env.close()

    def test_snapshot_restore_fork(self):
        dyn, _ = built("live_desk", "L3", 1)
        env = make_env([dyn], include_pool=False)
        ref = R.run_policy(env, dyn)
        acts = actions(ref.st["log"])
        full = judge(ref)
        self.assertTrue(full["success"])
        half = len(acts) // 2

        def run_from(sess, xs, end=True):
            for x in xs:
                if sess.done:
                    break
                if x["type"] == "call":
                    sess.call(x["name"], copy.deepcopy(x["args"]))
                elif x["type"] == "wait":
                    from pa_envs.scenarios.are_pa.timeutil import fmt_utc
                    sess.call("wait", {"until": fmt_utc(x["until"])} if x.get("until") else {})
                elif x["type"] == "say":
                    sess.say(x["text"])
                elif x["type"] == "poll":
                    sess.poll()
            if end and not sess.done:
                sess.finish()
            return sess

        s = LiveSession(env, dyn)
        s.start()
        run_from(s, acts[:half], end=False)
        sid = s.snapshot()
        clock_at = s.now
        run_from(s, acts[half:])
        first = (fingerprint(s), judge(s)["milestones"])
        self.assertTrue(judge(s)["success"])
        s.restore(sid)
        self.assertEqual(s.now, clock_at)                      # the clock goes back too
        self.assertFalse(s.done)
        run_from(s, acts[half:])
        self.assertEqual((fingerprint(s), judge(s)["milestones"]), first)
        s.restore(sid)
        kids = s.fork(sid, 2, lambda: make_env([dyn], include_pool=False))
        for k in kids:
            self.assertEqual(k.now, clock_at)
            run_from(k, acts[half:])
            self.assertEqual(judge(k)["milestones"], first[1])
            self.assertTrue(judge(k)["success"])
            k.env.close()
        env.close()

    def test_interrupt_between_calls(self):
        dyn, _ = built("live_desk", "L3", 1)
        inv = next(e for e in dyn["live"]["events"] if e["kind"] == "interrupt")
        env = make_env([dyn], include_pool=False)
        sess = R.run_policy(env, dyn)
        log = sess.st["log"]
        i_ev = next(i for i, x in enumerate(log) if x["type"] == "event" and x["id"] == inv["id"])
        prev = log[i_ev - 1]
        # The interruption happens right after the call that sends the 2nd e-mail to a speaker (same simulated time)
        # and is delivered before the next move
        self.assertEqual(prev["type"], "call")
        self.assertEqual(prev["name"], "Emails__send_email")
        self.assertEqual(prev["t"], log[i_ev]["t"])
        nxt = next(x for x in log[i_ev + 1:] if x["type"] in ("deliver", "call"))
        self.assertEqual(nxt["type"], "deliver")
        self.assertIn(inv["id"], nxt["events"])
        env.close()

    def test_static_async_answers_immediately(self):
        _, sta = built("live_desk", "L1", 0)
        env = make_env([sta], include_pool=False)
        s = LiveSession(env, sta)
        s.start()
        v = next(iter(sta["live"]["venues"]))
        r = s.call("Reservations__request_table", {"venue": v, "date": "2030-01-01", "time": "19:00", "party_size": 2})
        self.assertIn("Result:", r.output)
        self.assertNotEqual(next(iter(s.st["jobs"].values()))["status"], "pending")
        env.close()

    def test_dynamic_async_arrives_later(self):
        dyn, _ = built("live_desk", "L1", 0)
        env = make_env([dyn], include_pool=False)
        s = LiveSession(env, dyn)
        s.start()
        v = next(iter(dyn["live"]["venues"]))
        r = s.call("Reservations__request_table", {"venue": v, "date": "2030-01-01", "time": "19:00", "party_size": 2})
        self.assertIn("notified", r.output)
        self.assertEqual(next(iter(s.st["jobs"].values()))["status"], "pending")
        s.call("wait", {})
        msgs = []
        for _ in range(30):
            msgs += s.poll()
            if any("Reservation request" in m["content"] for m in msgs) or s.done:
                break
            s.call("wait", {})
        self.assertTrue(any("Reservation request" in m["content"] for m in msgs))
        env.close()

    def test_message_channels(self):
        """Three delivery paths: send_message_to_user (does not end the turn), a plain-text reply, and body text next
        to wait / set_wakeup (following the text_with_wait protocol)."""
        dyn, _ = built("live_desk", "L1", 0)
        env = make_env([dyn], include_pool=False)
        for policy in ("deliver", "drop"):
            s = LiveSession(env, dyn, text_with_wait=policy)
            s.start()
            self.assertIn("send_message_to_user", [t.name for t in s.tool_specs()])
            self.assertIn("also delivered" if policy == "deliver" else "including `wait`", s.system_prompt())
            r = s.call("send_message_to_user", {"text": "hello from the tool"})
            self.assertFalse(r.error)
            self.assertFalse(s.st["idle"])                       # does not end the turn
            self.assertFalse(s.assistant_text("narration next to a search", ["Emails__search_emails"]))
            got = s.assistant_text("It's settled: Arjun covers.", ["wait"])
            self.assertEqual(got, policy == "deliver")
            s.call("wait", {})
            texts = [x["text"] for x in s.said()]
            self.assertIn("hello from the tool", texts)
            self.assertEqual("It's settled: Arjun covers." in texts, policy == "deliver")
            self.assertNotIn("narration next to a search", texts)
        env.close()

    def test_old_tasks_untouched(self):
        """An ordinary task still runs reset → call_tool → verify: gold scores full marks (the live package does not
        change the adapter)."""
        env = make_env([], include_pool=False, include_base=True, per_family=2, per_restraint=1)
        for t in env.list_tasks("train")[:6]:
            env.reset(t.task_id)
            for g in env.gold_actions():
                env.call_tool(g.name, g.arguments)
            self.assertTrue(env.verify(env.gold_answer()).success, t.task_id)
        env.close()


if __name__ == "__main__":
    unittest.main()
