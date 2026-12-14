"""Unit tests of the newer task families (version "u1"): for every family the reference policy scores full marks, the
no-op and the counter-examples score 0, there are ≥ 6 counter-examples including "unrequested extra action", and
replaying the same action sequence twice gives the same world; the family split (≥ 6 visible families + ≥ 2 families
held out as whole families); dispatch of tiers("u1") / build_task; generation of older tasks (v0-v3) stays
byte-identical; knobs are turned according to the thread pool of the new families.

    python -W ignore -m unittest pa_envs.live.tests.test_families -v
"""
from __future__ import annotations

import hashlib
import json
import unittest

from pa_envs.evolve import knobs as K
from pa_envs.evolve.registry import make_env
from pa_envs.live import families as F
from pa_envs.live import reference as R
from pa_envs.live import tasks as LT
from pa_envs.live import tiers_v1, tiers_v2  # noqa: F401
from pa_envs.live.judge import judge

NEW = [f for f in F.SPLIT if f not in F.OLD_LADDER]
# Fingerprints of older tasks recorded before the new families were added to live/;
# key = version/family/tier/index/start shift in days
OLD_HASH = {
    "v0/live_days/L1/0/0": "c218fc0939655826", "v0/live_desk/L3/1/0": "9518dfc47310d4df",
    "v1/live_days/L2/2/7": "57983257681ea1e4", "v2/live_desk/L2/3/0": "5ef120fd91997b8b",
    "v3/live_days/L3/0/0": "c93193e71c18e4e2", "v3/live_desk/L1/1/7": "87df9c0653a8d0e5",
}


def sig(sess) -> str:
    snap = sess.env._snapshot()
    jobs = {k: (j["status"], j.get("submitted")) for k, j in sess.st["jobs"].items()}
    return json.dumps([snap, jobs, [(x["t"], x["text"]) for x in sess.said()]], sort_keys=True, default=str)


class TestFamilies(unittest.TestCase):
    def test_split(self):
        seen = [f for f, s in F.SPLIT.items() if s == "seen"]
        unseen = [f for f, s in F.SPLIT.items() if s == "unseen"]
        self.assertGreaterEqual(len(seen), 6)
        self.assertGreaterEqual(len(unseen), 2)
        for f in F.SPLIT:
            lv = set(F.LEVELS.get(f) or F.OLD_LADDER[f])
            self.assertLessEqual({"d00", "d0", "d1", "d2", "d3", "d4", "d5"}, lv, f)
            extra = ({"d6", "d6a"} if f in F.LEVEL_D6 else set()) | ({"d1q"} if f in F.LEVEL_D1Q else set())
            self.assertEqual(lv - {"d00", "d0", "d1", "d2", "d3", "d4", "d5"}, extra, f)

    def test_d0_d6_reference_full_negatives_zero(self):
        for fam in F.SPLIT:
            for lv in (["d00", "d0", "d6a", "d6"] if fam in F.LEVEL_D6 else ["d00", "d0"]):
                dyn, sta, _ = F.build(fam, lv, 1)
                env = make_env([dyn, sta], include_pool=False)
                for t in (dyn, sta):
                    v = R.validate(env, t)
                    self.assertTrue(v["ok"], (t["task_id"], v["problems"][:3]))
                    self.assertIn("unrequested extra action", {x.get("category") for k, x in v["results"].items()
                                                if k != "reference"}, t["task_id"])
                env.close()

    def test_reference_full_negatives_zero_replay(self):
        for fam in NEW:
            cats = set()
            for lv in ("d1", "d5"):
                dyn, sta, _ = F.build(fam, lv, 0)
                self.assertEqual(dyn["meta"]["live"]["split_hint"], F.SPLIT[fam])
                env = make_env([dyn, sta], include_pool=False)
                for t in (dyn, sta):
                    v = R.validate(env, t)
                    self.assertTrue(v["ok"], (t["task_id"], v["problems"][:3]))
                    negs = {k: x for k, x in v["results"].items() if k != "reference"}
                    cats |= {x.get("category") for x in negs.values()}
                    self.assertGreaterEqual(len(negs), 2, t["task_id"])
                    self.assertIn("unrequested extra action", {x.get("category") for x in negs.values()}, t["task_id"])
                    log = R.run_policy(env, t).st["log"]
                    a, b = R.replay_actions(env, t, log), R.replay_actions(env, t, log)
                    self.assertEqual(sig(a), sig(b), t["task_id"])
                    self.assertTrue(judge(a)["success"], t["task_id"])
                env.close()
            self.assertGreaterEqual(len(cats), 6, fam)     # ≥ 6 kinds of code-built counter-examples per family (an easy-level task has few threads, so a single task may have fewer than 6)

    def test_old_families_delegate(self):
        for fam in F.OLD_LADDER:
            dyn, sta, _ = F.build(fam, "d3", 0)
            self.assertTrue(dyn["task_id"].startswith(f"live_u1/{fam}_d3_000"))
            self.assertEqual(dyn["meta"]["live"]["built_from"]["idx"], F.OLD_IDX_OFFSET)
            env = make_env([dyn], include_pool=False)
            self.assertTrue(R.validate(env, dyn)["ok"])
            env.close()

    def test_tiers_and_dispatch(self):
        tiers = LT.tiers("u1")
        self.assertEqual(set(tiers), set(F.SPLIT))
        for fam in F.SPLIT:
            self.assertEqual(set(tiers[fam]), set(F.U1_TIER_LEVEL[fam]))
        dyn, _, _ = LT.build_task("live_bills", "L1", 2, version="u1")
        self.assertEqual(dyn["meta"]["live"]["level"], F.U1_TIER_LEVEL["live_bills"]["L1"])
        self.assertEqual(dyn["meta"]["live"]["tier"], "L1")

    def test_old_tasks_byte_identical(self):
        for key, h in OLD_HASH.items():
            ver, fam, tier, i, shift = key.split("/")
            d, s, _ = LT.build_task(fam, tier, int(i), version=ver, start_shift_days=int(shift))
            got = hashlib.sha256(json.dumps([d, s], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
            self.assertEqual(got, h, key)

    def test_spotcheck_fixes_1111(self):
        """Revisions after a spot check of failed trajectories: they apply to "u1" tasks only."""
        # (1) "parents are invited to watch the rehearsal" is not a parent meeting: the sentence no longer appears in
        #     "u1" tasks (older tasks keep it, see test_old_tasks_byte_identical)
        for fam in ("live_rules", "live_days"):
            for i in range(12):
                dyn, _, _ = F.build(fam, "d5", i)
                self.assertNotIn("invited to the recital rehearsal", json.dumps(dyn), (fam, i))
        # (2) on a late day only "late" is required and the home time is not forbidden (the evening event may start
        #     exactly at 18:30)
        dyn, _, _ = F.build("live_rules", "d5", 12)
        for s in dyn["live"]["checks"]["timed"]:
            if s.get("content") == [r"\blate\b"]:
                self.assertNotIn("not_content", s)
        # (3) an SMS already sent to the organiser before the interruption (listing the old slots) is first claimed by
        #     its original text, so that the "has the new time" matcher does not count two messages
        import copy
        import re
        dyn, _, _ = F.build("live_interrupt", "d3", 0)
        spec = next(d for d in dyn["live"]["checks"]["dynamic"] if d["type"] == "interrupt_slots")
        self.assertEqual(spec["variant"], "amend")
        env = make_env([dyn], include_pool=False)
        log = R.run_policy(env, dyn).st["log"]
        sends = [i for i, x in enumerate(log) if x["type"] == "call" and x["name"] == "Emails__send_email"]
        fix = next(r["special"] for r in dyn["live"]["reference"]
                   if (r.get("special") or {}).get("type") == "interrupt_slots")
        old_list = ", ".join(f"{p['full']} {p['old']}" for p in fix["people"])
        self.assertTrue(any(re.search(spec["organizer_new_re"], p["old"]) for p in fix["people"]))   # an old slot contains the new start time
        pre = {"type": "call", "name": "Messages__send_message",
               "args": {"user_id": spec["organizer_phone"], "content": f"The slot emails are out: {old_list}"}}
        log2 = copy.deepcopy(log[:sends[1] + 1]) + [pre] + copy.deepcopy(log[sends[1] + 1:])
        res = judge(R.replay_actions(env, dyn, log2))
        env.close()
        self.assertTrue(res["success"], res["failed"])

    def test_knobs_family_pool(self):
        kn = F.level_knobs("live_bills", "d1")
        nk, recs = K.bump(("live_bills", "L1"), kn, "up")
        self.assertEqual(recs[0]["knob"], "threads")
        self.assertEqual(nk["threads"], ["bill", "refund", "bill"])
        self.assertEqual(K._ladder("live_board", "days"), [1])
        self.assertNotIn("days", K.movable("live_triage", F.level_knobs("live_triage", "d3"), "up"))
        self.assertEqual(K._grow_threads(["rule", "promise"]), ["rule", "promise", "cover"])  # the original families are unchanged
        down, _ = K.bump(("live_triage", "L1"), F.level_knobs("live_triage", "d1"), "down")
        self.assertIn("triage", down["threads"])
        for fam in NEW:                         # the generator can use the resulting knob table directly and the self-check still passes
            nk, _ = K.bump((fam, "L2"), F.level_knobs(fam, "d3"), "up")
            dyn, _, _ = F.build(fam, "d3", 1, overrides=nk)
            env = make_env([dyn], include_pool=False)
            self.assertTrue(R.validate(env, dyn)["ok"], fam)
            env.close()


if __name__ == "__main__":
    unittest.main()
