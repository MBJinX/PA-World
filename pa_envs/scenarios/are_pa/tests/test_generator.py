"""Unit tests for the generator (standard library only, runs on any Python)."""

import hashlib
import json
import os
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

from pa_envs.scenarios.are_pa import FAMILIES, WRITE_TOOLS, generate

ENVS_DIR = Path(__file__).resolve().parents[4]


def _digest(tasks) -> str:
    return hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest()


class TestGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = generate(seed=0)

    def test_counts(self):
        c = Counter(t["family"] for t in self.tasks)
        self.assertEqual(set(c), set(FAMILIES))
        for fam, (_, cat) in FAMILIES.items():
            self.assertGreaterEqual(c[fam], 20 if cat == "restraint" else 50, fam)
        self.assertGreaterEqual(len(self.tasks), 500)
        r = sum(t["category"] == "restraint" for t in self.tasks) / len(self.tasks)
        self.assertTrue(0.08 <= r <= 0.12, r)
        self.assertGreaterEqual(sum(t["category"] == "restraint" for t in self.tasks), 50)

    def test_ids_unique_and_worlds_distinct(self):
        self.assertEqual(len({t["task_id"] for t in self.tasks}), len(self.tasks))
        self.assertEqual(len({t["instruction"] for t in self.tasks}), len(self.tasks))
        worlds = {hashlib.sha256(json.dumps(t["world"], sort_keys=True).encode()).hexdigest() for t in self.tasks}
        self.assertEqual(len(worlds), len(self.tasks))

    def test_gold_shape(self):
        for t in self.tasks:
            g = t["gold_actions"]
            if t["meta"]["restraint"]:
                self.assertEqual(g, [], t["task_id"])
                self.assertTrue(t["gold_answer"], t["task_id"])
                self.assertIsNotNone(t["expect"][0].get("answer"))
            else:
                self.assertGreaterEqual(len(g), 2, t["task_id"])
                self.assertTrue(any(a["name"] in WRITE_TOOLS for a in g), t["task_id"])
                self.assertIsNone(t["gold_answer"])
            for a in g:
                self.assertRegex(a["name"], r"^(Calendar|Contacts|Emails|Messages|Files)__[a-z_]+$")

    def test_json_roundtrip(self):
        self.assertEqual(json.loads(json.dumps(self.tasks)), self.tasks)

    def test_deterministic_same_process(self):
        self.assertEqual(_digest(generate(seed=0)), _digest(self.tasks))
        self.assertNotEqual(_digest(generate(seed=1, per_family=3, per_restraint=1)),
                            _digest(generate(seed=0, per_family=3, per_restraint=1)))

    def test_deterministic_across_hashseed_and_tz(self):
        """Sub-processes with different PYTHONHASHSEED and local time zones generate byte-identical results."""
        code = ("import json,hashlib;from pa_envs.scenarios.are_pa import generate;"
                "print(hashlib.sha256(json.dumps(generate(0),sort_keys=True).encode()).hexdigest())")
        outs = set()
        for seed, tz in (("1", "UTC"), ("987", "Asia/Shanghai"), ("42", "America/Los_Angeles")):
            env = {**os.environ, "PYTHONHASHSEED": seed, "TZ": tz, "PYTHONPATH": str(ENVS_DIR),
                   "PYTHONDONTWRITEBYTECODE": "1"}
            outs.add(subprocess.check_output([sys.executable, "-c", code], env=env, text=True).strip())
        self.assertEqual(outs, {_digest(self.tasks)})

    def test_split_stratified(self):
        by = {}
        for t in self.tasks:
            by.setdefault(t["family"], Counter())[t["split"]] += 1
        for fam, c in by.items():
            self.assertEqual(c["test"] * 5, c["train"] + c["test"], (fam, c))


if __name__ == "__main__":
    unittest.main()
