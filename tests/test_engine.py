import copy
import gzip
import json
from pathlib import Path
import unittest

import benchmark
import engine as e
from records import stream, pack, unpack
from replay import replay
from trials import deploy, fixed, tape, root
from features import observe, WIDTH


class Core(unittest.TestCase):
    def setUp(self):
        self.a = e.Agent("grid", "ppo", 8813, .018, 0.)

    def test_official_example(self):
        parent = next(stream("example"))["result"]["parents"][0]
        result = replay(parent, 0, 1)
        self.assertNotEqual(result["keep"]["digest"], result["slow"]["digest"])
        self.assertEqual(result["keep"]["cost"], result["slow"]["cost"])

    def test_restores_training(self):
        a = self.a
        for j in (0, 3, 4, 2):
            a.train(j)
        b = e.Agent.load(a.dump())
        for j in (1, 0, 0):
            self.assertEqual(a.train(j), b.train(j))
            self.assertEqual(a.dump(), b.dump())
        damaged = json.loads(a.dump())
        damaged["data"]["history"][0]["mse"] += .5
        with self.assertRaises(ValueError):
            e.Agent.load(e.canonical(damaged))

    def test_independent_isolation(self):
        a = self.a
        a.train()
        before = a.dump()
        x = a.evaluate(7, 12)
        self.assertEqual(before, a.dump())
        self.assertEqual(x, a.evaluate(7, 12))
        self.assertNotEqual(x["returns"], a.evaluate(8, 12)["returns"])
        left, right = a.clone(), a.clone()
        left.train(0, tail=1)
        right.train(0, tail=2)
        self.assertNotEqual(left.digest, right.digest)
        self.assertEqual(before, a.dump())

    def test_feature_mask(self):
        a = self.a
        a.train()
        x = observe(a, "learner")
        for level, width in WIDTH.items():
            self.assertEqual(observe(a, level), x[:width])
        a.hist[0]["grad"] += 99
        a.hist[0]["eval"] = -1e30
        a.seed += 1
        self.assertEqual(observe(a, "history"), x[:WIDTH["history"]])
        self.assertNotEqual(observe(a, "learner"), x)
        a.hist[0]["score"] = -999
        self.assertEqual(observe(a, "clock"), x[:WIDTH["clock"]])
        self.assertNotEqual(observe(a, "history"), x[:WIDTH["history"]])

    def test_schedule_isolation_and_cost(self):
        job = root("unittest", "stock", "a2c", 90)
        settings = dict(lr=.03, ent=.01)
        plan = [0,1,2,3,4]*2
        a = deploy(job, settings, tape(plan), info=2, detailed=True)
        b = deploy(job, settings, tape(plan), info=0, detailed=True)
        self.assertEqual(a["digests"], b["digests"])
        self.assertEqual(a["scores"], b["scores"])
        self.assertEqual(a["cost"]["telemetry"], e.STEPS*e.BLOCKS)
        self.assertEqual(b["cost"]["telemetry"], 0)
        hoof = deploy(job, settings, fixed, bound=.03, detailed=True)
        self.assertEqual(hoof["cost"]["train"], b["cost"]["train"])
        self.assertEqual(hoof["cost"]["probe"], 4*e.STEPS*e.BLOCKS)
        self.assertEqual(hoof["cost"]["actor"], 4*b["cost"]["actor"])
        self.assertEqual(hoof["cost"]["critic"], b["cost"]["critic"])
        for block in hoof["blocks"]:
            for trial in block["metrics"]["candidates"]:
                valid = [i for i in range(4) if trial[3*i] <= .03]
                best = max(valid, key=lambda i:trial[i*3+1]) if valid else -1
                self.assertEqual(best, trial[-1])

    def test_all_interventions_and_regimes(self):
        a = self.a
        for i in range(8):
            a.train(0)
        cp = benchmark.branch(a, 2)
        for cells in cp["outcomes"]:
            self.assertEqual(len(set(c["digest"] for c in cells)), 5)
            self.assertEqual(len(set(c["tail"] for c in cells)), 1)
            self.assertEqual(set(c["cost"]["train"] for c in cells), {2*e.STEPS})
        self.assertNotEqual(cp["outcomes"][0][0]["tail"], cp["outcomes"][1][0]["tail"])
        self.assertEqual(len(cp["y"]), 8)
        for diff, label in [(.05,"learning"),(.01,"plateau"),(-.1,"unstable")]:
            a.hist[-1]["score"] = a.hist[-2]["score"]+diff
            self.assertEqual(benchmark.phase(a), label)

    def test_corrupt_journal(self):
        raw = pack({"seed":4937})
        self.assertEqual(unpack(raw)["seed"], 4937)
        with self.assertRaises(ValueError):
            unpack(raw.replace(b"4937",b"4938"))
