import struct
import unittest
from collections import Counter
import json

from engine import Agent, DEV, BLOCKS, RECIPES
from evaluation import DERANGEMENTS, assignments, paired, replay_row, check_same, check_cost
from benchmark import cuts, deltas
from trials import jobs, LEVELS, root, deploy
from controller import Controller, TREES, score_action
from records import DATA


class Design(unittest.TestCase):
    def test_restart_zeros_only_actor_adam_once(self):
        a = Agent("stock", "ppo", 712, 0.018, 0.0)
        a.train()
        b = a.clone()
        # Independently clear the two moment arrays and set beta powers to 1
        # using the numeric codec. A single restart must then equal keep.
        header = struct.calcsize("<Iiiidd")
        net = (8 * 16 + 16 + 16 * 4 + 4) * 8
        off = header + net
        self.assertNotEqual(b.state.raw[off : off + net], bytes(net))
        b.state[off : off + 2 * net] = bytes(2 * net)
        b.state[off + 2 * net : off + 2 * net + 16] = struct.pack("<dd", 1.0, 1.0)
        a.train(4)
        b.train(0)
        self.assertEqual(a.digest, b.digest)

    def test_triplet_balance_and_lineage(self):
        rows = []
        for phase in (
            "recipes",
            "baselines",
            "design",
            "induced",
            "validation",
            "sizing",
            "audit",
            "test",
        ):
            for job in jobs(phase, DEV, RECIPES, 24):
                rows.append(job["seed"])
                if job["unit"] % 3 == 0:
                    indices = [i for j in range(3) for i in cuts(dict(job, unit=job["unit"] + j))]
                    self.assertEqual(sorted(indices), list(range(1, BLOCKS)))
        self.assertEqual(len(rows), len(set(rows)))

    def test_stratified_derangements(self):
        self.assertEqual(len(DERANGEMENTS), 9)
        for n in [4, 8, 64, 132, 256]:
            d = assignments("grid", "ppo", n)
            self.assertEqual(d, assignments("grid", "ppo", n))
            self.assertEqual(set(i["donor"] for i in d.values()), set(range(n)))
            self.assertTrue(all(n == 4 for n in Counter(i["block"] for i in d.values()).values()))
            for i, item in d.items():
                self.assertNotEqual(i, item["donor"])
                self.assertEqual(d[item["donor"]]["block"], item["block"])
        with self.assertRaises(ValueError):
            assignments("grid", "ppo", 17)

    def test_paired_deltas(self):
        rows = [
            [
                dict(raw=[-1, 0]),
                dict(raw=[0, 1]),
                dict(raw=[-1, 0]),
                dict(raw=[1, -1]),
                dict(raw=[-1, 0]),
            ],
            [
                dict(raw=[0, 0]),
                dict(raw=[1, -1]),
                dict(raw=[0, 0]),
                dict(raw=[0, -1]),
                dict(raw=[0, 0]),
            ],
        ]
        delta = deltas("catch", rows)
        self.assertAlmostEqual(delta[0], 1 / 1.75)
        self.assertAlmostEqual(delta[1], 0)
        self.assertEqual(delta[2:4], [0.0, 0.0])
        self.assertAlmostEqual(delta[5], -1 / 1.75)
        self.assertEqual(score_action(delta, 0.0, 0.005), 0)
        self.assertEqual(score_action(delta, 0.25, 0.005), 1)

    def test_paired_panels(self):
        recipes = json.loads((DATA / "selected.json").read_text())
        control = {"a2c": {"schedule": [0] + [1] * 9, "threshold": 0.08, "bound": 0.01}}

        def example_model(k):
            x = [0.0] * 8
            x[2 * k + 1] = 1.0
            return [[x] for _ in range(TREES)]

        models = {k: Controller(k, example_model(i), 0.25, 0, 12) for i, k in enumerate(LEVELS)}
        job = root("panel-check", "catch", "a2c", 0)
        out = paired(job, (recipes, control, models), True)
        self.assertEqual(len({x["digests"][0] for k, x in out.items() if k != "hoof"}), 1)
        self.assertEqual(len({tuple(out[k]["schedule"]) for k in LEVELS}), 3)
        row = {"result": out, "job": job}
        for name in LEVELS:
            candidate = out[name]
            pilot = deploy(
                job, recipes["a2c"], models[name], info=LEVELS.index(name), detailed=True
            )
            self.assertEqual(candidate["digests"], pilot["digests"])
            self.assertEqual(candidate["schedule"], pilot["schedule"])
            for x, y in zip(candidate["blocks"][:-1], pilot["blocks"][:-1]):
                self.assertEqual(x["evaluation"]["returns"][:8], y["evaluation"]["returns"][:8])
        replayed = replay_row(job, {("a2c", 0): row}, True, 4)
        self.assertEqual(replayed["donor"], 0)
        with self.assertRaises(AssertionError):
            check_same(out["learner"], out["fixed"])
        out["learner"]["cost"]["train"] += 1
        with self.assertRaises(AssertionError):
            check_cost(job, out["learner"], "learner")
