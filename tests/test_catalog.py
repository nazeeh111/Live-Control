"""The searchable positions must identify real, restorable checkpoints."""

import unittest

from catalog import checkpoint
from control import inspect_point
from controller import load
from engine import Agent, canonical
from records import DATA


class CheckpointIndex(unittest.TestCase):
    def test_example_is_one_development_observation(self):
        point = checkpoint("example", 0, 0)
        self.assertEqual(point, checkpoint("design", 1, 0))
        a = Agent.load(canonical(point["state"]))
        self.assertEqual((a.task, a.recipe, len(a.hist)), ("catch", "ppo", 3))

    def test_screened_state_and_absent_positions(self):
        point = checkpoint("drops", 43, 0)
        self.assertEqual((point["regime"], point["t"]), ("unstable", 2))
        with self.assertRaisesRegex(ValueError, "no such origin"):
            checkpoint("drops", 43, 1)
        with self.assertRaisesRegex(ValueError, "no such origin"):
            checkpoint("drops", 0, 0)
        with self.assertRaisesRegex(ValueError, "negative"):
            checkpoint("design", -1, 0)
        with self.assertRaisesRegex(ValueError, "no such record"):
            checkpoint("example", 1, 0)

    def test_released_choices(self):
        models = load(DATA / "models.json.gz")
        decisions = {k: inspect_point("example", 0, 0, m) for k, m in models.items()}
        self.assertEqual(len({v["checkpoint"] for v in decisions.values()}), 1)
        self.assertEqual(
            {k: v["action"] for k, v in decisions.items()},
            {"clock": "restart", "history": "keep", "learner": "keep"},
        )
