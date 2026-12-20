"""Hard-stop recovery keeps the measured components disjoint from allowances."""

import unittest
from copy import deepcopy

from overhead import resumed_charges


class RecoveryCosts(unittest.TestCase):
    def setUp(self):
        self.post = {
            "process_meters": [{"cpu": 17.0, "exit_codes": [0]}],
            "stages": {
                "live": {"cpu": 30.0},
                "donor-first": {"cpu": 10.0, "active_cpu": 8.0, "packing_cpu": 1.0, "roots": 5},
                "donor-traffic": {"cpu": 7.0},
                "donor-last": {"cpu": 6.0, "active_cpu": 5.0, "packing_cpu": 0.5, "roots": 5},
            },
        }

    def recover(self, post):
        return resumed_charges(
            post, ["live", "donor-first"], "donor-traffic", [1.0, 1.5], [1.0, 1.5, 2.0, 0.8], 2
        )

    def test_no_duplicate_charge(self):
        data = self.recover(self.post)
        self.assertEqual(data["known_test_cpu"], 30 + 10 + 2.5 + 17)
        self.assertEqual(data["restart_outside_stages_cpu"], 4)
        self.assertEqual(data["allowance_first_journaling_cpu"], 0.4)
        self.assertEqual(data["allowance_inflight_cpu"], 4)
        self.assertAlmostEqual(data["test_cpu_with_allowances"], 59.5 + 4 + 0.4 + 4)

    def test_incompatible_timers_rejected(self):
        for replacement in (
            [{"cpu": 11, "exit_codes": [0]}],
            [{"cpu": 17, "exit_codes": [1, 0]}],
            [],
        ):
            with self.subTest(meters=replacement):
                post = deepcopy(self.post)
                post["process_meters"] = replacement
                with self.assertRaises(ValueError):
                    self.recover(post)
