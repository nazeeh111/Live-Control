"""Reject stale pilot settings even when the recorded returns still parse."""

from copy import deepcopy
import unittest
from unittest.mock import patch

from develop import PILOT
from engine import DEV, RECIPES, canonical
from evaluation import settings, FILES
from records import sha
from test_panel import check_pilot_manifest, registration
from trials import jobs


class Freeze(unittest.TestCase):
    def test_changed_artifacts_stop_registration(self):
        roots = jobs("sizing", DEV, RECIPES, PILOT)
        manifest = dict(
            config=dict(inputs=settings(), detailed=False, n=PILOT),
            keys=sha(canonical(roots)),
            jobs=len(roots),
        )
        check_pilot_manifest(manifest)
        for file in FILES:
            stale = deepcopy(manifest)
            stale["config"]["inputs"]["data/" + file] = "0" * 64
            with (
                self.subTest(file=file),
                patch("test_panel.verify_data", return_value={"manifest": stale}),
            ):
                with self.assertRaisesRegex(ValueError, "sizing pilot and current policies"):
                    registration()
        shorter = deepcopy(manifest)
        shorter["keys"] = sha(canonical(roots[:-1]))
        with self.assertRaisesRegex(ValueError, "pilot root plan"):
            check_pilot_manifest(shorter)
