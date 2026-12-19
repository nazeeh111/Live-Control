import contextlib
import gzip
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import records
from engine import Agent
from trials import root


class Recovery(unittest.TestCase):
    def test_resume_validates_before_work(self):
        # Two real jobs. Interrupt at root two and verify root one is reused.
        tasks = [root("check", "catch", "a2c", i) for i in range(2)]
        called = []

        def train(job):
            called.append(job["unit"])
            if len(called) == 2:
                raise InterruptedError("simulated interrupted worker")
            a = Agent(job["task"], job["recipe"], job["seed"], 0.03, 0.01)
            a.train(0)
            return {"hash": a.digest, "score": a.evaluate(486, 8)["score"]}

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(records, "ROOT", Path(d)),
            patch.object(records, "DATA", Path(d) / "data"),
            patch.object(records, "core", return_value={}),
            contextlib.redirect_stdout(io.StringIO()),
        ):

            def run(config=None):
                records.stage("check", tasks, train, config or {}, workers=1)

            with self.assertRaises(InterruptedError):
                run()
            path = Path(d) / "work/journal/check/000000.gz"
            original = path.read_bytes()
            self.assertEqual(records.unpack(gzip.decompress(original))["job"], tasks[0])
            with self.assertRaises(ValueError):
                run({"changed": 1})
            self.assertEqual(called, [0, 1])
            run()
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(called, [0, 1, 1])
            self.assertEqual([r["job"] for r in records.stream("check")], tasks)
            run()
            self.assertEqual(called, [0, 1, 1])
            bundle = records.DATA / "check.jsonl.gz"
            bundle.write_bytes(bundle.read_bytes() + b"damaged")
            with self.assertRaises(ValueError):
                run()
            self.assertEqual(called, [0, 1, 1])
