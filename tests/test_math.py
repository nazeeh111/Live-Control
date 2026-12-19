from pathlib import Path
import os
import subprocess
import unittest


class Native(unittest.TestCase):
    def test_equations(self):
        root = Path(__file__).resolve().parents[1]
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-ffp-contract=off",
                "tests/math.cpp",
                "-o",
                "build/math",
            ],
            check=True,
            cwd=root,
        )
        subprocess.run(["build/math"], check=True, cwd=root)
