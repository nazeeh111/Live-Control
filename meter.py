"""Measure end-to-end child CPU and elapsed time, including imports and packing."""

import json
from pathlib import Path
import resource
import subprocess
import sys
import time


if __name__ == "__main__":
    allowed = {
        "development": ["develop.py"],
        "test": ["test_panel.py", "run"],
        "deployment": ["test_panel.py", "live"],
        "audit": ["test_panel.py", "audit"],
        "diagnosis": ["test_panel.py", "diagnose"],
    }
    phase = sys.argv[1]
    cmd = allowed[phase]
    path = Path("data") / f"meter-{phase}.jsonl"
    start = time.monotonic()
    result = subprocess.run([sys.executable, "-u", *cmd])
    elapsed = time.monotonic() - start
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    row = dict(
        command=cmd,
        exit=result.returncode,
        elapsed=elapsed,
        user=usage.ru_utime,
        system=usage.ru_stime,
    )
    with path.open("a") as fp:
        fp.write(json.dumps(row, sort_keys=True) + "\n")
    raise SystemExit(result.returncode)
