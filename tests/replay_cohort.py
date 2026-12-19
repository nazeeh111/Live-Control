"""Optional native replay across all test cells. Run from the repository root.

PYTHONPATH=. python3 tests/replay_cohort.py
PYTHONPATH=. python3 tests/replay_cohort.py --all

By default check all four collection policies once in each task and recipe.
Work is serial. Receipts in work/ are keyed by payload, executable and checker.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import process_time

from benchmark import REPS, continuation
from engine import ACTIONS, RECIPES, ROOT, TEST, Agent, canonical
from records import sealed, sha, signature, stream
from test_panel import verify_data, verify_lock
from trials import jobs


def replay_root(row):
    costs = Counter()
    for parent in row["result"]["parents"]:
        frame = canonical(parent["state"])
        a = Agent.load(frame)
        if a.dump() != frame:
            raise ValueError("could not load original state")
        for rep in range(REPS):
            for index, name in enumerate(ACTIONS):
                actual = continuation(a, index, rep)
                expected = parent["outcomes"][rep][index]
                if actual != expected or a.dump() != frame:
                    where = (row["index"], parent["t"], rep, name)
                    mismatch = sorted(k for k in actual if expected[k] != actual[k])
                    raise ValueError(f"native mismatch at {where}, fields {mismatch}")
                costs.update(actual["cost"])
    if costs["workers"] != 3 * REPS * len(ACTIONS):
        raise ValueError("incorrect number of continuations")
    return dict(costs=dict(costs), row_sha256=sha(canonical(row)))


def check(all_roots):
    start = process_time()
    spec = verify_lock()
    archive = verify_data("audit")
    identity = dict(
        payload=archive["sha256"],
        files=signature(
            [
                Path(__file__).resolve(),
                ROOT / "build/live.so",
                ROOT / "engine.py",
                ROOT / "benchmark.py",
            ]
        ),
    )
    folder = ROOT / "work" / "native-replay" / sha(canonical(identity))
    sealed(folder / "manifest.json", identity)
    count = spec["audit_per_cell"] if all_roots else 4
    planned = jobs("audit", TEST, RECIPES, count)
    total = Counter()
    n = reused = 0
    for job, row in zip(planned, stream("audit")):
        if job != row["job"] or row["index"] != n:
            raise ValueError("misordered audit lineage")
        path = folder / f"{n:04}.json"
        if path.exists():
            result = json.loads(path.read_bytes())
            if result["row_sha256"] != sha(canonical(row)):
                raise ValueError("receipt no longer identifies this root")
            reused += 1
        else:
            result = replay_root(row)
            sealed(path, result)
        n += 1
        total.update(result["costs"])
        if n % (len(TEST) * len(RECIPES)) == 0:
            print(n, "roots,", total["workers"], "continuations verified", flush=True)
    if n != len(planned) or total["workers"] != n * 3 * REPS * len(ACTIONS):
        raise ValueError("incomplete native replay")
    print(
        json.dumps(
            dict(roots=n, reused=reused, verified_costs=total, current_cpu=process_time() - start),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--all", action="store_true", help="check every held-out benchmark root")
    check(cli.parse_args().all)
