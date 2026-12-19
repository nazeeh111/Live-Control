"""Rerun one live controller, its own schedule and its assigned diagnostic schedule."""

import argparse
import json
from time import process_time

from engine import BLOCKS, RECIPES, TEST
from evaluation import assignments, check_cost, check_same, instruments, trace_hash
from heldout import run_trace
from records import DATA, stream
from test_panel import verify_data, verify_lock
from trials import LEVELS, root, tape


def select(name, task, recipe, indices):
    stage = name + "-" + task
    verify_data(stage)
    selected = {}
    for row in stream(stage):
        j = row["job"]
        if j["recipe"] == recipe and j["unit"] in indices:
            if j != root("test", task, recipe, j["unit"]):
                raise ValueError("wrong seed")
            selected[j["unit"]] = row["result"]
            if len(selected) == len(indices):
                return selected
    raise ValueError("missing schedule")


def rerun(task, recipe, i, tier):
    start = process_time()
    n = verify_lock()["per_cell"]
    proof = json.loads((DATA / "fidelity.json").read_text())
    expected = n * len(TEST) * len(RECIPES) * len(LEVELS)
    if (proof["matched"], proof["mismatches"], proof["matches_per_run"]) != (expected, 0, BLOCKS):
        raise ValueError("missing complete own-seed verification")
    if i not in range(n):
        raise ValueError("recipient out of range")
    j = root("test", task, recipe, i)
    params, _, models = instruments()
    own = select("live", task, recipe, {i})[i][tier]
    live = run_trace(j, params[recipe], models[tier], info=LEVELS.index(tier))
    check_cost(j, live, tier)
    check_same(own, live)
    report = dict(task=task, recipe=recipe, recipient=i, seed=j["seed"], tier=tier)

    def summarize(run):
        return dict(
            schedule=run["schedule"],
            final=run["scores"][-1],
            cost=run["cost"],
            trace_sha256=trace_hash(run),
        )

    report["live"] = summarize(live)
    for name in ("own", "donor"):
        record = select(name, task, recipe, {i})[i]
        if name == "own":
            source, d, group = own, i, None
        else:
            match = assignments(task, recipe, n)[i]
            d, group = match["donor"], match["block"]
            if d == i:
                raise ValueError("assignment has a fixed point")
            source = select("live", task, recipe, {d})[d][tier]
        donor_seed = root("test", task, recipe, d)["seed"]
        if (d, donor_seed, group) != (record["donor"], record["donor_seed"], record["block"]):
            raise ValueError("assignment does not match the released panel")
        result = run_trace(j, params[recipe], tape(source["schedule"]), info=0)
        check_cost(j, result, "schedule")
        if name == "own":
            check_same(live, result)
        archived = record["tiers"][tier]
        if any(result[k] != archived[k] for k in ("schedule", "digests", "scores")):
            raise ValueError("state or score mismatch")
        if trace_hash(result) != archived["trace_sha256"]:
            raise ValueError("episode trace mismatch")
        report[name] = dict(source=d, group=group, **summarize(result))
    report["verified"] = True
    report["total_cpu"] = process_time() - start
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=TEST, default="cart")
    p.add_argument("--recipe", choices=RECIPES, default="a2c")
    p.add_argument("--recipient", type=int, default=0)
    p.add_argument("--tier", choices=LEVELS, default="learner")
    args = p.parse_args()
    print(json.dumps(rerun(args.task, args.recipe, args.recipient, args.tier), indent=2))
