"""Independent, standard-library audit of the headline estimates.

This program deliberately imports no experiment or scientific computing module.
Run it on published results or a freshly rebuilt analysis. Analytic standard
errors below are a cross-check. The registered intervals are bootstrap intervals.
"""

import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, variance

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPORT = ROOT / "results"


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_bytes())


def rows(name):
    payload = DATA / (name + ".jsonl.gz")
    if hashlib.sha256(payload.read_bytes()).hexdigest() != read(DATA, name)["sha256"]:
        raise ValueError("invalid payload digest")
    with gzip.open(payload, "rt") as fp:
        for line in fp:
            row = json.loads(line)
            yield row["job"], row["result"]


def same(x, y, label):
    if not math.isclose(x, y, rel_tol=1e-9, abs_tol=2e-9):
        raise AssertionError(f"{label} differs: {x} vs {y}")


def score(task, r, plan):
    spec = plan["task_specs"][task]
    z = (r - spec["lo"]) / (spec["hi"] - spec["lo"])
    return z if plan["scoring"] == "affine" else math.asinh(z) / math.asinh(1.0)


def measures(path):
    # Slow direct definitions to check the vectorized analysis.
    falling = any(
        path[i] - max(path[j], path[j + 1]) >= 0.15 - 1e-14
        and max(path[j], path[j + 1]) <= path[i] - 0.15
        for i in range(8)
        for j in range(i + 1, 9)
    )
    record = {"final": path[-1], "sustained": float(falling)}
    for q in (50, 75):
        hits = [i for i, z in enumerate(path, 1) if z >= q / 100]
        record[f"time{q}"] = 2048 * (min(hits) if hits else 10)
        record[f"miss{q}"] = float(not hits)
    return record


def se(strata):
    return math.sqrt(sum(variance(v) / len(v) for v in strata.values())) / len(strata)


def check_live(plan):
    perf = read(REPORT, "performance")
    feed = read(REPORT, "feedback")
    n = plan["per_cell"]
    changes = Counter()
    primary = defaultdict(list)
    means = defaultdict(list)
    feedback = defaultdict(lambda: defaultdict(list))
    terms = Counter()
    observed = 0
    with (REPORT / "assignments.csv").open(newline="") as fp:
        index = {(d["task"], d["recipe"], int(d["recipient"])): d for d in csv.DictReader(fp)}
    for t in plan["test"]:
        tapes = {}
        totals = defaultdict(list)
        for job, runs in rows("live-" + t):
            r, i = job["recipe"], job["unit"]
            values = {}
            for m, o in runs.items():
                if len(o["blocks"]) != 10:
                    raise ValueError("missing audit")
                z = [score(t, fmean(block["evaluation"]["returns"]), plan) for block in o["blocks"]]
                totals[r, m].append(measures(z))
                values[m] = z[-1]
                terms.update(o["cost"])
                tapes[r, i, m] = (o["schedule"], z[-1], o["digests"], job["seed"])
                observed += 1
            primary[t, r].append(values["learner"] - values["history"])
        for (r, m), samples in totals.items():
            if len(samples) != n:
                raise ValueError("unbalanced cell")
            target = perf["cells"][t + "-" + r]["metrics"][m]
            for k in samples[0]:
                x = fmean(s[k] for s in samples)
                same(x, target[k], k)
                means[m, k].append(x)
            # Replicate each observation five times to include fractional fifths.
            tail = fmean(sorted(s["final"] for s in samples for _ in range(5))[:n])
            same(tail, target["tail20"], "lower tail")
            means[m, "tail20"].append(tail)
        for job, o in rows("own-" + t):
            for m, run in o["tiers"].items():
                a, z, d, seed = tapes[job["recipe"], job["unit"], m]
                if (a, d, seed) != (run["schedule"], run["digests"], o["donor_seed"]):
                    raise ValueError("own tape check failed")
        donors = defaultdict(set)
        grouped = defaultdict(list)
        for job, o in rows("donor-" + t):
            r, i = job["recipe"], job["unit"]
            a = index[t, r, i]
            donor, group = int(a["donor"]), int(a["group"])
            if donor == i or donor != o["donor"] or group != o["block"]:
                raise ValueError("invalid assignment")
            if index[t, r, donor]["group"] != a["group"]:
                raise ValueError("donor outside cluster")
            donors[r].add(donor)
            for m, run in o["tiers"].items():
                if (
                    run["schedule"] != tapes[r, donor, m][0]
                    or o["donor_seed"] != tapes[r, donor, m][3]
                ):
                    raise ValueError("wrong donated tape")
                changes[m] += int(tapes[r, i, m][0] != run["schedule"])
                grouped[r, group, m].append(tapes[r, i, m][1] - score(t, run["final"], plan))
        if any(len(ids) != n for ids in donors.values()) or len(donors) != 2:
            raise ValueError("missing donors")
        for (r, group, m), v in grouped.items():
            if len(v) != 4:
                raise ValueError("broken dependency group")
            feedback[m][t, r].append(fmean(v))
    for (m, k), v in means.items():
        same(fmean(v), perf["methods"][m][k]["estimate"], m + " " + k)
    if len(primary) != 12 or any(len(v) != n for v in primary.values()):
        raise ValueError("incorrect pairing")
    theta = fmean(fmean(v) for v in primary.values())
    same(theta, perf["comparisons"]["learner-history"]["final"]["estimate"], "primary")
    bound = next(
        b
        for b in perf["learned"]["bounds"]
        if b["method"] == "learner" and b["reference"] == "history"
    )
    same(se(primary), bound["se"], "paired standard error")
    for m, strata in feedback.items():
        same(
            fmean(fmean(v) for v in strata.values()), feed[m]["effect"]["estimate"], "donor effect"
        )
        same(changes[m], feed[m]["changed_runs"], "changed schedules")
    if changes["clock"] != 0:
        raise ValueError("clock control failed")
    charged = read(REPORT, "costs")["post_freeze"]["sections"]["live-"]
    for k in ("train", "eval_steps", "critic", "actor", "telemetry", "probe", "updates", "workers"):
        same(terms[k], charged[k], k + " bill")
    same(terms["train"], observed * 20480, "training cap")
    print("Live deployments", observed, "paired final difference", theta, "SE", se(primary))
    print("Donor-block SEs", {m: se(v) for m, v in feedback.items()})


def check_branches(plan):
    report = read(REPORT, "branches")
    choices = {}
    names = ["keep", "slow", "fast", "explore", "restart"]
    with (REPORT / "decisions.csv").open(newline="") as fp:
        for row in csv.DictReader(fp):
            k = int(row["seed"]), int(row["origin"]), row["controller"]
            if k in choices:
                raise ValueError("duplicated parent")
            choices[k] = names.index(row["choice"])
    strata = defaultdict(lambda: defaultdict(list))
    seen = 0
    phases = Counter()
    for job, out in rows("audit"):
        for state in out["parents"]:
            seen += 1
            phases[state["regime"]] += 1
            t = state["t"]
            for m in ("clock", "history", "learner"):
                j = choices.pop((job["seed"], t, m))
                for k, q in (("immediate", 0), ("terminal", -1), ("three", 1), ("lasting", -1)):
                    if k in ("lasting", "three") and t > 7:
                        continue
                    effects = [
                        score(job["task"], rep[j]["raw"][q], plan)
                        - score(job["task"], rep[0]["raw"][q], plan)
                        for rep in state["outcomes"]
                    ]
                    if len(effects) != 4:
                        raise ValueError("missing continuation")
                    strata[k, m][job["task"], job["recipe"], job["unit"] // 3].append(
                        fmean(effects)
                    )
    if choices or seen != plan["audit_per_cell"] * 12 * 3:
        raise ValueError("unmatched branch decision")
    for (h, m), groups in strata.items():
        if any(len(v) != (9 if h in ("immediate", "terminal") else 7) for v in groups.values()):
            raise ValueError("incomplete origin cluster")
        same(
            fmean(fmean(v) for v in groups.values()),
            report["estimates"][h][m]["estimate"],
            "branch",
        )
    print("Origin and horizon checks", seen, dict(phases))


def check_native_receipt():
    """Validate the optional receipt against archive bytes, costs and frozen inputs."""
    if not (REPORT / "native-replay.json").exists():
        return
    receipt = read(REPORT, "native-replay")
    inputs = receipt["evidence"]
    hashes = receipt["audit_row_sha256_in_order"]
    expected = receipt["measurements"]
    if (
        inputs["files"]["build/live.so"] != read(DATA, "freeze")["runtime"]["binary"]
        or inputs["payload"] != read(DATA, "audit")["sha256"]
    ):
        raise ValueError("wrong executable or archive in clean replay")
    for name in ("benchmark.py", "engine.py", "tests/replay_cohort.py"):
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != inputs["files"][name]:
            raise ValueError("changed native replay source")
    if expected["roots"] != len(hashes) or len(hashes) != 48 or expected["reused"]:
        raise ValueError("unexpected replay cohort")
    costs = Counter()
    with gzip.open(DATA / "audit.jsonl.gz", "rb") as fp:
        for i, digest in enumerate(hashes):
            raw = next(fp).rstrip(b"\n")
            row = json.loads(raw)
            if row["index"] != i or hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError("incorrect native replay origin")
            for parent in row["result"]["parents"]:
                for replicate in parent["outcomes"]:
                    for arm in replicate:
                        costs.update(arm["cost"])
    if dict(costs) != expected["verified_costs"] or costs["workers"] != 2880:
        raise ValueError("incomplete native replay receipt")
    print("Matched native replay receipt for", costs["workers"], "continuations")


if __name__ == "__main__":
    spec = read(DATA, "freeze")["specification"]
    check_live(spec)
    check_branches(spec)
    check_native_receipt()
    print("Independent endpoint, tail, timing, grouping and charge checks passed.")
