"""Describe input ranges, actual decision paths and branch noise after freeze.

This supplementary analysis cannot change a controller. It reads the training,
validation and branch banks, never the reassignment or deployment results.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from statistics import fmean, variance

from benchmark import REPS
from controller import FLOAT, load
from engine import ACTIONS, ROOT, norm
from features import KEYS, WIDTH
from records import DATA, atomic, stream


def as_input(x):
    """Trained tree thresholds act on binary32 inputs."""
    return tuple(FLOAT.unpack(FLOAT.pack(v))[0] for v in x)


def ranges(vectors):
    return [(min(col), max(col)) for col in zip(*vectors, strict=True)]


def path_features(tree, x):
    node = tree[0]
    while len(node) == 4:
        j, cut, left, right = node
        yield j
        node = tree[left if x[j] <= cut else right]


def path_counts(x, limits, model):
    """Count actual splits, preserving the distinction between states and paths."""
    a, b = WIDTH["clock"], WIDTH["history"]
    outside = {
        j for j, (v, (low, high)) in enumerate(zip(x, limits, strict=True)) if v < low or v > high
    }
    counts = Counter(
        states=1,
        paths=len(model.trees),
        outside_history=int(any(a <= i < b for i in outside)),
        outside_learner=int(any(i >= b for i in outside)),
    )
    counts.update("outside_" + KEYS[i] + "_feature" for i in outside)
    for tree in model.trees:
        features = set(path_features(tree, x))
        extra = {i for i in features if i >= b}
        counts["access_paths"] += bool(extra)
        counts["out_of_range_paths"] += bool(extra & outside)
        counts.update("queried_" + KEYS[i] for i in features)
    counts["access_states"] = int(counts["access_paths"] > 0)
    return counts


def moments(effects):
    """Observed squared mean = cross-replicate product + estimated mean noise.

    Independent tails conditional on the parent make the cross product
    unbiased for the squared conditional effect. Keep negative estimates.
    """
    n = len(effects)
    d2 = fmean(effects) ** 2
    error = variance(effects) / n
    cross = fmean(a * b for i, a in enumerate(effects) for b in effects[i + 1 :])
    if not math.isclose(d2, cross + error, rel_tol=1e-11, abs_tol=1e-13):
        raise ValueError("replicate moment identity failed")
    return d2, cross, error


def parents(*banks):
    for bank in banks:
        for row in stream(bank):
            for parent in row["result"]["parents"]:
                yield row["job"]["task"], parent


def describe(items, limits, models):
    all_counts = Counter()
    by_task = defaultdict(Counter)
    by_horizon = defaultdict(list)
    for task, p in items:
        x = as_input(p["x"])
        counts = path_counts(x, limits, models["learner"])
        la = models["learner"].decide(x)[0]
        ha = models["history"].decide(x)[0]
        counts["disagreements"] = int(la != ha)
        all_counts.update(counts)
        by_task[task].update(counts)
        reps = p["outcomes"]
        if len(reps) != REPS or len({r[0]["tail"] for r in reps}) != REPS:
            raise ValueError("branch replication mismatch")
        for label, idx in (("next", 0), ("final", -1)):
            for j in range(1, len(ACTIONS)):
                d = [norm(task, r[j]["raw"][idx]) - norm(task, r[0]["raw"][idx]) for r in reps]
                by_horizon[label].append(moments(d))
    values = {}
    for h, triplets in by_horizon.items():
        y2, effect2, noise = map(fmean, zip(*triplets, strict=True))
        values[h] = dict(
            n=len(triplets),
            mean_square=round(y2, 12),
            signal=round(effect2, 12),
            noise=round(noise, 12),
            noise_fraction=round(noise / y2, 12) if y2 else None,
        )
    return dict(overall=all_counts, tasks=by_task, replicated=values)


def analyze():
    train = list(parents("design", "induced", "drops"))
    limits = ranges([as_input(p["x"]) for task, p in train])
    models = load(DATA / "models.json.gz")
    result = dict(
        scope="Exploratory pre-action checkpoint support and replicate moments",
        training_ranges=dict(zip(KEYS, limits, strict=True)),
        splits=Counter(
            KEYS[node[0]] for tree in models["learner"].trees for node in tree if len(node) == 4
        ),
    )
    for bank, data in (
        ("train", train),
        ("validation", parents("validation")),
        ("audit", parents("audit")),
    ):
        result[bank] = describe(data, limits, models)
        s = result[bank]["overall"]
        print(
            bank,
            *(
                f"{k}={s[k]}"
                for k in (
                    "states",
                    "outside_history",
                    "outside_learner",
                    "paths",
                    "access_paths",
                    "out_of_range_paths",
                    "access_states",
                    "disagreements",
                )
            ),
            flush=True,
        )
        print(result[bank]["replicated"], flush=True)
    if result["train"]["overall"]["outside_learner"]:
        raise ValueError("training range mismatch")
    branches = json.loads((ROOT / "results/branches.json").read_text())
    audit = result["audit"]
    if audit["overall"]["disagreements"] != branches["disagreements"]:
        raise ValueError("decision mismatch")
    for label, rmse in zip(("next", "final"), branches["effect_rmse"]["zero"], strict=True):
        if abs(audit["replicated"][label]["mean_square"] - rmse**2) > 1e-11:
            raise ValueError("second moment differs from zero-forecast error")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    dest = ROOT / "results/support.json"
    raw = json.dumps(analyze(), sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"
    if args.check:
        if raw != dest.read_bytes():
            raise ValueError("support results differ")
    else:
        atomic(dest, raw)
