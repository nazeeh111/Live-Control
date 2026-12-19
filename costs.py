"""Account for all simulator, gradient, candidate and evaluation work.

The aggregate process ledger includes journal packing, native work and worker
pool overhead. Paired active CPU differences use each run's thread timer.
"""

from __future__ import annotations
from collections import Counter, defaultdict
import json
import math

import numpy as np

from engine import TEST, RECIPES, STEPS, BLOCKS
from records import DATA, stream
from evaluation import METHODS
from trials import LEVELS
from inference import interval, resample_mean

FIELDS = (
    "train",
    "actor",
    "critic",
    "updates",
    "probe",
    "boot",
    "telemetry",
    "eval_steps",
    "eval_episodes",
    "workers",
)
DEVELOP = ("recipes", "baselines", "design", "induced", "drops", "validation", "sizing")
LATER = ("audit",) + tuple(a + "-" + t for a in ("live", "own", "donor") for t in TEST)


def read(name):
    return json.loads((DATA / (name + ".json")).read_text())


def ledger(cost):
    return {k: int(cost.get(k, 0)) for k in FIELDS}


def stage_rows(name, result):
    if name in ("design", "induced", "drops", "validation", "audit"):
        yield "parent", result["cost"]
        for p in result["parents"]:
            for rep in p["outcomes"]:
                for i, a in enumerate(rep):
                    yield "branch" + str(i), a["cost"]
    elif name == "recipes":
        for run in result:
            yield "search", run["cost"]
    elif name.startswith(("donor-", "own-")):
        for method, run in result["tiers"].items():
            yield method, run["cost"]
    else:
        for method, run in result.items():
            yield method, run["cost"]


def summarize(name):
    receipt = read(name)
    costs = Counter()
    thread = 0.0
    by_method = defaultdict(Counter)
    for row in stream(name):
        thread += row["cpu"]
        for label, c in stage_rows(name, row["result"]):
            costs.update(ledger(c))
            by_method[label].update(c)
    pool = sum(x["cpu"] for x in receipt["attempts"])
    wall = sum(x["wall"] for x in receipt["attempts"])
    return (
        dict(
            **costs,
            roots=receipt["manifest"]["jobs"],
            cpu=pool + receipt["packing_cpu"],
            active_cpu=thread,
            packing_cpu=receipt["packing_cpu"],
            wall=wall,
            pool_size=max(x["workers"] for x in receipt["attempts"]),
        ),
        {k: dict(v) for k, v in by_method.items()},
    )


def meter(name):
    path = DATA / f"meter-{name}.jsonl"
    if not path.exists():
        return None
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    return dict(
        cpu=sum(x["user"] + x["system"] for x in lines),
        elapsed=sum(x["elapsed"] for x in lines),
        attempts=len(lines),
        exit_codes=[x["exit"] for x in lines],
    )


def calibration():
    original = read("smoke")
    replay = read("scale-check")
    costs = Counter()
    for r in replay["rows"]:
        costs.update(ledger(r["cost"]))
    return dict(
        **{k: 2 * v for k, v in costs.items()},
        cpu=original["timing"][-1][-2] + original["fit_check_cpu"] + replay["cpu"],
        roots=10,
        repeat=2,
    )


def combine(stages, names):
    total = Counter()
    for name in names:
        total.update(ledger(stages[name]))
    total["cpu"] = sum(stages[k]["cpu"] for k in names)
    return dict(total)


def development():
    stages = {"exploratory": calibration(), "rehearsal": read("rehearsal")}
    for name in DEVELOP:
        stages[name] = summarize(name)[0]
    for k in ("initial", "models"):
        x = read(k)
        stages["fit-" + k] = {"cpu": x["cpu"], "wall": x["wall"]}
    # The process meter starts at verification of the completed design bank.
    # Charge also loading imports and selection work outside worker stages.
    end_to_end = meter("development")
    measured = sum(
        stages[k]["cpu"]
        for k in ("fit-initial", "induced", "drops", "validation", "fit-models", "sizing")
    )
    residual = max(0.0, end_to_end["cpu"] - measured) if end_to_end else 0.0
    stages["setup_and_selection"] = {"cpu": residual}
    total = combine(stages, list(stages))
    return dict(stages=stages, total=total, meter=end_to_end)


def crossing(cost, saving):
    return int(math.ceil(cost / saving)) if saving > 0.0 else None


def compute_report(panel):
    dev = development()
    stages = {}
    charged = defaultdict(Counter)
    for name in LATER:
        stage, methods = summarize(name)
        stages[name] = stage
        if name.startswith("live-"):
            for m, c in methods.items():
                charged[m].update(c)
    meters = [m for m in [meter(n) for n in ("test", "deployment", "audit", "diagnosis")] if m]
    total = combine(stages, LATER)
    total["cpu"] = max(total["cpu"], sum(m["cpu"] for m in meters))
    sections = {
        k: combine(stages, [name for name in stages if name.startswith(k)])
        for k in ("audit", "live-", "own-", "donor-")
    }
    n = sections["live-"]["workers"] // len(METHODS)
    if not all(c["workers"] == n for c in charged.values()):
        raise ValueError("missing deploy costs")
    averages = {m: {k: v / n for k, v in c.items()} for m, c in charged.items()}
    shared = (sections["live-"]["cpu"] - sum(c["cpu"] for c in charged.values())) / (
        len(METHODS) * n
    )
    for method, c in averages.items():
        c["shared_cpu"] = shared
        c["including_shared"] = c["cpu"] + shared
        c["other_cpu"] = c["cpu"] - c["eval_cpu"] - c["decision_cpu"] - c["train_cpu"]
        if c["train"] != STEPS * BLOCKS:
            raise ValueError("mismatched simulator caps")
    # Keep seeds paired also for the uncertainty of measured CPU savings.
    cpu = defaultdict(list)
    for t in TEST:
        for row in stream("live-" + t):
            r = row["job"]["recipe"]
            cpu[t, r].append([row["result"][m]["cost"]["cpu"] for m in METHODS])
    samples = np.asarray([cpu[t, r] for t in TEST for r in RECIPES])
    mu, sim = resample_mean(samples, "cpu")
    crossings = {}
    ni = panel["all_methods"]["bounds"]
    for m in LEVELS:
        i = METHODS.index(m)
        crossings[m] = {}
        for ref in METHODS[:4]:
            j = METHODS.index(ref)
            saving = interval(mu[j] - mu[i], sim[:, j] - sim[:, i])
            ok = next(b["passes"] for b in ni if b["method"] == m and b["reference"] == ref)
            # The same per-run charge for shared output handling cancels.
            d = dev["total"]["cpu"]
            at = crossing(d, saving["estimate"])
            t = panel["methods"]
            early = t[ref]["time75"]["estimate"] - t[m]["time75"]["estimate"]
            crossings[m][ref] = dict(
                cpu_saving=saving,
                meets_return_margin=ok,
                cpu_runs=at,
                qualified_cpu_runs=at if ok and saving["low"] > 0 else None,
                cpu_runs_interval=[crossing(d, saving["high"]), crossing(d, saving["low"])],
                train_runs=None,
                restricted_train_saving=early,
                restricted_train_runs=crossing(dev["total"]["train"], early),
            )
    return dict(
        development=dev,
        post_freeze=dict(stages=stages, sections=sections, total=total, process_meters=meters),
        mean_deployment=averages,
        deployments_per_method=n,
        break_even=crossings,
    )
