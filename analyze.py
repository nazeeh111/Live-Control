"""Rebuild tables, scores and dependency-aware inference from the released traces."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json

import numpy as np

from assess import main_results, diagnostic
from branch_analysis import analyze_branches
from costs import compute_report
from engine import ACTIONS, ROOT, STEPS, TEST, RECIPES
from evaluation import METHODS, verify_fidelity
from inference import NAMES
from records import atomic, stream
from test_panel import verify_data, verify_lock
from trials import LEVELS

OUT = ROOT / "results"


def write(path, data, check):
    if check:
        if not path.exists() or path.read_bytes() != data:
            raise ValueError(f"recomputed output differs from {path.name}")
    else:
        atomic(path, data)


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float):
        return round(x, 12)
    return x


def report(name, obj, check):
    b = json.dumps(clean(obj), allow_nan=False, indent=2, sort_keys=True).encode() + b"\n"
    write(OUT / (name + ".json"), b, check)


def table(name, columns, rows, check):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns.split())
    for row in rows:
        writer.writerow(clean(row))
    data = buf.getvalue().encode()
    if name.endswith(".gz"):
        data = gzip.compress(data, compresslevel=6, mtime=0)
        if check:
            if gzip.decompress((OUT / name).read_bytes()) != gzip.decompress(data):
                raise ValueError("different table " + name)
            return
    write(OUT / name, data, check)


def outputs(check, n):
    schedules, receivers, traces = [], [], []
    for task in TEST:
        live = stream("live-" + task)
        donors = stream("donor-" + task)
        for x, y in zip(live, donors, strict=True):
            job = x["job"]
            ident = [task, job["recipe"], job["unit"], job["seed"]]
            d = y["result"]
            receivers.append(ident + [d["block"], d["donor"], d["donor_seed"]])
            for m in METHODS:
                run = x["result"][m]
                sequence = (
                    "".join(
                        str(int(rec[-1])) if rec[-1] >= 0 else "x"
                        for b in run["blocks"]
                        for rec in b["metrics"]["candidates"]
                    )
                    if m == "hoof"
                    else "".join(map(str, run["schedule"]))
                )
                schedules.append(
                    ident + [m, "batch-scale" if m == "hoof" else "block-action", sequence]
                )
                for i, b in enumerate(run["blocks"], start=1):
                    ev, c = b["evaluation"], b["charge"]
                    traces.append(
                        ident
                        + [
                            m,
                            i,
                            i * STEPS,
                            ev["mean"],
                            ev["score"],
                            ev["steps"],
                            len(ev["returns"]),
                            c["actor"],
                            c["critic"],
                            c["probe"],
                            c["telemetry"],
                            c["train_cpu"],
                            c["eval_cpu"],
                            c["decision_cpu"],
                            run["digests"][i - 1],
                        ]
                    )
    table("assignments.csv", "task recipe recipient seed group donor donor_seed", receivers, check)
    table("schedules.csv", "task recipe unit seed method unit_of_change codes", schedules, check)
    table(
        "traces.csv.gz",
        "task recipe unit seed method block train_steps raw_mean affine_mean "
        "audit_steps audit_episodes actor_examples critic_examples probe_forwards "
        "telemetry_forwards train_cpu eval_cpu decision_cpu state_sha256",
        traces,
        check,
    )


def branch_table(rows, check):
    def generate():
        for r in rows:
            for i, m in enumerate(LEVELS):
                a = int(r["choices"][i])
                u, v = (0.0, 0.0) if not a else r["forecast"][i, a - 1]
                measured = r["measured"]
                yield [
                    r["task"],
                    r["recipe"],
                    r["unit"],
                    r["unit"] // 3,
                    r["seed"],
                    r["t"],
                    r["regime"],
                    r["source"],
                    m,
                    ACTIONS[a],
                    u,
                    v,
                    measured["immediate"][i],
                    measured["terminal"][i],
                    measured["three"][i] if "three" in measured else None,
                ]

    table(
        "decisions.csv",
        "task recipe unit triplet seed origin regime source controller choice "
        "forecast_1_affine forecast_final_affine paired_1 paired_final paired_3",
        generate(),
        check,
    )


def summary_table(panel, check):
    table(
        "performance.csv",
        "method measure mean lower_95 upper_95 degenerate",
        (
            [m, k, s["estimate"], s["low"], s["high"], s["degenerate"]]
            for m in METHODS
            for k, s in panel["methods"][m].items()
        ),
        check,
    )
    table(
        "cells.csv",
        "task recipe method raw_final " + " ".join(NAMES),
        (
            [t, r, m, cell["raw"][m]] + [cell["metrics"][m][k] for k in NAMES]
            for t in TEST
            for r in RECIPES
            for cell in [panel["cells"][t + "-" + r]]
            for m in METHODS
        ),
        check,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check", action="store_true", help="compare to shipped tables without replacing"
    )
    args = p.parse_args()
    lock = verify_lock()
    n, rule = lock["per_cell"], lock["scoring"]
    for name in ["audit"] + [s + t for s in ["live-", "own-", "donor-"] for t in TEST]:
        verify_data(name)
    print("verified own replays", verify_fidelity(n), flush=True)
    result = main_results(n, rule, lock["margin"])
    print("primary", result["comparisons"]["learner-history"]["final"], flush=True)
    report("performance", result, args.check)
    summary_table(result, args.check)
    rows, branches = analyze_branches(rule)
    report("branches", branches, args.check)
    branch_table(rows, args.check)
    report("feedback", diagnostic(n, rule), args.check)
    outputs(args.check, n)
    report("costs", compute_report(result), args.check)
    print("analysis verified" if args.check else "tables written to results/")


if __name__ == "__main__":
    main()
