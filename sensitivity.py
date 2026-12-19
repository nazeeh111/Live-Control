"""Exploratory decomposition after completing the primary panel.

No fitting, policy changes, replay selection or simulator calls. Score the
history policy at the actual learner-policy state to hold the past fixed.
"""

import csv
import json
from collections import Counter
from statistics import fmean

import numpy as np

from analyze import report, table
from controller import load
from engine import ACTIONS, RECIPES, ROOT, TEST
from evaluation import METHODS
from inference import interval, resample_mean
from records import DATA, stream
from trials import LEVELS


def bits(seq):
    return "".join(map(str, seq))


def chosen_effects():
    """Compare action forecasts to measured effects at matched origins."""
    with (ROOT / "results/decisions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    selected = {}
    for r in rows:
        key = r["task"], r["recipe"], int(r["triplet"]), int(r["origin"]), r["controller"]
        if key in selected or int(r["triplet"]) != int(r["unit"]) // 3:
            raise ValueError("duplicate decision or broken triplet")
        selected[key] = r
    b = json.loads((ROOT / "results/branches.json").read_text())
    n = b["n_triads"] // (len(TEST) * len(RECIPES))
    if len(selected) != b["n"] * len(LEVELS) or b["n"] != n * 12 * 9:
        raise ValueError("incomplete decision table")
    report = {"scope": "Post hoc decision calibration. Includes the zero value of keep."}
    for last in (7, 9):
        cells = []
        # Match the fixed branch bootstrap's sorted order of cells and triplets.
        for task in sorted(TEST):
            for recipe in sorted(RECIPES):
                triads = []
                for group in range(n):
                    data = []
                    for m in LEVELS:
                        group_values = []
                        for t in range(1, last + 1):
                            d = selected[task, recipe, group, t, m]
                            u, v, a, z = [
                                float(d[k])
                                for k in (
                                    "forecast_1_affine",
                                    "forecast_final_affine",
                                    "paired_1",
                                    "paired_final",
                                )
                            ]
                            values = dict(
                                forecast_next=u,
                                observed_next=a,
                                optimism_next=u - a,
                                forecast_final=v,
                                observed_final=z,
                                optimism_final=v - z,
                                final_minus_next=z - a,
                            )
                            if last == 7:
                                values["observed_third"] = float(d["paired_3"])
                            group_values.append(list(values.values()))
                        data.append(np.mean(group_values, axis=0))
                    triads.append(data)
                cells.append(triads)
        observed, draws = resample_mean(cells, "branch")
        bank = {}
        for i, m in enumerate(LEVELS):
            r = {k: interval(observed[i, j], draws[:, i, j]) for j, k in enumerate(values)}
            reference = b["estimates"]["lasting" if last == 7 else "terminal"][m]
            for k in ("estimate", "low", "high"):
                if abs(reference[k] - r["observed_final"][k]) > 2e-10:
                    raise ValueError("terminal comparison drift")
            bank[m] = r
        report["origins_1_to_" + str(last)] = bank
    return report


def compute():
    perf = json.loads((ROOT / "results/performance.json").read_text())
    averages = {k: {m: d["metrics"][m]["final"] for m in METHODS} for k, d in perf["cells"].items()}
    full = {m: fmean(c[m] for c in averages.values()) for m in METHODS}
    omission = {}
    for key in [*averages, *TEST]:
        keep = [v for k, v in averages.items() if k != key and k.split("-")[0] != key]
        estimates = {m: fmean(y[m] for y in keep) for m in METHODS}
        omission[key] = dict(
            remaining=len(keep),
            means=estimates,
            clock_history=estimates["clock"] - estimates["history"],
            clock_fixed=estimates["clock"] - estimates["fixed"],
            learner_history=estimates["learner"] - estimates["history"],
        )
    models = load(DATA / "models.json.gz")
    stats = {}
    for t in TEST:
        c = {r: Counter() for r in RECIPES}
        hist = {r: {m: Counter() for m in ("history", "learner")} for r in RECIPES}
        for row in stream("live-" + t):
            r = row["job"]["recipe"]
            v = row["result"]
            k = c[r]
            k["seeds"] += 1
            a, b = v["history"], v["learner"]
            k["same_tape"] += a["schedule"] == b["schedule"]
            k["same_final_score"] += a["final"] == b["final"]
            k["same_final_state"] += a["digest"] == b["digest"]
            if a["schedule"] == b["schedule"] and a["digest"] != b["digest"]:
                raise ValueError("same schedule, different state")
            for m in hist[r]:
                hist[r][m][bits(v[m]["schedule"])] += 1
            for j in range(1, 10):
                k["decisions"] += 1
                choice = b["schedule"][j]
                k[ACTIONS[choice]] += 1
                x = b["blocks"][j]["x"]
                k["tape_mismatch"] += a["schedule"][j] != choice
                k["same_state_mismatch"] += models["history"].decide(x)[0] != choice
            for m in v["hoof"]["blocks"]:
                for q in m["metrics"]["candidates"]:
                    k["hoof_batches"] += 1
                    k["hoof_rejected"] += sum(q[3 * i] > v["hoof"]["kl_bound"] for i in range(4))
                    k["hoof_skipped"] += int(q[-1] < 0)
        for r in RECIPES:
            counts = dict(c[r])
            for m in hist[r]:
                leader, freq = hist[r][m].most_common(1)[0]
                counts[m + "_modal_tape"] = leader
                counts[m + "_modal_frequency"] = freq
                counts[m + "_unique_tapes"] = len(hist[r][m])
            stats[t + "-" + r] = counts
            print(
                t,
                r,
                counts["same_tape"],
                counts["same_state_mismatch"],
                counts["learner_modal_tape"],
                flush=True,
            )
    totals = Counter()
    for k, v in stats.items():
        totals.update(
            {
                a: b
                for a, b in v.items()
                if isinstance(b, int) and "modal" not in a and "unique" not in a
            }
        )
    if totals["tape_mismatch"] != perf["learner_history_changed_actions"]:
        raise ValueError("schedule counts differ")
    return dict(
        scope="Post hoc descriptions, fixed trained policies and panel",
        means=full,
        omission=omission,
        decisions=stats,
        totals=dict(totals),
    )


if __name__ == "__main__":
    import sys

    x = compute()
    check = "--check" in sys.argv
    report("sensitivity", x, check)
    report("calibration", chosen_effects(), check)
    table(
        "omissions.csv",
        "omitted remaining_cells clock_history clock_fixed learner_history " + " ".join(METHODS),
        (
            [m, d["remaining"], d["clock_history"], d["clock_fixed"], d["learner_history"]]
            + [d["means"][k] for k in METHODS]
            for m, d in x["omission"].items()
        ),
        check,
    )
    print("Decision totals", x["totals"])
