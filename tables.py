"""Populate article tables directly from verified analysis JSON."""

import argparse
import json

from engine import BLOCKS, RECIPES, ROOT, TEST
from evaluation import METHODS
from records import stream
from trials import LEVELS

LABEL = {
    "fixed": "Unchanged",
    "schedule": "Tuned schedule",
    "rule": "Reactive rule",
    "hoof": "HOOF",
    "clock": "Clock",
    "history": "History",
    "learner": "Learner",
    "learner-history": "Learner $-$ history",
    "split_replicates": "Split trials",
}
TASK = {
    "cart": "CartPole",
    "acrobot": "Acrobot",
    "cards": "Blackjack",
    "traffic": "Traffic",
    "mountain": "MountainCar",
    "pendulum": "Pendulum",
}
PAPER = ROOT / "paper"


def read(name):
    return json.loads((ROOT / name).read_text())


def write(name, lines, check):
    content = "\n".join(lines) + "\n"
    dest = PAPER / (name + ".tex")
    if check:
        if dest.read_text() != content:
            raise ValueError("Different table " + name)
    else:
        dest.write_text(content)


def r(*cells):
    return " & ".join(cells) + r" \\"


def val(x, d=2):
    rounded = round(float(x), d)
    return f"{rounded + 0.0:.{d}f}"


def point(x, d=2, mul=100):
    return "$" + val(x["estimate"] * mul, d) + "$"


def ci(x, d=2, mul=100):
    if x["degenerate"]:
        return "$" + val(x["estimate"] * mul, d) + r"^{\dagger}$"
    return (
        "$"
        + val(x["estimate"] * mul, d)
        + r"\;["
        + val(x["low"] * mul, d)
        + ", "
        + val(x["high"] * mul, d)
        + "]$"
    )


def thousands(n):
    return f"{n:,}".replace(",", r"\,")


def facts(check):
    sizing = read("data/sizing-plan.json")
    models = read("data/models.json")
    n = sizing["n"]
    count = sum(len(x["result"]["parents"]) for x in stream("drops"))
    frac = 100 * sizing["extremes"]
    decision = (
        "The affine rule was retained."
        if sizing["transform"] == "affine"
        else "The pilot triggered the inverse hyperbolic sine transformation."
    )
    txt = "The observed extreme fraction was " + val(frac, 2) + r"\%. " + decision
    values = {
        "NumSeeds": str(n),
        "NumDrops": str(count),
        "NumTrainStates": thousands(models["train"]),
        "NumUnits": thousands(sizing["test_seeds"]),
        "NumTrials": thousands(sizing["test_seeds"] * 7),
        "NumReplays": thousands(sizing["test_seeds"] * 3),
        "PilotSD": val(sizing["worst_sd"], 4),
        "PilotScale": txt,
    }
    write("facts", [r"\newcommand{\%s}{%s}" % (k, v) for k, v in values.items()], check)


def outcomes(panel, check):
    rows = []
    for m in METHODS:
        x = panel["methods"][m]
        rows.append(
            r(
                LABEL[m],
                ci(x["final"], 3, 1),
                point(x["sustained"], 1),
                point(x["tail20"], 3, 1),
                point(x["time50"], 1, 0.001),
                point(x["miss50"], 1),
                point(x["time75"], 1, 0.001),
                point(x["miss75"], 1),
            )
        )
    write("outcomes", rows, check)
    raw = []
    for i, t in enumerate(TEST):
        if i:
            raw.append(r"\addlinespace[2pt]")
        for recipe in RECIPES:
            cell = panel["cells"][t + "-" + recipe]["raw"]
            fmt = 3 if t == "cards" else 1
            raw.append(
                r(
                    TASK[t] if recipe == RECIPES[0] else "",
                    recipe.upper(),
                    *["$" + val(cell[m], fmt) + "$" for m in METHODS],
                )
            )
    write("raw", raw, check)
    ni = []
    for m in LEVELS:
        row = []
        for fam in ("learned", "all_methods"):
            comp = [d for d in panel[fam]["bounds"] if d["method"] == m]
            if any(x["lower"] is None for x in comp):
                row.extend(["--", "Unresolved"])
            else:
                worst = min(comp, key=lambda x: x["lower"])
                row.extend([LABEL[worst["reference"]], "$" + val(worst["lower"] * 100, 2) + "$"])
        ni.append(r(LABEL[m], *row))
    write("bounds", ni, check)


def branches(b, check):
    lines = []
    for m in (*LEVELS, "learner-history", "split_replicates"):
        if m in ("learner-history", "split_replicates"):
            lines.append(r"\midrule")
        lines.append(
            r(LABEL[m], *[ci(b["estimates"][h][m]) for h in ("immediate", "terminal", "lasting")])
        )
    write("branch_values", lines, check)
    loss = []
    for m in (*LEVELS, "zero"):
        v = b["effect_rmse"][m]
        if m == "zero":
            loss.append(r("Predict zero", val(100 * v[0]), val(100 * v[1]), "--", "--"))
        else:
            loss.append(
                r(
                    LABEL[m],
                    val(100 * v[0]),
                    val(100 * v[1]),
                    *[ci(x, 2, 10000) for x in b["excess_mse"][m]],
                )
            )
    write("forecast", loss, check)

    names = {
        "early": "First block",
        "learning": "Learning",
        "plateau": "Plateau",
        "unstable": "Unstable",
        "drift": "Drift",
    }
    groups = []
    for field, labels in (
        ("regime", names),
        ("source", {k: LABEL[k] for k in ("fixed", *LEVELS)}),
    ):
        heading = "Training phase" if field == "regime" else "Collection policy"
        groups.append(r"\multicolumn{8}{@{}l}{\emph{" + heading + r"}} \\")
        values = b["groups"][field]
        if set(values) - set(labels) or sum(v["n"] for v in values.values()) != b["n"]:
            raise ValueError("unrecognized branch stratum")
        for key, label in labels.items():
            if key in values:
                data = values[key]
                groups.append(
                    r(
                        label,
                        str(data["n"]),
                        *[
                            "$" + val(data[h][m] * 100) + "$"
                            for h in ("immediate", "terminal")
                            for m in LEVELS
                        ],
                    )
                )
        if field == "regime":
            groups.append(r"\midrule")
    write("conditional", groups, check)


def input_support(s, check):
    rows = []
    for key, label in (("train", "Fitting"), ("validation", "Validation"), ("audit", "Held out")):
        c = s[key]["overall"]
        noise = s[key]["replicated"]
        rows.append(
            r(
                label,
                thousands(c["states"]),
                str(c["outside_history"]),
                str(c["outside_learner"]),
                val(100 * c["access_paths"] / c["paths"], 1),
                val(100 * c["out_of_range_paths"] / c["paths"], 1),
                val(100 * noise["next"]["noise_fraction"], 1),
                val(100 * noise["final"]["noise_fraction"], 1),
            )
        )
    write("range_counts", rows, check)


def diagnosis(panel, summary, n, check):
    lines = []
    for m in LEVELS:
        x = summary[m]
        changed = x["changed_runs"]
        acts = sum(panel["actions"][m][1:])
        lines.append(
            r(
                LABEL[m],
                val(100 * acts / (n * (BLOCKS - 1)), 1),
                val(100 * changed / n, 1),
                val(100 * x["changed_decisions"] / (n * (BLOCKS - 1)), 1),
                "$" + val(x["live"], 3) + "$",
                "$" + val(x["reassigned"], 3) + "$",
                ci(x["effect"]),
            )
        )
    write("feedback", lines, check)
    # Each task contributes two equally weighted 128-seed cells.
    decisions = read("results/sensitivity.json")["decisions"]
    task_rows = []
    for task in TEST:
        counts = [decisions[task + "-" + r] for r in RECIPES]
        matches = sum(c["same_tape"] for c in counts)
        mismatch = sum(c["same_state_mismatch"] for c in counts)
        num_decisions = sum(c["decisions"] for c in counts)
        task_rows.append(
            r(
                TASK[task],
                ci(panel["task_gaps"][task]),
                "$" + val(100 * panel["leave_one_task_out"][task]) + "$",
                str(matches),
                val(100 * mismatch / num_decisions, 2),
                *[
                    "$" + val(100 * summary[m]["per_task"][task]) + "$"
                    for m in ("history", "learner")
                ],
            )
        )
    write("task_diagnostics", task_rows, check)


def charges(cost, check):
    rows = []
    for m in METHODS:
        x = cost["mean_deployment"][m]
        rows.append(
            r(
                LABEL[m],
                val(x["actor"] / 1000, 1),
                val(x["probe"] / 1000, 1),
                val(x["telemetry"] / 1000, 1),
                val(x["eval_steps"] / 1000, 1),
                val(x["train_cpu"] * 1000, 1),
                val(x["decision_cpu"] * 1000, 2),
                val(x["eval_cpu"] * 1000, 1),
                val(x["including_shared"] * 1000, 1),
            )
        )
    write("resources", rows, check)
    post = cost["post_freeze"]
    pieces = post["sections"]
    recovered = read("results/economics.json")["interruption"]
    donor = dict(pieces["donor-"])
    test = dict(post["total"])
    if recovered:
        # The pre-interruption prefix did not reach the stage pool timer.
        donor["cpu"] += recovered["first_retained_worker_cpu"]
        test["cpu"] = recovered["known_test_cpu"]
    stages = []
    scopes = [
        ("Development", cost["development"]["total"]),
        ("Live", pieces["live-"]),
        ("Branches", pieces["audit"]),
        ("Source replay", pieces["own-"]),
        ("Reassigned", donor),
        ("All test work", test),
    ]
    for name, v in scopes:
        if name in ("Live", "All test work"):
            stages.append(r"\midrule")
        stages.append(
            r(
                name,
                thousands(v["workers"]),
                *[
                    val(v[k] / 1e6, 1)
                    for k in ("train", "eval_steps", "actor", "critic", "probe", "telemetry")
                ],
                val(v["cpu"], 1),
            )
        )
    write("stages", stages, check)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--facts-only", action="store_true")
    opts = p.parse_args()
    facts(opts.check)
    if opts.facts_only:
        return
    panel = read("results/performance.json")
    outcomes(panel, opts.check)
    branches(read("results/branches.json"), opts.check)
    input_support(read("results/support.json"), opts.check)
    diagnosis(
        panel,
        read("results/feedback.json"),
        read("data/sizing-plan.json")["test_seeds"],
        opts.check,
    )
    charges(read("results/costs.json"), opts.check)


if __name__ == "__main__":
    main()
