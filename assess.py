"""Numerical reports for the locked, equal-cell experiment."""

from __future__ import annotations
from collections import Counter
from itertools import combinations
from types import SimpleNamespace
import numpy as np

from engine import TEST, RECIPES, BLOCKS
from records import stream
from trials import LEVELS
from evaluation import METHODS, assignments, trace_hash, instruments
from inference import (
    NAMES,
    resample_metrics,
    resample_mean,
    simultaneous,
    interval,
    score_transform,
    target,
)

CELLS = [(t, r) for t in TEST for r in RECIPES]


def label(task, recipe):
    return task + "-" + recipe


def describe(y, margin, methods=METHODS, identical=()):
    full, boot = resample_metrics(y)
    mean = full.mean(axis=0)
    summary = {}
    comparisons = {}
    for i, m in enumerate(methods):
        summary[m] = {name: interval(mean[i, k], boot[:, i, k]) for k, name in enumerate(NAMES)}
        for j, b in enumerate(methods):
            if i <= j:
                continue
            comparisons[m + "-" + b] = {
                name: interval(mean[i, k] - mean[j, k], boot[:, i, k] - boot[:, j, k])
                for k, name in enumerate(NAMES)
            }

    def ni(family):
        which = [methods.index(m) for m in family]
        return simultaneous(y[:, :, which, -1], boot[:, which, 0], family, margin, identical)

    return dict(
        methods=summary,
        comparisons=comparisons,
        learned=ni(LEVELS),
        all_methods=ni(methods),
        cheapest=next(iter(ni(LEVELS)["eligible"]), None),
        cell_means=full,
    )


def panel_data(n):
    y = np.zeros((len(CELLS), n, len(METHODS), BLOCKS))
    raw_final = np.zeros_like(y[..., 0])
    schedule = np.zeros((*y.shape[:2], len(LEVELS), BLOCKS), dtype=int)
    counts = Counter()
    for task in TEST:
        for row in stream("live-" + task):
            j = row["job"]
            c = CELLS.index((task, j["recipe"]))
            idx = j["unit"]
            counts[c, idx] += 1
            for k, method in enumerate(METHODS):
                out = row["result"][method]
                y[c, idx, k] = out["scores"]
                raw_final[c, idx, k] = out["final"]
                if method in LEVELS:
                    schedule[c, idx, LEVELS.index(method)] = out["schedule"]
    if len(counts) != len(CELLS) * n or max(counts.values()) != 1:
        raise ValueError("missing or duplicate test root")
    return y, raw_final, schedule


def deterministic_tapes(tools):
    """Enumerate input paths for policies whose actions cannot depend on returns."""
    recipes, control, models = tools
    tables = {"fixed": {}, "schedule": {}, "clock": {}}
    for recipe in RECIPES:
        stub = SimpleNamespace(recipe=recipe, hist=[dict(action=0)], **recipes[recipe])
        for _ in range(BLOCKS - 1):
            action, _ = models["clock"](stub)
            stub.hist.append(dict(action=action))
        tables["fixed"][recipe] = [0] * BLOCKS
        tables["schedule"][recipe] = control[recipe]["schedule"]
        tables["clock"][recipe] = [row["action"] for row in stub.hist]
    return tables


def main_results(n, rule, margin):
    z, raw, tapes = panel_data(n)
    y = score_transform(z, rule)
    # Only a proof from deterministic inputs can certify equality for
    # policy classes. We leave other zero-variance comparisons undecided.
    deterministic = deterministic_tapes(instruments())
    for j, (_, recipe) in enumerate(CELLS):
        if not np.all(tapes[j, :, 0] == deterministic["clock"][recipe]):
            raise ValueError("clock sequence differs from its setting-only reconstruction")
    identical = [
        frozenset((m, k))
        for m, k in combinations(deterministic, 2)
        if deterministic[m] == deterministic[k]
    ]
    out = describe(y, margin, identical=identical)
    out["deterministic_tapes"] = deterministic
    cells = out.pop("cell_means")
    idx = METHODS.index("learner")
    prev = METHODS.index("history")
    gap = y[:, :, idx, -1] - y[:, :, prev, -1]
    out["cells"] = {}
    for i, (t, r) in enumerate(CELLS):
        z0, z1 = resample_mean(gap[i][None, :], "cell-" + label(t, r))
        out["cells"][label(t, r)] = dict(
            learner_history=interval(z0, z1),
            raw={m: float(v) for m, v in zip(METHODS, raw[i].mean(axis=0))},
            metrics={m: dict(zip(NAMES, map(float, cells[i, j]))) for j, m in enumerate(METHODS)},
        )
    out["leave_one_task_out"] = {}
    out["task_gaps"] = {}
    for t in TEST:
        flag = np.array([q == t for q, _ in CELLS])
        out["leave_one_task_out"][t] = float(gap[~flag].mean())
        avg, sim = resample_mean(gap[flag], "task-" + t)
        out["task_gaps"][t] = interval(avg, sim)
    out["algorithm_gaps"] = {}
    for r in RECIPES:
        avg, sim = resample_mean(gap[[a == r for _, a in CELLS]], "algorithm-" + r)
        out["algorithm_gaps"][r] = interval(avg, sim)
    out["alternatives"] = {}
    for name, v in (
        ("affine", z),
        ("clipped", np.clip(z, 0.0, 1.0)),
        ("asinh", score_transform(z, "asinh")),
    ):
        est, sim = resample_mean(v[:, :, idx, -1] - v[:, :, prev, -1], "sensitivity")
        out["alternatives"][name] = interval(est, sim)
    out["learning_curve"] = {
        m: y[:, :, j, :].mean(axis=(0, 1)).tolist() for j, m in enumerate(METHODS)
    }
    out["confirmed"] = {}
    for k, m in enumerate(METHODS):
        out["confirmed"][m] = {}
        for goal in (0.5, 0.75):
            a, b = target(y[:, :, k], goal, confirm=True)
            out["confirmed"][m][str(goal)] = dict(time=float(a.mean()), miss=float(b.mean()))
    out["actions"] = {
        m: np.bincount(tapes[:, :, k, 1:].ravel(), minlength=5).tolist()
        for k, m in enumerate(LEVELS)
    }
    out["learner_history_changed_runs"] = int(
        np.any(tapes[:, :, 1] != tapes[:, :, 2], axis=-1).sum()
    )
    out["learner_history_changed_actions"] = int((tapes[:, :, 1] != tapes[:, :, 2]).sum())
    return out


def diagnostic(n, rule):
    diffs = np.full((len(CELLS), n, len(LEVELS)), np.nan)
    live = np.zeros_like(diffs)
    reassigned = np.zeros_like(diffs)
    changes = np.zeros_like(diffs, dtype=int)
    blocks = np.zeros((len(CELLS), n), dtype=int)
    for task in TEST:
        originals = {(x["job"]["recipe"], x["job"]["unit"]): x for x in stream("live-" + task)}
        expected = {r: assignments(task, r, n) for r in RECIPES}
        seen = set()
        for row in stream("donor-" + task):
            j = row["job"]
            r, i = j["recipe"], j["unit"]
            c = CELLS.index((task, r))
            match = expected[r][i]
            d = row["result"]
            if (r, i) in seen or any(d[k] != v for k, v in match.items()) or d["donor"] == i:
                raise ValueError("bad schedule reassignment")
            seen.add((r, i))
            donor = originals[r, d["donor"]]
            recipient = originals[r, i]
            if d["donor_seed"] != donor["job"]["seed"] or j != recipient["job"]:
                raise ValueError("schedule identity mismatch")
            blocks[c, i] = d["block"]
            for k, m in enumerate(LEVELS):
                tape = d["tiers"][m]
                orig = recipient["result"][m]
                if tape["schedule"] != donor["result"][m]["schedule"]:
                    raise ValueError("wrong donor tape")
                changes[c, i, k] = sum(a != b for a, b in zip(tape["schedule"], orig["schedule"]))
                if changes[c, i, k] == 0 and trace_hash(orig) != tape["trace_sha256"]:
                    raise ValueError("identical tape has different trajectory")
                live[c, i, k] = orig["scores"][-1]
                reassigned[c, i, k] = tape["scores"][-1]
                diffs[c, i, k] = live[c, i, k] - reassigned[c, i, k]
    if not np.isfinite(diffs).all() or np.any(changes[:, :, 0]) or np.any(diffs[:, :, 0]):
        raise ValueError("incomplete donation or failed clock control")
    live, reassigned = score_transform(live, rule), score_transform(reassigned, rule)
    diffs = live - reassigned
    grouped = []
    for cell, matches in zip(diffs, blocks):
        if not np.all(np.bincount(matches) == 4):
            raise ValueError("partial dependence block")
        grouped.append(cell[matches.argsort()].reshape(n // 4, 4, len(LEVELS)).mean(axis=1))
    estimate, draws = resample_mean(grouped, "donor")
    report = {}
    for i, m in enumerate(LEVELS):
        report[m] = dict(
            live=float(live[:, :, i].mean()),
            reassigned=float(reassigned[:, :, i].mean()),
            effect=interval(estimate[i], draws[:, i]),
            changed_runs=int((changes[:, :, i] > 0).sum()),
            mean_on_changed=float(diffs[:, :, i][changes[:, :, i] > 0].mean())
            if np.any(changes[:, :, i] > 0)
            else None,
            changed_decisions=int(changes[:, :, i].sum()),
            per_task={t: float(diffs[[t == q for q, r in CELLS], :, i].mean()) for t in TEST},
        )
    report["learner-history"] = interval(estimate[2] - estimate[1], draws[:, 2] - draws[:, 1])
    report["blocks"] = len(CELLS) * n // 4
    return report
