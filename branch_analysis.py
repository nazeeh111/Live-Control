"""Evaluate the frozen map on disjoint states, using every action replicate."""

from __future__ import annotations
from collections import Counter, defaultdict
import numpy as np

from engine import ACTIONS, SPEC, Agent, canonical
from features import observe, phase
from controller import load
from benchmark import deltas
from records import DATA, stream
from inference import score_transform, resample_mean, interval
from trials import LEVELS

HEADS = ("immediate", "terminal", "three", "lasting")
LABELS = (*LEVELS, "split_replicates")
REGIMES = ("early", "learning", "plateau", "unstable", "drift")


def branch_rows(record, models, rule):
    task = record["job"]["task"]
    for p in record["result"]["parents"]:
        agent = Agent.load(canonical(p["state"]))
        if (
            agent.task != task
            or agent.seed != record["job"]["seed"]
            or len(agent.hist) != p["t"]
            or phase(agent) != p["regime"]
            or observe(agent, "learner") != p["x"]
        ):
            raise ValueError("bad branch metadata")
        # Decisions are produced before consulting any outcomes.
        pred = [models[k](agent) for k in LEVELS]
        raw = np.asarray([[x["raw"] for x in row] for row in p["outcomes"]])
        z = (raw - SPEC[task]["lo"]) / (SPEC[task]["hi"] - SPEC[task]["lo"])
        z = score_transform(z, rule)
        effects = z - z[:, 0:1, :]
        mean = effects.mean(axis=0)
        forecast = np.asarray([r[1] for r in pred]).reshape(len(pred), 4, 2)
        choices = np.array([r[0] for r in pred])
        values = mean[choices]
        # Finite-replication reference. Never use a replicate both to choose
        # an action and to score that choice, and never deploy these actions.
        half = np.array_split(effects, 2)
        cross = []
        for i in range(2):
            x = half[i].mean(axis=0)
            j = np.argmax(0.25 * x[:, 0] + 0.75 * x[:, -1])
            cross.append(half[1 - i][:, j, :].mean(axis=0))
        values = np.vstack([values, np.mean(cross, axis=0)])
        measured = {"immediate": values[:, 0], "terminal": values[:, -1]}
        if p["t"] <= 7:
            measured.update(three=values[:, 1], lasting=values[:, -1])
        # Frozen targets are affine. Keep predictive checks on that scale.
        affine = np.array(deltas(task, p["outcomes"])).reshape(4, 2)
        if not np.array_equal(affine.flatten(), np.array(p["y"])):
            raise ValueError("changed branch training target")
        yield dict(
            task=task,
            recipe=agent.recipe,
            unit=record["job"]["unit"],
            seed=agent.seed,
            t=p["t"],
            regime=p["regime"],
            source=record["result"]["behavior"],
            choices=choices,
            measured=measured,
            all_effects=mean,
            forecast=forecast,
            affine=affine,
        )


def summarize_branches(rows):
    reports = {}
    triads = defaultdict(list)
    actions = {m: Counter() for m in LEVELS}
    for r in rows:
        triads[r["task"], r["recipe"], r["unit"] // 3].append(r)
        for m, j in zip(LEVELS, r["choices"]):
            actions[m][ACTIONS[j]] += 1
    if not triads or not all(
        sorted(r["t"] for r in group) == list(range(1, 10)) for group in triads.values()
    ):
        raise ValueError("unbalanced origin groups")
    cells = sorted(set(k[:2] for k in triads))
    for head in HEADS:
        means = defaultdict(list)
        for (task, recipe, idx), group in sorted(triads.items()):
            x = [r["measured"][head] for r in group if head in r["measured"]]
            if len(x) != (7 if head in ("three", "lasting") else 9):
                raise ValueError("unequal time coverage")
            means[task, recipe].append(np.mean(x, axis=0))
        est, rep = resample_mean([means[c] for c in cells], "branch")
        reports[head] = {m: interval(est[i], rep[:, i]) for i, m in enumerate(LABELS)}
        reports[head]["learner-history"] = interval(est[2] - est[1], rep[:, 2] - rep[:, 1])
        reports[head]["history-clock"] = interval(est[1] - est[0], rep[:, 1] - rep[:, 0])
        reports[head]["n"] = sum(head in r["measured"] for r in rows)
    by_group = {}
    for field in ("regime", "source", "task", "recipe"):
        by_group[field] = {}
        for val in sorted(set(r[field] for r in rows)):
            sub = [r for r in rows if r[field] == val]
            scores = {"n": len(sub)}
            for h in HEADS:
                ys = [r["measured"][h] for r in sub if h in r["measured"]]
                if ys:
                    scores[h] = dict(zip(LABELS, map(float, np.mean(ys, axis=0))))
                    scores[h + "_n"] = len(ys)
            by_group[field][val] = scores
    observed = np.stack([r["affine"] for r in rows])
    forecast = np.stack([r["forecast"] for r in rows])
    forecasts = {}
    for i, m in enumerate((*LEVELS, "zero")):
        pred = forecast[:, i] if m != "zero" else np.zeros_like(observed)
        forecasts[m] = np.sqrt(np.mean((pred - observed) ** 2, axis=(0, 1))).tolist()
    # Rank accuracy can be distorted by selecting the largest noisy label.
    # A paired squared-loss difference cancels additive target noise in expectation.
    loss, impact = defaultdict(list), defaultdict(list)
    for (task, recipe, idx), group in sorted(triads.items()):
        adjusted = []
        applied = []
        for r in group:
            pred, obs = r["forecast"], r["affine"]
            adjusted.append(np.mean(pred**2 - 2 * pred * obs, axis=1))
            if r["t"] <= 7:
                applied.append(r["all_effects"][:, [0, 1, -1]])
        loss[task, recipe].append(np.mean(adjusted, axis=0))
        impact[task, recipe].append(np.mean(applied, axis=0))
    e, b = resample_mean([loss[c] for c in cells], "branch")
    mse = {m: [interval(e[i, k], b[:, i, k]) for k in range(2)] for i, m in enumerate(LEVELS)}
    mse["learner-history"] = [
        interval(e[2, k] - e[1, k], b[:, 2, k] - b[:, 1, k]) for k in range(2)
    ]
    e, b = resample_mean([impact[c] for c in cells], "branch")
    restricted = {
        m: [interval(e[i, k], b[:, i, k]) for k in range(3)] for i, m in enumerate(ACTIONS)
    }
    static = {}
    for j, a in enumerate(ACTIONS):
        static[a] = dict(
            immediate=fmean_of(rows, j, 0),
            terminal=fmean_of(rows, j, -1),
            lasting=fmean_of([r for r in rows if r["t"] <= 7], j, -1),
        )
    changed = [r for r in rows if r["choices"][1] != r["choices"][2]]
    return dict(
        groups=by_group,
        n=len(rows),
        n_triads=len(triads),
        estimates=reports,
        choices=actions,
        disagreements=len(changed),
        effect_rmse=forecasts,
        excess_mse=mse,
        restricted_action_effects=restricted,
        unconditional_action_values=static,
    )


def fmean_of(rows, j, h):
    return float(np.mean([r["all_effects"][j, h] for r in rows]))


def analyze_branches(rule):
    models = load(DATA / "models.json.gz")
    rows = [r for row in stream("audit") for r in branch_rows(row, models, rule)]
    return rows, summarize_branches(rows)
