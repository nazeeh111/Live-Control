"""Matched potential outcomes from entire checkpoints. No learned continuation."""
from __future__ import annotations
import argparse
import json
from functools import partial
from statistics import fmean
from engine import ACTIONS, Agent, key, ROOT, DEV, RECIPES, BLOCKS, norm
from features import observe, phase
from records import DATA, stage, signature
from trials import LEVELS, jobs, launch, cost_block, add, fixed

REPS = 4


def horizons(t):
    # One-block, three-block (where observable) and terminal readouts.
    return sorted({1, min(3, BLOCKS-t), BLOCKS-t})


def continuation(a, choice, rep):
    """Clone, replace only future random streams, act once, then use the base recipe."""
    b = a.clone()
    t = len(a.hist)
    tail = key("fork", a.seed, t, rep)
    cost = dict(eval_steps=0, eval_episodes=0, workers=1)
    measurements = []
    ne = {"catch":48, "cards":512}.get(a.task, 16)
    when = horizons(t)
    for h in range(1, BLOCKS-t+1):
        s = b.train(choice if h == 1 else 0, info=0, tail=tail if h == 1 else None)
        add(cost, **cost_block(s, b.recipe))
        if h in when:
            ev = b.evaluate(key("readout", a.seed, t, rep, h), ne)
            add(cost, eval_steps=ev["steps"], eval_episodes=ne)
            measurements.append(ev["mean"])
    return dict(tail=tail, raw=measurements, digest=b.digest, cost=cost)


def deltas(task, outcomes):
    """Targets ordered by intervention, then by horizon (immediate, final)."""
    reps = []
    for cells in outcomes:
        row = []
        for action in range(1, len(ACTIONS)):
            for slot in (0, -1):
                row.append(norm(task, cells[action]["raw"][slot]) -
                           norm(task, cells[0]["raw"][slot]))
        reps.append(row)
    return [fmean(col) for col in zip(*reps)]


def branch(a, reps):
    frame = a.dump()
    # Exercise the real decoder for every benchmark checkpoint.
    b = Agent.load(frame)
    if b.dump() != frame:
        raise ValueError("noncanonical restart")
    x, regime = observe(b, "learner"), phase(b)
    outcomes = [[continuation(b, j, rep) for j in range(len(ACTIONS))]
                for rep in range(reps)]
    if b.dump() != frame:
        raise AssertionError("parent modified")
    return dict(t=len(a.hist), state=json.loads(frame), x=x, regime=regime,
                outcomes=outcomes, y=deltas(a.task, outcomes))


def cuts(job):
    # Random origins balanced within early, middle and late thirds. The
    # origin index is fixed before training, independent of return or diagnosis.
    return [1+3*i+(job["unit"]+key("origin",job["phase"],job["task"],
                                    job["recipe"],i,job["unit"]//3))%3 for i in range(3)]


def behavior(job, models=None):
    if models is None:
        if job["unit"] % 2 == 0:
            return "fixed", fixed
        def explore(a):
            u = key("explore", job["seed"], len(a.hist)) % 8
            return (0 if u < 4 else u-3), None
        return "random", explore
    variants = list(LEVELS) if job["phase"] == "induced" else ["fixed", *LEVELS]
    mode = variants[job["unit"] % len(variants)]
    return mode, fixed if mode == "fixed" else models[mode]


def collect(job, recipes, models, reps):
    mode, policy = behavior(job, models)
    which = cuts(job)
    a = launch(job, recipes[job["recipe"]])
    parents, cost = [], dict(workers=1)
    for t in range(1, max(which)+1):
        j = policy(a)[0] if a.hist else 0
        s = a.train(j, info=2)
        add(cost, **cost_block(s, a.recipe))
        if t in which:
            parents.append(branch(a, reps))
    return dict(behavior=mode, cost=cost, parents=parents)


def build(name, n, models=None, model_hash=None, reps=REPS, tasks=DEV, workers=2):
    recipes = json.loads((DATA/"selected.json").read_text())
    cfg = dict(recipes=recipes, models=model_hash, reps=reps, actions=ACTIONS,
               code=signature([ROOT / p for p in ("benchmark.py", "features.py", "trials.py")]))
    cfg["actions"] = list(ACTIONS)
    stage(name, jobs(name, tasks, RECIPES, n),
          partial(collect, recipes=recipes, models=models, reps=reps), cfg, workers)


if __name__ == "__main__":
    build("design", 18)
