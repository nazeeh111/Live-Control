"""Development-only recipe and baseline selection. No held-out trajectories."""
from itertools import product
import json
from statistics import fmean
import sys
from engine import DEV, RECIPES, ROOT
from records import DATA, stage, stream, sealed
from trials import jobs, deploy, fixed, tape, reactive

RATES = dict(a2c=[.012, .03, .065], ppo=[.003, .008, .018])
COEFS = [0., .01]
SCHEDULES = {
    "decay": "0000001111", "early": "0222200000", "anneal": "0222000111",
    "warm": "0111000000", "late": "0000002222", "cycle": "0210210210",
    "boost": "0222222222", "cool": "0111111111", "entropy": "0333000000",
}
THRESHOLDS = [.03, .08, .15]
BOUNDS = [.01, .03, .08]


def sweep(job):
    results = []
    for rate, ent in product(RATES[job["recipe"]], COEFS):
        results.append(deploy(job, dict(lr=rate, ent=ent), fixed))
    return results


def compare(job):
    params = RECIPES_SELECTED[job["recipe"]]
    out = {"fixed":deploy(job, params, fixed)}
    for name, actions in SCHEDULES.items():
        out[name] = deploy(job, params, tape(list(map(int, actions))))
    for th in THRESHOLDS:
        out[f"rule{th}"] = deploy(job, params, reactive(th), info=1)
    for th in BOUNDS:
        out[f"hoof{th}"] = deploy(job, params, fixed, bound=th)
    return out


def choose(name, recipe, columns):
    rows = [row["result"] for row in stream(name) if row["job"]["recipe"] == recipe]
    values = {i:fmean(row[i]["scores"][-1] for row in rows) for i in columns}
    print(recipe, values, flush=True)
    return max(values, key=values.get)


def select_recipe():
    config = dict(rates=RATES, entropies=COEFS, criterion="mean final score")
    stage("recipes", jobs("recipes", DEV, RECIPES, 8), sweep, config)
    selected = {}
    for r in RECIPES:
        choices = list(product(RATES[r], COEFS))
        lr, ent = choices[choose("recipes", r, range(len(choices)))]
        selected[r] = dict(lr=lr, ent=ent)
    sealed(DATA / "selected.json", selected)
    return selected


def select_baseline():
    stage("baselines", jobs("baselines", DEV, RECIPES, 8), compare,
          dict(recipes=RECIPES_SELECTED, schedule=SCHEDULES, thresholds=THRESHOLDS, kl=BOUNDS))
    best = {}
    for r in RECIPES:
        sched = choose("baselines", r, SCHEDULES)
        rule = choose("baselines", r, ["rule"+str(q) for q in THRESHOLDS])
        hoof = choose("baselines", r, ["hoof"+str(q) for q in BOUNDS])
        best[r] = dict(name=sched, schedule=list(map(int, SCHEDULES[sched])),
                       threshold=float(rule[4:]), bound=float(hoof[4:]))
    sealed(DATA / "comparators.json", best)
    return best


if __name__ == "__main__":
    RECIPES_SELECTED = select_recipe()
    if "--recipes-only" not in sys.argv:
        select_baseline()
