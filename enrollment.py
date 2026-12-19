"""Training-only enrichment for naturally observed, infrequent score drops."""

from functools import partial
import json
from benchmark import branch, REPS
from engine import ROOT, DEV, RECIPES, BLOCKS
from features import phase
from records import DATA, stage, signature
from trials import LEVELS, launch, jobs, add, cost_block, fixed

N_ENROLL = 32


def first_drop(job, recipes, models):
    """Never inspect a future branch to decide whether to enroll the state."""
    source = ("fixed", *LEVELS)[job["unit"] % 4]
    policy = fixed if source == "fixed" else models[source]
    a = launch(job, recipes[job["recipe"]])
    points = []
    cost = dict(workers=1)
    for _ in range(1, BLOCKS):
        j = policy(a)[0] if a.hist else 0
        s = a.train(j, info=2)
        add(cost, **cost_block(s, a.recipe))
        if phase(a) == "unstable":
            points.append(branch(a, REPS))
            break
    return dict(
        behavior=source,
        cost=cost,
        parents=points,
        screened=len(a.hist),
        screening_scores=[x["score"] for x in a.hist],
    )


def enrich(models, digest, workers=2):
    recipes = json.loads((DATA / "selected.json").read_text())
    cfg = dict(
        recipes=recipes,
        models=digest,
        reps=REPS,
        trigger="first score decline >= .08 through block 9",
        code=signature(
            [
                ROOT / p
                for p in (
                    "enrollment.py",
                    "benchmark.py",
                    "features.py",
                    "controller.py",
                    "trials.py",
                )
            ]
        ),
    )
    stage(
        "drops",
        jobs("drops", DEV, RECIPES, N_ENROLL),
        partial(first_drop, recipes=recipes, models=models),
        cfg,
        workers,
    )
