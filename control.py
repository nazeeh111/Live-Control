"""Ask a frozen controller for a decision from a checkpoint without giving it labels."""

import argparse
from itertools import islice
import json

from controller import load
from engine import ACTIONS, Agent, canonical
from features import observe
from records import DATA, stream
from trials import LEVELS


def inspect_point(name, idx, origin, model):
    row = next(islice(stream(name), idx, None))
    parent = row["result"]["parents"][origin]
    a = Agent.load(canonical(parent["state"]))
    vec = observe(a, model.level)
    choice, estimate = model.decide(vec)
    return dict(
        task=a.task,
        recipe=a.recipe,
        seed=a.seed,
        checkpoint=a.digest,
        after_block=len(a.hist),
        tier=model.level,
        action=ACTIONS[choice],
        gate=model.gate,
        immediate_weight=model.mix,
        predicted_effects={
            k: dict(next_block=u, terminal=v)
            for k, u, v in zip(ACTIONS[1:], estimate[::2], estimate[1::2])
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--set",
        dest="name",
        choices=["example", "design", "validation", "induced", "audit"],
        default="example",
    )
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--origin", type=int, choices=range(3), default=0)
    p.add_argument("--tier", choices=LEVELS, default="learner")
    p.add_argument("--initial", action="store_true")
    args = p.parse_args()
    models = load(DATA / ("initial.json.gz" if args.initial else "models.json.gz"))
    print(
        json.dumps(inspect_point(args.name, args.index, args.origin, models[args.tier]), indent=2)
    )
