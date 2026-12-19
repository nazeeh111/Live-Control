"""Verify a paired branch directly from released state using only the standard library."""

import argparse
import json

from benchmark import continuation, horizons
from catalog import BANKS
from catalog import checkpoint as get_checkpoint
from engine import ACTIONS, Agent, canonical
from features import observe, phase


def replay(checkpoint, rep, intervention):
    if not 1 <= intervention < len(ACTIONS):
        raise ValueError("specify a non-control intervention")
    if not 0 <= rep < len(checkpoint["outcomes"]):
        raise ValueError("unavailable replicate")
    frame = canonical(checkpoint["state"])
    parent = Agent.load(frame)
    if (
        parent.dump() != frame
        or len(parent.hist) != checkpoint["t"]
        or phase(parent) != checkpoint["regime"]
        or observe(parent, "learner") != checkpoint["x"]
    ):
        raise AssertionError("initial state mismatch")
    output = dict(
        task=parent.task,
        recipe=parent.recipe,
        seed=parent.seed,
        checkpoint=parent.digest,
        after=len(parent.hist),
        horizons=horizons(len(parent.hist)),
        replicate=rep,
    )
    for index in (0, intervention):
        result = continuation(Agent.load(frame), index, rep)
        expected = checkpoint["outcomes"][rep][index]
        if result != expected:
            mismatch = {
                field: dict(expected=expected.get(field), actual=result.get(field))
                for field in sorted(set(result) | set(expected))
                if expected.get(field) != result.get(field)
            }
            raise AssertionError(f"{ACTIONS[index]} continuation differs: {mismatch}")
        output[ACTIONS[index]] = result
    treatment = output[ACTIONS[intervention]]
    if (
        output["keep"]["tail"] != treatment["tail"]
        or output["keep"]["cost"]["train"] != treatment["cost"]["train"]
    ):
        raise AssertionError("unpaired continuation")
    output["verified"] = True
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", default="example", dest="name", choices=("example", *BANKS))
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--origin", type=int, default=0, choices=range(3))
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--action", choices=ACTIONS[1:], default="slow")
    args = parser.parse_args()
    point = get_checkpoint(args.name, args.index, args.origin)
    print(json.dumps(replay(point, args.rep, ACTIONS.index(args.action)), indent=2))
