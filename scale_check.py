"""Reconstruct the exploratory scale check from its rounded console log.

The policy never consumes these reference values. Re-evaluate the same keys to
count exact audit steps, and debit both the original and the verification run.
"""

from __future__ import annotations

import json
import time
from engine import Agent, DEV, RECIPES, key, BLOCKS
from records import DATA, sealed
from trials import cost_block, add


def main():
    source = json.loads((DATA / "smoke.json").read_text())
    start = time.process_time()
    wall = time.monotonic()
    rows = []
    for task in DEV:
        for recipe in RECIPES:
            ref = source["timing"][len(rows)]
            if ref[:2] != [task, recipe]:
                raise ValueError("wrong exploratory run")
            seed = key("smoke", task, recipe)
            a = Agent(task, recipe, seed, 0.03 if recipe == "a2c" else 0.008, 0.01)
            cost = dict(workers=1)
            raw, current = [], []
            for i in range(BLOCKS):
                m = a.train()
                ev = a.evaluate(key("bench-eval", seed, i), 16)
                add(cost, **cost_block(m, recipe), eval_steps=ev["steps"], eval_episodes=16)
                raw.append(ev["mean"])
                current.append(ev["score"])
            old = [v / 18 if task == "chain" else s for v, s in zip(raw, current)]
            if [round(s, 3) for s in old] != ref[2]:
                raise AssertionError("exploratory timing log not reproduced")
            if [m["kl"], m["entropy"]] != ref[3:5]:
                raise AssertionError("end-state statistics changed")
            rows.append(
                dict(task=task, recipe=recipe, seed=seed, cost=cost, raw=raw, current=current)
            )
    out = DATA / "scale-check.json"
    if out.exists():
        if json.loads(out.read_text())["rows"] != rows:
            raise ValueError("scale check differs from published")
    else:
        sealed(out, dict(rows=rows, cpu=time.process_time() - start, wall=time.monotonic() - wall))
    print("Reproduced all ten exploratory trajectories after the chain anchor revision.")


if __name__ == "__main__":
    main()
