"""Paired deployments and a separate, post hoc schedule-assignment experiment."""

from __future__ import annotations
from functools import partial
import itertools
import json

from controller import load
from heldout import readouts, run_trace
from engine import BLOCKS, STEPS, BLOCK_BATCHES, SPEC, ROOT, TEST, RECIPES, canonical, key
from records import DATA, sealed, sha, stage, stream, signature
from trials import LEVELS, jobs, fixed, tape, reactive, deploy, episodes

METHODS = ("fixed", "schedule", "rule", "hoof", *LEVELS)
FILES = ("selected.json", "comparators.json", "models.json.gz")
GROUP = 4
DERANGEMENTS = tuple(
    p for p in itertools.permutations(range(GROUP)) if all(i != j for i, j in enumerate(p))
)


def limits(task, recipe, detailed=True):
    samples = STEPS * BLOCKS
    ep = (
        (BLOCKS - 1) * readouts(task, False) + readouts(task, True)
        if detailed
        else (BLOCKS - 1) * episodes(task) + episodes(task, True)
    )
    return dict(
        train=samples,
        actor=(3 if recipe == "ppo" else 1) * samples * 4,
        critic=(3 if recipe == "ppo" else 1) * samples,
        probe=4 * samples,
        telemetry=samples,
        eval_steps=int(SPEC[task]["limit"]) * ep,
        eval_episodes=ep,
        boot=samples,
        workers=1,
        decisions=BLOCKS - 1,
        updates=5 * (6 if recipe == "ppo" else 1) * BLOCK_BATCHES * BLOCKS,
    )


def check_cost(job, result, method):
    budget = limits(job["task"], job["recipe"], "blocks" in result or "trace_sha256" in result)
    c = result["cost"]
    if any(not 0 <= c[k] <= v for k, v in budget.items()):
        raise AssertionError(f"deployment cap exceeded: {method} {c} vs {budget}")
    for k in ("train", "eval_episodes", "critic", "workers"):
        if c[k] != budget[k]:
            raise AssertionError(f"incomplete deployment: {method} {k}")
    multiplier = 4 if method == "hoof" else 1
    if (
        c["actor"] != multiplier * c["critic"]
        or c["probe"] != (budget["probe"] if method == "hoof" else 0)
        or c["telemetry"] != (budget["train"] if method == "learner" else 0)
    ):
        raise AssertionError("unexpected candidate or telemetry charge")


def instruments():
    recipes = json.loads((DATA / "selected.json").read_text())
    control = json.loads((DATA / "comparators.json").read_text())
    models = load(DATA / "models.json.gz")
    return recipes, control, models


def paired(job, instruments, detailed):
    recipes, control, models = instruments
    recipe = job["recipe"]
    params, c = recipes[recipe], control[recipe]
    rules = {
        "fixed": (fixed, 0, 0.0),
        "schedule": (tape(c["schedule"]), 0, 0.0),
        "rule": (reactive(c["threshold"]), 1, 0.0),
        "hoof": (fixed, 0, c["bound"]),
    }
    rules.update({level: (models[level], i, 0.0) for i, level in enumerate(LEVELS)})
    out = {}
    # Counterbalance host contention, with no order dependence in any learner RNG.
    for m in sorted(METHODS, key=lambda name: key("method-order", job["seed"], name)):
        f, info, bound = rules[m]
        out[m] = (
            run_trace(job, params, f, info=info, bound=bound)
            if detailed
            else deploy(job, params, f, info=info, bound=bound)
        )
        check_cost(job, out[m], m)
    return out


def settings():
    paths = [DATA / p for p in FILES] + [
        ROOT / p
        for p in (
            "controller.py",
            "features.py",
            "evaluation.py",
            "heldout.py",
            "trials.py",
            "records.py",
        )
    ]
    return signature(paths)


def panel(name, tasks, n, detailed, workers=2):
    phase = "test" if detailed else "sizing"
    stage(
        name,
        jobs(phase, tasks, RECIPES, n),
        partial(paired, instruments=instruments(), detailed=detailed),
        dict(inputs=settings(), detailed=detailed, n=n),
        workers,
    )


def assignments(task, recipe, n):
    """Random blocking followed by one uniform permutation of each block.

    Draw ordered keys independently of all scores and schedules. The parties
    in each block are also the dependence cluster for paired inference.
    """
    if n % GROUP or n < GROUP:
        raise ValueError("balanced donor groups required")
    order = sorted(range(n), key=lambda i: key("block", task, recipe, i))
    rows = {}
    for k in range(0, n, GROUP):
        group = order[k : k + GROUP]
        # Rejection avoids modulo bias, including for a non-power-of-two count.
        r = 0
        while True:
            v = key("derange", task, recipe, k, r)
            if v < 2**64 - (2**64 % len(DERANGEMENTS)):
                break
            r += 1
        perm = DERANGEMENTS[v % len(DERANGEMENTS)]
        for i, receiver in enumerate(group):
            rows[receiver] = dict(block=k // GROUP, donor=group[perm[i]])
    if set(d["donor"] for d in rows.values()) != set(rows):
        raise ValueError("non-bijective matching")
    return rows


def trace_hash(out):
    return sha(canonical([out["digests"], [block["evaluation"] for block in out["blocks"]]]))


def check_same(old, new):
    if (
        old["schedule"] != new["schedule"]
        or old["scores"] != new["scores"]
        or trace_hash(old) != trace_hash(new)
    ):
        raise AssertionError("own-seed fidelity failed")


def replay_row(job, live, own, n):
    r, i = job["recipe"], job["unit"]
    match = dict(donor=i, block=None) if own else assignments(job["task"], r, n)[i]
    donor = live[r, match["donor"]]
    original = live[r, i]
    results = {}
    for level in LEVELS:
        source = donor["result"][level]
        paid = run_trace(job, source["params"], tape(source["schedule"]), info=0)
        check_cost(job, paid, "schedule")
        if own:
            check_same(original["result"][level], paid)
        paid["trace_sha256"] = trace_hash(paid)
        paid["audit_steps"] = [b["evaluation"]["steps"] for b in paid.pop("blocks")]
        results[level] = paid
    return dict(**match, donor_seed=donor["job"]["seed"], tiers=results)


def replay_panel(task, n, own, workers=2):
    name = "live-" + task
    rows = list(stream(name))
    live = {(r["job"]["recipe"], r["job"]["unit"]): r for r in rows}
    if len(live) != len(rows) or [r["job"] for r in rows] != jobs("test", [task], RECIPES, n):
        raise AssertionError("mismatched live identities")
    phase = ("own-" if own else "donor-") + task
    stage(
        phase,
        [r["job"] for r in rows],
        partial(replay_row, live=live, own=own, n=n),
        dict(input=sha((DATA / (name + ".jsonl.gz")).read_bytes()), code=settings(), own=own),
        workers,
    )


def verify_fidelity(n):
    matches = 0
    for task in TEST:
        rows = stream("live-" + task)
        replays = stream("own-" + task)
        count = 0
        for a, b in zip(rows, replays, strict=True):
            if a["job"] != b["job"] or b["result"]["donor_seed"] != a["job"]["seed"]:
                raise ValueError("wrong self assignment")
            count += 1
            for level in LEVELS:
                x = a["result"][level]
                y = b["result"]["tiers"][level]
                if (
                    x["digests"] != y["digests"]
                    or trace_hash(x) != y["trace_sha256"]
                    or x["scores"] != y["scores"]
                    or x["schedule"] != y["schedule"]
                ):
                    raise ValueError("failed replay")
                matches += 1
        if count != len(RECIPES) * n:
            raise ValueError("incomplete replay")
    sealed(
        DATA / "fidelity.json",
        dict(
            matched=matches,
            mismatches=0,
            matches_per_run=BLOCKS,
            comparisons=["digests", "schedule", "scores", "episode traces"],
        ),
    )
    return matches
