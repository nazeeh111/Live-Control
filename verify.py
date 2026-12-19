"""Verify study data, lineage partitions, donor assignments and released models."""

from __future__ import annotations
import argparse
from collections import Counter
import math
from statistics import fmean

from benchmark import REPS, cuts
from benchmark import deltas, horizons, behavior
from controller import load
from engine import (
    BLOCKS,
    ACTIONS,
    BLOCK_BATCHES,
    RECIPES,
    DEV,
    TEST,
    SPEC,
    Agent,
    canonical,
    key,
    norm,
    STEPS,
)
from evaluation import METHODS, assignments, check_cost, instruments, verify_fidelity, trace_hash
from features import observe, phase
from heldout import readouts
from records import DATA, stream, sha
from test_panel import DEVELOPMENT, verify_data, verify_lock
from trials import LEVELS, jobs, root, reactive, fixed


def require(ok, message):
    if not ok:
        raise ValueError(message)


def manifest(name):
    receipt = verify_data(name)
    seen = []
    for i, row in enumerate(stream(name)):
        j = row["job"]
        require(
            i == row["index"] and j == root(j["phase"], j["task"], j["recipe"], j["unit"]),
            "wrong root or seed",
        )
        require(row["cpu"] >= 0 and row["wall"] >= 0, "bad timing")
        seen.append(j)
        yield row
    meta = receipt["manifest"]
    require(
        len(seen) == meta["jobs"] and sha(canonical(seen)) == meta["keys"],
        "root list mismatch in " + name,
    )


def branch_check(j, result, actors):
    name = j["phase"]
    which = [p["t"] for p in result["parents"]]
    if name == "drops":
        s = result["screening_scores"]
        first = [i + 1 for i in range(1, len(s)) if s[i] - s[i - 1] <= -0.08]
        require(
            len(s) == result["screened"]
            and (first == which == [len(s)] or (not first and not which and len(s) == BLOCKS - 1)),
            "invalid event inclusion",
        )
        last = len(s)
        src = ("fixed", *LEVELS)[j["unit"] % 4]
        f = fixed if src == "fixed" else actors[src]
    else:
        require(which == cuts(j), "wrong origin plan")
        last = max(which)
        src, f = behavior(j, actors)
    require(
        result["cost"]["train"] == last * STEPS and result["behavior"] == src,
        "parent budget or source",
    )
    prev = []
    for p in result["parents"]:
        a = Agent.load(canonical(p["state"]))
        t = p["t"]
        require((a.seed, a.task, a.recipe) == (j["seed"], j["task"], j["recipe"]), "state identity")
        require(t == len(a.hist) and a.hist[: len(prev)] == prev, "lineage prefix mismatch")
        for b in range(len(prev), t):
            prefix = a.clone()
            prefix.hist = a.hist[:b]
            expected = f(prefix)[0] if b else 0
            require(a.hist[b]["action"] == expected, "wrong parent action")
        prev = a.hist
        require(observe(a, "learner") == p["x"] and phase(a) == p["regime"], "pre-action mismatch")
        if name == "drops":
            require(
                [m["score"] for m in a.hist] == result["screening_scores"],
                "screening scores differ",
            )
        tail_len = BLOCKS - t
        require(len(p["outcomes"]) == REPS, "missing replications")
        ne = {"catch": 48, "cards": 512}.get(a.task, 16)
        for i, rep in enumerate(p["outcomes"]):
            require(len(rep) == len(ACTIONS), "action count mismatch")
            for cell in rep:
                require(cell["tail"] == key("fork", a.seed, t, i), "mispaired fork key")
                c = cell["cost"]
                require(
                    c["train"] == tail_len * STEPS
                    and c["actor"] == c["critic"] == c["train"] * (1 if a.recipe == "a2c" else 3)
                    and c["probe"] == 0
                    and c["eval_episodes"] == len(horizons(t)) * ne,
                    "branch budget",
                )
                require(
                    len(cell["raw"]) == len(horizons(t)) and all(map(math.isfinite, cell["raw"])),
                    "bad branch readout",
                )
        require(p["y"] == deltas(a.task, p["outcomes"]), "bad paired effect")


def check_development(include_test=False, partial=False):
    initial = load(DATA / "initial.json.gz")
    final = load(DATA / "models.json.gz") if (DATA / "models.json.gz").exists() else None
    identities = set()
    for name in (*DEVELOPMENT, *(["audit"] if include_test else [])):
        if partial and not (DATA / (name + ".json")).exists():
            continue
        counts = Counter()
        sources = Counter()
        roots = 0
        for row in manifest(name):
            j = row["job"]
            require(
                j["phase"] == name and j["task"] in (TEST if name == "audit" else DEV),
                "partition mismatch",
            )
            require(j["seed"] not in identities, "reused training seed")
            identities.add(j["seed"])
            roots += 1
            result = row["result"]
            if name in ("design", "induced", "drops", "validation", "audit"):
                models = None if name == "design" else final if name == "audit" else initial
                branch_check(j, result, models)
                counts.update(p["regime"] for p in result["parents"])
                sources[result["behavior"]] += 1
            elif name == "sizing":
                for m in METHODS:
                    check_cost(j, result[m], m)
        print(name, roots, dict(counts), dict(sources), flush=True)
    return identities


def check_live(j, m, out, tools):
    recipes, control, models = tools
    recipe = j["recipe"]
    cfg = control[recipe]
    check_cost(j, out, m)
    require(
        len(out["blocks"]) == len(out["schedule"]) == len(out["digests"]) == BLOCKS, "truncated run"
    )
    params = recipes[recipe]
    require(params == out["params"], "wrong deployment settings")
    a = Agent(j["task"], recipe, j["seed"], **params)
    rejected = skipped = 0
    for i, b in enumerate(out["blocks"]):
        s = b["metrics"]
        e = b["evaluation"]
        score = norm(a.task, math.fsum(e["returns"]) / len(e["returns"]))
        require(
            len(e["returns"]) == len(e["lengths"]) == readouts(a.task, i == BLOCKS - 1)
            and all(0 < n <= SPEC[a.task]["limit"] for n in e["lengths"])
            and e["steps"] == sum(e["lengths"])
            and e["seed"] == key("independent-audit", a.seed, i)
            and math.isclose(e["mean"], fmean(e["returns"]), abs_tol=1e-12)
            and score == e["score"] == out["scores"][i],
            "bad evaluation",
        )
        require(s["info"] == ({"rule": 1, "history": 1, "learner": 2}.get(m, 0)), "wrong access")
        expected = 0
        if i and m in LEVELS:
            x = observe(a, m)
            require(x == b["x"], "bad decision features")
            expected, pred = models[m].decide(x)
            require(pred == out["predictions"][i - 1], "bad effect forecast")
        elif m == "schedule":
            expected = cfg["schedule"][i]
        elif i and m == "rule":
            expected = reactive(cfg["threshold"])(a)[0]
        elif m == "hoof":
            require(len(s["candidates"]) == BLOCK_BATCHES, "HOOF candidate count")
            for record in s["candidates"]:
                feasible = [k for k in range(4) if record[k * 3] <= cfg["bound"]]
                rejected += 4 - len(feasible)
                skipped += not feasible
                best = max(feasible, key=lambda k: record[k * 3 + 1]) if feasible else -1
                require(record[-1] == best, "HOOF sample KL or WIS mismatch")
        require(out["schedule"][i] == s["action"] == expected, "wrong intervention")
        a.hist.append(s)
    if m == "hoof":
        require(out["rejected"] == rejected and out["skipped"] == skipped, "candidate accounting")
    require(out["digest"] == out["digests"][-1] and out["final"] == e["mean"], "wrong endpoint")
    for k in ("train", "actor", "critic", "eval_episodes", "eval_steps", "probe", "telemetry"):
        require(sum(b["charge"][k] for b in out["blocks"]) == out["cost"][k], "bad cost " + k)


def verify_test(identities):
    spec = verify_lock()
    n = spec["per_cell"]
    tools = instruments()
    for t in TEST:
        live = {}
        order = []
        for row in manifest("live-" + t):
            j = row["job"]
            require(j["seed"] not in identities, "reused test seed")
            identities.add(j["seed"])
            order.append(j)
            require(set(row["result"]) == set(METHODS), "missing competitor")
            for m, out in row["result"].items():
                check_live(j, m, out, tools)
            starts = set(out["digests"][0] for m, out in row["result"].items() if m != "hoof")
            require(len(starts) == 1, "nonpaired start")
            live[j["recipe"], j["unit"]] = row
        require(order == jobs("test", [t], RECIPES, n), "live test identities")
        for r in RECIPES:
            schedules = {tuple(live[r, i]["result"]["clock"]["schedule"]) for i in range(n)}
            require(len(schedules) == 1, "clock should be seed invariant")
        for prefix in ("own-", "donor-"):
            assigned = {r: assignments(t, r, n) for r in RECIPES}
            for row, job in zip(manifest(prefix + t), order, strict=True):
                require(row["job"] == job, "schedule recipient mismatch")
                r, i = job["recipe"], job["unit"]
                d = row["result"]
                match = {"donor": i, "block": None} if prefix == "own-" else assigned[r][i]
                require(d["block"] == match["block"] and d["donor"] == match["donor"], "bad match")
                donor = live[r, d["donor"]]
                require(d["donor_seed"] == donor["job"]["seed"], "donor seed")
                for m in LEVELS:
                    v = d["tiers"][m]
                    check_cost(job, v, "schedule")
                    require(v["schedule"] == donor["result"][m]["schedule"], "tape differs")
                    orig = live[r, i]["result"][m]
                    if v["schedule"] == orig["schedule"]:
                        require(v["trace_sha256"] == trace_hash(orig), "replay mismatch")
        print(t, n * len(RECIPES), "paired roots, schedules and traces verified", flush=True)
    verify_fidelity(n)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--partial-development", action="store_true")
    p.add_argument("--development", action="store_true")
    args = p.parse_args()
    full = not (args.partial_development or args.development)
    ids = check_development(full, args.partial_development)
    if full:
        verify_test(ids)
    print(len(ids), "unique roots checked", flush=True)
