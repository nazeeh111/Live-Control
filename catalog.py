"""Index the replayable parent states and all replicated continuations."""

import argparse
import csv
import gzip
import io
from itertools import islice

from benchmark import REPS, deltas, horizons
from engine import ACTIONS, ROOT, Agent, canonical, key, norm
from features import KEYS, observe, phase
from records import atomic, stream
from test_panel import verify_data

BANKS = ("design", "induced", "drops", "validation", "audit")


def checkpoint(bank, index, origin):
    if bank not in ("example", *BANKS) or min(index, origin) < 0:
        raise ValueError("unknown bank or negative position")
    row = next(islice(stream(bank), index, None), None)
    if row is None or row["index"] != (1 if bank == "example" else index):
        raise ValueError("no such record in " + bank)
    ps = row["result"]["parents"]
    if origin >= len(ps):
        raise ValueError("no such origin in this record, see results/checkpoints.csv")
    return ps[origin]


def put(name, table, check):
    path = ROOT / "results" / name
    raw = table.getvalue().encode()
    if check:
        data = path.read_bytes()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        if data != raw:
            raise ValueError("catalog changed at " + name)
    else:
        if path.suffix == ".gz":
            raw = gzip.compress(raw, compresslevel=6, mtime=0)
        atomic(path, raw)


def build(check):
    states, trials = io.StringIO(newline=""), io.StringIO(newline="")
    write = csv.writer(states, lineterminator="\n").writerow
    add = csv.writer(trials, lineterminator="\n").writerow
    identity = ["bank", "index", "origin", "task", "recipe", "unit", "seed", "after_block"]
    write([*identity, "regime", "source", "state_sha256", "frame_sha256", *KEYS])
    add(
        [
            *identity,
            "rep",
            "tail",
            "action",
            "train_steps",
            "eval_steps",
            "raw_next",
            "raw_third",
            "raw_final",
            "delta_next",
            "delta_third",
            "delta_final",
            "end_sha256",
        ]
    )
    seen = set()
    branches = 0
    for bank in BANKS:
        verify_data(bank)
        n = 0
        for i, row in enumerate(stream(bank)):
            j = row["job"]
            if j["phase"] != bank or row["index"] != i:
                raise ValueError("record outside its partition")
            for origin, p in enumerate(row["result"]["parents"]):
                t, task, seed = p["t"], j["task"], j["seed"]
                a = Agent.load(canonical(p["state"]))
                if (seed, t) in seen or (a.task, a.recipe, a.seed, len(a.hist)) != (
                    task,
                    j["recipe"],
                    seed,
                    t,
                ):
                    raise ValueError("unexpected parent")
                seen.add((seed, t))
                n += 1
                ident = [bank, i, origin, task, j["recipe"], j["unit"], seed, t]
                v = observe(a, "learner")
                if v != p["x"] or phase(a) != p["regime"]:
                    raise ValueError("pre-action signals differ")
                write(
                    [
                        *ident,
                        p["regime"],
                        row["result"]["behavior"],
                        a.digest,
                        p["state"]["sha256"],
                        *v,
                    ]
                )
                outcomes = p["outcomes"]
                if len(outcomes) != REPS or deltas(task, outcomes) != p["y"]:
                    raise ValueError("incorrect paired labels")
                times = horizons(t)
                for rep, runs in enumerate(outcomes):
                    control = dict(zip(times, runs[0]["raw"], strict=True))
                    for action, result in zip(ACTIONS, runs, strict=True):
                        if result["tail"] != key("fork", seed, t, rep):
                            raise ValueError("unmatched random stream")
                        c = result["cost"]
                        raw = dict(zip(times, result["raw"], strict=True))
                        delta = {k: norm(task, r) - norm(task, control[k]) for k, r in raw.items()}
                        add(
                            [
                                *ident,
                                rep,
                                result["tail"],
                                action,
                                c["train"],
                                c["eval_steps"],
                                raw[1],
                                raw.get(3),
                                result["raw"][-1],
                                delta[1],
                                delta.get(3),
                                delta[times[-1]],
                                result["digest"],
                            ]
                        )
                        branches += 1
        print(bank, n, "checkpoints", flush=True)
    if branches != len(seen) * len(ACTIONS) * REPS:
        raise ValueError("missing continuation")
    put("checkpoints.csv", states, check)
    put("replicates.csv.gz", trials, check)
    print(len(seen), "unique checkpoints,", branches, "replicated continuations")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    build(cli.parse_args().check)
