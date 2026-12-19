"""Fit, collect controller-induced states, validate and run the sizing pilot."""

from __future__ import annotations
import argparse
import json
from statistics import fmean, stdev
import math
import time

from benchmark import build
from enrollment import enrich
from controller import fit_all, load, save
from engine import ROOT, TEST, DEV, RECIPES
from evaluation import panel, METHODS
from records import DATA, sealed, sha, stream, signature
from trials import LEVELS

PILOT = 32
NI = 0.02
HW = 0.01
MAX_N = 256
MIN_N = 64


def train_model(final):
    tic, cpu = time.monotonic(), time.process_time()
    name = "models" if final else "initial"
    train_sets = ["design", "induced", "drops"] if final else ["design"]
    groups = train_sets + (["validation"] if final else [])
    dest = DATA / (name + ".json.gz")
    receipt = DATA / (name + ".json")
    inputs = signature(
        [DATA / (n + ".jsonl.gz") for n in groups] + [ROOT / "controller.py", ROOT / "features.py"]
    )
    if receipt.exists():
        info = json.loads(receipt.read_text())
        if info["inputs"] != inputs or info["sha256"] != sha(dest.read_bytes()):
            raise ValueError(f"superseded {name}")
        return load(dest), info["sha256"]
    seen = set()
    banks = {}
    for g in groups:
        banks[g] = []
        for record in stream(g):
            j = record["job"]
            if j["seed"] in seen or j["task"] not in DEV or j["phase"] != g:
                raise ValueError("train/validation leakage")
            seen.add(j["seed"])
            banks[g].extend({k: p[k] for k in ("x", "y")} for p in record["result"]["parents"])
    train = [sample for g in train_sets for sample in banks[g]]
    models, selection = fit_all(train, banks.get("validation"))
    save(dest, models)
    checked = load(dest)
    for level in LEVELS:
        for p in train:
            if checked[level].decide(p["x"]) != models[level].decide(p["x"]):
                raise AssertionError("deployment tree differs from fit")
    digest = sha(dest.read_bytes())
    sealed(
        receipt,
        dict(
            inputs=inputs,
            sha256=digest,
            search=selection,
            chosen={
                k: dict(mix=m.mix, gate=m.gate, leaf=m.leaf, nodes=sum(map(len, m.trees)))
                for k, m in models.items()
            },
            train=len(train),
            validation=len(banks.get("validation", [])),
            cpu=time.process_time() - cpu,
            wall=time.monotonic() - tic,
        ),
    )
    print(name, digest, flush=True)
    return checked, digest


def sizing(rows):
    values = [r["result"][m]["scores"][-1] for r in rows for m in METHODS]
    frac = fmean(not 0 <= z <= 1 for z in values)
    extremes = fmean(z < -1 or z > 2 for z in values)
    transform = "asinh" if extremes > 0.01 else "affine"
    to_score = (lambda z: math.asinh(z) / math.asinh(1.0)) if transform == "asinh" else float
    cells = {}
    for t in DEV:
        for alg in RECIPES:
            group = [r for r in rows if (r["job"]["task"], r["job"]["recipe"]) == (t, alg)]
            if len(group) != PILOT or len({r["job"]["seed"] for r in group}) != PILOT:
                raise ValueError("pilot must have independent runs")
            x = [r["result"] for r in group]
            diff = [
                to_score(a["learner"]["scores"][-1]) - to_score(a["history"]["scores"][-1])
                for a in x
            ]
            cells[t + "-" + alg] = dict(
                sd=stdev(diff),
                mean=fmean(diff),
                raw_sd=stdev(a[m]["final"] for a in x for m in METHODS),
                scaled_sd=stdev(a[m]["scores"][-1] for a in x for m in METHODS),
            )
    s = max(c["sd"] for c in cells.values())
    unrounded = (1.96 * 1.5 * s / HW) ** 2 / (len(TEST) * len(RECIPES))
    n = max(MIN_N, min(MAX_N, 4 * math.ceil(unrounded / 4)))
    return dict(
        pilot_per_cell=PILOT,
        extremes=extremes,
        outside_unit=frac,
        cells=cells,
        worst_sd=s,
        planned_halfwidth=HW,
        transform=transform,
        margin=NI,
        proposed_n=unrounded,
        n=n,
        test_seeds=n * len(TEST) * len(RECIPES),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stop", choices=["initial", "induced", "validation", "models", "pilot"], default="pilot"
    )
    args = parser.parse_args()
    build("design", 18)
    models, digest = train_model(False)
    if args.stop == "initial":
        return
    build("induced", 18, models, digest)
    if args.stop == "induced":
        return
    enrich(models, digest)
    build("validation", 12, models, digest)
    if args.stop == "validation":
        return
    train_model(True)
    if args.stop == "models":
        return
    panel("sizing", DEV, PILOT, False)
    plan = sizing(list(stream("sizing")))
    sealed(DATA / "sizing-plan.json", plan)
    print(plan, flush=True)


if __name__ == "__main__":
    main()
