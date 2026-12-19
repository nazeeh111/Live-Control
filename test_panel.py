"""Lock a developed study before running independent test families.

Invoke 'freeze' only on a new experiment. Published tests can be verified offline.
"""

from __future__ import annotations
import argparse
import json
import platform
import subprocess

from benchmark import build, REPS
from controller import load
from develop import sizing
from engine import ROOT, DEV, TEST, SPEC, RECIPES, BLOCKS, STEPS, canonical
from evaluation import limits, panel, replay_panel, verify_fidelity, METHODS
from records import DATA, core, sealed, sha, signature, stream
from trials import jobs

AUDIT_RUNS = 24
DEVELOPMENT = ("recipes", "baselines", "design", "induced", "drops", "validation", "sizing")
DEPENDENCIES = (
    "trials.py",
    "records.py",
    "benchmark.py",
    "features.py",
    "pilots.py",
    "controller.py",
    "enrollment.py",
    "develop.py",
    "heldout.py",
    "evaluation.py",
    "test_panel.py",
    "inference.py",
    "branch_analysis.py",
    "assess.py",
    "costs.py",
    "docs/protocol.md",
    "requirements.txt",
)


def verify_data(name):
    receipt = json.loads((DATA / (name + ".json")).read_text())
    payload = DATA / (name + ".jsonl.gz")
    if sha(payload.read_bytes()) != receipt["sha256"]:
        raise ValueError("unexpected payload " + name)
    if receipt["manifest"]["core"] != core():
        raise ValueError("learner source changed")
    return receipt


def registration():
    plan = json.loads((DATA / "sizing-plan.json").read_text())
    if sizing(list(stream("sizing"))) != plan:
        raise ValueError("cannot reproduce sampling plan")
    inputs = [ROOT / p for p in DEPENDENCIES]
    inputs += [
        DATA / p
        for p in (
            "selected.json",
            "comparators.json",
            "sizing-plan.json",
            "initial.json.gz",
            "models.json.gz",
            "initial.json",
            "models.json",
        )
    ]
    seen = set()
    for name in DEVELOPMENT:
        receipt = verify_data(name)
        inputs.append(DATA / (name + ".json"))
        job_ids = []
        for row in stream(name):
            j = row["job"]
            if j["seed"] in seen or j["task"] not in DEV or j["phase"] != name:
                raise ValueError("contaminated development partition")
            seen.add(j["seed"])
            job_ids.append(j)
        if sha(canonical(job_ids)) != receipt["manifest"]["keys"]:
            raise ValueError("development job list mismatch")
    n = plan["n"]
    seed_sets = {}
    for stage, count in (("test", n), ("audit", AUDIT_RUNS)):
        members = jobs(stage, TEST, RECIPES, count)
        for j in members:
            if j["seed"] in seen:
                raise ValueError("test leakage")
            seen.add(j["seed"])
        seed_sets[stage] = sha(canonical(members))
    return dict(
        format=1,
        code={**core(), **signature(inputs)},
        test=list(TEST),
        dev=list(DEV),
        recipes=list(RECIPES),
        methods=list(METHODS),
        scoring=plan["transform"],
        task_specs=SPEC,
        seed_keys=seed_sets,
        per_cell=n,
        audit_per_cell=AUDIT_RUNS,
        replicates=REPS,
        margin=plan["margin"],
        steps=STEPS * BLOCKS,
        primary="learner-history",
        caps={t: {r: limits(t, r) for r in RECIPES} for t in TEST},
    )


def freeze():
    target = DATA / "freeze.json"
    if not target.exists():
        for directory in (DATA, ROOT / "work" / "journal"):
            for pattern in ("live-*", "own-*", "donor-*", "audit*", "fidelity*"):
                if any(directory.glob(pattern)):
                    raise ValueError("test artifacts already exist before freeze")
    spec = registration()
    if target.exists():
        if json.loads(target.read_text())["specification"] != spec:
            raise ValueError("freeze drift")
        return
    cc = subprocess.run(["c++", "--version"], capture_output=True, text=True, check=True)
    runtime = dict(
        compiler=cc.stdout.splitlines()[0],
        architecture=platform.machine(),
        os=platform.system(),
        python=platform.python_version(),
        binary=sha((ROOT / "build/live.so").read_bytes()),
    )
    sealed(target, dict(specification=spec, runtime=runtime))
    print("Frozen", sha(target.read_bytes()), flush=True)


def verify_lock(binary=False):
    lock = json.loads((DATA / "freeze.json").read_text())
    spec = lock["specification"]
    if binary and sha((ROOT / "build/live.so").read_bytes()) != lock["runtime"]["binary"]:
        raise ValueError("test executable differs from locally frozen executable")
    for name, digest in spec["code"].items():
        path = (ROOT / name).resolve()
        if ROOT not in path.parents or sha(path.read_bytes()) != digest:
            raise ValueError(f"lock mismatch at {name}")
    if spec["test"] != list(TEST) or spec["task_specs"] != SPEC:
        raise ValueError("test panel drift")
    return spec


def execute(mode, workers):
    spec = verify_lock(binary=True)
    n = spec["per_cell"]
    if mode in ("run", "live"):
        for task in TEST:
            verify_lock(binary=True)
            panel("live-" + task, [task], n, True, workers)
    if mode in ("run", "audit"):
        verify_lock(binary=True)
        models = load(DATA / "models.json.gz")
        build(
            "audit",
            AUDIT_RUNS,
            models,
            sha((DATA / "models.json.gz").read_bytes()),
            tasks=TEST,
            workers=workers,
        )
    if mode in ("run", "diagnose"):
        for task in TEST:
            verify_data("live-" + task)
        for task in TEST:
            verify_lock(binary=True)
            replay_panel(task, n, True, workers)
        print("Own-seed replays verified:", verify_fidelity(n), flush=True)
        for task in TEST:
            verify_lock(binary=True)
            replay_panel(task, n, False, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze", "check", "run", "live", "audit", "diagnose"])
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze()
    elif args.mode == "check":
        if registration() != verify_lock():
            raise ValueError("registration drift")
        print("Frozen specification and development partitions verified.")
    else:
        execute(args.mode, args.workers)
